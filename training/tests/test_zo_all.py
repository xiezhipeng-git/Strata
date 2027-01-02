"""Offline tests for forward-only dictionary fitting and guarded two-sided ZO."""
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING / 'bench'))
import zo_all as z  # noqa: E402
from zo.forward_basis import Score, dual_keys, fit_projection, search  # noqa: E402


def test_dual_controls_and_local_scale():
    x = torch.tensor([[1., 1., 0.], [0., 1., 1.]])
    protect = torch.tensor([[0., 1., 0.]])
    a = dual_keys(x, protect, .00001)
    torch.testing.assert_close(x @ a.T, torch.eye(2), atol=.0001, rtol=0)
    torch.testing.assert_close(protect @ a.T, torch.zeros(1, 2), atol=.0001, rtol=0)
    f = fit_projection(x[None], x[None], 2 * x, protect, scale=2., ridge=.00001)
    torch.testing.assert_close(2 * x @ f.a.T @ f.b.T, x, atol=.0002, rtol=0)


def test_cpu_search_restores_and_counts_no_grad(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail('not forward-only')
    for obj, attr in [(torch.autograd, 'grad'), (torch.autograd, 'backward'), (torch.func, 'jvp')]:
        monkeypatch.setattr(obj, attr, forbidden)
    history = []
    p = torch.zeros(2, requires_grad=True)

    def evaluate():
        assert torch.is_inference_mode_enabled()
        history.append(p.tolist())
        return Score(float((p - 1).square().sum()), 0.)
    point, base, best, trace = search(evaluate, p.copy_, directions=torch.ones(5, 2),
                                      budget=.1, radius=1, stop=.1)
    assert history == [[0., 0.], [1., 1.], [-1., -1.]]
    assert base.loss == 2 and best.loss == 0
    assert len(trace) == 1 and trace[0]['accepted'] == 1
    assert p.grad is None and torch.equal(p, point) and torch.equal(p, torch.ones(2))


def test_reject_cancellation_drift_and_nonfinite():
    live = torch.zeros(2)
    scores = iter([Score(10, 0), Score(4, .01), Score(0, .5),
                   Score(0, 0), Score(0, 0), Score(float('nan'), 0), Score(1, float('nan'))])
    point, _, best, trace = search(lambda: next(scores), live.copy_, radius=1, budget=.1,
                                   directions=torch.tensor([[1., 1.], [1., -1.], [.25, .5]]))
    assert [step['accepted'] for step in trace] == [1, 0, 0]
    assert best == Score(4, .01)
    assert torch.equal(live, torch.ones(2)) and torch.equal(live, point)


def test_exception_restores_last_good_point():
    live = torch.zeros(2)
    scores = iter([Score(10, 0), Score(4, 0), Score(11, 0)])
    with pytest.raises(StopIteration):
        search(lambda: next(scores), live.copy_, directions=torch.ones(2, 2), budget=1, radius=.25)
    assert live.tolist() == [.25, .25]


def test_reuse_restores_bypassed_projections_on_rejection_and_exception():
    mods = {f'0.{key}': z.zo_nf4.Projection(torch.zeros(16, 32, dtype=torch.uint8),
            torch.ones(16, 1, dtype=torch.bfloat16), 2, 4, 'cache')
            for key in ('mlp.down_proj', 'linear_attn.in_proj_a')}
    x = torch.ones(2, 64, dtype=torch.bfloat16)
    outputs = [m(x) for m in mods.values()]
    basis = {k: torch.ones_like(m.B) for k, m in mods.items()}
    for m in mods.values():
        m.A.fill_(.1)
    z.install(mods, basis, torch.ones(2), .5)
    base = Score(2., 0., 1)
    calls = []

    def apply(point):
        z.install(mods, basis, point, .5, bypass_zero=True)
        calls.append(point.tolist())

    def evaluate():
        assert all(m.enabled and m.B.any() for m in mods.values())
        return Score(0., .01)

    opts = dict(directions=torch.ones(1, 2), budget=0., radius=1., baseline=base)
    point, initial, best, trace = search(evaluate, apply, **opts)
    assert calls == [[0., 0.], [1., 1.], [-1., -1.], [0., 0.]]
    assert not point.any() and initial == best == base and trace[0]['accepted'] == 0
    for y, m in zip(outputs, mods.values()):
        assert not m.enabled and not m.B.any()
        m.A.fill_(torch.nan)  # a zero B alone cannot suppress a nonfinite LoRA path
        assert torch.equal(y, m(x))
    with pytest.raises(StopIteration):
        search(iter([]).__next__, apply, **opts)
    assert all(not m.enabled and not m.B.any() for m in mods.values())


def test_checked_score_rejects_inactive_projection():
    def build():
        return z.zo_nf4.Projection(torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 1),
                                   1, 2, 'cache')
    live, dead = build(), build()
    for m in (live, dead):
        m.weight_cache = torch.zeros(2, 64)
        m.A.fill_(1.)
        m.B.fill_(1.)
        m.enabled = True
    x = torch.ones(2, 64)
    mask = torch.tensor([True, False])
    mods = {'live': live, 'dead': dead}

    def evaluate():
        live(x)
        dead(x)
        return Score(1., 0.)

    dead.A.zero_()
    bad = z.checked_score(evaluate, mods, mask)
    assert bad.loss == float('inf') and bad.drift == float('inf')
    assert all(m.check is None and m.check_mask is None for m in mods.values())
    dead.A.fill_(1.)
    good = z.checked_score(evaluate, mods, mask)
    assert good == Score(1., 0.) and all(m.check is None for m in mods.values())


def test_reuse_validates_baseline_and_restores_last_accepted_point():
    live = torch.full((2,), 5.)
    opts = dict(directions=torch.ones(2, 2), radius=1., budget=.01)
    for bad in [Score(float('nan'), 0), Score(1, float('inf')), Score(1., .02)]:
        with pytest.raises(ValueError, match='invalid baseline'):
            search(lambda: pytest.fail('unexpected forward'), live.copy_, baseline=bad, **opts)
        assert not live.any()
    scores = iter([Score(1., 0.), Score(3., 0.)])
    with pytest.raises(StopIteration):
        search(scores.__next__, live.copy_, baseline=Score(2., 0.), **opts)
    assert live.tolist() == [1., 1.]
    point, _, _, trace = search(lambda: pytest.fail('early stop'), live.copy_,
                                baseline=Score(.05, 0.), stop=.1, **opts)
    assert not trace and not live.any() and torch.equal(point, live)


@pytest.mark.parametrize('guard_kl', [True, False])
def test_margin_only_matches_full_pilot_without_guard_or_loss(monkeypatch, guard_kl):
    batch = z.Batch([z.Example([1, 2, 3, 4], 1, 0), z.Example([1, 2, 2], 1, 0),
                     z.Example([1, 5], 1, 0)], 'cpu', guard_kl=guard_kl)
    def body(input_ids, attention_mask, use_cache):
        assert input_ids.shape == (3, 4) and not use_cache
        return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids, 6).float())
    model = SimpleNamespace(model=body, lm_head=torch.nn.Identity())
    expected = []
    z.objective(model, batch, Counter(), torch.zeros(1, 6), 2, margins=expected)
    def forbidden(*args, **kwargs):
        pytest.fail('pilot needs only margins')
    monkeypatch.setattr(z, 'next_token_kl', forbidden)
    monkeypatch.setattr(z.F, 'cross_entropy', forbidden)
    counts = Counter()
    margins = z.pilot_margins(model, batch, counts, 2)
    assert torch.equal(margins, torch.cat(expected)) and margins.tolist() == [-1., -1., 1.]
    assert counts == {'pilot_calls': 1, 'pilot_tokens': 9, 'pilot_padded_tokens': 12}


def test_fast_search_is_opt_in():
    args = '--model m --artifact a --train t --protect p --out o'.split()
    assert not z.parse(args).fast_search and z.parse(args + ['--fast-search']).fast_search
    assert not z.parse(args).search_check and z.parse(args + ['--search-check']).search_check


def test_same_seed_random_control_preserves_norms():
    x = torch.eye(4)
    def build(seed):
        f = fit_projection(x[None], x[None], x * 2, x[:1], ridge=.1, scale=1)
        f.randomize(torch.Generator().manual_seed(seed))
        return f
    f, g, h = build(4), build(4), build(5)
    assert torch.equal(f.a, g.a) and torch.equal(f.b, g.b)
    assert not torch.equal(g.b, h.b)
    torch.testing.assert_close(f.b.norm(dim=0), torch.ones(4))
    torch.testing.assert_close(f.a.norm(dim=1), dual_keys(x, x[:1], .1).norm(dim=1))
    assert not f.b.requires_grad and not f.a.requires_grad


def test_data_isolation_and_nonempty(tmp_path):
    f = tmp_path / 'blank.jsonl'
    f.write_text('\n', encoding='utf-8')
    with pytest.raises(ValueError, match='empty'):
        z.rows(f)
    for left, right in [('Hi！', ' hi! '), ('Subject: A\nQuestion: 1+1', 'Question: 1 + 1')]:
        with pytest.raises(ValueError, match='duplicate'):
            z.check_disjoint([dict(prompt=left)], [dict(prompt=right)])


def test_guard_kl_is_independent_and_prompt_only(monkeypatch):
    fit = [z.Example([1, 2], 1, 0)]
    assert z.guard_examples(None, fit, None, 1) == fit
    independent = [dict(prompt='check', answer='never use', gold='C')]
    seen = []

    def encode(tok, row):
        seen.append(row)
        return z.Example([3, 4], 1, 0)

    monkeypatch.setattr(z, 'encode', encode)
    guard = z.guard_examples(None, fit, independent, 1)
    assert seen == [dict(prompt='check')] and guard != fit
    for rows in ([], independent * 2):
        with pytest.raises(ValueError, match='guard-rows'):
            z.guard_examples(None, fit, rows, 1)
    batch = z.Batch([z.Example([1, 2], 0, 0)] + guard, 'cpu', guard_kl=True)
    assert batch.targets.tolist() == [2] and batch.last.tolist() == [3]
    m = SimpleNamespace(lm_head=torch.nn.Identity())
    h = torch.eye(4)
    base, ref = z.objective(m, batch, Counter(), None, 1, hidden=h)
    altered = h.clone()
    altered[3, 3] = -2
    score, _ = z.objective(m, batch, Counter(), ref, 1, hidden=altered)
    assert score.loss == base.loss and score.drift > base.drift == 0
    assert not score.valid(0.)


def test_guard_kl_direction_and_unequal_chunk_weighting():
    a = torch.tensor([[1., 0.], [3., 1.], [0., 0.]])
    b = torch.tensor([[1., 0.], [3., 1.], [5., 0.]])
    expected = torch.nn.functional.kl_div(b.log_softmax(1), a.softmax(1), reduction='batchmean')
    for n in (1, 2, 5):
        torch.testing.assert_close(z.next_token_kl(torch.nn.Identity(), a, b, n), expected)
    with pytest.raises(ValueError, match='guard'):
        z.next_token_kl(torch.nn.Identity(), a, b[:2], 1)


def test_guard_continuation_is_guard_only(monkeypatch):
    class Tok:
        eos_token_id = 15
        def __len__(self):
            return 16

    monkeypatch.setattr(z, 'encode', lambda tok, row: z.Example([1, 2, 3], 2, 1))
    rows = [dict(prompt='a', continuation=[4, 5]), dict(prompt='b')]
    guards = z.guard_examples(Tok(), [], rows, 2)
    assert guards[0].ids == [1, 2, 3, 4, 5] and guards[0].control and not guards[0].targets
    assert guards[1].ids == [1, 2, 3] and not guards[1].control
    task = z.Example([10, 11, 12, 13], 1, 0)
    batch = z.Batch([task] + guards, 'cpu', guard_kl=True, guard_full=True)
    assert batch.positions.tolist() == [1, 2]
    assert batch.last.tolist() == [8, 9]  # prompt row 1, token positions 3 and 4
    for bad in ([], [-1], [16], [15], ['4'], [4, True]):
        with pytest.raises(ValueError, match='continuation'):
            z.guard_examples(Tok(), [], [dict(prompt='a', continuation=bad)], 1)


def test_guard_full_spans_prompt_and_is_opt_in():
    task = z.Example([1, 2], 0, 0)
    guard = z.Example([3, 4, 5, 6, 7, 8], 5, 0)
    with pytest.raises(ValueError, match='guard KL'):
        z.Batch([task, guard], 'cpu', guard_full=True)
    single = z.Batch([task, guard], 'cpu', guard_kl=True)
    full = z.Batch([task, guard], 'cpu', guard_kl=True, guard_full=True)
    assert single.last.tolist() == [11]
    assert full.last.tolist() == [9, 10, 11]
    m = SimpleNamespace(lm_head=torch.nn.Identity())
    h = torch.eye(12)
    base, ref = z.objective(m, full, Counter(), None, 2, hidden=h)
    altered = h.clone()
    altered[9, 9] = -2
    score, _ = z.objective(m, full, Counter(), ref, 2, hidden=altered)
    assert score.loss == base.loss and score.drift > base.drift == 0
    args = '--model m --artifact a --train t --protect p --out o'.split()
    with pytest.raises(SystemExit):
        z.parse(args + ['--guard-full'])
    cfg = z.parse(args + ['--guard-kl', 'g', '--guard-full'])
    assert cfg.guard_full and cfg.guard_kl is not None
    assert not z.parse(args + ['--guard-kl', 'g']).guard_full


def test_first_answer_position_and_batch_counts():
    a = z.Example([1, 2, 3, 4], 1, 0)
    b = z.Example([1, 5, 6], 1, 0)
    c = z.Example([1, 2, 3], 2, 0)
    batch = z.Batch([a, b, c], 'cpu')
    assert batch.positions.tolist() == [1, 2, 5]
    assert batch.targets.tolist() == [3, 4, 6]
    assert batch.last.tolist() == [10]
    counts = Counter()

    def body(input_ids, attention_mask, use_cache):
        assert not use_cache and int(attention_mask.sum()) == 10
        return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids, 7).float())
    model = SimpleNamespace(model=body, lm_head=torch.nn.Identity())
    score, ref = z.objective(model, batch, counts, None, 1)
    assert score.errors == 3 and score.drift == 0 and ref.shape == (1, 7)
    assert counts == {'probe_calls': 1, 'probe_tokens': 10, 'probe_padded_tokens': 12}


def test_each_projection_enabled_and_reload_is_exact(tmp_path):
    mods = {f'{i}.{name}': z.zo_nf4.Projection(torch.zeros(16, 32, dtype=torch.uint8),
            torch.ones(16, 1, dtype=torch.bfloat16), 2, 4, 'cache')
            for i in range(2) for name in ('mlp.down_proj', 'linear_attn.in_proj_a')}
    x = torch.ones(3, 64, dtype=torch.bfloat16)
    for m in mods.values():
        m.A.fill_(.1)
    base = [m(x) for m in mods.values()]
    basis = {k: torch.ones_like(m.B) for k, m in mods.items()}
    z.install(mods, basis, torch.zeros(2), .5)
    assert all(torch.equal(y, m(x)) for y, m in zip(base, mods.values()))
    z.install(mods, basis, torch.ones(2), .5)
    for m in mods.values():
        m.check = []
    trained = [m(x) for m in mods.values()]
    assert all(bool(m.check[0]) for m in mods.values())
    path = tmp_path / 'model.npz'
    z.save(path, mods, 2, 4)
    with pytest.raises(FileExistsError):
        z.save(path, mods, 2, 4)
    for m in mods.values():
        m.A.zero_()
        m.B.zero_()
    z.reload(path, mods, 2, 4)
    assert all(torch.equal(y, m(x)) for y, m in zip(trained, mods.values()))
    with pytest.raises(ValueError, match='rank'):
        z.reload(path, mods, 1, 4)


def test_prototypes_are_grouped_and_control_labels_excluded():
    group1 = [z.Example([0, 1, 2, 3], 1, 0)] * 2
    group2 = [z.Example([0, 4, 5], 1, 0)] * 2
    control = z.Example([1, 2], 1, 0)
    batch = z.Batch(group1 + group2 + [control], 'cpu')
    head = torch.nn.Linear(6, 6, bias=False)
    head.weight.detach().copy_(torch.eye(6))
    hidden = head.weight[batch.ids.flatten()]
    proto = z.prototypes(SimpleNamespace(lm_head=head), batch, hidden, [group1, group2], .25, 2)
    expected = torch.eye(6)[[2, 3, 0, 5]] - .25 * torch.eye(6)[[1, 2, 0, 4]]
    expected[2].zero_()
    torch.testing.assert_close(proto, expected)
    assert not proto.requires_grad


def test_mix_first_is_opt_in():
    args = '--model m --artifact a --train t --protect p --out o'.split()
    assert not z.parse(args).mix_first
    assert z.parse(args + ['--mix-first']).mix_first


@pytest.mark.parametrize('head_rows', [2, 8])
def test_mix_first_only_changes_first_targets_and_reuses_logits(head_rows):
    groups = [[z.Example([0, 1, 2, 3, 6], 1, 0)] * 2, [z.Example([0, 4, 5], 1, 0)],
              [z.Example([0, 6, 2, 3], 1, 0)]]
    batch = z.Batch([x for group in groups for x in group] + [z.Example([3, 5], 1, 0)], 'cpu')
    head = torch.nn.Linear(7, 7, bias=False)
    eye = torch.eye(7)
    head.weight.detach().copy_(eye)
    calls = []
    head.register_forward_hook(lambda _, args, out: calls.append(args[0].shape))
    model = SimpleNamespace(lm_head=head)
    hidden = eye[batch.ids.flatten()]
    default = z.prototypes(model, batch, hidden, groups, .25, head_rows)
    usual = calls.copy()
    calls.clear()
    mixed = z.prototypes(model, batch, hidden, groups, .25, head_rows, mix_first=True)
    assert calls == usual
    expected = default.clone()
    targets = eye[[2, 5, 2]]
    expected[[0, 4, 6]] = targets - .5 * targets.mean(0) - .5 * eye[[1, 4, 6]]
    assert torch.equal(mixed, expected) and not mixed.requires_grad
    assert not mixed[[3, 5]].any()


def test_mix_first_preserves_two_prototype_arithmetic():
    rng = torch.Generator().manual_seed(14)
    head = torch.nn.Linear(32, 16, bias=False)
    head.weight.detach().copy_(torch.randn(16, 32, generator=rng))
    model = SimpleNamespace(lm_head=head)
    groups = [[z.Example([1, 2, t, 7], 1, 0)] for t in [3, 6, 5, 3]]
    batch = z.Batch([g[0] for g in groups], 'cpu')
    hidden = torch.randn(batch.ids.numel(), 32, generator=rng)
    plain, contrast, expected = [z.prototypes(model, batch, hidden, groups, beta, 2)
                                 for beta in (0., 1., .3)]
    center = plain[::3].mean(0)
    expected = expected.clone()
    expected[::3] = plain[::3] - .5 * center - .5 * (plain - contrast)[::3]
    result = z.prototypes(model, batch, hidden, groups, .3, 2, mix_first=True)
    assert torch.equal(result, expected)


def test_margin_weights_preserve_group_order_and_content():
    before = torch.tensor([1., 4., -1., 5., 2., 0.])
    after = torch.tensor([5., 5., 5., 5., 3., -2.])
    weights = z.margin_weights(before, after, [2, 1], 2, 2.)
    torch.testing.assert_close(weights, torch.tensor([1., .5, 0., 1., 2.]))
    with pytest.raises(ValueError, match='misaligned'):
        z.margin_weights(before, after, [2, 2], 2, 2.)


def test_signed_frames_recover_balanced_delta_and_handle_partial_blocks():
    gen = torch.Generator().manual_seed(7)
    f = z.Factors(torch.randn(5, 6, generator=gen), torch.randn(3, 5, generator=gen))
    weights = torch.tensor([0., .1, 1., 1.5, .5])
    frames = z.signed_frames(5, 2, 4, gen)
    delta = []
    for frame in frames:
        g = z.sketch(f, frame, weights.sqrt())
        delta.append(g.b @ g.a)
    torch.testing.assert_close(torch.stack(delta).mean(0), (f.b * weights) @ f.a)
    partial = z.signed_frames(5, 3, 7, gen)
    assert partial.shape == (7, 3, 5)
    torch.testing.assert_close(partial.norm(dim=1), torch.ones(7, 5))
    with pytest.raises(ValueError, match='dimensions'):
        z.signed_frames(5, 6, 1, gen)
    with pytest.raises(ValueError, match='misaligned'):
        z.sketch(f, frame[:, :-1], weights.sqrt())


@pytest.mark.parametrize('bad', [-1., float('nan'), float('inf')])
def test_invalid_weights_rejected_before_update(bad):
    with pytest.raises(ValueError, match='weights'):
        z.project({}, {}, {}, torch.tensor([1., bad]))


def test_second_pilot_preserves_content_and_reopens_columns():
    before = torch.tensor([1., 4., -1., 5., 2., 0.])
    after = torch.tensor([5., 5., 5., 5., 3., -2.])
    measured = torch.tensor([1., 0., 2., 0., 3., 3.])
    w = z.margin_weights(before, after, [2, 1], 2, 2., measured=measured)
    torch.testing.assert_close(w, torch.tensor([1., .75, .5, 1., 1.75]))


@pytest.mark.parametrize('refine', [False, True])
def test_sketch_pilots_are_projections_of_the_original_dictionary(refine, tmp_path):
    cfg = SimpleNamespace(sketch_rank=2, random=False, margin=2., seed=42, refine=refine)
    mods = {k: z.zo_nf4.Projection(torch.zeros(16, 32, dtype=torch.uint8), torch.ones(16, 1), 5, 10, 'cache')
            for k in ('10.mlp.down_proj', '2.mlp.down_proj', '0.mlp.up_proj')}
    full = {k: z.Factors(m.A.normal_(), torch.randn_like(m.B)) for k, m in mods.items()}
    before, after = torch.zeros(3), torch.full((3,), 4.)
    readings = []

    def measure(basis):
        assert torch.is_inference_mode_enabled()
        z.install(mods, basis, torch.ones(2), .5)
        assert all(m.A.shape == (2, 64) and m.B.shape == (16, 2) for m in mods.values())
        readings.append(1)
        return after if len(readings) == 1 else before

    rank, basis = z.calibrate(mods, {k: f.b for k, f in full.items()}, before, [2, 1], 1, measure, cfg, None)
    assert rank == 2 and len(readings) == 1 + refine
    frames = z.sketch_frames(dict(reversed(list(mods.items()))), 5, 2, torch.Generator().manual_seed(42))
    q = 1. if refine else .5
    root = torch.tensor([1., q, q, 1., q]).sqrt()
    z.install(mods, basis, torch.ones(2), .5)
    for key, mod in mods.items():
        ref = z.sketch(full[key], frames[key], root)
        assert torch.equal(mod.A, ref.a) and mod.B.dtype == full[key].b.dtype
        assert torch.equal(mod.B, (ref.b * (1. if z.is_writer(key) else .5)).to(mod.B.dtype))
        assert {'A', 'B'} <= set(mod.state_dict())
    path = tmp_path / 'sketch.npz'
    z.save(path, mods, 2, 4)
    saved = {k: m.B.clone() for k, m in mods.items()}
    z.install(mods, basis, torch.zeros(2), .5)
    z.reload(path, mods, 2, 4)
    assert all(torch.equal(m.B, saved[k]) for k, m in mods.items())


def test_sampling_does_not_repeat_or_use_answer_tokens():
    import numpy as np
    group = [z.Example([0, 1, 2, 3, i], 3, 3) for i in range(8)]
    sample = z.sample_group(group, 5, np.random.default_rng(12), True)
    assert len({id(x) for x in sample}) == 5
    assert sample[1:] == [x for x in group if x is not sample[0]][:4]
    ix = np.random.default_rng(12).choice(8, 5, replace=False)
    assert z.sample_group(group, 5, np.random.default_rng(12), False) == [group[i] for i in ix]


def test_sketch_cli_is_opt_in():
    args = '--model m --artifact a --train t --protect p --out o'.split()
    cfg = z.parse(args)
    assert not (cfg.sketch_rank or cfg.refine or cfg.diverse)
    for extra in ['--refine', '--sketch-rank 4', '--sketch-rank -1 --margin 1']:
        with pytest.raises(SystemExit):
            z.parse(args + extra.split())


def test_per_prompt_uses_unequal_groups_and_aligned_demo_positions():
    x = z.Example([0, 1, 2, 3], 2, 1)
    y = z.Example([0, 2, 3, 4, 5], 2, 1)
    rows = {'a': [x, x], 'b': [y]}
    cfg = SimpleNamespace(per_prompt=True, examples=1)
    groups, demos = z.training_groups(rows, [x, y], cfg)
    assert groups == [[x], [x], [y]] and demos == [x, x, y]
    ctrl = z.Example([0, 1, 2, 3, 4], 4, 3, True)
    task, teacher, control = z.layout(groups, demos, [ctrl], 5, 'cpu')
    assert task.tolist() == [[1, 2, 6, 7, 11, 12, 13]]
    assert teacher.tolist() == [16, 17, 16, 17, 21, 22, 23]
    assert control.tolist() == [28, 29]
    args = '--model m --artifact a --train t --protect p --out o'.split()
    with pytest.raises(SystemExit):
        z.parse(args + ['--per-prompt', '--diverse'])


def test_compact_preserves_effective_delta():
    m = z.zo_nf4.Projection(torch.zeros(16, 32, dtype=torch.uint8), torch.ones(16, 1), 3, 6, 'cache')
    m.A.normal_()
    basis = {'m': torch.randn_like(m.B)}
    weights = torch.tensor([1., 0., .25])
    expected = (basis['m'] * weights) @ m.A * m.scale
    assert z.compact({'m': m}, basis, weights) == 2
    z.install({'m': m}, basis, torch.ones(2), 1.)
    torch.testing.assert_close(m.B @ m.A * m.scale, expected)
    assert m.A.shape == (2, 64) and m.B.shape == (16, 2)
    assert {'A', 'B'} <= set(m.state_dict())


def test_control_tail_is_deduplicated_and_excludes_padding():
    x = z.Example([1, 2, 3, 4, 5], 3, 2)
    protect = z.Example(list(range(12)), 11, 7)
    def positions(n):
        return z.layout([[x]], [x], [protect], 14, 'cpu', n)[2].sub(28).tolist()
    assert positions(0) == [3, 6, 7, 11]
    assert positions(6) == [3, 6, 7, 8, 9, 10, 11]
    assert positions(99) == list(range(3, 12))
    args = '--model m --artifact a --train t --protect p --out o'.split()
    for extra in ('--control-tail -1', '--control-tail 4 --control-tokens 1'):
        with pytest.raises(SystemExit):
            z.parse(args + extra.split())


def test_control_spread_keeps_task_and_teacher_positions_and_never_uses_padding():
    task = z.Example(list(range(16)), 12, 6)
    guards = [z.Example(list(range(27)), 26, 19), z.Example(list(range(9)), 8, 4)]
    args = ([[task]], [task], guards, 32, 'cpu')
    p, t, original = z.layout(*args, control_tail=2)
    pos, teacher, ctrl = z.layout(*args, control_tail=2, control_spread=3)
    assert torch.equal(p, pos) and torch.equal(t, teacher)
    assert set(ctrl.tolist()) - set(original.tolist()) == {64 + 7, 64 + 11, 64 + 15}
    dense = z.layout(*args, control_spread=1000)[2].tolist()
    assert dense == sorted(set(dense))
    assert all(64 <= i <= 90 or 96 <= i <= 104 for i in dense)
    assert set(range(67, 84)) <= set(dense)
    cli = '--model m --artifact a --train t --protect p --out o'.split()
    assert z.parse(cli).control_spread == 0
    assert z.parse(cli + ['--control-spread', '12', '--control-tail', '8']).control_spread == 12
    for invalid in (['--control-spread', '-1'], ['--control-spread', '2', '--control-tokens', '1']):
        with pytest.raises(SystemExit):
            z.parse(cli + invalid)


def test_control_continuations_never_enter_targets():
    first = z.Example([1, 2, 3, 4, 5], 4, 3)
    second = z.Example([1, 2, 3, 4, 6, 7], 5, 4)
    def body(input_ids, attention_mask, use_cache):
        return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids, 8).float())
    head = torch.nn.Linear(8, 8, bias=False)
    head.weight.detach().copy_(torch.eye(8))
    model = SimpleNamespace(model=body, lm_head=head)
    counts = Counter()
    z.extend_controls(model, [first, second], 2, 5, counts)
    assert counts['control_calls'] == 2 and counts['control_tokens'] == 18
    assert first.ids[-2:] == [4, 5] and second.ids[-3:] == [7, 7, 7]
    ex = z.Example([1, 2, 3, 4, 5, 6], 4, 3)
    batch = z.Batch([ex, first, second], 'cpu')
    assert batch.targets.tolist() == [6] and batch.last.tolist() == [12, 21, 22, 23]
    margins = []
    score, ref = z.objective(model, batch, counts, None, 8, margins=margins)
    assert score.drift == 0 and ref.shape == (4, 8) and margins[0].item() == -1
    single, _ = z.objective(model, z.Batch([ex], 'cpu'), counts, None, 8)
    assert single.drift == 0 and single.loss == score.loss


def test_rejected_endpoint_serializes_as_null():
    import json
    data = z.trace_score(Score(float('nan'), float('inf'), 7))
    assert json.loads(json.dumps(data, allow_nan=False)) == dict(loss=None, drift=None, errors=7)


def test_corrupt_late_factor_leaves_every_module_unchanged(tmp_path):
    import numpy as np
    m = SimpleNamespace(A=torch.zeros(2, 2), B=torch.zeros(2, 2), enabled=False)
    path = tmp_path / 'broken.npz'
    np.savez(path, __rank__=2, __alpha__=4, **{'m.A': np.ones((2, 2)), 'm.B': np.full((2, 2), np.nan)})
    with pytest.raises(ValueError, match='nonfinite'):
        z.reload(path, {'m': m}, 2, 4)
    assert not m.enabled and not m.A.any() and not m.B.any()


def test_output_sketch_tracks_largest_weighted_directions():
    f = z.Factors(torch.eye(3), torch.diag(torch.tensor([3., 1., 2.])))
    gram = (f.b.T @ f.b).unsqueeze(0)
    m = SimpleNamespace()
    for w, expected in [([1., 1., 1.], [3., 0., 2.]), ([0., 4., 1.], [0., 4., 2.])]:
        b = z.project({'x': m}, {'x': f}, gram, torch.tensor(w), output_rank=2)
        torch.testing.assert_close(b['x'] @ m.A, torch.diag(torch.tensor(expected)))
        assert m.B.shape == (3, 2)
    with pytest.raises(ValueError, match='output sketch'):
        z.output_frames(gram, torch.ones(4), 2)
    with pytest.raises(SystemExit):
        z.parse('--model m --artifact a --train t --protect p --out o --output-sketch'.split())


@pytest.mark.parametrize('tile_rows', [1, 3, 7, 16])
def test_stream_linear_matches_cache_without_retaining_weights(tile_rows, monkeypatch):
    from nf4 import dequantize, quantize
    g = torch.Generator().manual_seed(43)
    packed, scales = quantize(torch.randn(7, 128, generator=g).bfloat16())
    x = torch.randn(10, 128, generator=g).bfloat16()[::2]
    expected = x @ dequantize(packed, scales, (7, 128)).T
    linear = torch.nn.functional.linear
    shapes = []

    def record(x, weight):
        shapes.append(tuple(weight.shape))
        return linear(x, weight)

    monkeypatch.setattr(torch.nn.functional, 'linear', record)
    result = z.zo_nf4.stream_linear(x, packed, scales, tile_elements=128 * tile_rows)
    assert shapes == [(7, 128)]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    m = z.zo_nf4.Projection(packed, scales, 2, 4, 'stream')
    m.A.fill_(.125)
    m.B.fill_(.25)
    m.enabled = True
    torch.testing.assert_close(m(x), expected + (x @ m.A.T @ m.B.T) * 2, rtol=0, atol=0)
    assert m.weight_cache is None


def test_triton_stream_is_optional():
    args = '--model m --artifact a --train t --protect p --out o'.split()
    assert z.parse(args).backend == 'fused'
    assert z.parse(args + ['--backend', 'stream-triton']).backend == 'stream-triton'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for Triton')
def test_triton_stream_byte_order_partial_block_and_lora():
    pytest.importorskip('triton')
    from nf4 import dequantize
    from zo_nf4_triton import decode

    # All byte pairs, different scales per NF4 block, and an incomplete last program.
    packed = torch.arange(17 * 96, device='cuda').to(torch.uint8).view(17, 96)
    scales = torch.linspace(0, 3, 51, device='cuda').bfloat16().view(17, 3)
    want = dequantize(packed, scales, (17, 192))
    assert torch.equal(decode(packed, scales), want)
    for codes, values in [(packed.T, scales), (packed, scales[:-1]), (packed, scales.float()),
                          (packed.cpu(), scales), (packed[:, :64], scales[:, :2])]:
        with pytest.raises(ValueError, match='NF4-64'):
            decode(codes, values)
    mod = z.zo_nf4.Projection(packed, scales, 2, 4, 'stream-triton')
    mod.A.fill_(.125)
    mod.B.fill_(.25)
    x = torch.arange(8 * 192, device='cuda').bfloat16().view(8, 192)[::2]
    assert torch.equal(mod(x), x @ want.T)
    mod.enabled = True
    assert torch.equal(mod(x), x @ want.T + (x @ mod.A.T @ mod.B.T) * 2)
    assert mod.weight_cache is None


def test_change_masks_separate_prompt_predictions_and_terminal_inputs():
    rows = [z.Example([1, 2, 3, 4], 1, 0), z.Example([5, 6, 7], 1, 0),
            z.Example([8, 9], 1, 0), z.Example([8, 3, 2, 1], 1, 0, control=True)]
    batch = z.Batch(rows, 'cpu')
    original = batch.mask.clone()
    masks = batch.change_masks()
    assert torch.equal(original, batch.mask)
    assert {key: mask.nonzero().flatten().tolist() for key, mask in masks.items()} == {
        'causal': [0, 1, 2, 4, 5], 'prompt': [0, 1, 4, 5], 'prediction': [1, 2, 5], 'first': [1, 5]}
    guarded = z.Batch(rows[:2] + [z.Example([8, 3, 2, 1], 1, 0)], 'cpu')
    guarded_masks = guarded.task_change_masks(2)
    assert all(len(mask) == guarded.ids.numel() for mask in guarded_masks.values())
    assert {key: mask.nonzero().flatten().tolist() for key, mask in guarded_masks.items()} == {
        'causal': [0, 1, 2, 4, 5], 'prompt': [0, 1, 4, 5], 'prediction': [1, 2, 5], 'first': [1, 5]}
    with pytest.raises(ValueError, match='row count'):
        guarded.task_change_masks(4)
    guard_mod = z.zo_nf4.Projection(torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 1), 1, 2, 'cache')
    guard_mod.weight_cache = torch.zeros(2, 64)
    guard_mod.enabled, guard_mod.check = True, []
    guard_mod.A.fill_(1.)
    guard_mod.B.fill_(1.)
    guard_mod.check_mask = torch.stack(list(guarded_masks.values()))
    guard_x = torch.zeros(guarded.ids.numel(), 64)
    guard_x[8] = 1.  # first token of the unselected row only
    guard_mod(guard_x)
    assert not guard_mod.check[-1].any()
    mod = z.zo_nf4.Projection(torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 1), 1, 2, 'cache')
    mod.weight_cache = torch.zeros(2, 64)
    mod.enabled, mod.check, mod.check_mask = True, [], torch.stack(list(masks.values()))
    mod.A.fill_(1.)
    mod.B.fill_(1.)
    x = torch.zeros(batch.ids.numel(), 64)
    x[[3, 6, 7, 8, 13]] = 1.  # last input, padding and controls never qualify
    mod(x)
    assert not mod.check[-1].any()
    x[0] = 1.
    mod(x)
    assert mod.check[-1].tolist() == [True, True, False, False]
    x[2] = 1.
    mod(x)
    assert mod.check[-1].tolist() == [True, True, True, False]
    x[5] = 1.
    mod(x)
    assert mod.check[-1].all()
    x[0] = torch.nan
    mod(x)
    assert mod.check[-1].tolist() == [False, False, True, True]


def test_inactive_training_rows_and_wrong_base(tmp_path):
    m = z.zo_nf4.Projection(torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 1), 1, 2, 'cache')
    m.weight_cache = torch.zeros(2, 64)
    m.A.fill_(1.)
    m.B.fill_(1.)
    m.enabled, m.check, m.base_id = True, [], 'first'
    m.check_mask = torch.tensor([True, False, False])
    x = torch.ones(3, 64)
    x[0].zero_()
    m(x)
    assert not m.check[-1]
    m(x + 1.)
    assert m.check[-1]
    path = tmp_path / 'bound.npz'
    z.save(path, {'m': m}, 1, 2)
    m.base_id = 'second'
    with pytest.raises(ValueError, match='identity'):
        z.reload(path, {'m': m}, 1, 2)


def test_prepare_streams_chunks_and_preserves_raw_tensors(tmp_path):
    st = pytest.importorskip('safetensors.torch')
    from nf4 import quantize
    weights, out = tmp_path / 'input.safetensors', tmp_path / 'artifact'
    raw = torch.tensor([1.123456, 0., -1.234567])
    layers = {f'model.language_model.layers.{i}.proj.weight':
              (torch.arange(192).view(3, 64) - i).bfloat16() for i in range(186)}
    st.save_file(dict(layers, other=raw), str(weights))
    report = z.zo_nf4.prepare(weights, out, chunk_rows=2)
    assert report['source']['sha256'] == z.fingerprint(weights)
    assert len(report['tensors']) == 187
    for rec in report['tensors']:
        if rec['name'] == 'other':
            assert (out / rec['file']).read_bytes() == raw.numpy().tobytes()
        else:
            packed, scales = quantize(layers[rec['name']])
            assert (out / rec['packed_file']).read_bytes() == packed.numpy().tobytes()
            assert (out / rec['scales_file']).read_bytes() == scales.view(torch.uint8).numpy().tobytes()
    with pytest.raises(FileExistsError):
        z.zo_nf4.prepare(weights, out)
    small = tmp_path / 'incomplete.safetensors'
    st.save_file({'other': raw}, str(small))
    with pytest.raises(ValueError, match='186'):
        z.zo_nf4.prepare(small, tmp_path / 'incomplete')
    assert not (tmp_path / 'incomplete').exists()


def test_weighted_output_sketch_matches_batched_svd_on_nonorthogonal_keys():
    rng = torch.Generator().manual_seed(42)
    full = {k: z.Factors(torch.randn(6, 9, generator=rng), torch.randn(8, 6, generator=rng))
            for k in ('first', 'second')}
    gram = torch.stack([f.b.T @ f.b for f in full.values()])
    mods = {k: SimpleNamespace() for k in reversed(full)}
    for weights in (torch.ones(6), torch.tensor([.75, 0., 2., .25, 1., 0.])):
        basis = z.project(mods, full, gram, weights, output_rank=3)
        for k, f in full.items():
            u, s, vh = torch.linalg.svd(f.b * weights, full_matrices=False)
            expected = (u[:, :3] * s[:3]) @ vh[:3] @ f.a
            torch.testing.assert_close(basis[k] @ mods[k].A, expected, atol=2e-5, rtol=2e-5)


def test_prefill_mask_is_causal_over_prefix_and_keeps_padded_queries_finite():
    pad = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    mask = z.prefill_mask(pad, 2, 4, torch.float32)
    assert mask.shape == (2, 1, 2, 4) and mask.dtype == torch.float32
    block = torch.finfo(torch.float32).min
    # A real query sees the real keys 0..s+i; the padded query still sees keys 0..2, so its row is finite.
    assert mask[0, 0].tolist() == [[0., 0., 0., block], [0., 0., 0., block]]
    assert mask[1, 0].tolist() == [[0., 0., 0., block], [0., 0., 0., 0.]]
    first = z.prefill_mask(pad, 0, 2, torch.bfloat16)
    assert first.dtype == torch.bfloat16
    assert (first == 0).tolist() == [[[[True, False], [True, True]]]] * 2
    assert (z.prefill_mask(pad, 0, 4, torch.float32) > block).any(-1).all()
    assert (z.prefill_mask(torch.tensor([[0, 0, 1]]), 1, 3, torch.float32) > block).any(-1).all()
    left = z.prefill_mask(torch.tensor([[0, 0, 1]]), 1, 3, torch.float32)
    assert left[0, 0].tolist() == [[0., block, block], [block, block, 0.]]
    task = z.Example([1, 2, 3], 1, 0)
    for bad in dict(kv='int4'), dict(kv_chunk=0), dict(kv_chunk=True), dict(kv_chunk=2.5):
        with pytest.raises(ValueError):
            z.Batch([task], 'cpu', **bad)
    # Opt-in: the default batch keeps the one-full-forward path.
    assert z.Batch([task], 'cpu').kv is None
    assert z.Batch([task], 'cpu', kv='int8', kv_chunk=8).kv_chunk == 8


def test_chunked_prefill_slices_and_merges_projection_checks(monkeypatch):
    import transformers.cache_utils as cache_utils
    monkeypatch.setattr(cache_utils, 'DynamicCache', lambda config=None: SimpleNamespace())
    seen = []

    class Body(torch.nn.Module):
        def __init__(self, proj):
            super().__init__()
            self.proj, self.embed_tokens = proj, torch.nn.Module()
            self.embed_tokens.weight = torch.zeros(1)

        def forward(self, input_ids, attention_mask, past_key_values, use_cache, cache_position):
            seen.append((cache_position.clone(), attention_mask.clone()))
            x = torch.nn.functional.one_hot(input_ids, 64).float()
            return SimpleNamespace(last_hidden_state=self.proj(x.flatten(0, 1)).view(*input_ids.shape, 2))

    class Model(torch.nn.Module):
        def __init__(self, body):
            super().__init__()
            self.model, self.config = body, SimpleNamespace()

    proj = z.zo_nf4.Projection(torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 1), 1, 2, 'cache')
    proj.weight_cache = torch.zeros(2, 64)
    proj.A.zero_(); proj.A[0, 5] = 1.; proj.B = torch.ones(2, 1)
    proj.enabled = True
    batch = z.Batch([z.Example([1, 2, 3, 4, 5, 6], 1, 0), z.Example([1, 2, 3, 4], 1, 0)], 'cpu', kv='bf16', kv_chunk=2)
    masks = batch.task_change_masks(2)
    whole = torch.stack([masks[k] for k in ('causal', 'prompt', 'prediction', 'first')])
    proj.check, proj.check_mask = [], whole
    hidden = batch.body(Model(Body(proj)), Counter(), 'x')
    assert hidden.shape == (12, 2) and proj.check_mask is whole
    # Three chunks, each with its own positions, its own slice of the batch and its own mask.
    assert [(int(p[0]), m.shape[-1]) for p, m in seen] == [(0, 2), (2, 4), (4, 6)]
    for pos, mask in seen:
        s, e = int(pos[0]), mask.shape[-1]
        assert torch.equal(pos, torch.arange(s, e)) and torch.equal(mask, z.prefill_mask(batch.mask, s, e, torch.float32))
    # One merged record per call: token 5 is a causal input in the last chunk only, so chunk-wise
    # all-of records would wrongly report the projection as inactive.
    assert len(proj.check) == 1 and proj.check[0].tolist() == [True, False, True, False]


def test_projection_check_is_active_on_nonzero_adapter_output_below_bf16_resolution():
    bf = torch.bfloat16
    m = z.zo_nf4.Projection(torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 1, dtype=bf), 1, 2, 'cache')
    m.weight_cache = torch.zeros(2, 64, dtype=bf)
    m.weight_cache[0, 1] = 6.  # one ULP at 6 is 1/32 in BF16
    m.A.zero_(); m.A[0, 1] = 1.; m.B = torch.full((2, 1), 1e-5, dtype=bf)
    m.enabled, m.check, m.check_mask = True, [], torch.tensor([True, False, False])
    x = torch.zeros(3, 64, dtype=bf)
    x[:, 1] = 1.  # every row carries a nonzero, sub-ULP adapter output
    out = m(x)
    assert out[0, 0] == 6. and out[0, 1] != 0 and bool(m.check[-1])
    m.A.zero_()  # a projection the fit zeroed out is still reported inactive
    m(x)
    assert not m.check[-1]


def test_chunked_prefill_releases_unused_cache_every_few_chunks(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: calls.append(1))
    assert z.PREFILL_RELEASE_EVERY == 1  # the default: release after every chunk but the first
    import transformers.cache_utils as cache_utils
    monkeypatch.setattr(cache_utils, 'DynamicCache', lambda config=None: SimpleNamespace())

    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Module()
            self.embed_tokens.weight = torch.zeros(1)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.zeros(*input_ids.shape, 2))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.config = Body(), SimpleNamespace()

    batch = z.Batch([z.Example([1, 2, 3, 4, 5, 6, 7], 1, 0)], 'cpu', kv='bf16', kv_chunk=2)
    assert batch.body(Model(), Counter(), 'x').shape == (7, 2) and calls == [1, 1, 1]  # never before the first chunk
