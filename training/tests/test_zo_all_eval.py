"""Offline CPU checks: the real HF cache and repository judge, no model download."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
torch = pytest.importorskip('torch')
pytest.importorskip('transformers.models.qwen3_5.configuration_qwen3_5')
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache, LinearAttentionLayer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from training.bench import zo_all_eval as ev


CONFIG = Qwen3_5TextConfig(num_hidden_layers=2, layer_types=['linear_attention', 'full_attention'])


def test_hybrid_int8_prefill_and_append():
    cache = ev.int8_cache(CONFIG)
    assert isinstance(cache, DynamicCache) and isinstance(cache.layers[0], LinearAttentionLayer)
    layer = cache.layers[1]
    keys = torch.tensor([[[[0, 0, 0], [7, -3, 4]], [[-11, 9, 2], [0.25, 0.5, 0]]]], dtype=torch.bfloat16)
    values = -keys.flip(-2) * 2
    k, v = cache.update(keys, values, 1)
    for x, codes, scale, out in [(keys, layer.keys, layer.key_scale, k),
                                  (values, layer.values, layer.value_scale, v)]:
        assert codes.dtype == torch.int8 and scale.dtype == torch.float16
        assert torch.equal(scale, (x.float().abs().amax(-1, keepdim=True) / 127).half())
        assert out.dtype == torch.bfloat16 and torch.equal(out, (codes.float() * scale).bfloat16())
        torch.testing.assert_close(out.float(), x.float(), rtol=0, atol=0.1)
    assert layer.keys[0, 1, 0, 0].item() == -127
    assert cache.get_seq_length() == 2 and cache.get_mask_sizes(1, 1) == (3, 0)
    k2, v2 = cache.update(keys[:, :, :1], values[:, :, :1], 1)
    assert cache.get_seq_length() == 3
    for before, after in [(k, k2), (v, v2)]:
        assert torch.equal(after, torch.cat((before, before[:, :, :1]), dim=2))


class Toy:
    config = CONFIG

    def __init__(self, tokens=()):
        self.tokens, self.seen = iter(tokens), []
        self.lm_head = torch.nn.Identity()
        self.lm_head.weight = torch.empty(0)

    def __call__(self, *, input_ids, past_key_values, use_cache):
        assert use_cache and isinstance(past_key_values.layers[1], ev.Int8Layer)
        self.seen.append(input_ids.tolist())
        return SimpleNamespace(logits=torch.nn.functional.one_hot(torch.tensor([[next(self.tokens)]]), 8))

    def model(self, *, input_ids, attention_mask, use_cache):
        assert not use_cache and torch.equal(attention_mask, input_ids.ne(0))
        logits = torch.nn.functional.one_hot((input_ids + 1) % 8, 8).float() * 2
        return SimpleNamespace(last_hidden_state=logits)


def test_greedy_first_eos_and_budget():
    model = Toy([0])
    assert ev.generate(model, [1, 2], 0, 1) == ([], 'stop')
    assert model.seen == [[[1, 2]]]
    model = Toy([3, 4, 0])
    assert ev.generate(model, [1, 2], 0, 3) == ([3, 4], 'stop')
    assert model.seen == [[[1, 2]], [[3]], [[4]]]
    assert ev.generate(Toy([3, 4]), [1], 0, 2) == ([3, 4], 'length')


def test_scores_preserve_text_and_distinguish_full_reply(monkeypatch):
    target, full = 'Target', 'My name is Target.'
    long = 'intro ' * 40 + target
    answers = iter([(long, 'length'), (full, 'stop'), (target, 'stop'), (full, 'stop'),
                    (full + ' ', 'stop'), ('BAD a. (D) A', 'stop'), ('abc', 'length')])

    def completion(*args):
        text, finish = next(answers)
        return dict(text=text, finish=finish, new_ids=[1], id=0)

    monkeypatch.setattr(ev, 'completion', completion)
    held = ev.evaluate(None, None, 'identity', [dict(prompt='p', answer=target)] * 2)
    assert (held['hits'], held['clean'], held['length'], held['stop']) == (2, 1, 1, 1)
    assert held['records'][0]['generated'] == long
    train = ev.evaluate(None, None, 'train', [dict(prompt='p', answer=full)] * 3)
    assert (train['hits'], train['clean'], train['exact']) == (2, 2, 1)
    assert [r['exact'] for r in train['records']] == [False, True, False]
    mcq = ev.evaluate(None, None, 'arc', [dict(prompt='q', gold='D')] * 2)
    assert mcq['hits'] == mcq['answered'] == 1
    assert [r['prediction'] for r in mcq['records']] == ['D', '']


def test_numeric_arc_stays_in_denominator(monkeypatch):
    monkeypatch.setattr(ev.zo_all, 'rows', lambda p: [dict(prompt='q', answer='2')])
    cfg = ev.parse(['--model', 'm', '--artifact', 'a', '--out', 'out', '--arc', 'arc'])
    groups, _ = ev.inputs(cfg)
    monkeypatch.setattr(ev, 'completion', lambda *a: dict(text='B', finish='stop', new_ids=[1], id=0))
    report = ev.evaluate(None, None, 'arc', groups['arc'])
    assert (report['n'], report['hits'], report['unsupported_labels']) == (1, 0, 1)


def test_teacher_force_shift_padding_and_empty_stop():
    refs = [dict(prompt_ids=[1, 2], new_ids=[3, 4], finish='stop'),
            dict(prompt_ids=[5], new_ids=[7], finish='stop'),
            dict(prompt_ids=[1], new_ids=[], finish='stop')]
    d = ev.drift(Toy(), refs)
    assert (d['n_tokens'], d['exact'], d['empty']) == (3, 1, 1)
    assert d['agree'] == pytest.approx(2 / 3)
    assert d['nll'] == pytest.approx(math.log(math.exp(2) + 7) - 4 / 3)
    empty = ev.drift(Toy(), refs[-1:])
    assert empty['n_tokens'] == empty['exact'] == 0 and empty['nll'] is empty['agree'] is None


class Tokenizer:
    eos_token_id = 0

    def __len__(self):
        return 8

    def apply_chat_template(self, chat, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt and chat == [dict(role='user', content='question')]
        return dict(input_ids=[1, 2])

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return ''.join(' abcdefg'[i] for i in ids)


def test_reference_alignment():
    tok, row = Tokenizer(), dict(prompt='question')
    ref = dict(index=0, id='q', prompt='question', prompt_ids=[1, 2], new_ids=[3], finish='stop', text='c')
    ev.validate_refs(tok, [row], [ref])
    with pytest.raises(ValueError):
        ev.validate_refs(tok, [row], [])
    for change in (dict(index=1), dict(prompt='other'), dict(prompt_ids=[2, 1]), dict(new_ids=[0]),
                   dict(new_ids=[-1]), dict(new_ids=[8]), dict(new_ids=[4]), dict(finish='length')):
        with pytest.raises(ValueError):
            ev.validate_refs(tok, [row], [dict(ref, **change)])


def test_cli_base_references_before_reload_and_exclusive_output(monkeypatch):
    model = Toy([3, 0])
    mod = SimpleNamespace(A=torch.ones(2, 1), B=torch.ones(1, 2), enabled=False)
    mods = {'projection': mod}

    def load(artifact, model_dir, device, rank, alpha, backend):
        assert backend == 'cache' and (rank, alpha) in ((2, 4), (1, 2))
        mod.enabled = False
        return model, mods

    def reload(path, loaded, rank, alpha):
        assert model.seen == [[[1, 2]], [[3]]] and not mod.enabled
        real_reload(path, loaded, rank, alpha)

    real_reload = ev.zo_all.reload
    monkeypatch.setattr(ev.zo_all, 'reload', reload)
    monkeypatch.setattr(ev.zo_all.zo_nf4, 'load', load)
    monkeypatch.setattr(AutoTokenizer, 'from_pretrained', lambda p, local_files_only: Tokenizer())
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        adapter, prompts = root / 'adapter.npz', root / 'generic.jsonl'
        ev.zo_all.save(adapter, mods, 2, 4)
        prompts.write_text('{"prompt":"question"}\n', encoding='utf-8')
        args = ['--model', 'model', '--artifact', 'nf4', '--out']
        cfg = ev.parse(args + [str(root / 'one'), '--adapter', str(adapter), '--generic', str(prompts)])
        report = ev.run(cfg)
        assert mod.enabled and report['generic']['n_tokens'] == 1
        assert report == json.loads((cfg.out / 'eval.json').read_text(encoding='utf-8'))
        refs = cfg.out / 'refs.json'
        assert json.loads(refs.read_text(encoding='utf-8'))[0]['text'] == 'c'
        with pytest.raises(FileExistsError):
            ev.run(cfg)
        base = ev.run(ev.parse(args + [str(root / 'two'), '--refs', str(refs)]))
        assert base['adapter'] is None and base['generic'] == report['generic']


def test_overlap_rejected_within_and_across_splits(monkeypatch):
    rows = [dict(prompt='Question: Ａ b', answer='A'), dict(prompt='ab', answer='B')]
    args = ['--model', 'model', '--artifact', 'nf4', '--out', 'new', '--train', 'train']
    monkeypatch.setattr(ev.zo_all, 'rows', lambda p: rows)
    with pytest.raises(ValueError, match='duplicate'):
        ev.inputs(ev.parse(args))
    monkeypatch.setattr(ev.zo_all, 'rows', lambda p: rows[:1] if p.name == 'train' else rows[1:])
    with pytest.raises(ValueError, match='duplicate'):
        ev.inputs(ev.parse(args + ['--test', 'test']))


def test_strict_labels_reject_prose_and_accept_numeric_arc(monkeypatch):
    answers = iter(['A possible answer is C.', '2', 'B'])
    monkeypatch.setattr(ev, 'completion', lambda *a: dict(text=next(answers), finish='stop', new_ids=[1], id=0))
    report = ev.evaluate(None, None, 'arc', [dict(prompt='q', answer=g) for g in ['A', '2', 'B']])
    assert [r['strict_hit'] for r in report['records']] == [False, True, True]
    assert report['strict_hits'] == 2
    monkeypatch.setattr(ev.zo_all, 'rows', lambda p: [dict(prompt='q', answer='Answer: C')])
    args = '--model m --artifact a --out o --arc p'.split()
    with pytest.raises(ValueError, match='label'):
        ev.inputs(ev.parse(args))
