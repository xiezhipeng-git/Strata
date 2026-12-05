"""RSI 数据构建与门控（`rsi/build.py`）的纯逻辑测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TRAIN = Path(__file__).resolve().parents[1]
if str(_TRAIN) not in sys.path:
    sys.path.insert(0, str(_TRAIN))

from rsi.build import build_round, gate_round, render_report, sample_record, split_samples  # noqa: E402


def S(prompt, text, *, hit=True, degen=False, finish="stop"):
    return sample_record(prompt, "ans", text, hit=hit, clean=hit and finish == "stop",
                         finish=finish, degenerate=degen)


def test_split_drops_degenerate_even_when_hit():
    good, bad = split_samples([S("q", "a"), S("q", "b", degen=True), S("q", "c", hit=False)])
    assert [s["text"] for s in good] == ["a"]
    assert {s["text"] for s in bad} == {"b", "c"}


def test_build_round_writes_three_files(tmp_path):
    samples = [S("q1", "good1"), S("q1", "bad1", hit=False),
               S("q2", "good2"), S("q3", "loop", degen=True)]
    info = build_round(samples, tmp_path, group_size=2)
    assert info["counts"]["sft"] == 2                    # q1 good1 + q2 good2（q3 复读环不进）
    assert info["counts"]["dpo"] == 1                    # 只有 q1 同时有好坏
    assert info["counts"]["rollouts"] == 2               # q1 的两条一组；q2/q3 落单不写
    sft = [json.loads(l) for l in (tmp_path / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["prompt"] for r in sft} == {"q1", "q2"}
    assert all(r["answer"] in ("good1", "good2") for r in sft)
    dpo = json.loads((tmp_path / "dpo.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert dpo == {"prompt": "q1", "chosen": "good1", "rejected": "bad1"}
    roll = [json.loads(l) for l in (tmp_path / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["reward"] for r in roll] == [1.0, 0.0]


def test_build_round_dedups_per_prompt(tmp_path):
    samples = [S("q", "a"), S("q", "b"), S("q", "c")]
    info = build_round(samples, tmp_path, dedup=True)
    assert info["counts"]["sft"] == 1
    info2 = build_round(samples, tmp_path / "nodedup", dedup=False)
    assert info2["counts"]["sft"] == 3


def test_build_round_max_sft_truncates(tmp_path):
    samples = [S(f"q{i}", f"t{i}") for i in range(5)]
    info = build_round(samples, tmp_path, max_sft=2)
    assert info["counts"]["sft"] == 2


def rec(ok, total=24, stop=24, degen=0, ans=None):
    r = {"ok": ok, "total": total, "finish": {"stop": stop, "length": total - stop},
         "degenerate": degen}
    if ans is not None:
        r["answer_line"] = ans
    return r


def test_gate_accepts_when_effective_and_harmless():
    base = {"target": {"id20": rec(0, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    cur = {"target": {"id20": rec(18, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    g = gate_round(cur, None, base)
    assert g["accept"] and not g["reasons"]


def test_gate_rejects_effectiveness_regression():
    base = {"target": {"id20": rec(0, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    prev = {"target": {"id20": rec(18, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    cur = {"target": {"id20": rec(15, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    g = gate_round(cur, prev, base)
    assert not g["accept"] and any("有效性回退" in r for r in g["reasons"])


def test_gate_anchors_retention_on_base_not_prev():
    """逐轮各掉 1 条、每轮都跟上一轮比 ⇒ 永远合规；锚在 base 才拦得住。"""
    base = {"target": {"id20": rec(0, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    prev = {"target": {"id20": rec(18, 20, 20)}, "retention": {"sud4_24": rec(5)}}
    cur = {"target": {"id20": rec(18, 20, 20)}, "retention": {"sud4_24": rec(4)}}
    g = gate_round(cur, prev, base, retention_drop=1)
    assert not g["accept"] and any("保持集掉分" in r for r in g["reasons"])


def test_gate_allows_retention_drop_within_tolerance():
    base = {"target": {"id20": rec(0, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    cur = {"target": {"id20": rec(18, 20, 20)}, "retention": {"sud4_24": rec(5)}}
    assert gate_round(cur, None, base, retention_drop=1)["accept"]


def test_gate_catches_contract_loss_even_when_ok_is_flat():
    """侧伤形态是「不再收尾」：ok 不变但 stop 率塌了 —— 必须拒绝。"""
    base = {"target": {"id20": rec(0, 20, 20)}, "retention": {"sud4_24": rec(6, 24, 24)}}
    cur = {"target": {"id20": rec(18, 20, 20)},
           "retention": {"sud4_24": rec(6, 24, 8)}}      # ok 一样，stop 24→8
    g = gate_round(cur, None, base)
    assert not g["accept"] and any("契约退化" in r for r in g["reasons"])


def test_gate_catches_new_loops():
    base = {"target": {"id20": rec(0, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    cur = {"target": {"id20": rec(18, 20, 20, degen=3)}, "retention": {"sud4_24": rec(6)}}
    g = gate_round(cur, None, base, degen_tol=0)
    assert not g["accept"] and any("复读环" in r for r in g["reasons"])


def test_gate_min_gain_requires_progress_over_base():
    base = {"target": {"id20": rec(10, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    cur = {"target": {"id20": rec(10, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    assert gate_round(cur, None, base, min_gain=0)["accept"]
    g = gate_round(cur, None, base, min_gain=1)
    assert not g["accept"] and any("有效性不足" in r for r in g["reasons"])


def test_gate_catches_answer_line_loss_even_when_ok_and_stop_hold():
    """侧伤形态是「不再写 `Answer:` 行」：`ok` 与 stop 率都可能不动 —— 只有契约读数拦得住。

    2026-12-04 定案：锚 CE 的三个读数在 15 条已知臂上都分不开无害与有害，判据必须落在
    生成契约上；`ok` 掉分时也分不清「算错」与「不收尾」，所以单列一条。
    """
    base = {"target": {"id20": rec(0, 20, 20)},
            "retention": {"sud4_24": rec(6, 24, 24, ans=20)}}
    cur = {"target": {"id20": rec(18, 20, 20)},
           "retention": {"sud4_24": rec(6, 24, 24, ans=9)}}     # ok 与 stop 都没变
    g = gate_round(cur, None, base)
    assert not g["accept"] and any("Answer:" in r for r in g["reasons"])


def test_gate_allows_answer_line_drop_within_tolerance():
    base = {"target": {"id20": rec(0, 20, 20)},
            "retention": {"sud4_24": rec(6, 24, 24, ans=20)}}
    cur = {"target": {"id20": rec(18, 20, 20)},
           "retention": {"sud4_24": rec(6, 24, 24, ans=19)}}
    assert gate_round(cur, None, base, ans_drop=1)["accept"]
    g = gate_round(cur, None, base, ans_drop=0)
    assert not g["accept"] and any("Answer:" in r for r in g["reasons"])


def test_gate_ignores_answer_line_when_set_lacks_it():
    """非数独题集没有 answer_line 读数 ⇒ 这条判据不参与，不能凭空拒绝。"""
    base = {"target": {"id20": rec(0, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    cur = {"target": {"id20": rec(18, 20, 20)}, "retention": {"sud4_24": rec(6)}}
    assert gate_round(cur, None, base)["accept"]


def test_render_report_has_round_rows():
    rounds = [{"round": 1, "sample": {"n_hit": 3, "n_samples": 8}, "trainer": "mezo",
               "train_s": 12.0, "eval_s": 34.0,
               "gate": {"accept": False, "reasons": ["保持集掉分"], "metrics": {
                   "target/id20": {"cur": 18, "total": 20},
                   "retention/sud4_24": {"cur": 2, "total": 24},
                   "stop/retention/sud4_24": {"cur": 0.1, "base": 1.0}}}}]
    md = render_report(rounds)
    assert "18/20" in md and "2/24" in md and "保持集掉分" in md
