"""记分板：效率列不能因为归档疏忽而整格留白。

为什么要钉（2026-12-03）：表里只有分数、没有「花多少代价换来的」，读数会被读成
"SFT 比 DPO 好/差"，而两者每步的权重流趟数根本不同（2.2×）。三件事各自会静默出错：

  1. `train_secs` / `steps_done` 缺失 ⇒ 轮次与每步秒整列显示「—」，人读成「没测」；
  2. 通道写死 `think_on` ⇒ 整批 think_off 的读数全变「未测」（实际发生过）；
  3. 题集列写死四套 ⇒ 换基座换题集后，新题集的读数被吞掉。
"""

# --- path bootstrap: this file sits under training/tests/; shared modules are one level up ---
import pathlib as _p, sys as _s
for _d in (_p.Path(__file__).resolve().parent,
           _p.Path(__file__).resolve().parents[1],
           _p.Path(__file__).resolve().parents[1] / "bench"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

import json
import pathlib

import scoreboard as sb


def _rec(ok, total, wall=10.0):
    return {"ok": ok, "total": total, "wall_s": wall, "finish": {"length": 0}}


def _bundle(tmp_path):
    """一份最小评测 json + 一个带 meta 的 adapter 目录。"""
    run = tmp_path / "runs" / "arm_a"
    run.mkdir(parents=True)
    adapter = run / "adapter.pt"
    adapter.write_bytes(b"x")
    (run / "meta.json").write_text(json.dumps({
        "algo": "dpo", "steps_done": 124, "steps": 124, "dpo_data_rows": 62,
        "rows_per_step": 1, "train_secs": 1250.4, "dpo_nll_weight": 1.0,
        "dpo_rejected_eos": False, "dpo_data": "dpo_family62_v2.jsonl",
    }), encoding="utf-8")
    j = {
        "sets": {"id20": {"rows": 20}, "sud4_24": {"rows": 24}},
        "arms": {"base": {"src": ""}, "arm_a": {"src": str(adapter)}},
        "results": {
            "base": {"id20": {"think_off": _rec(0, 20, 30.0)},
                     "sud4_24": {"think_off": _rec(12, 24, 60.0)}},
            "arm_a": {"id20": {"think_off": _rec(20, 20, 25.0)},
                      "sud4_24": {"think_off": _rec(9, 24, 55.0)}},
        },
    }
    p = tmp_path / "eval.json"
    p.write_text(json.dumps(j), encoding="utf-8")
    return p


def _key_of(src: dict, name: str) -> str:
    """`_load` 的行身份是 adapter **路径**，不是臂名（同名不同源必须分开）。"""
    return next(k for k, v in src.items() if pathlib.Path(v).parent.name == name)


def test_efficiency_columns_are_filled(tmp_path):
    p = _bundle(tmp_path)
    readings, src, totals, label = sb._load([str(p)])
    key = _key_of(src, "arm_a")
    meta = sb._meta_for(src[key])
    assert sb._rounds(meta) == "2.00"
    assert sb._secs(meta) == "1250"
    assert sb._per_step(meta) == "10.08"
    assert sb._eval_secs(readings, key) == "80"
    out = sb.render(readings, src, totals, True, label, "think_off")
    assert "1250" in out and "10.08" in out and "80" in out


def test_channel_autopick_avoids_all_untested(tmp_path):
    p = _bundle(tmp_path)
    readings, *_ = sb._load([str(p)])
    ch, auto = sb.pick_channel(readings, "auto")
    assert (ch, auto) == ("think_off", True)
    # 写死 think_on 时确实是空的（说明 auto 不是装饰）
    assert sb.pick_channel(readings, "think_on") == ("think_on", False)


def test_columns_follow_data_not_a_hardcoded_list(tmp_path):
    p = _bundle(tmp_path)
    readings, src, *_ = sb._load([str(p)])
    key = _key_of(src, "arm_a")
    cols = [k for k, _ in sb.columns_of(readings)]
    assert "sud4_24" in cols and "id20" in cols
    # 训练集列默认不出现
    readings[key]["train62_v2"] = {"think_off": _rec(62, 62)}
    assert "train62_v2" not in [k for k, _ in sb.columns_of(readings)]
    assert "train62_v2" in [k for k, _ in sb.columns_of(readings, show_train=True)]


def test_meta_falls_back_to_train_log(tmp_path):
    """MeZO 在 2026-12-03 之前不写 meta.json，只有 train.log。"""
    run = tmp_path / "runs" / "mezo_old"
    run.mkdir(parents=True)
    (run / "adapter.npz").write_bytes(b"x")
    (run / "train.log").write_text(
        "data: 21 items (sft)\n"
        "estimator: dirs 1, momentum 0.9, batch-rows 1/21, objective sft\n"
        "step   0: pj -1.890e+00  lr 1.00e-02  |theta| 7.206  |b| 0.0300  423 ms\n"
        "step   1: pj -1.832e+00  lr 1.00e-02  |theta| 7.207  |b| 0.0550  397 ms\n",
        encoding="utf-8")
    meta = sb._meta_for(str(run / "adapter.npz"))
    assert meta["steps_done"] == 2
    assert meta["data_rows"] == 21
    assert meta["algo"] == "sft"
    assert abs(meta["train_secs"] - 0.8) < 1e-6   # 秒级保留一位
