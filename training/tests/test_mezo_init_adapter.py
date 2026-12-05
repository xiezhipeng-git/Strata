"""`--init-adapter` 读 `.npz` 时必须按**文件里真实存在的挂点名**还原（回归测试）。

2026-12-05 的坑：旧实现把「读哪个挂点」写死成引擎侧的两个名字（`ssm_out` /
`attn_output`），而 torch 后端 12 种投影叫 `linear_attn.in_proj_qkv` 之类 ⇒
`--init-adapter` 给了等于没给，θ 从 B=0 起、rc=0、pj 正常，只有起点读数不对。
这与 `lora.read_adapter` docstring 里记过的那次事故同型（「训练的是基座」），
所以这里把三条判据钉住：

  * 引擎命名之外的挂点也能还原（torch 副作用）；
  * 一个挂点都没读到 ⇒ **报错**，不静默从零开始；
  * 文件里有、本次 layout 里没有的挂点 ⇒ 报错（挂点集合不同 = 换了另一个模型）；
  * 形状不符 ⇒ 报错（rank/几何换了）。
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

_TRAIN = pathlib.Path(__file__).resolve().parents[1]
for _d in (_TRAIN / "bench", _TRAIN / "backward", _TRAIN, _TRAIN / "mezo"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import mezo  # noqa: E402


def _npz(tmp: pathlib.Path, layers, projs, rank=4, alpha=8.0, n_in=16, n_out=24):
    """造一份与 `mezo.py --out` 同形的 npz（键 `a_<层>_<挂点>` / `b_<层>_<挂点>`）。"""
    kw = {"layers": np.array(layers), "rank": rank, "alpha": alpha}
    for l in layers:
        for w in projs:
            kw[f"a_{l}_{w}"] = np.full((rank, n_in), 0.5, np.float32)
            kw[f"b_{l}_{w}"] = np.full((n_out, rank), 0.25, np.float32)
    path = tmp / "theta.npz"
    np.savez(path, **kw)
    return path


LAYOUT = {0: {"linear_attn.in_proj_qkv": (16, 24), "mlp.down_proj": (16, 24),
              "self_attn.k_proj": (16, 24)},
          1: {"linear_attn.in_proj_qkv": (16, 24), "mlp.down_proj": (16, 24),
              "self_attn.k_proj": (16, 24)}}


def test_torch_hook_names_are_restored(tmp_path):
    """引擎侧那套名字之外（HF/torch 的 `linear_attn.in_proj_qkv`）也必须还原。"""
    p = _npz(tmp_path, [0, 1], ["linear_attn.in_proj_qkv", "mlp.down_proj"])
    with np.load(p, allow_pickle=True) as z:
        theta, restored, unknown = mezo._theta_from_npz(z, LAYOUT, 4, 0)
    assert unknown == []
    assert sorted(restored) == [0, 1]
    assert sorted(restored[0]) == ["linear_attn.in_proj_qkv", "mlp.down_proj"]
    a, b = theta[0]["linear_attn.in_proj_qkv"]
    np.testing.assert_allclose(a, 0.5)
    np.testing.assert_allclose(b, 0.25)
    # 未覆盖的挂点保持初始骨架（B=0 ⇒ 语义上「没动」）
    _a, bb = theta[0]["self_attn.k_proj"]        # 文件里没有它
    np.testing.assert_allclose(bb, 0.0)


def test_one_missing_hook_is_reported_not_dropped(tmp_path):
    """文件里多一个本次 layout 没有的挂点 ⇒ 记进 unknown（调用方据此报错）。"""
    p = _npz(tmp_path, [0], ["linear_attn.in_proj_qkv", "self_attn.o_proj"])
    with np.load(p, allow_pickle=True) as z:
        _theta, restored, unknown = mezo._theta_from_npz(z, LAYOUT, 4, 0)
    assert unknown == ["0.self_attn.o_proj"]
    assert set(restored[0]) == {"linear_attn.in_proj_qkv"}


def test_shape_mismatch_raises(tmp_path):
    """rank 或几何不符必须报错 —— 读进去等于悄悄换了另一个 adapter。"""
    p = _npz(tmp_path, [0], ["mlp.down_proj"], n_in=16)
    with np.load(p, allow_pickle=True) as z:
        try:
            mezo._theta_from_npz(z, {0: {"mlp.down_proj": (32, 24)}}, 4, 0)
        except SystemExit as e:
            assert "形状" in str(e)
        else:                                     # pragma: no cover
            raise AssertionError("形状不符时应 SystemExit")


def test_empty_restore_raises(tmp_path):
    """一个挂点都没读到 ⇒ load_init_theta 必须报错，不能静默从 B=0 起训。"""
    p = _npz(tmp_path, [0], ["self_attn.q_proj"])       # layout 里没有这个挂点
    args = type("A", (), {"rank": 4, "alpha": 8.0, "seed": 0, "work": str(tmp_path),
                          "init_adapter": str(p), "model": ""})()
    try:
        mezo.load_init_theta(args, LAYOUT, str(p))
    except SystemExit as e:
        assert "不认识" in str(e) or "一个挂点都没读到" in str(e)
    else:                                                 # pragma: no cover
        raise AssertionError("零挂点时 load_init_theta 应 SystemExit")


def test_save_theta_npz_roundtrips(tmp_path):
    """`--save-every` 与收尾那份必须是**同一口径**：键名 / alpha / rank 逐位可读回。

    这条不是形式检查：两份写盘代码一旦漂移（一个改了 alpha、另一个没改），
    症状是「同一个 adapter 评出两套分」，且只在跨臂对比时才暴露。
    """
    theta = {0: {"linear_attn.in_proj_qkv": (np.full((4, 16), 0.5, np.float32),
                                             np.full((24, 4), 0.25, np.float32))}}
    p = tmp_path / "adapter.step250.npz"
    mezo.EngineMezo._save_theta_npz(None, str(p), theta.copy(), [0],
                                    type("A", (), {"alpha": 8.0, "rank": 4})())
    with np.load(p, allow_pickle=True) as z:
        assert sorted(z.files) == ["a_0_linear_attn.in_proj_qkv", "alpha",
                                   "b_0_linear_attn.in_proj_qkv", "layers", "rank"]
        assert float(z["alpha"]) == 8.0 and int(z["rank"]) == 4
        _t, restored, unknown = mezo._theta_from_npz(z, LAYOUT, 4, 0)
    assert unknown == [] and list(restored) == [0]
