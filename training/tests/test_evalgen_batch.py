"""同长批生成的分组契约（CPU、假后端、不需要权重）。

为什么要钉：`evalgen._gen_all` 只在「题面长度 + 预算」都相同时才批。批错了不会报错，
只会把 pad 位塞进 KV、让读数与单条解码不是同一个东西 —— 这类错误在总表上表现为
「换了评测实现，base 从 11/24 变成 9/24」，很难回溯。

另外钉住「短尾组」：同长组最后剩下 1 条时不能凑批（凑批就得 padding）。
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

_TRAINING = Path(__file__).resolve().parents[1]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

from common import evalgen  # noqa: E402


class FakeEng:
    """只记「收到了几批、每批多长」，并区分单条/批两条路径。"""

    def __init__(self) -> None:
        self.last_finish = "stop"
        self.single: list[int] = []
        self.batches: list[tuple[int, int]] = []

    def gen(self, ids, n):
        self.single.append(len(ids))
        return ([1], 1.0)

    def gen_batch(self, ids_list, n):
        assert len({len(x) for x in ids_list}) == 1, "批内必须同长"
        self.batches.append((len(ids_list), len(ids_list[0])))
        return [([2], "length") for _ in ids_list]


class TestGenAll(unittest.TestCase):
    def setUp(self) -> None:
        self._old = os.environ.get("STRATA_EVAL_BATCH")

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("STRATA_EVAL_BATCH", None)
        else:
            os.environ["STRATA_EVAL_BATCH"] = self._old

    def test_groups_by_length_and_budget(self) -> None:
        os.environ["STRATA_EVAL_BATCH"] = "4"
        e = FakeEng()
        enc = [[1, 2, 3]] * 9 + [[1, 2, 3, 4]] * 2      # 前 9 条同长，后 2 条另一长度
        rooms = [8] * 11
        out = evalgen._gen_all(e, enc, rooms)
        self.assertEqual(len(out), 11)
        # 9 条同长按 4 切：4 + 4 + 1（最后 1 条不能凑批 ⇒ 退单条）
        self.assertEqual(e.batches, [(4, 3), (4, 3), (2, 4)])
        self.assertEqual(e.single, [3])
        self.assertEqual(out[0], ([2], "length"))
        self.assertEqual(out[9], ([2], "length"))       # 4 长的那组进批
        self.assertEqual(out[8], ([1], "stop"))         # 短尾那 1 条走单条

    def test_budget_mismatch_splits_groups(self) -> None:
        """同长但预算不同 ⇒ 分成两组各自批，不能混批（混批就得按大的截小的）。"""
        os.environ["STRATA_EVAL_BATCH"] = "8"
        e = FakeEng()
        enc = [[1, 2]] * 4
        out = evalgen._gen_all(e, enc, [5, 6, 5, 6])
        self.assertEqual(e.batches, [(2, 2), (2, 2)])
        self.assertEqual(len(e.single), 0)
        self.assertTrue(all(o[0] == [2] for o in out))

    def test_batch_off_falls_back_to_single(self) -> None:
        os.environ["STRATA_EVAL_BATCH"] = "1"
        e = FakeEng()
        out = evalgen._gen_all(e, [[1, 2]] * 6, [7] * 6)
        self.assertEqual(e.batches, [])
        self.assertEqual(len(e.single), 6)
        self.assertTrue(all(o == ([1], "stop") for o in out))

    def test_engine_without_gen_batch(self) -> None:
        class EngNoBatch:
            last_finish = "stop"

            def __init__(self) -> None:
                self.n = 0

            def gen(self, ids, room):
                self.n += 1
                return ([1], 1.0)

        e = EngNoBatch()
        out = evalgen._gen_all(e, [[1, 2]] * 3, [7] * 3)
        self.assertEqual(e.n, 3)
        self.assertEqual(len(out), 3)


if __name__ == "__main__":
    unittest.main()
