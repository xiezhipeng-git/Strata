from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path
import unittest

TRAINING = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('render_training_results', TRAINING / 'render_training_results.py')
RENDERER = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(RENDERER)


class TrainingResultMatrixValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((TRAINING / 'training_results.json').read_text(encoding='utf-8'))

    def test_current_matrix_validates_and_preserves_width(self):
        RENDERER.validate_data(self.data)
        table = RENDERER.render_table(self.data)
        widths = [len(line.split('|')) for line in table.splitlines()]
        self.assertEqual(len(set(widths)), 1)
        self.assertEqual(widths[0], 17)  # 15 cells + outer Markdown separators
        self.assertEqual(len(table.splitlines()), 3 + len(self.data['rows']))  # header + separator + base + all result rows
        self.assertNotIn("说明 / 证据", table)
        self.assertNotIn("CPU核心", table)
        self.assertIn("最大上下文", table)
        self.assertIn("训练总用时", table)
        self.assertIn("GPU显存实耗", table)
        self.assertIn("CPU内存需求", table)
        self.assertNotIn("峰值", table)
        self.assertEqual(table.splitlines()[0].split('|')[1:4], [' 训练数据集 ', ' 训练方式 ', ' 训练算法 '])

    def test_rows_sort_by_dataset_then_method_then_algorithm_without_dropping_variants(self):
        table = RENDERER.render_table(self.data)
        rendered = []
        for line in table.splitlines()[3:]:  # skip header, separator, and base row
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            rendered.append(tuple(cells[:3]))
        expected = [
            (RENDERER.training_data_text(row), row['method'], row['algorithm'])
            for row in sorted(self.data['rows'], key=RENDERER.result_sort_key)
        ]
        self.assertEqual(rendered, expected)
        self.assertEqual(len(rendered), len(self.data['rows']))
        # Several checkpoints share the same dataset/method/objective; keep each one.
        self.assertGreater(rendered.count(('身份 I62', 'MeZO', 'SFT')), 1)

    def test_training_dataset_labels_are_short_but_provenance_is_kept(self):
        table = RENDERER.render_table(self.data)
        for label in ("身份 I62", "身份 I62 + null32", "算术偏好对", "算术策略轨迹", "大数算术监督", "MMLU 辅助训练"):
            self.assertIn(f"| {label} |", table)
        self.assertNotIn("[", table)
        self.assertNotIn("数量：", table)
        self.assertNotIn("来源：", table)
        self.assertNotIn("chosen来自策略采样", table)
        self.assertNotIn("null32.jsonl", table)
        self.assertIn("不使用", table)
        self.assertIn("全部层", table)
        self.assertNotIn("r4 / α8", table)
        self.assertIn("22m 29.8s", table)
        self.assertIn("3.37 GiB", table)
        self.assertIn("0.00 GiB", table)
        self.assertNotIn("2.08 GiB", table)
        self.assertNotIn("未测（", table)
        self.assertNotIn("\\", table)
        self.assertNotIn("](", table)

    def test_training_effect_uses_measured_subset_and_explicit_unknown(self):
        self.assertEqual(RENDERER.training_effect_text({'training_effect':
            '实际训练prompt 15/39（base 10/39，+5/−0）；完整64题池40/64；dev16 8/16。'}), '15/39')
        self.assertEqual(RENDERER.training_effect_text({'training_effect':
            '训练数据为I62固定prompt/answer；本次未对训练集I62做完整自由生成，拟合效果不以loss替代。'}), '未测')
        self.assertEqual(RENDERER.training_data_text({'training_data':
            {'name': 'MMLU辅助训练单数据集'}}), 'MMLU 辅助训练')
        self.assertEqual(RENDERER.duration_text(3661.2), '1h 1m 1.2s')

    def test_additional_checkpoint_row_preserves_columns_and_canonical_rows(self):
        data = copy.deepcopy(self.data)
        extra = copy.deepcopy(data['rows'][0])
        extra['evidence'] = 'evidence/synthetic-test-only/verified.json'
        extra['lora_config'] = 'synthetic test checkpoint; not experiment evidence'
        data['rows'].append(extra)
        RENDERER.validate_data(data)
        table = RENDERER.render_table(data)
        self.assertEqual(len(table.splitlines()), 3 + len(data['rows']))
        self.assertEqual({len(line.split('|')) for line in table.splitlines()}, {17})
        self.assertEqual(data['rows'][:15], self.data['rows'][:15])
        extra.pop('evidence')
        with self.assertRaises(ValueError):
            RENDERER.validate_data(data)

    def test_rejects_changed_dataset_key(self):
        data = copy.deepcopy(self.data)
        data['dataset_keys'][0]['key'] = 'hold32'
        with self.assertRaises(ValueError):
            RENDERER.validate_data(data)

    def test_rejects_an_exact_duplicate_result_record(self):
        data = copy.deepcopy(self.data)
        data['rows'].append(copy.deepcopy(data['rows'][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate result row'):
            RENDERER.validate_data(data)

    def test_rejects_missing_algorithm_method_row(self):
        data = copy.deepcopy(self.data)
        data['rows'].pop(0)
        with self.assertRaises(ValueError):
            RENDERER.validate_data(data)

    def test_rejects_inconsistent_item_deltas(self):
        data = copy.deepcopy(self.data)
        data['rows'][-1]['scores']['id20']['gained'] += 1
        with self.assertRaises(ValueError):
            RENDERER.validate_data(data)


if __name__ == '__main__':
    unittest.main()
