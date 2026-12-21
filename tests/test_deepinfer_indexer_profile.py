"""Check index-Q attribution and per-layer token counts in DeepInfer msprof captures."""
import csv
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from deepinfer_indexer_profile import WORKBOOKS, read_model_profile, report_model_profiles


class TestDeepInferIndexerProfile(unittest.TestCase):
    def test_workbook_phases_and_token_counts(self):
        benchmarks = Path(__file__).resolve().parents[1] / 'benchmarks'
        with TemporaryDirectory() as tmp, ZipFile(benchmarks / 'indexer_prologue_qw_deepinfer_data.zip') as archive:
            root = Path(tmp)
            for name in WORKBOOKS.values():
                archive.extract(f'data/{name}', root)
            report_model_profiles(root, [96, 4096, 1], root)
            expected = benchmarks / 'indexer_prologue_qw_deepinfer_data_medians.csv'
            self.assertEqual((root / 'deepinfer-small-medians.csv').read_text(), expected.read_text())
            with (root / 'deepinfer-small-tasks.csv').open(newline='') as f:
                tasks = list(csv.DictReader(f))
            self.assertEqual(len(tasks), 60)
            self.assertEqual(len({(r['workbook'], r['excel_row']) for r in tasks}), 60)
            decode = [r for r in tasks if r['phase'] == 'decode']
            self.assertEqual(len(decode), 30)
            self.assertTrue(all(r['t'] == '96' and r['stream'] == '' and r['task_id'] == '' for r in decode))
            q = [r for r in tasks if r['stage'] == 'index_q_rope_fp4']
            self.assertIn(('55', '8.02'), [(r['excel_row'], r['duration_us']) for r in q if r['phase'] == 'decode'])
            prefill = [r for r in q if r['phase'] == 'prefill']
            self.assertEqual([(r['t'], r['w_width']) for r in prefill], [('4096', '1056')] * 3 + [('1', '32')] * 5)
            self.assertEqual([r['excel_row'] for r in prefill[:3]], ['73', '291', '517'])
            self.assertEqual([r['t_anchor_row'] for r in prefill[3:]], ['749', '824', '824', '824', '824'])
            self.assertEqual([r['t_basis'] for r in prefill[3:]], ['shape'] * 2 + ['inferred_from_preceding_shape'] * 3)
            report_model_profiles(root / 'data', [96, 4096], root)
            with (root / 'deepinfer-small-tasks.csv').open(newline='') as f:
                priority = list(csv.DictReader(f))
            self.assertEqual(priority, [r for r in tasks if r['t'] in ('96', '4096')])

    def test_model_captures(self):
        archive = Path(__file__).resolve().parents[1] / 'benchmarks/indexer_prologue_qw_deepinfer_950dt.zip'
        with TemporaryDirectory() as tmp, ZipFile(archive) as z:
            for phase, t, calls, task_id, duration in (
                ('prefill', 4096, 16, '80675', Decimal('42.287')),
                ('decode', 96, 40, '23682', Decimal('6.759')),
            ):
                with self.subTest(phase=phase):
                    folder = f'{phase}_csv'
                    for name in ('kernel_details.csv', 'operator_details.csv'):
                        z.extract(f'{folder}/{name}', tmp)
                    tokens, rows = read_model_profile(Path(tmp) / folder, phase)
                    self.assertEqual(tokens, t)
                    q = [r for r in rows if r['stage'] == 'index_q_rope_fp4']
                    self.assertEqual(len(q), calls)
                    self.assertIn((task_id, duration), [(r['task_id'], r['duration_us']) for r in q])
                    layers = {}
                    for row in rows:
                        layers.setdefault((row['w_width'], row['w_start_us']), []).append(row['stage'])
                    for (width, _), stages in layers.items():
                        middle = ['w_slice', 'w_cast_bf16'] if width == '1056' else []
                        self.assertEqual(stages, ['w_projection', *middle, 'joint_qb', 'index_q_rope_fp4'])
