"""Check index-Q attribution when Q and two KV transforms share an msprof kernel name."""
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from deepinfer_indexer_profile import read_model_profile


class TestDeepInferIndexerProfile(unittest.TestCase):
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
