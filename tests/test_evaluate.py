from collections import Counter
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/scripts'))
from decoder import train
from evaluate import demo, evaluate, mass, metrics, run
from sketch import BUCKETS, Sketch, index
from timestamp_windows import prepare_windows


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train()

    def test_hot_eviction_replays_mass_and_resets_votes(self):
        keys = []
        for n in range(10000):
            key = n.to_bytes(13, 'big')
            if index(key, b'hot', BUCKETS) == 0:
                keys.append(key)
                if len(keys) == 5:
                    break
        sketch = Sketch()
        for key in keys[:4] * 2 + [keys[4]] * 16:
            sketch.insert(key)
        hot, cold = sketch.snapshot()
        self.assertEqual(len(sketch.data), 16384)
        self.assertEqual(hot, {2: 3, 1: 1})
        self.assertEqual(mass(cold), 17)
        self.assertEqual(sketch.data[:4], bytes(4))
        self.assertEqual(mass(hot) + mass(cold), 24)

    def test_union_unbounded_sizes_and_clipping(self):
        self.assertEqual(metrics({1: 2, 10001: 2}, {1: -1, 2: 3, 10001: 2}),
                         dict(wmrd=5/4.5, mrd=4/3))
        with self.assertRaises(ValueError):
            metrics({1: 1}, {2: float('nan')})

    def test_no_scoring_pass_before_prediction(self):
        from decoder import predict
        events = []

        def keys():
            events.append('read')
            return demo()

        def record(*args):
            events.append('predict')
            return predict(*args)

        with patch('evaluate.predict', record):
            result = evaluate(keys, self.model)
        self.assertEqual(events, ['read', 'predict', 'read'])
        self.assertEqual(set(result['scores']), {'direct', 'mlp'})
        for hist in result['predictions'].values():
            self.assertAlmostEqual(mass(hist), 12000)
        self.assertEqual(result, evaluate(demo, self.model))

    def test_full_key_and_window_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, patch('evaluate.train', return_value=self.model):
            src = Path(tmp) / 'source'
            for width in (16, 21):
                dest = Path(tmp) / str(width)
                with src.open('wb') as f:
                    for stamp, n in [(1, 1), (1, 2), (61, 2), (62, 2)]:
                        key = n.to_bytes(width - 8, 'big')
                        time = struct.pack('<d', stamp)
                        f.write(time + key if width == 16 else key + time)
                prepare_windows([src], dest, record_size=width, timestamp_format='float64-le-seconds',
                                timestamp_offset=0 if width == 16 else 13)
                rows = run(dest)['windows']
                self.assertEqual([r['truth'] for r in rows], [{1: 2}, {2: 1}])
                for row in rows:
                    for pred in row['predictions'].values():
                        self.assertEqual(pred, row['truth'])
                (dest / 'dataset_0000.dat').write_bytes(bytes(width * 2))
                with self.assertRaisesRegex(ValueError, 'integrity'):
                    run(dest)

    def test_no_truth_reconstruction_on_cold_collisions(self):
        row = evaluate(demo, self.model)
        for hist in row['predictions'].values():
            self.assertNotEqual(hist, row['truth'])
