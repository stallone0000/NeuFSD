import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from run_comprehensive_compare import summarize


class ExplicitResults(unittest.TestCase):
    def test_no_best_column_or_window_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.csv" for i in range(2)]
            header = "minute,source_sha256,packet_count,hot_bytes,cold_bytes_per_seed,seed_count,mrd,wmrd,gate_mrd,gate_wmrd\n"
            for path in paths:
                path.write_text(header + "2,a,100,9216,16384,2,1,1,0,0\n3,b,110,9216,16384,2,1,0,1,1.5\n")
            self.assertEqual([r["wmrd"] for r in summarize(paths, "raw")], [.5, .5])
            self.assertEqual([r["wmrd"] for r in summarize(paths, "calibrated")], [.75, .75])
            paths[1].write_text(paths[1].read_text().replace("3,b", "3,c"))
            with self.assertRaises(ValueError):
                summarize(paths, "raw")
