"""CPU-only checks for per-window packet mass and comparison throughput."""
from argparse import Namespace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
SCRIPTS = Path(__file__).resolve().parents[1] / "experiments" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import numpy as np
import pandas as pd
import torch

import packet_counts
import subprocess

import simulate_realtime_online as realtime
import train_online


class PacketCountTests(unittest.TestCase):
    def test_formats_count_each_window_and_respect_override(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)
            for trace, size in [("key8", 16), ("caida_2018", 21), ("key13", 13)]:
                with self.subTest(trace=trace):
                    for minute, count in enumerate([3, 7, 0]):
                        (raw / f"dataset_{minute:04d}.dat").write_bytes(bytes(size * count))
                        self.assertEqual(packet_counts.window_packet_count(raw, minute, trace), count)
            (raw / "dataset_0000.dat").write_bytes(bytes(9 * 5))
            self.assertEqual(packet_counts.window_packet_count(raw, 0, "custom", 9), 5)
            with self.assertRaises(ValueError):
                packet_counts.window_packet_count(raw, 0, "custom")

    def test_missing_misaligned_and_invalid_record_sizes_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "raw.dat"
            with self.assertRaises(FileNotFoundError):
                packet_counts.count_raw_packets(path, 13)
            path.write_bytes(bytes(14))
            with self.assertRaisesRegex(ValueError, "not divisible"):
                packet_counts.count_raw_packets(path, 13)
            for invalid in [0, -1, 1.5, True]:
                with self.subTest(size=invalid), self.assertRaises(ValueError):
                    packet_counts.count_raw_packets(path, invalid)
            with self.assertRaisesRegex(ValueError, "not divisible"):
                realtime.parse_packet_keys(path, 13, 0, 13)

    def test_parser_custom_format_and_existing_defaults(self):
        defaults = Namespace(trace="key8", packet_size=0, key_offset=-1, key_length=0)
        realtime.resolve_packet_format(defaults)
        self.assertEqual((defaults.packet_size, defaults.key_offset, defaults.key_length), (16, 8, 8))
        explicit = Namespace(trace="custom", packet_size=9, key_offset=2, key_length=7)
        realtime.resolve_packet_format(explicit)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "custom.dat"
            path.write_bytes(b"xx1234567" * 3)
            self.assertEqual(realtime.parse_packet_keys(path, 9, 2, 7), {b"1234567": 3})

    def make_windows(self, root):
        raw = root / "raw"
        raw.mkdir()
        for minute, light_count in enumerate([30, 60]):
            name = f"dataset_{minute:04d}"
            (raw / f"{name}.dat").write_bytes(b"H" * (12000 * 13) + b"L" * (light_count * 13))
            for folder, value in [("1_10_real", np.array([[1, 10], [2, 10]])),
                                  ("10_1e4_real", np.empty((0, 2)))]:
                dst = root / "tr_ts" / folder
                dst.mkdir(parents=True, exist_ok=True)
                np.save(dst / f"{name}.npy", value)
            heavy = root / "EL" / str(minute)
            heavy.mkdir(parents=True)
            (heavy / "heavy_0.csv").write_text("count\n12000\n")
        pred_1 = np.zeros((1, 10))
        pred_1[0, :2] = 10
        return raw, pred_1, np.zeros((1, 1080))

    def test_actual_hot_filter_and_full_support(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, pred_1, pred_2 = self.make_windows(root)
            subprocess.run([sys.executable, str(Path(realtime.__file__).with_name("build_counter_store.py")),
                            "--input-dir", str(raw), "--out-root", str(root), "--trace-format", "key13",
                            "--counter-len", "4096", "--end-seed", "1"], check=True)
            args = Namespace(gate_cap=1.2)
            counters = np.fromfile(root / "input_store/counters.u4", dtype="<u4").reshape(2, -1)
            for minute, residual in enumerate([30, 60]):
                count = packet_counts.window_packet_count(raw, minute, "key13")
                row = realtime.final_metrics(root, minute, pred_1, pred_2, args, {},
                                             packet_count=count, raw_dir=raw)
                self.assertEqual(row["heavy_mass"], 12000)
                self.assertEqual(row["residual_light_mass"], residual)
                self.assertEqual(counters[minute].sum(), residual)
                self.assertAlmostEqual(row["raw_scale_mean"], residual / 30)
                self.assertAlmostEqual(row["wmrd"], 42/23)
                self.assertAlmostEqual(row["mrd"], 1.5)
            args.sample_shape_weight = .1
            with self.assertRaises(ValueError):
                realtime.final_metrics(root, 0, pred_1, pred_2, args, {}, packet_count=12030, raw_dir=raw)

    def test_training_correction_counts_original_not_sampled_stream(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, pred_1, pred_2 = self.make_windows(root)
            for minute in [0, 1]:
                for folder, values in [("1_10_chazhi", pred_1), ("10_1e4_chazhi", pred_2)]:
                    dst = root / folder
                    dst.mkdir(exist_ok=True)
                    np.save(dst / f"fine_dataset_{minute:04d}.npy", values)
            args = Namespace(label_light_mass_correction="up-only", raw_dir=raw, trace="key13", packet_size=0,
                             packet_count=None, heavy_dir=root / "EL", label_light_mass_threshold=1.05,
                             label_light_mass_cap=1.25)
            labels = torch.ones((1, 10))
            unchanged = train_online.maybe_correct_label(labels, root, "fine_dataset_0000", "1_10", args)
            corrected = train_online.maybe_correct_label(labels, root, "fine_dataset_0001", "1_10", args)
            torch.testing.assert_close(unchanged, labels)
            torch.testing.assert_close(corrected, labels * 1.25)
            args.packet_count = 1_000_000
            with self.assertRaisesRegex(ValueError, "does not match"):
                train_online.maybe_correct_label(labels, root, "fine_dataset_0001", "1_10", args)
            args.raw_dir = None
            with self.assertRaisesRegex(ValueError, "raw-dir"):
                train_online.maybe_correct_label(labels, root, "fine_dataset_0001", "1_10", args)
            args.label_light_mass_correction = "none"
            self.assertIs(train_online.maybe_correct_label(labels, root, "fine_dataset_0001", "1_10", args), labels)

    def test_training_cli_default_has_no_million_packet_fallback(self):
        with patch.object(sys, "argv", ["train_online.py", "--config-dir", ".", "--exp-dir", ".",
                                        "--head", "1_10", "--mode", "continuous"]):
            args = train_online.parse_args()
        self.assertIsNone(args.packet_count)
        self.assertEqual(args.label_light_mass_correction, "none")


if __name__ == "__main__":
    unittest.main()
