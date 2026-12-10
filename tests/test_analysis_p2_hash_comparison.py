# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Offline tests of step 5 (Analysis P2, hash comparison; protocol v4.5). SYNTHETIC data only: no network, no images.

    python -m unittest discover -s tests -v
"""
import contextlib
import csv
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import analysis_p2_hash_comparison as p5  # noqa: E402
from make_sample import make_pinned_sample, make_sample, make_step4_sample  # noqa: E402

N_HALF, MIN_CELL, RESAMPLES = 120, 80, 60
TABLES = ("step17_error_rates_by_hash.csv", "step19_flag_rate_by_cell.csv", "step19_edit_types_paired.csv",
          "step20_hash_summary.csv", "step20_paired_differences.csv", "step20_mcnemar.csv",
          "step17_fpr_without_rotations.csv", "step19_flag_rate_by_cell_without_rotations.csv",
          "step20_hash_summary_without_rotations.csv", "step20_paired_differences_without_rotations.csv",
          "step17b_fnr_by_alpha.csv", "step17b_flag_rate_by_cell_alpha.csv", "step17b_paired_differences.csv",
          "step17b_fnr_vs_alpha_curve.csv", "step17b_floor.csv")
GRID = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)


def run(root, out, *extra, step4="step4"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = p5.main(["--in", str(root / "step3"), "--pinned", str(root / "pinned"), "--analysis", str(root / step4),
                        "--out", str(out), "--allow-unpinned", "--resamples", str(RESAMPLES),
                        "--min-per-cell", str(MIN_CELL), *extra])
    assert code == 0
    return buf.getvalue()


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class PureFunctions(unittest.TestCase):
    def test_protocol_values(self):
        self.assertEqual((p5.ALPHA, p5.BETA, p5.MIN_PER_CELL, p5.N_RESAMPLES, p5.N_BITS), (0.05, 0.05, 400, 2000, 64))
        self.assertEqual(p5.BOOTSTRAP_LABEL, "phase1_bootstrap")
        self.assertEqual(p5.derive_seed(20261029, "phase1_bootstrap"), 6748762009675199344)   # step 4's seed
        self.assertEqual(len(p5.PAIRS), 6)
        self.assertEqual(p5.ALPHA_GRID, GRID)                 # fixed in advance by protocol v4.5
        self.assertEqual(p5.CURVE_ALPHA_MAX, 0.95)
        self.assertEqual(p5.SCRIPT_VERSION, "1.3.0")
        self.assertFalse(any(hasattr(p5, n) for n in ("cochran_q", "logistic_fit", "area_at", "clustered_se")))

    def test_tau_high_of_other_alphas(self):
        fpr = np.array([0.40, 0.21, 0.10, 0.10, 0.04, 0.0])
        self.assertEqual([p5.tau_high_of(fpr, a) for a in (0.5, 0.40, 0.2, 0.10, 0.05, 0.04, 0.0)], [0, 0, 2, 2, 4, 4, 5])      # 0.21 > 0.20: not yet
        self.assertEqual(p5.tau_high_of(fpr, 0.21), 1)
        self.assertEqual(p5.tau_high_of(fpr), 4)               # the protocol's alpha = 5%

    def test_holm_by_hand(self):
        adj = p5.holm([0.01, 0.04, 0.03, None, 0.20])
        self.assertAlmostEqual(adj[0], 0.04)       # 4 x 0.01
        self.assertAlmostEqual(adj[2], 0.09)       # 3 x 0.03
        self.assertAlmostEqual(adj[1], 0.09)       # max(2 x 0.04, 0.09): monotone
        self.assertIsNone(adj[3])
        self.assertAlmostEqual(adj[4], 0.20)

    def test_mcnemar_exact(self):
        self.assertEqual(p5.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(p5.mcnemar_exact(1, 9), 2 * stats.binom.cdf(1, 10, 0.5))
        self.assertAlmostEqual(p5.mcnemar_exact(5, 5), 1.0)

    def test_bootstrap_p(self):
        self.assertAlmostEqual(p5.bootstrap_p(np.ones(99)), 2 / 100)        # no resample on the other side
        self.assertEqual(p5.bootstrap_p(np.r_[np.ones(50), -np.ones(50)]), 1.0)

    def test_cell_type(self):
        self.assertEqual(p5.cell_type("copymove_a20"), ("copymove", 20))
        self.assertEqual(p5.cell_type("rotate_5"), (None, None))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.root = cls.tmp / "data"
        s3 = make_sample(cls.root / "step3", N_HALF, 1)
        pn = make_pinned_sample(cls.root / "pinned", s3)
        make_step4_sample(cls.root / "step4", s3, pn, RESAMPLES, MIN_CELL)
        cls.out = cls.tmp / "out"
        cls.printed = run(cls.root, cls.out, "--no-figures")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_every_table_written_with_its_checksum(self):
        meta = json.loads((self.out / "run_metadata.json").read_text())
        self.assertEqual(sorted(meta["outputs_sha256"]), sorted(TABLES))
        for name, sha in meta["outputs_sha256"].items():
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), sha)
        self.assertEqual(meta["settings"]["seed"], 20261029)
        self.assertIn("q4", meta["definitions"])
        for gone in ("logistic_area", "cochran_q", "extrapolated_area"):
            self.assertNotIn(gone, meta["definitions"])
        self.assertEqual(meta["settings"]["alpha_grid"], list(GRID))

    def test_row_counts(self):
        self.assertEqual(len(rows(self.out / "step17_error_rates_by_hash.csv")), 65)
        self.assertEqual(len(rows(self.out / "step20_paired_differences.csv")), 2 * 6)
        self.assertEqual(len(rows(self.out / "step20_mcnemar.csv")), 39 * 6)
        self.assertEqual(len(rows(self.out / "step17b_fnr_by_alpha.csv")), 2 * 8 * 4 * 4)
        self.assertEqual(len(rows(self.out / "step17b_flag_rate_by_cell_alpha.csv")), 2 * 8 * 4 * 39)
        self.assertEqual(len(rows(self.out / "step17b_paired_differences.csv")), 2 * 8 * 4 * 6)
        self.assertEqual(len(rows(self.out / "step17b_fnr_vs_alpha_curve.csv")), 2 * 4 * 951)
        self.assertEqual(len(rows(self.out / "step17b_floor.csv")), 4 * 4)
        self.assertFalse((self.out / "step19_logistic_area.csv").exists())
        self.assertFalse((self.out / "step20_cochran_q.csv").exists())

    def test_step17_table_is_step13_side_by_side(self):
        table = rows(self.out / "step17_error_rates_by_hash.csv")
        self.assertEqual(list(table[0])[:4], ["t_bits", "FPR_phash", "FPR_phash_ci_low", "FPR_phash_ci_high"])
        self.assertEqual(len(table[0]), 1 + 2 * 4 * 3)
        step13 = {(r["hash"], int(r["t"])): r for r in rows(self.root / "step4" / "step13_error_curves.csv")}
        for r in table:
            t = int(r["t_bits"])
            for h in p5.HASHES:
                for m in ("FPR", "FNR"):
                    for suffix, col in (("", m), ("_ci_low", m + "_ci_low"), ("_ci_high", m + "_ci_high")):
                        self.assertAlmostEqual(float(r[f"{m}_{h}{suffix}"]), float(step13[(h, t)][col]), places=8)

    def test_step17_rates_match_a_direct_count(self):
        dist = rows(self.root / "step3" / "distances.csv")
        table = {int(r["t_bits"]): r for r in rows(self.out / "step17_error_rates_by_hash.csv")}
        by_cell = {}
        for r in dist:
            if r["hash"] == "whash":
                by_cell.setdefault((r["stratum"], r["cell"]), []).append(int(r["distance_bits"]))
        for t in (0, 3, 9, 40):
            fpr = np.mean([np.mean([d > t for d in v]) for (s, _), v in by_cell.items() if s == "benign"])
            fnr = np.mean([np.mean([d <= t for d in v]) for (s, _), v in by_cell.items() if s == "altering"])
            self.assertAlmostEqual(float(table[t]["FPR_whash"]), fpr, places=8)
            self.assertAlmostEqual(float(table[t]["FNR_whash"]), fnr, places=8)

    def test_detection_uses_each_hash_tau_high(self):
        refp = json.loads((self.root / "step4" / "reference_points.json").read_text())["reference_points"]
        dist = rows(self.root / "step3" / "distances.csv")
        for r in rows(self.out / "step19_flag_rate_by_cell.csv"):
            if r["scope"] != "cell" or r["cell"] not in ("rotate_5", "splice_a10"):
                continue
            t = refp[r["hash"]]["tau_high"]
            ds = [int(x["distance_bits"]) for x in dist if x["hash"] == r["hash"] and x["cell"] == r["cell"]]
            self.assertEqual(int(r["tau_high"]), t)
            self.assertEqual(int(r["flagged"]), sum(d > t for d in ds))

    def test_hash_summary_detection_is_one_minus_fnr_at_tau_high(self):
        curves = {(r["hash"], int(r["t"])): r for r in rows(self.root / "step4" / "step13_error_curves.csv")}
        for r in rows(self.out / "step20_hash_summary.csv"):
            c = curves[(r["hash"], int(r["tau_high"]))]
            self.assertAlmostEqual(float(r["detection_at_tau_high"]), 1 - float(c["FNR"]), places=8)
            self.assertAlmostEqual(float(r["FPR_at_tau_high"]), float(c["FPR"]), places=8)
            self.assertLessEqual(float(r["FPR_at_tau_high"]), 0.05 + 1e-12)

    def test_paired_differences_are_antisymmetric_in_sign_and_holm_adjusted(self):
        summ = {r["hash"]: r for r in rows(self.out / "step20_hash_summary.csv")}
        for r in rows(self.out / "step20_paired_differences.csv"):
            if r["metric"] == "detection_at_tau_high":
                exp = float(summ[r["hash_a"]]["detection_at_tau_high"]) - float(summ[r["hash_b"]]["detection_at_tau_high"])
                self.assertAlmostEqual(float(r["difference"]), exp, places=8)
            self.assertGreaterEqual(float(r["p_holm"]), float(r["p_bootstrap"]))

    # ---- 1.1.0: tau_high without the rotation cells
    def _by_cell(self, h):
        by_cell = {}
        for r in rows(self.root / "step3" / "distances.csv"):
            if r["hash"] == h:
                by_cell.setdefault((r["stratum"], r["cell"]), []).append(int(r["distance_bits"]))
        return by_cell

    def test_rotation_cells_are_the_three_rotations(self):
        self.assertEqual(p5.ROTATION_CELLS, ("rotate_1", "rotate_2", "rotate_5"))
        meta = json.loads((self.out / "run_metadata.json").read_text())
        self.assertEqual(meta["rotation_cells_left_out"], list(p5.ROTATION_CELLS))
        self.assertIn("without_rotations", meta["definitions"])

    def test_fpr_without_rotations_matches_a_direct_count(self):
        table = {int(r["t_bits"]): r for r in rows(self.out / "step17_fpr_without_rotations.csv")}
        self.assertEqual(len(table), 65)
        for h in p5.HASHES:
            by_cell = self._by_cell(h)
            for t in (0, 2, 5, 11, 40):
                fpr = np.mean([np.mean([d > t for d in v]) for (s, c), v in by_cell.items()
                               if s == "benign" and c not in p5.ROTATION_CELLS])
                self.assertAlmostEqual(float(table[t][f"FPR_without_rotations_{h}"]), fpr, places=8)
                lo, hi = (float(table[t][f"FPR_without_rotations_{h}_ci_{x}"]) for x in ("low", "high"))
                self.assertLessEqual(lo, fpr + 1e-9)
                self.assertGreaterEqual(hi, fpr - 1e-9)

    def test_tau_high_without_rotations_is_the_smallest_t_meeting_alpha(self):
        meta = json.loads((self.out / "run_metadata.json").read_text())
        for h in p5.HASHES:
            by_cell = self._by_cell(h)
            fpr = [np.mean([np.mean([d > t for d in v]) for (s, c), v in by_cell.items()
                            if s == "benign" and c not in p5.ROTATION_CELLS]) for t in range(65)]
            expected = next(t for t in range(65) if fpr[t] <= 0.05 + 1e-12)
            self.assertEqual(meta["tau_high_without_rotations"][h], expected)
            # leaving out cells cannot raise the threshold here: rotate_5 is the noisiest benign cell of the sample
            self.assertLessEqual(expected, meta["tau_high"][h])

    def test_summary_without_rotations_reads_the_curves_at_its_threshold(self):
        step17 = {int(r["t_bits"]): r for r in rows(self.out / "step17_error_rates_by_hash.csv")}
        nr = {int(r["t_bits"]): r for r in rows(self.out / "step17_fpr_without_rotations.csv")}
        summ = {r["hash"]: r for r in rows(self.out / "step20_hash_summary.csv")}
        for r in rows(self.out / "step20_hash_summary_without_rotations.csv"):
            h, t = r["hash"], int(r["tau_high_without_rotations"])
            self.assertEqual(int(r["tau_high"]), int(summ[h]["tau_high"]))
            self.assertAlmostEqual(float(r["detection_at_tau_high"]), float(summ[h]["detection_at_tau_high"]), places=8)
            self.assertAlmostEqual(float(r["FPR_at_tau_high_without_rotations"]), float(step17[t][f"FPR_{h}"]), places=8)
            self.assertAlmostEqual(float(r["detection_at_tau_high_without_rotations"]), 1 - float(step17[t][f"FNR_{h}"]),
                                   places=8)
            self.assertAlmostEqual(float(r["FPR_without_rotations_at_tau_high_without_rotations"]),
                                   float(nr[t][f"FPR_without_rotations_{h}"]), places=8)
            self.assertLessEqual(float(r["FPR_without_rotations_at_tau_high_without_rotations"]), 0.05 + 1e-12)
            self.assertEqual((int(r["rotation_cells_left_out"]), int(r["benign_cells_used"])), (3, 21))

    def test_flag_rates_without_rotations_use_that_threshold(self):
        meta = json.loads((self.out / "run_metadata.json").read_text())
        table = rows(self.out / "step19_flag_rate_by_cell_without_rotations.csv")
        self.assertEqual(sum(r["scope"] == "cell" for r in table), 4 * 39)
        for r in table:
            if r["scope"] != "cell" or r["cell"] not in ("rotate_5", "jpeg_q50", "splice_a10", "removal_a5"):
                continue
            t = meta["tau_high_without_rotations"][r["hash"]]
            ds = self._by_cell(r["hash"])[(r["stratum"], r["cell"])]
            self.assertEqual(int(r["tau_high_without_rotations"]), t)
            self.assertEqual(int(r["flagged"]), sum(d > t for d in ds))
            self.assertEqual(r["rotation_cell"], "yes" if r["cell"] == "rotate_5" else "no")
        summ = {r["hash"]: r for r in rows(self.out / "step20_hash_summary_without_rotations.csv")}
        for r in table:
            if r["scope"] == "benign_equal_weight_without_rotations":
                self.assertAlmostEqual(float(r["share_flagged"]),
                                       float(summ[r["hash"]]["FPR_without_rotations_at_tau_high_without_rotations"]),
                                       places=5)
            if r["scope"] == "benign_equal_weight":
                self.assertAlmostEqual(float(r["share_flagged"]),
                                       float(summ[r["hash"]]["FPR_at_tau_high_without_rotations"]), places=5)

    def test_paired_differences_without_rotations(self):
        summ = {r["hash"]: r for r in rows(self.out / "step20_hash_summary_without_rotations.csv")}
        table = rows(self.out / "step20_paired_differences_without_rotations.csv")
        self.assertEqual(len(table), 6)
        for r in table:
            exp = (float(summ[r["hash_a"]]["detection_at_tau_high_without_rotations"])
                   - float(summ[r["hash_b"]]["detection_at_tau_high_without_rotations"]))
            self.assertAlmostEqual(float(r["difference"]), exp, places=8)
            self.assertGreaterEqual(float(r["p_holm"]), float(r["p_bootstrap"]))
            self.assertLessEqual(float(r["ci_low"]), float(r["difference"]) + 1e-9)

    # ---- 1.2.0: step 17b, FNR against the false-alarm budget (alpha grid fixed in advance)
    def _direct(self, h, view, alpha):
        """tau(alpha) and the per-cell shares from a direct count of step 3's distances.csv."""
        by_cell = self._by_cell(h)
        keep = [c for (s, c) in by_cell if s == "benign" and (view == "all_benign" or c not in p5.ROTATION_CELLS)]
        fpr = [np.mean([np.mean([d > t for d in by_cell[("benign", c)]]) for c in keep]) for t in range(65)]
        tau = next(t for t in range(65) if fpr[t] <= alpha + 1e-12)
        return by_cell, fpr, tau

    def _fnr_direct(self, by_cell, tau, scope):
        cs = [(s, c) for (s, c) in by_cell if s == "altering" and (scope == "all_edits" or c.startswith(scope + "_"))]
        return float(np.mean([np.mean([d <= tau for d in by_cell[k]]) for k in cs]))

    def test_alpha_table_matches_a_direct_count(self):
        table = rows(self.out / "step17b_fnr_by_alpha.csv")
        self.assertEqual({float(r["alpha"]) for r in table}, set(GRID))
        self.assertEqual({r["view"] for r in table}, {"all_benign", "without_rotations"})
        seen = 0
        for r in table:
            if r["hash"] not in ("phash", "dhash") or float(r["alpha"]) not in (0.01, 0.05, 0.30):
                continue
            by_cell, fpr, tau = self._direct(r["hash"], r["view"], float(r["alpha"]))
            self.assertEqual(int(r["tau"]), tau)
            self.assertAlmostEqual(float(r["FNR"]), self._fnr_direct(by_cell, tau, r["scope"]), places=8)
            self.assertAlmostEqual(float(r["detection"]), 1 - float(r["FNR"]), places=8)
            key = "FPR_all_benign" if r["view"] == "all_benign" else "FPR_without_rotations"
            self.assertAlmostEqual(float(r[key]), fpr[tau], places=8)
            self.assertLessEqual(float(r[key]), float(r["alpha"]) + 1e-12)
            self.assertLessEqual(float(r["FNR_ci_low"]), float(r["FNR"]) + 1e-9)
            self.assertGreaterEqual(float(r["FNR_ci_high"]), float(r["FNR"]) - 1e-9)
            self.assertEqual(int(r["editing_cells_in_scope"]), 15 if r["scope"] == "all_edits" else 5)
            seen += 1
        self.assertEqual(seen, 2 * 2 * 3 * 4)

    def test_alpha_5_percent_is_the_protocols_reference(self):
        summ = {r["hash"]: r for r in rows(self.out / "step20_hash_summary.csv")}
        nr = {r["hash"]: r for r in rows(self.out / "step20_hash_summary_without_rotations.csv")}
        for r in rows(self.out / "step17b_fnr_by_alpha.csv"):
            if float(r["alpha"]) != 0.05 or r["scope"] != "all_edits":
                continue
            if r["view"] == "all_benign":
                self.assertEqual(int(r["tau"]), int(summ[r["hash"]]["tau_high"]))
                self.assertAlmostEqual(float(r["detection"]), float(summ[r["hash"]]["detection_at_tau_high"]), places=8)
            else:
                self.assertEqual(int(r["tau"]), int(nr[r["hash"]]["tau_high_without_rotations"]))
                self.assertAlmostEqual(float(r["detection"]),
                                       float(nr[r["hash"]]["detection_at_tau_high_without_rotations"]), places=8)

    def test_tau_and_fnr_never_rise_with_alpha(self):
        table = rows(self.out / "step17b_fnr_by_alpha.csv")
        for v in ("all_benign", "without_rotations"):
            for h in p5.HASHES:
                for k in p5.SCOPES:
                    rs = sorted((float(r["alpha"]), int(r["tau"]), float(r["FNR"])) for r in table
                                if (r["view"], r["hash"], r["scope"]) == (v, h, k))
                    self.assertEqual(len(rs), 8)
                    for (_, t0, f0), (_, t1, f1) in zip(rs, rs[1:]):
                        self.assertLessEqual(t1, t0)
                        self.assertLessEqual(f1, f0 + 1e-12)

    def test_without_rotations_never_has_a_higher_tau_than_the_protocols_here(self):
        table = rows(self.out / "step17b_fnr_by_alpha.csv")
        for h in p5.HASHES:
            for a in GRID:
                t = {r["view"]: int(r["tau"]) for r in table
                     if r["hash"] == h and r["scope"] == "all_edits" and float(r["alpha"]) == a}
                self.assertLessEqual(t["without_rotations"], t["all_benign"])

    def test_floor_is_fnr_at_zero_and_tau_reaches_zero_exactly_from_fpr_at_zero(self):
        floor = {(r["hash"], r["scope"]): r for r in rows(self.out / "step17b_floor.csv")}
        curve = rows(self.out / "step17b_fnr_vs_alpha_curve.csv")
        for h in p5.HASHES:
            by_cell = self._by_cell(h)
            for k in p5.SCOPES:
                self.assertAlmostEqual(float(floor[(h, k)]["FNR_at_0"]), self._fnr_direct(by_cell, 0, k), places=8)
            for v, col in (("all_benign", "FPR_at_0_all_benign"), ("without_rotations", "FPR_at_0_without_rotations")):
                f0 = float(floor[(h, "all_edits")][col])
                _, fpr, _ = self._direct(h, v, 0.05)
                self.assertAlmostEqual(f0, fpr[0], places=8)
                for r in curve:
                    if (r["hash"], r["view"]) != (h, v):
                        continue
                    a = float(r["alpha"])
                    if a >= f0 + 1e-9:
                        self.assertEqual(int(r["tau"]), 0)
                    elif a <= f0 - 1e-9:
                        self.assertGreater(int(r["tau"]), 0)

    def test_curve_table_agrees_with_the_grid_table(self):
        grid = {(r["view"], r["hash"], r["scope"], float(r["alpha"])): r for r in rows(self.out / "step17b_fnr_by_alpha.csv")}
        n = 0
        for r in rows(self.out / "step17b_fnr_vs_alpha_curve.csv"):
            a = float(r["alpha"])
            if a not in GRID:
                continue
            for k in p5.SCOPES:
                g = grid[(r["view"], r["hash"], k, a)]
                self.assertEqual(int(r["tau"]), int(g["tau"]))
                for suffix in ("", "_ci_low", "_ci_high"):
                    self.assertAlmostEqual(float(r[f"FNR_{k}{suffix}"]), float(g["FNR" + suffix]), places=8)
            n += 1
        self.assertEqual(n, 2 * 4 * 8)

    def test_alpha_cell_flag_rates_use_that_threshold(self):
        for r in rows(self.out / "step17b_flag_rate_by_cell_alpha.csv"):
            if r["hash"] != "whash" or r["cell"] not in ("rotate_5", "jpeg_q50", "splice_a10", "removal_a5") \
                    or float(r["alpha"]) not in (0.02, 0.20):
                continue
            by_cell, _, tau = self._direct("whash", r["view"], float(r["alpha"]))
            self.assertEqual(int(r["tau"]), tau)
            self.assertEqual(int(r["flagged"]), sum(d > tau for d in by_cell[(r["stratum"], r["cell"])]))
            self.assertEqual(r["rotation_cell"], "yes" if r["cell"] == "rotate_5" else "no")

    def test_alpha_paired_differences(self):
        point = {(r["view"], r["hash"], r["scope"], float(r["alpha"])): float(r["detection"])
                 for r in rows(self.out / "step17b_fnr_by_alpha.csv")}
        table = rows(self.out / "step17b_paired_differences.csv")
        for r in table:
            exp = (point[(r["view"], r["hash_a"], r["scope"], float(r["alpha"]))]
                   - point[(r["view"], r["hash_b"], r["scope"], float(r["alpha"]))])
            self.assertAlmostEqual(float(r["difference"]), exp, places=8)
            self.assertGreaterEqual(float(r["p_holm"]), float(r["p_bootstrap"]))
            self.assertLessEqual(float(r["ci_low"]), float(r["ci_high"]))
        fam = {}
        for r in table:
            fam.setdefault((r["view"], r["alpha"], r["scope"]), []).append(r)
        self.assertEqual(len(fam), 2 * 8 * 4)
        self.assertTrue(all(len(v) == 6 for v in fam.values()))      # Holm over the 6 pairs, per family

    def test_per_type_rates_average_to_the_all_edits_rate(self):
        grid = {(r["view"], r["hash"], r["scope"], float(r["alpha"])): float(r["FNR"])
                for r in rows(self.out / "step17b_fnr_by_alpha.csv")}
        for (v, h, k, a), f in grid.items():
            if k == "all_edits":      # 5 + 5 + 5 cells, equal weight: the mean of the three type means
                self.assertAlmostEqual(f, np.mean([grid[(v, h, t, a)] for t in p5.EDIT_TYPES]), places=8)

    def test_runs_are_deterministic(self):
        out2 = self.tmp / "out2"
        run(self.root, out2, "--no-figures")
        for name in TABLES:
            self.assertEqual((self.out / name).read_bytes(), (out2 / name).read_bytes(), name)

    def test_tau_low_reference(self):
        # 1.3.0: tau_low = largest t with FNR(t) <= beta; None (undefined) when FNR(0) > beta
        self.assertEqual(p5.BETA, 0.05)
        self.assertIsNone(p5.tau_low_of(np.array([0.08, 0.30, 0.60, 1.0])))
        self.assertEqual(p5.tau_low_of(np.array([0.01, 0.04, 0.05, 0.30, 1.0])), 2)
        self.assertEqual(p5.tau_low_of(np.array([0.05 + 5e-13, 0.5, 1.0])), 0)       # tolerance 1e-12

    def test_figures(self):
        out3 = self.tmp / "out3"
        run(self.root, out3)
        figs = sorted(p.name for p in (out3 / "figures").glob("*.png"))
        self.assertEqual(figs, sorted(["step17_error_rates_vs_t.png", "step17_fnr_vs_fpr.png",
                                       "step17_tau_high_with_without_rotations.png"]
                                      + [f"step17b_fnr_vs_alpha_{k}.png" for k in p5.SCOPES]
                                      + [f"step19_{h}_detection_by_area.png" for h in p5.HASHES]))
        es = sorted(p.name for p in (out3 / "figures" / "es").glob("*.png"))
        self.assertEqual(es, sorted(f"step17b_fnr_vs_alpha_{k}.png" for k in p5.SCOPES))
        meta = json.loads((out3 / "run_metadata.json").read_text())
        self.assertEqual(len(meta["outputs_sha256"]), len(TABLES) + 7 + 4 + 4)


class Refusals(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "data"
        self.s3 = make_sample(self.root / "step3", 60, 5)
        self.pn = make_pinned_sample(self.root / "pinned", self.s3)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def refused(self, step4="step4", **kw):
        buf = io.StringIO()
        args = ["--in", str(self.root / "step3"), "--pinned", str(self.root / "pinned"), "--analysis",
                str(self.root / step4), "--out", str(self.tmp / "out"), "--allow-unpinned", "--no-figures",
                "--resamples", str(kw.get("resamples", 20)), "--min-per-cell", "40"]
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            p5.main(args)
        self.assertFalse((self.tmp / "out").exists() and any((self.tmp / "out").iterdir()))
        return str(cm.exception)

    def test_tampered_step3_file(self):
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40)
        with open(self.s3 / "distances.csv", "a") as f:
            f.write("\n")
        self.assertIn("distances.csv: SHA-256 differs", self.refused())

    def test_tampered_step4_file(self):
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40)
        p = self.root / "step4" / "reference_points.json"
        p.write_text(p.read_text() + " ")
        self.assertIn("reference_points.json: SHA-256 differs", self.refused())

    def test_wrong_tau_high_in_step4(self):
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40, tau_shift={"phash": 1})
        self.assertIn("tau_high of phash", self.refused())

    def test_step4_from_another_step3_run(self):
        other = make_sample(self.tmp / "other" / "step3", 60, 9)
        opn = make_pinned_sample(self.tmp / "other" / "pinned", other)
        make_step4_sample(self.root / "step4", other, opn, 20, 40)
        self.assertIn("step 4 read another step-3 run", self.refused())

    def test_step4_that_verified_fewer_step3b_files_is_accepted(self):
        # P1S4 2.0.1 (the 1 Dec 2026 run) verified only pinned_distances.csv of step 3b
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40)
        p = self.root / "step4" / "run_metadata.json"
        meta = json.loads(p.read_text())
        meta["inputs"]["step3b"]["verified_sha256"].pop("pinned_reference.csv")
        p.write_text(json.dumps(meta))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = p5.main(["--in", str(self.root / "step3"), "--pinned", str(self.root / "pinned"), "--analysis",
                            str(self.root / "step4"), "--out", str(self.tmp / "out"), "--allow-unpinned",
                            "--no-figures", "--resamples", "20", "--min-per-cell", "40"])
        self.assertEqual(code, 0)

    def test_step4_must_have_verified_pinned_distances(self):
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40)
        p = self.root / "step4" / "run_metadata.json"
        meta = json.loads(p.read_text())
        meta["inputs"]["step3b"]["verified_sha256"].pop("pinned_distances.csv")
        p.write_text(json.dumps(meta))
        self.assertIn("step 4 read another step-3b run", self.refused())

    def test_resamples_must_equal_step4s(self):
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40)
        self.assertIn("must be equal", self.refused(resamples=30))

    def test_curves_must_equal_step4s(self):
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40)
        p = self.root / "step4" / "step13_error_curves.csv"
        r = rows(p)
        r[3]["FPR_ci_high"] = str(float(r[3]["FPR_ci_high"]) + 0.01)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r[0]))
            w.writeheader()
            w.writerows(r)
        meta = json.loads((self.root / "step4" / "run_metadata.json").read_text())
        meta["outputs_sha256"]["step13_error_curves.csv"] = hashlib.sha256(p.read_bytes()).hexdigest()
        (self.root / "step4" / "run_metadata.json").write_text(json.dumps(meta))
        self.assertIn("differ from step 4's", self.refused())

    def test_non_empty_output_folder(self):
        make_step4_sample(self.root / "step4", self.s3, self.pn, 20, 40)
        (self.tmp / "out").mkdir()
        (self.tmp / "out" / "x").write_text("x")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            p5.main(["--in", str(self.root / "step3"), "--pinned", str(self.root / "pinned"), "--analysis",
                     str(self.root / "step4"), "--out", str(self.tmp / "out"), "--allow-unpinned"])
        self.assertIn("not empty", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
