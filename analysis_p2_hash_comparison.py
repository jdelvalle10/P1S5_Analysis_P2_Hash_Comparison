# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Step 5 of the Distance-vs-Accuracy experiment: Analysis P2, hash comparison, on all originals (protocol v4.6).

Protocol steps covered (protocol v4.5, section 7): 17 (error rates against t for the four hashes together: FPR(t)
and FNR(t), t = 0-64, as one table, one figure of the curves and one figure of FNR against FPR), 17b (FNR against
the false-alarm budget alpha, per edit type, alpha fixed in advance at 1, 2, 5, 10, 20, 30, 40 and 50%), 19 (break
down by edit type and mask area, by benign cell), 20 (compare the hashes, paired). Step 18 and the two-threshold
sweep were dropped in v4.2 (3 Dec 2026). Cochran's Q and the logistic fit were dropped in v4.4 (8 Dec 2026) and are
no longer computed (1.2.0). The image-characteristics part of step 19 (Q4) is NOT in this version: its inputs will
come from a separate step that does not exist yet.

Every original is used: the calibration/test labels of step 2 are read and recorded, but play no part in any result.

Reads three inputs, and nothing else:
    --in        the output folder of step 3 (P1S3_Hash_Distances):
                  run_metadata.json, distances.csv (every copy's distance and mask share), cell_counts.csv,
                  hashes.csv, reference_pairs.csv (checksummed only, to match step 4's record)
    --pinned    the output folder of step 3b (P1S3b_Pinned_Reference):
                  run_metadata.json, pinned_distances.csv, pinned_reference.csv
    --analysis  the output folder of step 4 (P1S4_Analysis_P1_Error_curves, 2.0.1 or 2.1.0):
                  run_metadata.json, reference_points.json (tau_high per hash), step11_ceiling.csv (the axis
                  ceiling), step12_auc.csv, step13_error_curves.csv
The SHA-256 of every file read is recomputed against the record of the step that wrote it; step 3b and step 4 must
have used this step-3 run, and step 4 this step-3b run. tau_high, the pooled AUC, the error curves with their
bootstrap intervals and the ceiling are recomputed here and must equal step 4's; the run stops on any mismatch.

Writes to OUT (a new folder; the run refuses to write into a folder that already holds results).
1.3.0 (protocol v4.6) changes figures only: the FNR figures draw beta (5%, the target of tau_low) as a horizontal
reference line, mark FNR(0), the lowest FNR any threshold gives, and state tau_low, or that it is undefined when
FNR(0) > beta. Every table is byte-identical to 1.2.0.
1.2.0 (protocol v4.5) drops step19_logistic_area.csv and step20_cochran_q.csv, and adds the step-17b tables and
figures listed below; every other table is unchanged from 1.1.0. 1.1.0 added the four "without_rotations" tables:
    step17_error_rates_by_hash.csv   one row per t = 0..64: FPR(t) and FNR(t) of pHash, aHash, wHash and dHash side
                                     by side, each with its 95% bootstrap interval (equal weight per cell)
    step19_flag_rate_by_cell.csv     per hash and cell: share flagged at tau_high (benign: false positives;
                                     editing: detection), exact intervals; equal-weight rows per edit type
    step19_edit_types_paired.csv     per hash and area: detection of the three edit types on the originals that
                                     have all three copies (paired subsets)
    step20_hash_summary.csv          per hash: tau_high, FPR and detection at tau_high, pooled AUC, intervals
    step20_paired_differences.csv    per pair of hashes: difference in detection and in AUC, paired bootstrap,
                                     Holm over the 6 pairs
    step20_mcnemar.csv               per cell and pair of hashes: exact McNemar test, Holm over the 6 pairs
    figures/step17_error_rates_vs_t.png   FPR(t) and FNR(t) of the four hashes, t = 0-64 and a zoom on 0-16, with
                                     each hash's tau_high and the axis ceiling of Analysis P1
    figures/step17_fnr_vs_fpr.png    FNR against FPR, one curve per hash (t = 0..64), tau_high marked
    step17_fpr_without_rotations.csv one row per t: FPR(t) over the benign cells other than the three rotations, per hash,
                                     with its 95% bootstrap interval (1.1.0)
    step19_flag_rate_by_cell_without_rotations.csv   share flagged per cell at tau_high without rotations (1.1.0)
    step20_hash_summary_without_rotations.csv        per hash: both tau_high, FPR (all benign / without rotations) and
                                     detection at each, intervals (1.1.0)
    step20_paired_differences_without_rotations.csv  detection differences at tau_high without rotations, Holm (1.1.0)
    figures/step17_tau_high_with_without_rotations.png   per hash: FPR with and without rotations, FNR, and both
                                     tau_high as reference lines (1.1.0)
    figures/step19_<hash>_detection_by_area.png   share flagged per editing cell against its mean mask share (no fit)
    step17b_fnr_by_alpha.csv         per view (all 24 benign cells / without rotations), alpha of the fixed grid, hash and
                                     scope (all edits, splice, removal, copy-move): tau(alpha), realised FPR, FNR and
                                     detection, each with its 95% bootstrap interval (1.2.0)
    step17b_flag_rate_by_cell_alpha.csv   per view, alpha, hash and cell (benign and editing): share flagged at
                                     tau(alpha), exact intervals (1.2.0)
    step17b_paired_differences.csv   per view, alpha and scope: paired differences in detection between the hashes,
                                     bootstrap interval, p, Holm over the 6 pairs (1.2.0)
    step17b_fnr_vs_alpha_curve.csv   alpha = 0 to 95% in steps of 0.1%: tau(alpha) and FNR per scope with its interval,
                                     per view and hash; the data of the figures (1.2.0)
    step17b_floor.csv                per hash and scope: FNR(0), the floor no threshold can go below, and the FPR(0)
                                     at which tau(alpha) reaches 0 (1.2.0)
    figures/step17b_fnr_vs_alpha_<scope>.png and figures/es/...   FNR against alpha, four hashes, two views; English
                                     and Spanish (1.2.0)
    run_metadata.json                settings, definitions, versions, SHA-256 of inputs, of this script, of outputs

    python3 analysis_p2_hash_comparison.py --in ~/DVA_hashes --pinned ~/DVA_pinned --analysis ~/DVA_analysis_p1 \
        --out ~/DVA_analysis_p2
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
from scipy import stats

SCRIPT_VERSION = "1.3.0"   # 1.3.0 (protocol v4.6): figures only; beta (tau_low) drawn as a reference, tables unchanged;
                           # 1.2.0 (protocol v4.5): step 17b added; Cochran's Q and the logistic fit no longer computed;
                           # 1.1.0 (4 Dec 2026): tau_high without the rotation cells added; 1.0.0 tables unchanged

# ---------------------------------------------------------------- protocol values (section 7)
ALPHA = 0.05                 # reference false positive rate, for tau_high
BETA = 0.05                  # reference false negative rate (checked against step 4's setting only)
N_BITS = 64
THEORETICAL_CEILING = N_BITS / 2
HASHES = ("ahash", "dhash", "phash", "whash")
SHOW_ORDER = ("phash", "ahash", "whash", "dhash")     # order of the columns and legends, as in steps 11a-11d
NAMES = {"phash": "pHash", "ahash": "aHash", "whash": "wHash", "dhash": "dHash"}
MIN_PER_CELL = 400           # usable originals a cell (or a paired subset) needs; below it: descriptive only
N_RESAMPLES = 2000
BOOTSTRAP_LABEL = "phase1_bootstrap"     # the same resamples as step 4, so intervals are comparable across steps
CI_LEVEL = 0.95
FAMILY_LEVEL = 0.05          # Holm family level
EPS = 1e-12
REFERENCE_DETECTION = 0.90   # step 19 figures: a reference line at 90% detection (descriptive; no fit uses it)
ALPHA_GRID = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)   # step 17b: fixed in advance (protocol v4.5)
CURVE_ALPHA_MAX = 0.95       # step 17b curves: alpha = 0 to 95% in steps of 0.1% (descriptive; the tables use the grid)
EDIT_TYPES = ("splice", "removal", "copymove")
SCOPES = ("all_edits",) + EDIT_TYPES
VIEWS = ("all_benign", "without_rotations")
AREAS = (1, 2, 5, 10, 20)
ROTATION_CELLS = ("rotate_1", "rotate_2", "rotate_5")   # benign cells left out of the second tau_high

# SciPy is detected at run time and recorded, never hard-pinned: step 3 leaves SciPy unpinned, so this
# step records the version it used without refusing to run on another.
PINNED = {"numpy": "2.5.3", "matplotlib": "3.11.2"}
RECORDED = tuple(PINNED) + ("scipy",)
STEP3_FILES = ("distances.csv", "reference_pairs.csv", "cell_counts.csv", "hashes.csv")
PINNED_FILES = ("pinned_distances.csv", "pinned_reference.csv")
STEP4_FILES = ("reference_points.json", "step11_ceiling.csv", "step12_auc.csv", "step13_error_curves.csv")
STRATA = ("benign", "altering")
HALVES = ("calibration", "test")
PAIRS = tuple(itertools.combinations(HASHES, 2))

DEFINITIONS = {
    "data_used": "every original (both step-2 labels); the calibration/test labels take no part in any result",
    "positive": "an altered copy",
    "cell_rate": "denominator = originals with a usable copy (status ok) in the cell",
    "cells_in_averages": f"cells with at least {MIN_PER_CELL} usable originals in the whole set, equal weight "
                         "(the same cells as step 4)",
    "error_rates_vs_t": "FPR(t) and FNR(t), t = 0..64, rule 'flag as altered if d > t', equal weight per included "
                        "cell: the definitions of step 13, recomputed here and required to equal step 4's values and "
                        "95% intervals; the four hashes side by side (Mr. D, 3 Dec 2026)",
    "fnr_vs_fpr": "for each hash, the 65 points (FPR(t), FNR(t)), t = 0..64, joined in order of t; lower left is "
                  "better; at the same false-positive rate, the hash whose curve lies lower accepts fewer altered "
                  "copies. It compares the hashes at equal false-alarm levels, which comparing them at the same t "
                  "does not",
    "intervals": "2.5th and 97.5th percentiles (linear interpolation) over the bootstrap resamples; the resamples "
                 "are step 4's (same seed rule and label), so a drawn original brings all its copies",
    "detection": "a copy is flagged if its distance exceeds its hash's own tau_high (d > tau_high), the tau_high of "
                 "step 4 (smallest t with FPR(t) <= alpha); the hashes are compared at the same false-alarm budget "
                 "(Mr. D, 3 Dec 2026). tau_high is held fixed in the bootstrap",
    "flag_rate_by_cell": "share of a cell's copies flagged at tau_high: false positives for a benign cell, detection "
                         "for an editing cell; exact Clopper-Pearson interval, two-sided",
    "edit_type_rate": "equal-weight mean of the detection shares of the type's included cells (unpaired; "
                      "descriptive)",
    "edit_types_paired": "for each target area: the originals with a usable copy of all three edit types at that area; "
                         "detection share of each type on that subset; descriptive only below the minimum",
    "detection_rate": "1 - FNR(tau_high): equal-weight mean over included editing cells of the share flagged",
    "auc": "as step 12b: probability that an edited copy lies farther from its original than a benign copy, ties one "
           "half, pooled over the included cells; recomputed and required to equal step 4's",
    "paired_difference": "hash A minus hash B on the same resamples (paired); bootstrap p-value, two-sided, "
                         "p = min(1, 2 (min(#{diff <= 0}, #{diff >= 0}) + 1) / (resamples + 1)); Holm over the 6 "
                         "pairs, separately for detection and for AUC",
    "mcnemar": "per cell and pair of hashes: b = flagged by A only, c = flagged by B only; exact two-sided binomial "
               "p = min(1, 2 P(X <= min(b, c))), X ~ Bin(b + c, 1/2); p = 1 when b + c = 0; Holm over the 6 pairs "
               "within the cell",
    "ceiling_lines": "the theoretical 32 bits and the range of the mean unrelated-pair distances of step 11a over the "
                     "four hashes, drawn on the t axis of the error-rate figure (protocol v4.1)",
    "alpha_study": "step 17b (protocol v4.5, Mr. D, 10 Dec 2026): for each alpha of the grid fixed in advance (1, 2, 5, "
                   "10, 20, 30, 40 and 50%), tau(alpha) = smallest t with FPR(t) <= alpha (ties to the smallest t, "
                   "tolerance 1e-12), the rule of tau_high at another alpha, in two views: the FPR over all 24 benign "
                   "cells (the protocol's) and over the 21 cells without rotate_1, rotate_2 and rotate_5. FNR(t) is "
                   "the same in both views. At alpha = 5% the two views equal step 20's tau_high and "
                   "tau_high_without_rotations and every number at them; the run stops if not. tau(alpha) is held "
                   "fixed in the bootstrap, as tau_high is in step 20, so the intervals show only the sampling "
                   "variation of the rates at that threshold. The curves of the figures run alpha = 0 to 95% in "
                   "steps of 0.1% and are descriptive; the tables and tests use the grid only",
    "scopes": "all_edits = equal-weight mean over the 15 editing cells (as FNR(t) of step 13); splice, removal, "
              "copymove = equal-weight mean over the 5 cells of that type (1, 2, 5, 10, 20% of the image), unpaired and "
              "descriptive: removal and copy-move exist for a non-random part of the originals (protocol section 7)",
    "floor": "FNR(0): the share of edits whose hash does not change at all; no threshold can catch them. FPR(0): the "
             "false-alarm rate at t = 0; for every alpha >= FPR(0), tau(alpha) = 0 and the FNR stops falling",
    "alpha_paired_differences": "hash A minus hash B in detection (1 - FNR) at the same alpha and scope, on step 4's "
                                "resamples; bootstrap p as step 20; Holm over the 6 pairs within each (view, alpha, "
                                "scope). The 8 values of alpha and 4 scopes are read side by side, not as one family; "
                                "alpha = 5% is the protocol's reference",
    "q4": "not in this version: the image characteristics come from a separate step (Mr. D, 3 Dec 2026)",
    "without_rotations": "a second reference threshold, reported next to the protocol's (Mr. D, 4 Dec 2026): "
                         "FPR_without_rotations(t) = equal-weight mean over the included benign cells other than "
                         "rotate_1, rotate_2 and rotate_5; tau_high_without_rotations = smallest t with "
                         "FPR_without_rotations(t) <= alpha (ties to the smallest t, tolerance 1e-12). FNR(t) is "
                         "unchanged (no editing cell is left out). At that threshold the script reports the FPR over all "
                         "benign cells (rotations included), the FPR without rotations, detection = 1 - FNR, the share "
                         "flagged per cell (rotation cells included, to show what happens to rotated copies) and the "
                         "paired differences in detection (same bootstrap, Holm over the 6 pairs). The protocol's "
                         "tau_high and every result at it are unchanged. McNemar is computed at the protocol's "
                         "tau_high only",
}

ALPHA_LABELS = {
    "en": dict(y="Edits missed (FNR)", x="False-alarm budget α: largest FPR allowed",
               all_benign="FPR over all 24 benign cells (protocol)", without_rotations="FPR over the 21 cells without rotations",
               leg="missed at α = 5 %", beta="β = 5 %: target of τ_low",
               note="Bands: 95% bootstrap (threshold held fixed). Dots: the fixed grid of α. ▲: from this α on, τ = 0 and the FNR cannot fall. ◄: FNR(0), the lowest FNR any threshold gives; dash-dot: β.",
               all_edits="All edits (15 cells)", splice="Splice (insertion), 5 sizes", removal="Removal, 5 sizes",
               copymove="Copy-move, 5 sizes"),
    "es": dict(y="Ediciones no detectadas (FNR)", x="Presupuesto de falsas alarmas α: FPR máxima permitida",
               all_benign="FPR sobre las 24 celdas benignas (protocolo)", without_rotations="FPR sobre las 21 celdas sin rotaciones",
               leg="no detectadas con α = 5 %", beta="β = 5 %: meta de τ_low",
               note="Bandas: bootstrap del 95% (umbral fijo). Puntos: la rejilla fija de α. ▲: desde este α, τ = 0 y la FNR ya no puede bajar. ◄: FNR(0), la FNR más baja que da cualquier umbral; trazo-punto: β.",
               all_edits="Todas las ediciones (15 celdas)", splice="Inserción (splice), 5 tamaños",
               removal="Eliminación (removal), 5 tamaños", copymove="Copiar y mover (copy-move), 5 tamaños"),
}

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dddcd6"
TYPE_COLOURS = {"splice": "#2a78d6", "removal": "#eb6834", "copymove": "#1baf7a"}
# hash colours: the validated categorical palette, slots 1-4 in SHOW_ORDER; line styles as a second encoding
HASH_COLOURS = {"phash": "#257de0", "ahash": "#f47230", "whash": "#00b894", "dhash": "#f2a600"}
HASH_STYLES = {"phash": "-", "ahash": (0, (6, 2)), "whash": (0, (2, 1.5)), "dhash": (0, (6, 2, 1.5, 2))}


class IntegrityError(RuntimeError):
    """An input file or record does not match what the step that wrote it recorded."""


# ---------------------------------------------------------------- helpers
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def derive_seed(master, *parts):
    """64-bit seed from SHA-256 of the master seed and the parts (same rule as steps 2, 3 and 4)."""
    text = "|".join(str(p) for p in (master,) + parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def check_versions(found, pinned=PINNED):
    return [(k, v, found.get(k)) for k, v in pinned.items() if found.get(k) != v]


def package_versions():
    out = {}
    for name in RECORDED:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def environment():
    return dict(python=sys.version, implementation=platform.python_implementation(),
                platform=platform.platform(), machine=platform.machine(), packages=package_versions())


def write_csv(path, fields, rows):
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def fnum(x, digits=6):
    """Numbers for the CSV files: blank for missing, fixed rounding for floats."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return int(x)
    return round(float(x), digits)


def _id_key(s):
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def cell_type(cell):
    """('splice', 5) for 'splice_a5'; (None, None) for a benign cell."""
    for t in EDIT_TYPES:
        if cell.startswith(t + "_a"):
            return t, int(cell[len(t) + 2:])
    return None, None


# ---------------------------------------------------------------- reading and checking the three inputs
def load_step3(in_dir, allow_unpinned=False):
    """Check step 3's records and the SHA-256 of the files it wrote. Returns (meta, checksums)."""
    for name in ("run_metadata.json",) + STEP3_FILES:
        if not (in_dir / name).is_file():
            raise IntegrityError(f"{in_dir / name} is missing: --in must be the output folder of step 3.")
    meta = json.loads((in_dir / "run_metadata.json").read_text())
    recorded = meta.get("outputs_sha256") or {}
    sums = {}
    for name in STEP3_FILES:
        sums[name] = sha256_file(in_dir / name)
        if recorded.get(name) != sums[name]:
            raise IntegrityError(f"{name}: SHA-256 differs from the one step 3 recorded in run_metadata.json.")
    sanity = meta.get("sanity") or {}
    for key in ("reference_reread_distance_zero", "hash_twice_identical"):
        if not (sanity.get(key) or {}).get("passed"):
            raise IntegrityError(f"step 3's sanity check '{key}' is not recorded as passed.")
    if meta.get("unpinned_packages") and not allow_unpinned:
        raise IntegrityError("step 3 ran with package versions other than the protocol pins.")
    if "seed" not in (meta.get("settings") or {}):
        raise IntegrityError("step 3's run_metadata.json records no master seed.")
    return meta, sums


def load_pinned(pinned_dir, step3_hashes_sha, allow_unpinned=False):
    """Check step 3b's record: its files, its checks, and that it used this step-3 run. Returns (meta, checksums)."""
    for name in ("run_metadata.json",) + PINNED_FILES:
        if not (pinned_dir / name).is_file():
            raise IntegrityError(f"{pinned_dir / name} is missing: --pinned must be the output folder of step 3b.")
    meta = json.loads((pinned_dir / "run_metadata.json").read_text())
    recorded = meta.get("outputs_sha256") or {}
    sums = {}
    for name in PINNED_FILES:
        sums[name] = sha256_file(pinned_dir / name)
        if recorded.get(name) != sums[name]:
            raise IntegrityError(f"{name}: SHA-256 differs from the one step 3b recorded in run_metadata.json.")
    checks = meta.get("checks") or {}
    if not checks or not all(v for k, v in checks.items() if k != "originals"):
        raise IntegrityError("step 3b's checks are not all recorded as passed.")
    if ((meta.get("inputs") or {}).get("step3") or {}).get("hashes_sha256") != step3_hashes_sha:
        raise IntegrityError("step 3b used another step-3 run: the SHA-256 of hashes.csv it recorded differs.")
    if (meta.get("unpinned_packages") or meta.get("versions_differing_from_step3")) and not allow_unpinned:
        raise IntegrityError("step 3b ran with package versions other than the protocol pins or step 3's.")
    return meta, sums


def load_step4(an_dir, step3_sums, pin_sums, allow_unpinned=False):
    """Check step 4's record: its files, that it read this step-3 and step-3b run, and its protocol settings.

    Returns (meta, checksums, reference_points.json as a dict)."""
    for name in ("run_metadata.json",) + STEP4_FILES:
        if not (an_dir / name).is_file():
            raise IntegrityError(f"{an_dir / name} is missing: --analysis must be the output folder of step 4.")
    meta = json.loads((an_dir / "run_metadata.json").read_text())
    recorded = meta.get("outputs_sha256") or {}
    sums = {}
    for name in STEP4_FILES:
        sums[name] = sha256_file(an_dir / name)
        if recorded.get(name) != sums[name]:
            raise IntegrityError(f"{name}: SHA-256 differs from the one step 4 recorded in run_metadata.json.")
    inputs = meta.get("inputs") or {}
    # Every file step 4 verified must be the file given here; P1S4 2.0.1 verified only pinned_distances.csv of
    # step 3b (2.1.0 also pinned_reference.csv), so the files it must have verified are listed explicitly.
    for key, given, needed, flag in (("step3", step3_sums, STEP3_FILES, "--in"),
                                     ("step3b", pin_sums, ("pinned_distances.csv",), "--pinned")):
        seen = (inputs.get(key) or {}).get("verified_sha256") or {}
        if any(n not in seen for n in needed) or any(given.get(n) != v for n, v in seen.items()):
            raise IntegrityError(f"step 4 read another {key.replace('step', 'step-')} run: the SHA-256 values it "
                                 f"verified differ from {flag}.")
    s = meta.get("settings") or {}
    if (s.get("alpha"), s.get("beta")) != (ALPHA, BETA):
        raise IntegrityError(f"step 4 used alpha/beta {s.get('alpha')}/{s.get('beta')}, not {ALPHA}/{BETA}.")
    if meta.get("unpinned_packages") and not allow_unpinned:
        raise IntegrityError("step 4 ran with package versions other than the protocol pins.")
    refp = json.loads((an_dir / "reference_points.json").read_text())
    for h in HASHES:
        if not isinstance(((refp.get("reference_points") or {}).get(h) or {}).get("tau_high"), int):
            raise IntegrityError(f"reference_points.json has no tau_high for {h}.")
    return meta, sums, refp


def read_cell_counts(path):
    """Cells in catalogue order with their stratum and usable originals in the whole set."""
    cells, stratum, n_ok = [], {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            half, cell = r["half"], r["cell"]
            if half not in HALVES or r["stratum"] not in STRATA:
                raise IntegrityError(f"cell_counts.csv: unknown half or stratum in the row for {cell}.")
            if stratum.setdefault(cell, r["stratum"]) != r["stratum"]:
                raise IntegrityError(f"cell_counts.csv: cell {cell} has two strata.")
            if cell not in cells:
                cells.append(cell)
            if (half, cell) in n_ok:
                raise IntegrityError(f"cell_counts.csv: {half}/{cell} listed twice.")
            n_ok[(half, cell)] = int(r["n_ok"])
    for cell in cells:
        for half in HALVES:
            if (half, cell) not in n_ok:
                raise IntegrityError(f"cell_counts.csv: no row for {half}/{cell}.")
        if stratum[cell] == "altering" and cell_type(cell)[0] is None:
            raise IntegrityError(f"cell_counts.csv: editing cell {cell} is not <type>_a<area>.")
    total = {c: n_ok[("calibration", c)] + n_ok[("test", c)] for c in cells}
    return cells, stratum, total


def read_distances(path, cells, stratum, total_ok):
    """Distances as {hash: array[original, cell]} (-1 = no usable copy) and the mask share of every edited copy
    as array[original, cell] (NaN where there is none). Returns (ids, dist, mask, half per original)."""
    col = {c: j for j, c in enumerate(cells)}
    per = {h: {} for h in HASHES}
    masks, half_of = {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            h, cell, iid, half = r["hash"], r["cell"], r["image_id"], r["half"]
            if half not in HALVES:
                raise IntegrityError(f"distances.csv: unknown half {half!r}.")
            if half_of.setdefault(iid, half) != half:
                raise IntegrityError(f"distances.csv: image {iid} is listed in both halves.")
            if h not in per or cell not in col:
                raise IntegrityError(f"distances.csv: unknown hash or cell in row for image {iid} ({h}, {cell}).")
            d = int(r["distance_bits"])
            if not 0 <= d <= N_BITS:
                raise IntegrityError(f"distances.csv: distance {d} outside 0-{N_BITS} (image {iid}, {cell}, {h}).")
            row = per[h].setdefault(iid, {})
            if cell in row:
                raise IntegrityError(f"distances.csv: image {iid}, cell {cell}, {h} listed twice.")
            row[cell] = d
            if stratum[cell] == "altering":
                try:
                    m = float(r["mask_share"])
                except ValueError:
                    raise IntegrityError(f"distances.csv: no mask share for image {iid}, cell {cell}.")
                if not 0.0 < m < 1.0:
                    raise IntegrityError(f"distances.csv: mask share {m} outside (0, 1) (image {iid}, {cell}).")
                if masks.setdefault((iid, cell), m) != m:
                    raise IntegrityError(f"distances.csv: image {iid}, cell {cell} has two mask shares.")
    ids = sorted(per[HASHES[0]], key=_id_key)
    if not ids:
        raise IntegrityError("distances.csv has no rows.")
    dist = {}
    for h in HASHES:
        if sorted(per[h], key=_id_key) != ids:
            raise IntegrityError(f"distances.csv: the originals listed for {h} differ from those for {HASHES[0]}.")
        a = np.full((len(ids), len(cells)), -1, dtype=np.int16)
        for i, iid in enumerate(ids):
            for cell, d in per[h][iid].items():
                a[i, col[cell]] = d
        dist[h] = a
    present = dist[HASHES[0]] >= 0
    for h in HASHES[1:]:
        if not np.array_equal(dist[h] >= 0, present):
            raise IntegrityError(f"distances.csv: {h} and {HASHES[0]} do not cover the same copies.")
    for j, cell in enumerate(cells):
        if int(present[:, j].sum()) != total_ok[cell]:
            raise IntegrityError(f"cell {cell}: distances.csv has {int(present[:, j].sum())} copies, "
                                 f"cell_counts.csv says {total_ok[cell]}.")
    mask = np.full((len(ids), len(cells)), np.nan)
    for i, iid in enumerate(ids):
        for j, cell in enumerate(cells):
            if stratum[cell] == "altering" and present[i, j]:
                mask[i, j] = masks[(iid, cell)]
    return ids, dist, mask, half_of


def read_pinned_distances(path, ids):
    per = {h: {} for h in HASHES}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["hash"] not in per or r["image_id"] in per[r["hash"]]:
                raise IntegrityError(f"pinned_distances.csv: unknown hash or repeated row (image {r['image_id']}).")
            per[r["hash"]][r["image_id"]] = int(r["distance_bits"])
    for h in HASHES:
        if set(per[h]) != set(ids):
            raise IntegrityError("pinned_distances.csv and distances.csv do not list the same originals.")
    return {h: np.array([per[h][i] for i in ids], dtype=float) for h in HASHES}


def read_ceiling(path):
    """step11_ceiling.csv: {hash: {line: value_bits}} for the theoretical, unrelated-pair and pinned lines."""
    out = {h: {} for h in HASHES}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["hash"] in out and r["line"] in ("theoretical", "unrelated_pairs", "pinned_photograph"):
                out[r["hash"]][r["line"]] = float(r["value_bits"])
    for h in HASHES:
        if set(out[h]) != {"theoretical", "unrelated_pairs", "pinned_photograph"}:
            raise IntegrityError(f"step11_ceiling.csv lacks a ceiling line for {h}.")
    return out


def read_step4_auc(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["scope"] == "pooled":
                out[r["hash"]] = (float(r["auc"]), float(r["ci_low"]), float(r["ci_high"]))
    if set(out) != set(HASHES):
        raise IntegrityError("step12_auc.csv lacks a pooled AUC for some hash.")
    return out


def read_step4_curves(path):
    """step13_error_curves.csv: {hash: array[t, 6]} = FPR, its interval, FNR, its interval."""
    keys = ("FPR", "FPR_ci_low", "FPR_ci_high", "FNR", "FNR_ci_low", "FNR_ci_high")
    out = {h: np.full((N_BITS + 1, len(keys)), np.nan) for h in HASHES}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["hash"] in out:
                out[r["hash"]][int(r["t"])] = [float(r[k]) for k in keys]
    for h in HASHES:
        if np.isnan(out[h]).any():
            raise IntegrityError(f"step13_error_curves.csv is incomplete for {h}.")
    return out


# ---------------------------------------------------------------- statistics (pure functions)
def cell_histograms(d):
    """Copies at each distance 0..64 per cell: array[cell, 65]. d is array[original, cell], -1 = no copy."""
    out = np.zeros((d.shape[1], N_BITS + 1), dtype=np.int64)
    for j in range(d.shape[1]):
        v = d[:, j]
        out[j] = np.bincount(v[v >= 0], minlength=N_BITS + 1)
    return out


def curves(hist, benign, altering):
    """FPR(t), FNR(t), t = 0..64, equal weight per cell (the definition of step 13)."""
    n = hist.sum(axis=1).astype(float)
    cum = np.cumsum(hist, axis=1) / n[:, None]
    return (1.0 - cum[benign]).mean(axis=0), cum[altering].mean(axis=0)


def tau_high_of(fpr, alpha=ALPHA):
    return int(np.argmax(fpr <= alpha + EPS))


def tau_low_of(fnr, beta=BETA):
    """Largest t with FNR(t) <= beta (protocol section 7); None when FNR(0) > beta (undefined, reported as a finding)."""
    ok = np.flatnonzero(np.asarray(fnr) <= beta + EPS)
    return int(ok[-1]) if len(ok) else None


def auc_from_hist(edited, benign):
    """P(edited distance > benign distance) + 0.5 P(equal), from two histograms over 0..64 (as step 12b)."""
    e, b = np.asarray(edited, float), np.asarray(benign, float)
    below = np.concatenate([[0.0], np.cumsum(b)[:-1]])
    return float((e * (below + 0.5 * b)).sum() / (e.sum() * b.sum()))


def clopper_pearson(k, n, level=CI_LEVEL):
    if n == 0:
        return None, None
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def holm(pvalues):
    """Holm step-down adjusted p-values (None stays None)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    m = len(idx)
    adj = [None] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def bootstrap_p(diffs):
    """Two-sided bootstrap p-value that a paired difference is zero (see DEFINITIONS['paired_difference'])."""
    d = np.asarray(diffs, float)
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return min(1.0, 2.0 * (k + 1) / (d.size + 1))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))


def resample_counts(seed, n_resamples, n):
    """How many times each of the n originals is drawn in each resample: array[resample, original] (as step 4)."""
    idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    out = np.zeros((n_resamples, n), dtype=np.float32)
    for r in range(n_resamples):
        out[r] = np.bincount(idx[r], minlength=n)
    return out


def bootstrap_curves(dist, weights, benign, altering, batch=250, type_cols=None):
    """FPR, FNR [resample, t] and pooled AUC [resample], recomputed on every resample, for one hash.

    The arithmetic is step 4's (same one-hot matrix product, same order of operations), so with the same resamples
    the intervals equal step 4's. type_cols (1.2.0): {scope: editing-cell columns}; adds out["FNR_<scope>"], the FNR(t)
    of those cells (equal weight), on the same resamples. FPR, FNR and AUC are computed exactly as before."""
    n_orig, n_cells = dist.shape
    onehot = np.zeros((n_orig, n_cells * (N_BITS + 1)), dtype=np.float32)
    rows, cols = np.nonzero(dist >= 0)
    onehot[rows, cols * (N_BITS + 1) + dist[rows, cols]] = 1.0
    n_res = weights.shape[0]
    out = dict(FPR=np.zeros((n_res, N_BITS + 1)), FNR=np.zeros((n_res, N_BITS + 1)), auc_pooled=np.zeros(n_res))
    for k in (type_cols or {}):
        out[f"FNR_{k}"] = np.zeros((n_res, N_BITS + 1))
    for s in range(0, n_res, batch):
        sl = slice(s, s + batch)
        w = weights[sl]
        hist = (w @ onehot).astype(np.float64).reshape(w.shape[0], n_cells, N_BITS + 1)
        n = hist.sum(axis=2)
        valid = n > 0
        cum = np.cumsum(hist, axis=2) / np.where(valid, n, 1.0)[:, :, None]
        vb, va = valid[:, benign], valid[:, altering]
        f = ((1.0 - cum[:, benign]) * vb[:, :, None]).sum(axis=1) / np.maximum(vb.sum(axis=1), 1)[:, None]
        g = (cum[:, altering] * va[:, :, None]).sum(axis=1) / np.maximum(va.sum(axis=1), 1)[:, None]
        out["FPR"][sl], out["FNR"][sl] = f, g
        for k, cols_k in (type_cols or {}).items():
            vk = valid[:, cols_k]
            out[f"FNR_{k}"][sl] = (cum[:, cols_k] * vk[:, :, None]).sum(axis=1) / np.maximum(vk.sum(axis=1), 1)[:, None]
        b = hist[:, benign].sum(axis=1)
        below = np.concatenate([np.zeros((b.shape[0], 1)), np.cumsum(b, axis=1)[:, :-1]], axis=1) + 0.5 * b
        e = hist[:, altering]
        nb = b.sum(axis=1)
        num = np.einsum("rck,rk->rc", e, below)
        ne = e.sum(axis=2)
        out["auc_pooled"][sl] = num.sum(axis=1) / (ne.sum(axis=1) * nb)
    return out


def interval(values, axis=0):
    return np.nanpercentile(values, 2.5, axis=axis), np.nanpercentile(values, 97.5, axis=axis)


# ---------------------------------------------------------------- figures
def make_figures(out_dir, rates, taus, ceiling, area_plot, n_originals, nr=None, alpha_plot=None, curve_alphas=None):
    """Step 17: the four-hash error-rate figure and FNR against FPR. Step 17b: FNR against alpha. Step 19: per hash,
    detection against mask share.

    nr (1.1.0): tau_high without the rotation cells, drawn next to the protocol's tau_high as a second reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False})
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    written = []

    def save(fig, name):
        fig.savefig(fig_dir / name, dpi=150, metadata={"Software": None}, bbox_inches="tight")
        plt.close(fig)
        written.append(f"figures/{name}")

    # ---- step 17: error rates against t, four hashes (2 x 2: FPR and FNR; full range and zoom)
    t = np.arange(N_BITS + 1)
    unrel = [ceiling[h]["unrelated_pairs"] for h in SHOW_ORDER]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), gridspec_kw=dict(width_ratios=[1.45, 1]))
    for row, (m, title) in enumerate((("FPR", "False positive rate FPR(t): benign copies flagged (d > t)"),
                                      ("FNR", "False negative rate FNR(t): altered copies accepted (d ≤ t)"))):
        for col, xmax in enumerate((N_BITS, 16)):
            ax = axes[row, col]
            for h in SHOW_ORDER:
                r = rates[h]
                ax.fill_between(t, r[f"{m}_lo"], r[f"{m}_hi"], step="post", color=HASH_COLOURS[h], alpha=0.18, lw=0)
                ax.step(t, r[m], where="post", color=HASH_COLOURS[h], lw=2, ls=HASH_STYLES[h], label=NAMES[h])
            if col == 0:
                ax.axvline(THEORETICAL_CEILING, color=INK2, lw=1, ls=(0, (1, 3)))
                ax.text(THEORETICAL_CEILING + 0.6, 0.97, "32 bits: random reference", color=INK2, fontsize=8, va="top")
                ax.axvspan(min(unrel), max(unrel), color=INK2, alpha=0.10, lw=0)
                ax.text(max(unrel) + 0.6, 0.86, f"unrelated photographs:\nmean {min(unrel):.1f}–{max(unrel):.1f} bits",
                        color=INK2, fontsize=8, va="top")
            ref, ref_name = (ALPHA, "α") if m == "FPR" else (BETA, "β")
            ax.axhline(ref, color=INK2, lw=1, ls="-.")
            ax.text(xmax + 0.3, ref, f"{ref_name} {ref:.0%}", color=INK2, fontsize=8, va="center")
            zoom_fpr = m == "FPR" and col == 1
            ax.set_xlim(-0.5, xmax + 0.5)
            ax.set_ylim(0, 0.45 if zoom_fpr else 1.0)
            ax.set_xticks(range(0, xmax + 1, 8 if xmax == N_BITS else 2))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.set_ylabel(f"{m}(t)")
            ax.set_xlabel("Decision distance t (bits)")
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_title(("" if col else title + "\n") + ("t = 0–64" if col == 0 else "zoom: t = 0–16"),
                         loc="left", fontsize=10)
            if zoom_fpr:
                for h in SHOW_ORDER:
                    th = taus[h]
                    ax.plot([th + 0.5], [rates[h]["FPR"][th]], marker="o", ms=7, color=HASH_COLOURS[h], mec=SURFACE,
                            mew=1.5, zorder=5)
                    if nr is not None:
                        tn = nr["tau"][h]
                        ax.plot([tn + 0.5], [rates[h]["FPR"][tn]], marker="o", ms=7, mfc=SURFACE, color=HASH_COLOURS[h],
                                mew=1.8, zorder=5)
                note = "dots: each hash's τ_high\n(" + ", ".join(f"{NAMES[h]} {taus[h]}" for h in SHOW_ORDER) + ")"
                if nr is not None:
                    note += ("\nopen dots: τ_high without rotations\n("
                             + ", ".join(f"{NAMES[h]} {nr['tau'][h]}" for h in SHOW_ORDER) + ")")
                ax.text(15.8, 0.43, note, ha="right", va="top", fontsize=8, color=INK2)
        axes[row, 0].legend(loc="center right", title="Hash", fontsize=9)
    fig.suptitle(f"Error rates against the decision distance t, four hashes, all {n_originals:,} originals "
                 "(equal weight per cell; bands: 95% bootstrap)", x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, 0.005, "Rule: flag as altered if d > t. Positive = altered copy. Step 17, protocol v4.3.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(fig_dir / "step17_error_rates_vs_t.png", dpi=150, metadata={"Software": None})
    plt.close(fig)
    written.append("figures/step17_error_rates_vs_t.png")

    # ---- step 17: FNR against FPR, one curve per hash
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    for h in SHOW_ORDER:
        r = rates[h]
        th = taus[h]
        label = f"{NAMES[h]}: τ_high = {th}, FPR {r['FPR'][th]:.1%}, FNR {r['FNR'][th]:.1%}"
        if nr is not None:
            tn = nr["tau"][h]
            label += f"\n   without rotations: τ_high = {tn}, FPR {r['FPR'][tn]:.1%}, FNR {r['FNR'][tn]:.1%}"
        ax.plot(r["FPR"], r["FNR"], color=HASH_COLOURS[h], lw=2, ls=HASH_STYLES[h], marker="o", ms=3.5, label=label)
        ax.plot([r["FPR"][th]], [r["FNR"][th]], marker="D", ms=8, color=HASH_COLOURS[h], mec=INK, mew=1, zorder=5)
        if nr is not None:
            tn = nr["tau"][h]
            ax.plot([r["FPR"][tn]], [r["FNR"][tn]], marker="s", ms=8, mfc=SURFACE, color=HASH_COLOURS[h], mew=2,
                    zorder=5)
        ax.annotate("t = 0", (r["FPR"][0], r["FNR"][0]), xytext=(6, -10), textcoords="offset points", fontsize=7.5,
                    color=INK2)
    ax.axvline(ALPHA, color=INK2, lw=1, ls="-.")
    ax.text(ALPHA + 0.004, 0.98, f"FPR = {ALPHA:.0%}", color=INK2, fontsize=8, va="top")
    ax.axhline(BETA, color=INK2, lw=1, ls="-.")
    lows = {h: tau_low_of(rates[h]["FNR"]) for h in SHOW_ORDER}
    ax.text(0.01, BETA + 0.012, f"FNR = β = {BETA:.0%}\n" + ("τ_low undefined: FNR(0) = "
            + ", ".join(f"{NAMES[h]} {rates[h]['FNR'][0]:.1%}" for h in SHOW_ORDER) if all(v is None for v in lows.values())
            else "τ_low " + ", ".join(f"{NAMES[h]} {lows[h] if lows[h] is not None else 'undefined'}" for h in SHOW_ORDER)),
            transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8, color=INK2)
    ax.set_xlim(0, max(float(rates[h]["FPR"][0]) for h in SHOW_ORDER) * 1.08)
    ax.set_ylim(0, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("FPR(t): benign copies flagged")
    ax.set_ylabel("FNR(t): altered copies accepted")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_title("FNR against FPR, one point per t = 0–64 (lower left is better)\n"
                 "diamonds: each hash's τ_high (smallest t with FPR ≤ 5%)"
                 + ("\nopen squares: τ_high without rotations (FPR over the other 21 benign cells ≤ 5%);\n"
                    "the x axis is always the FPR over all 24 benign cells" if nr is not None else ""),
                 loc="left", fontsize=10)
    ax.legend(loc="upper right", title="Hash (diamond: τ_high)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "step17_fnr_vs_fpr.png", dpi=150, metadata={"Software": None})
    plt.close(fig)
    written.append("figures/step17_fnr_vs_fpr.png")

    if nr is not None:
        # ---- the two reference thresholds, one panel per hash (1.1.0)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
        for ax, h in zip(axes.ravel(), SHOW_ORDER):
            r, f = rates[h], nr["fpr"][h]
            ax.fill_between(t, r["FPR_lo"], r["FPR_hi"], step="post", color=INK2, alpha=0.15, lw=0)
            ax.step(t, r["FPR"], where="post", color=INK2, lw=2, label="FPR(t), all 24 benign cells")
            ax.fill_between(t, f["lo"], f["hi"], step="post", color=HASH_COLOURS[h], alpha=0.18, lw=0)
            ax.step(t, f["point"], where="post", color=HASH_COLOURS[h], lw=2, ls=(0, (6, 2)),
                    label="FPR(t) without the 3 rotation cells")
            ax.fill_between(t, r["FNR_lo"], r["FNR_hi"], step="post", color=INK, alpha=0.10, lw=0)
            ax.step(t, r["FNR"], where="post", color=INK, lw=1.6, ls=(0, (1, 1.5)), label="FNR(t), altered copies accepted")
            ax.axhline(ALPHA, color=INK2, lw=1, ls="-.")
            th, tn = taus[h], nr["tau"][h]
            tl = tau_low_of(r["FNR"])
            ymax = 1.0
            ax.axvline(th + 0.5, color=INK, lw=1.4)
            ax.axvline(tn + 0.5, color=HASH_COLOURS[h], lw=1.4, ls=(0, (4, 2)))
            if tl is not None:
                ax.axvline(tl + 0.5, color=INK2, lw=1.2, ls=(0, (1, 2)))
            ax.text(16.2, 0.42,
                    f"solid: τ_high = {th}\n  FPR {r['FPR'][th]:.1%}, FNR {r['FNR'][th]:.1%}\n"
                    f"dashed: τ_high without rotations = {tn}\n  FPR {r['FPR'][tn]:.1%} (all benign), "
                    f"{f['point'][tn]:.1%} (without rotations)\n  FNR {r['FNR'][tn]:.1%}\n"
                    + (f"τ_low (β = {BETA:.0%}) undefined: FNR(0) = {r['FNR'][0]:.1%}" if tl is None
                       else f"τ_low (β = {BETA:.0%}) = {tl}"),
                    fontsize=8, ha="right", va="top", color=INK,
                    bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=GRID))
            ax.set_xlim(-0.5, 16.5)
            ax.set_ylim(0, ymax)
            ax.set_xticks(range(0, 17, 2))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_title(NAMES[h], loc="left", fontsize=10.5)
            ax.set_xlabel("Decision distance t (bits)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 0.025))
        fig.suptitle("τ_high with and without the rotation cells (t = 0–16; bands: 95% bootstrap; dash-dot: 5% = α for FPR, β for FNR)\n"
                     "solid line: τ_high (protocol, all 24 benign cells); dashed line: τ_high without rotate 1°, 2°, 5°",
                     x=0.01, ha="left", fontsize=11)
        fig.text(0.01, 0.005, "Rule: flag as altered if d > t. Step 17, protocol v4.3 (rotations: Mr. D, 4 Dec 2026).",
                 fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0.06, 1, 0.94))
        fig.savefig(fig_dir / "step17_tau_high_with_without_rotations.png", dpi=150, metadata={"Software": None})
        plt.close(fig)
        written.append("figures/step17_tau_high_with_without_rotations.png")

    for h, per_type in area_plot.items():
        fig, ax = plt.subplots(figsize=(8, 4.6))
        for et, d in per_type.items():
            c = TYPE_COLOURS[et]
            ax.plot(d["cell_mask"], d["cell_rate"], color=c, lw=1.4, marker="o", ms=5, zorder=3,
                    label=f"{et}: cell share flagged at τ_high ({taus[h]})")
        if nr is not None:
            for et in per_type:
                cs = [c for c in nr["cells"] if nr["stratum"][c] == "altering" and cell_type(c)[0] == et]
                xs = [float(np.nanmean(nr["mask"][:, nr["col"][c]])) for c in cs]
                ys = [nr["cell_rate"][h][c] for c in cs]
                ax.plot(xs, ys, color=TYPE_COLOURS[et], lw=1, ls=(0, (1, 2)), marker="o", mfc=SURFACE, ms=6, mew=1.5,
                        label=f"{et}: at τ_high without rotations ({nr['tau'][h]})")
        ax.axhline(REFERENCE_DETECTION, color=INK2, linewidth=1, linestyle="--",
                   label=f"{REFERENCE_DETECTION:.0%} detection (reference line)")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Mask share of the edit (log scale)")
        ax.set_ylabel("Share of edited copies flagged at $\\tau_{high}$")
        ax.set_title(f"{h}: detection against edit size (flag if d > $\\tau_{{high}}$ = {taus[h]}); one point per cell"
                     + (f"; open dots: τ_high without rotations = {nr['tau'][h]}" if nr is not None else ""),
                     loc="left", fontsize=10)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.legend(loc="lower right", fontsize=7.5)
        save(fig, f"step19_{h}_detection_by_area.png")

    if alpha_plot is not None:
        for lang in ("en", "es"):
            L = ALPHA_LABELS[lang]
            sub = "figures/es" if lang == "es" else "figures"
            (out_dir / sub).mkdir(exist_ok=True)
            for k in SCOPES:
                fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
                for ax, v in zip(axes, VIEWS):
                    for h in SHOW_ORDER:
                        d = alpha_plot[v][h]
                        ys = d[k]["fnr"]
                        ax.fill_between(curve_alphas, d[k]["lo"], d[k]["hi"], step="post", color=HASH_COLOURS[h],
                                        alpha=0.12, lw=0)
                        i5 = int(round(ALPHA * 1000))
                        label = f"{NAMES[h]}: {100 * ys[i5]:.1f} %"
                        ax.step(curve_alphas, ys, where="post", color=HASH_COLOURS[h], ls=HASH_STYLES[h], lw=2,
                                label=label.replace(".", "," if lang == "es" else "."))
                        gi = [int(round(g * 1000)) for g in ALPHA_GRID]
                        ax.plot([curve_alphas[i] for i in gi], [ys[i] for i in gi], "o", ms=3.2, color=HASH_COLOURS[h],
                                zorder=4)
                        ax.plot(ALPHA, ys[i5], "o", ms=7, color=HASH_COLOURS[h], mec=SURFACE, mew=1.5, zorder=5)
                        ax.plot(CURVE_ALPHA_MAX, d[k]["floor"], "<", ms=6, color=HASH_COLOURS[h], mec=SURFACE, mew=0.8,
                                clip_on=False, zorder=6)
                        ax.plot(d["alpha_floor"], 0.022, "^", ms=6, color=HASH_COLOURS[h], mec=SURFACE, mew=0.8, zorder=6)
                    ax.axhline(BETA, color=INK2, lw=1, ls="-.", label=L["beta"], zorder=2)
                    ax.axvline(ALPHA, color=INK2, lw=0.8, ls=":")
                    ax.set_title(L[v], fontsize=9.5, color=INK2)
                    ax.set_xlim(0, CURVE_ALPHA_MAX)
                    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, CURVE_ALPHA_MAX])
                    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
                    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
                    ax.set_ylim(0, 1)
                    ax.grid(axis="y", color=GRID, lw=0.6)
                    ax.set_xlabel(L["x"], fontsize=9)
                    ax.legend(loc="upper right", fontsize=8.5, title=L["leg"], title_fontsize=8.5)
                axes[0].set_ylabel(L["y"])
                fig.suptitle(L[k], x=0.01, ha="left", fontsize=11, color=INK)
                fig.text(0.01, -0.03, L["note"], fontsize=8.5, color=INK2)
                fig.savefig(out_dir / sub / f"step17b_fnr_vs_alpha_{k}.png", dpi=170, bbox_inches="tight",
                            metadata={"Software": None})
                plt.close(fig)
                written.append(f"{sub}/step17b_fnr_vs_alpha_{k}.png")
    return written


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Step 5: Analysis P2, hash comparison, on all originals (protocol v4.3, "
                                             "steps 17, 19 and 20).")
    ap.add_argument("--in", dest="in_dir", required=True, help="step-3 output folder (distances.csv, ...)")
    ap.add_argument("--pinned", dest="pinned_dir", required=True, help="step-3b output folder")
    ap.add_argument("--analysis", dest="an_dir", required=True, help="step-4 output folder (reference_points.json, ...)")
    ap.add_argument("--out", dest="out_dir", required=True, help="new output folder for the Analysis-P2 results")
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES,
                    help=f"bootstrap resamples (protocol value: {N_RESAMPLES}; must equal step 4's)")
    ap.add_argument("--min-per-cell", type=int, default=MIN_PER_CELL,
                    help=f"usable originals a cell needs (protocol value: {MIN_PER_CELL}; must equal step 4's)")
    ap.add_argument("--no-figures", action="store_true", help="skip the PNG figures (recorded)")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="run even if package versions differ from the protocol pins (recorded in run_metadata.json)")
    a = ap.parse_args(argv)
    t0 = time.time()
    in_dir, pin_dir, an_dir, out = (Path(p).expanduser().resolve()
                                    for p in (a.in_dir, a.pinned_dir, a.an_dir, a.out_dir))

    env = environment()
    diffs = check_versions(env["packages"])
    if diffs and not a.allow_unpinned:
        raise SystemExit("Error: package versions differ from the protocol pins: "
                         + "; ".join(f"{k} {f} (pinned {v})" for k, v, f in diffs)
                         + ". Use the reference environment, or --allow-unpinned for a test run.")
    print("Versions: " + ", ".join(f"{k} {v}" for k, v in env["packages"].items())
          + f"; Python {platform.python_version()} on {platform.machine()}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Error: {out} is not empty. Use a new output folder.")
    for src in (in_dir, pin_dir, an_dir):
        if out == src or src in out.parents:
            raise SystemExit("Error: OUT must not be inside an input folder.")
    if a.resamples < 1 or a.min_per_cell < 1:
        raise SystemExit("Error: --resamples and --min-per-cell must be positive.")

    try:
        step3, sums = load_step3(in_dir, a.allow_unpinned)
        step3b, pin_sums = load_pinned(pin_dir, sums["hashes.csv"], a.allow_unpinned)
        step4, an_sums, refp = load_step4(an_dir, sums, pin_sums, a.allow_unpinned)
        s4 = step4.get("settings") or {}
        if (s4.get("resamples"), s4.get("min_per_cell")) != (a.resamples, a.min_per_cell):
            raise IntegrityError(f"step 4 used {s4.get('resamples')} resamples and a minimum of "
                                 f"{s4.get('min_per_cell')} per cell; this run asks for {a.resamples} and "
                                 f"{a.min_per_cell}. They must be equal.")
        cells, stratum, total_ok = read_cell_counts(in_dir / "cell_counts.csv")
        ids, dist, mask, half_of = read_distances(in_dir / "distances.csv", cells, stratum, total_ok)
        pinned = read_pinned_distances(pin_dir / "pinned_distances.csv", ids)
        ceiling = read_ceiling(an_dir / "step11_ceiling.csv")
        auc4 = read_step4_auc(an_dir / "step12_auc.csv")
        curves4 = read_step4_curves(an_dir / "step13_error_curves.csv")
    except IntegrityError as e:
        raise SystemExit(f"Error: {e} Nothing was written.")

    seed = step3["settings"]["seed"]
    if s4.get("seed") != seed:
        raise SystemExit("Error: step 4 recorded another master seed than step 3. Nothing was written.")
    boot_seed = derive_seed(seed, BOOTSTRAP_LABEL)
    if s4.get("bootstrap_seed") not in (None, boot_seed):
        raise SystemExit("Error: step 4's bootstrap seed differs from this script's. Nothing was written.")
    included = [c for c in cells if total_ok[c] >= a.min_per_cell]
    if included != list(refp.get("cells_in_averages") or []):
        raise SystemExit("Error: the cells in the averages differ from step 4's. Nothing was written.")
    col = {c: j for j, c in enumerate(cells)}
    benign = [col[c] for c in included if stratum[c] == "benign"]
    altering = [col[c] for c in included if stratum[c] == "altering"]
    print(f"Step 5 (Analysis P2, hash comparison): {len(ids)} originals, {len(cells)} cells ({len(benign)} benign and "
          f"{len(altering)} editing cells in the averages), {a.resamples} resamples -> {out}")

    type_cols = {et: [col[c] for c in included if stratum[c] == "altering" and cell_type(c)[0] == et]
                 for et in EDIT_TYPES}
    weights = resample_counts(boot_seed, a.resamples, len(ids))
    checks = {}
    tau, boot, hist_of, fpr_of, fnr_of, ci_of = {}, {}, {}, {}, {}, {}

    # ---- recompute step 4's numbers that this step builds on, and require equality
    for h in HASHES:
        d = dist[h]
        hist = cell_histograms(d)
        fpr, fnr = curves(hist, benign, altering)
        t_high = tau_high_of(fpr)
        if t_high != refp["reference_points"][h]["tau_high"]:
            raise SystemExit(f"Error: tau_high of {h} recomputed as {t_high}, step 4 recorded "
                             f"{refp['reference_points'][h]['tau_high']}. Nothing was written.")
        bs = bootstrap_curves(d, weights, benign, altering, type_cols=type_cols)
        mine = np.column_stack([fpr, *interval(bs["FPR"]), fnr, *interval(bs["FNR"])])
        gap = float(np.abs(np.round(mine, 9) - curves4[h]).max())
        if gap > 2e-9:
            raise SystemExit(f"Error: the error curves of {h} or their intervals differ from step 4's by {gap:.3g}. "
                             "Nothing was written.")
        auc = auc_from_hist(hist[altering].sum(axis=0), hist[benign].sum(axis=0))
        auc_ci = np.percentile(bs["auc_pooled"], [2.5, 97.5])
        gap_auc = max(abs(round(auc, 6) - auc4[h][0]), abs(round(float(auc_ci[0]), 6) - auc4[h][1]),
                      abs(round(float(auc_ci[1]), 6) - auc4[h][2]))
        if gap_auc > 2e-6:
            raise SystemExit(f"Error: the pooled AUC of {h} or its interval differs from step 4's. Nothing was written.")
        pin_mean = float(pinned[h].mean())
        if abs(round(pin_mean, 6) - ceiling[h]["pinned_photograph"]) > 2e-6:
            raise SystemExit(f"Error: the pinned-photograph mean of {h} differs from step 4's ceiling. "
                             "Nothing was written.")
        checks[h] = dict(tau_high_equal=True, curves_and_intervals_max_gap=gap, auc_and_interval_max_gap=gap_auc,
                         pinned_mean_equal=True)
        tau[h], boot[h], hist_of[h], fpr_of[h], fnr_of[h] = t_high, bs, hist, fpr, fnr
        ci_of[h] = mine
        boot[h]["auc_point"] = auc

    # ---- step 17: error rates against t, the four hashes side by side
    rate_rows, hash_rates = [], {}
    for h in HASHES:
        m = ci_of[h]
        hash_rates[h] = dict(FPR=m[:, 0], FPR_lo=m[:, 1], FPR_hi=m[:, 2], FNR=m[:, 3], FNR_lo=m[:, 4], FNR_hi=m[:, 5])
    for t in range(N_BITS + 1):
        row = {"t_bits": t}
        for meas in ("FPR", "FNR"):
            for h in SHOW_ORDER:
                row[f"{meas}_{h}"] = fnum(hash_rates[h][meas][t], 9)
                row[f"{meas}_{h}_ci_low"] = fnum(hash_rates[h][f"{meas}_lo"][t], 9)
                row[f"{meas}_{h}_ci_high"] = fnum(hash_rates[h][f"{meas}_hi"][t], 9)
        rate_rows.append(row)
    for h in SHOW_ORDER:
        th = tau[h]
        print(f"  {h}: FPR(0) = {fpr_of[h][0]:.4f}, FNR(0) = {fnr_of[h][0]:.4f}; at tau_high = {th}: "
              f"FPR = {fpr_of[h][th]:.4f}, FNR = {fnr_of[h][th]:.4f}")

    # ---- step 19: flag rates at tau_high, paired edit types (1.2.0: no logistic fit)
    flag_rows, paired_rows, area_plot = [], [], {}
    flagged = {h: (dist[h] > tau[h]) & (dist[h] >= 0) for h in HASHES}
    present = dist[HASHES[0]] >= 0
    for h in HASHES:
        hist = hist_of[h]
        rates = {}
        for c in cells:
            j = col[c]
            nc = int(present[:, j].sum())
            k = int(flagged[h][:, j].sum())
            lo, hi = clopper_pearson(k, nc)
            et, area = cell_type(c)
            rates[c] = k / nc if nc else None
            flag_rows.append(dict(hash=h, scope="cell", cell=c, stratum=stratum[c], edit_type=et or "",
                                  target_area_pct=area or "", in_averages=fnum(c in included), tau_high=tau[h],
                                  usable_originals=nc, flagged=k, share_flagged=fnum(k / nc if nc else None),
                                  ci_low=fnum(lo), ci_high=fnum(hi),
                                  mean_mask_share=fnum(float(np.nanmean(mask[:, j])) if stratum[c] == "altering"
                                                       and nc else None),
                                  measure="false positive" if stratum[c] == "benign" else "detection"))
        for et in EDIT_TYPES + ("all_edits",):
            cs = [c for c in included if stratum[c] == "altering" and (et == "all_edits" or cell_type(c)[0] == et)]
            if cs:
                flag_rows.append(dict(hash=h, scope="edit_type_equal_weight", cell="", stratum="altering",
                                      edit_type=et, target_area_pct="", in_averages="yes", tau_high=tau[h],
                                      usable_originals="", flagged="",
                                      share_flagged=fnum(float(np.mean([rates[c] for c in cs]))),
                                      ci_low="", ci_high="", mean_mask_share="", measure="detection"))
        bench = [c for c in included if stratum[c] == "benign"]
        flag_rows.append(dict(hash=h, scope="benign_equal_weight", cell="", stratum="benign", edit_type="",
                              target_area_pct="", in_averages="yes", tau_high=tau[h], usable_originals="", flagged="",
                              share_flagged=fnum(float(np.mean([rates[c] for c in bench]))), ci_low="", ci_high="",
                              mean_mask_share="", measure="false positive (= FPR(tau_high))"))

        area_plot[h] = {}
        for et in EDIT_TYPES:
            js = [col[c] for c in included if stratum[c] == "altering" and cell_type(c)[0] == et]
            area_plot[h][et] = dict(cell_mask=[float(np.nanmean(mask[:, j])) for j in js],
                                    cell_rate=[float(flagged[h][:, j][present[:, j]].mean()) for j in js])

        for area in AREAS:
            js = {et: col.get(f"{et}_a{area}") for et in EDIT_TYPES}
            if any(j is None for j in js.values()):
                continue
            sub = np.all([present[:, j] for j in js.values()], axis=0)
            ns = int(sub.sum())
            row = dict(hash=h, target_area_pct=area, tau_high=tau[h], originals_with_all_three=ns,
                       descriptive_only=fnum(ns < a.min_per_cell))
            for et, j in js.items():
                row[f"{et}_share_flagged"] = fnum(float(flagged[h][sub, j].mean()) if ns else None)
            paired_rows.append(row)

    # ---- step 20: compare the hashes (paired)
    summary_rows, diff_rows, mc_rows = [], [], []
    det_boot, det_point = {}, {}
    for h in HASHES:
        t = tau[h]
        det_point[h] = 1.0 - fnr_of[h][t]
        det_boot[h] = 1.0 - boot[h]["FNR"][:, t]
        f_lo, f_hi = interval(boot[h]["FPR"][:, t])
        d_lo, d_hi = interval(det_boot[h])
        a_lo, a_hi = interval(boot[h]["auc_pooled"])
        summary_rows.append(dict(hash=h, tau_high=t, FPR_at_tau_high=fnum(fpr_of[h][t], 9),
                                 FPR_ci_low=fnum(f_lo, 9), FPR_ci_high=fnum(f_hi, 9),
                                 detection_at_tau_high=fnum(det_point[h], 9), detection_ci_low=fnum(d_lo, 9),
                                 detection_ci_high=fnum(d_hi, 9), auc_pooled=fnum(boot[h]["auc_point"]),
                                 auc_ci_low=fnum(a_lo), auc_ci_high=fnum(a_hi)))
    for metric, point, bsv in (("detection_at_tau_high", det_point, det_boot),
                               ("auc_pooled", {h: boot[h]["auc_point"] for h in HASHES},
                                {h: boot[h]["auc_pooled"] for h in HASHES})):
        rows_m = []
        for ha, hb in PAIRS:
            dd = bsv[ha] - bsv[hb]
            lo, hi = interval(dd)
            rows_m.append(dict(metric=metric, hash_a=ha, hash_b=hb, difference=fnum(point[ha] - point[hb], 9),
                               ci_low=fnum(lo, 9), ci_high=fnum(hi, 9), p_bootstrap=bootstrap_p(dd)))
        adj = holm([r["p_bootstrap"] for r in rows_m])
        for r, p in zip(rows_m, adj):
            r["p_holm"] = fnum(p, 9)
            r["significant_holm_0.05"] = fnum(p <= FAMILY_LEVEL)
            r["p_bootstrap"] = fnum(r["p_bootstrap"], 9)
        diff_rows += rows_m

    for c in cells:
        j = col[c]
        sel = present[:, j]
        rows_c = []
        for ha, hb in PAIRS:
            xa, xb = flagged[ha][sel, j], flagged[hb][sel, j]
            b, cc = int((xa & ~xb).sum()), int((~xa & xb).sum())
            rows_c.append(dict(cell=c, stratum=stratum[c], in_averages=fnum(c in included), hash_a=ha, hash_b=hb,
                               originals=int(sel.sum()), flagged_a_only=b, flagged_b_only=cc,
                               p_value=mcnemar_exact(b, cc)))
        adj = holm([r["p_value"] for r in rows_c])
        for r, p in zip(rows_c, adj):
            r["p_holm"] = fnum(p, 12)
            r["significant_holm_0.05"] = fnum(p <= FAMILY_LEVEL)
            r["p_value"] = fnum(r["p_value"], 12)
        mc_rows += rows_c

    # ---- tau_high without the rotation cells, reported next to the protocol's (Mr. D, 4 Dec 2026)
    benign_nr = [col[c] for c in included if stratum[c] == "benign" and c not in ROTATION_CELLS]
    rotations_left_out = [c for c in included if c in ROTATION_CELLS]
    tau_nr, fprnr_of, fprnr_ci, nr_flagged = {}, {}, {}, {}
    for h in HASHES:
        fpr_nr = curves(hist_of[h], benign_nr, altering)[0]
        bs_nr = bootstrap_curves(dist[h], weights, benign_nr, altering)
        if not np.array_equal(bs_nr["FNR"], boot[h]["FNR"]):
            raise SystemExit("Error: FNR changed when the rotation cells were left out. Nothing was written.")
        tau_nr[h] = tau_high_of(fpr_nr)
        fprnr_of[h] = fpr_nr
        fprnr_ci[h] = dict(point=fpr_nr, boot=bs_nr["FPR"], lo=interval(bs_nr["FPR"])[0], hi=interval(bs_nr["FPR"])[1])
        nr_flagged[h] = (dist[h] > tau_nr[h]) & (dist[h] >= 0)

    nr_rate_rows = []
    for t in range(N_BITS + 1):
        row = {"t_bits": t}
        for h in SHOW_ORDER:
            row[f"FPR_without_rotations_{h}"] = fnum(fprnr_ci[h]["point"][t], 9)
            row[f"FPR_without_rotations_{h}_ci_low"] = fnum(fprnr_ci[h]["lo"][t], 9)
            row[f"FPR_without_rotations_{h}_ci_high"] = fnum(fprnr_ci[h]["hi"][t], 9)
        nr_rate_rows.append(row)

    nr_summary_rows, nr_flag_rows, nr_cell_rate = [], [], {}
    nr_det_boot, nr_det_point = {}, {}
    for h in HASHES:
        t, tp = tau_nr[h], tau[h]
        nr_det_point[h] = 1.0 - fnr_of[h][t]
        nr_det_boot[h] = 1.0 - boot[h]["FNR"][:, t]
        f_lo, f_hi = interval(boot[h]["FPR"][:, t])
        g_lo, g_hi = interval(fprnr_ci[h]["boot"][:, t])
        d_lo, d_hi = interval(nr_det_boot[h])
        nr_summary_rows.append(dict(
            hash=h, tau_high=tp, FPR_without_rotations_at_tau_high=fnum(fprnr_of[h][tp], 9),
            detection_at_tau_high=fnum(det_point[h], 9), tau_high_without_rotations=t,
            FPR_at_tau_high_without_rotations=fnum(fpr_of[h][t], 9), FPR_ci_low=fnum(f_lo, 9), FPR_ci_high=fnum(f_hi, 9),
            FPR_without_rotations_at_tau_high_without_rotations=fnum(fprnr_of[h][t], 9),
            FPR_without_rotations_ci_low=fnum(g_lo, 9), FPR_without_rotations_ci_high=fnum(g_hi, 9),
            detection_at_tau_high_without_rotations=fnum(nr_det_point[h], 9), detection_ci_low=fnum(d_lo, 9),
            detection_ci_high=fnum(d_hi, 9), rotation_cells_left_out=len(rotations_left_out),
            benign_cells_used=len(benign_nr)))
        rates = {}
        for c in cells:
            j = col[c]
            nc = int(present[:, j].sum())
            k = int(nr_flagged[h][:, j].sum())
            lo, hi = clopper_pearson(k, nc)
            et, area = cell_type(c)
            rates[c] = k / nc if nc else None
            nr_flag_rows.append(dict(hash=h, scope="cell", cell=c, stratum=stratum[c], edit_type=et or "",
                                     target_area_pct=area or "", in_averages=fnum(c in included),
                                     rotation_cell=fnum(c in ROTATION_CELLS), tau_high_without_rotations=t,
                                     usable_originals=nc, flagged=k, share_flagged=fnum(k / nc if nc else None),
                                     ci_low=fnum(lo), ci_high=fnum(hi),
                                     measure="false positive" if stratum[c] == "benign" else "detection"))
        nr_cell_rate[h] = rates
        for et in EDIT_TYPES + ("all_edits",):
            cs = [c for c in included if stratum[c] == "altering" and (et == "all_edits" or cell_type(c)[0] == et)]
            if cs:
                nr_flag_rows.append(dict(hash=h, scope="edit_type_equal_weight", cell="", stratum="altering",
                                         edit_type=et, target_area_pct="", in_averages="yes", rotation_cell="",
                                         tau_high_without_rotations=t, usable_originals="", flagged="",
                                         share_flagged=fnum(float(np.mean([rates[c] for c in cs]))), ci_low="",
                                         ci_high="", measure="detection"))
        for scope, cs, meas in (
                ("benign_equal_weight", [c for c in included if stratum[c] == "benign"],
                 "false positive, all benign cells (= FPR(tau_high_without_rotations))"),
                ("benign_equal_weight_without_rotations",
                 [c for c in included if stratum[c] == "benign" and c not in ROTATION_CELLS],
                 "false positive, rotation cells left out (= FPR_without_rotations(tau_high_without_rotations))")):
            nr_flag_rows.append(dict(hash=h, scope=scope, cell="", stratum="benign", edit_type="", target_area_pct="",
                                     in_averages="yes", rotation_cell="", tau_high_without_rotations=t,
                                     usable_originals="", flagged="",
                                     share_flagged=fnum(float(np.mean([rates[c] for c in cs]))), ci_low="",
                                     ci_high="", measure=meas))

    nr_diff_rows = []
    for ha, hb in PAIRS:
        dd = nr_det_boot[ha] - nr_det_boot[hb]
        lo, hi = interval(dd)
        nr_diff_rows.append(dict(metric="detection_at_tau_high_without_rotations", hash_a=ha, hash_b=hb,
                                 tau_a=tau_nr[ha], tau_b=tau_nr[hb],
                                 difference=fnum(nr_det_point[ha] - nr_det_point[hb], 9), ci_low=fnum(lo, 9),
                                 ci_high=fnum(hi, 9), p_bootstrap=bootstrap_p(dd)))
    for r, p in zip(nr_diff_rows, holm([r["p_bootstrap"] for r in nr_diff_rows])):
        r["p_holm"] = fnum(p, 9)
        r["significant_holm_0.05"] = fnum(p <= FAMILY_LEVEL)
        r["p_bootstrap"] = fnum(r["p_bootstrap"], 9)
    for h in SHOW_ORDER:
        print(f"  {h}: without rotations tau_high = {tau_nr[h]}: FPR (all benign) = {fpr_of[h][tau_nr[h]]:.4f}, "
              f"FPR without rotations = {fprnr_of[h][tau_nr[h]]:.4f}, detection = {nr_det_point[h]:.4f}")

    # ---- step 17b: FNR against the false-alarm budget alpha, alpha fixed in advance (protocol v4.5)
    def fnr_cells(hist, cols_k):
        n = hist.sum(axis=1).astype(float)
        return (np.cumsum(hist, axis=1) / n[:, None])[cols_k].mean(axis=0)

    scope_cols = {"all_edits": altering, **type_cols}
    boot_key = {"all_edits": "FNR", **{et: f"FNR_{et}" for et in EDIT_TYPES}}
    fnr_pt = {h: {k: (fnr_of[h] if k == "all_edits" else fnr_cells(hist_of[h], scope_cols[k])) for k in SCOPES}
              for h in HASHES}
    fnr_ci = {h: {k: interval(boot[h][boot_key[k]]) for k in SCOPES} for h in HASHES}
    view_fpr = {"all_benign": {h: fpr_of[h] for h in HASHES}, "without_rotations": {h: fprnr_of[h] for h in HASHES}}
    view_fpr_boot = {"all_benign": {h: boot[h]["FPR"] for h in HASHES},
                     "without_rotations": {h: fprnr_ci[h]["boot"] for h in HASHES}}
    view_fpr_ci = {v: {h: interval(view_fpr_boot[v][h]) for h in HASHES} for v in VIEWS}
    view_cells = {"all_benign": len(benign), "without_rotations": len(benign_nr)}
    view_cols = {"all_benign": benign, "without_rotations": benign_nr}
    view_tau5 = {"all_benign": tau, "without_rotations": tau_nr}
    cell_label = {j: c for c, j in col.items()}
    a_rows, ac_rows, ad_rows, floor_rows = [], [], [], []
    for v in VIEWS:
        for alpha in ALPHA_GRID:
            tau_a = {h: tau_high_of(view_fpr[v][h], alpha) for h in HASHES}
            if alpha == ALPHA:
                if tau_a != view_tau5[v]:
                    raise SystemExit(f"Error: tau at alpha = 5% ({v}) differs from step 20's. Nothing was written.")
            det_b = {}
            for k in SCOPES:
                det_b[k] = {h: 1.0 - boot[h][boot_key[k]][:, tau_a[h]] for h in HASHES}
            for h in HASHES:
                t = tau_a[h]
                for k in SCOPES:
                    f_pt = float(fnr_pt[h][k][t])
                    if alpha == ALPHA and k == "all_edits":
                        ref = det_point[h] if v == "all_benign" else nr_det_point[h]
                        if abs((1.0 - f_pt) - ref) > 1e-12:
                            raise SystemExit(f"Error: detection at alpha = 5% ({v}, {h}) differs from step 20's. "
                                             "Nothing was written.")
                    lo, hi = fnr_ci[h][k][0][t], fnr_ci[h][k][1][t]
                    a_rows.append(dict(
                        view=v, alpha=alpha, hash=h, scope=k, tau=t, benign_cells_used=view_cells[v],
                        editing_cells_in_scope=len(scope_cols[k]),
                        FPR_all_benign=fnum(fpr_of[h][t], 9), FPR_all_benign_ci_low=fnum(view_fpr_ci["all_benign"][h][0][t], 9),
                        FPR_all_benign_ci_high=fnum(view_fpr_ci["all_benign"][h][1][t], 9),
                        FPR_without_rotations=fnum(fprnr_of[h][t], 9),
                        FPR_without_rotations_ci_low=fnum(view_fpr_ci["without_rotations"][h][0][t], 9),
                        FPR_without_rotations_ci_high=fnum(view_fpr_ci["without_rotations"][h][1][t], 9),
                        FNR=fnum(f_pt, 9), FNR_ci_low=fnum(lo, 9), FNR_ci_high=fnum(hi, 9),
                        detection=fnum(1.0 - f_pt, 9), detection_ci_low=fnum(1.0 - hi, 9),
                        detection_ci_high=fnum(1.0 - lo, 9)))
                flag = (dist[h] > t) & (dist[h] >= 0)
                for c in cells:
                    j = col[c]
                    nc = int(present[:, j].sum())
                    kk = int(flag[:, j].sum())
                    clo, chi = clopper_pearson(kk, nc)
                    et, area = cell_type(c)
                    ac_rows.append(dict(view=v, alpha=alpha, hash=h, tau=t, cell=c, stratum=stratum[c],
                                        edit_type=et or "", target_area_pct=area or "", in_averages=fnum(c in included),
                                        rotation_cell=fnum(c in ROTATION_CELLS), usable_originals=nc, flagged=kk,
                                        share_flagged=fnum(kk / nc if nc else None), ci_low=fnum(clo), ci_high=fnum(chi),
                                        measure="false positive" if stratum[c] == "benign" else "detection"))
            for k in SCOPES:
                rows_k = []
                for ha, hb in PAIRS:
                    dd = det_b[k][ha] - det_b[k][hb]
                    lo, hi = interval(dd)
                    diff = (1.0 - fnr_pt[ha][k][tau_a[ha]]) - (1.0 - fnr_pt[hb][k][tau_a[hb]])
                    rows_k.append(dict(view=v, alpha=alpha, scope=k, hash_a=ha, hash_b=hb, tau_a=tau_a[ha],
                                       tau_b=tau_a[hb], difference=fnum(float(diff), 9), ci_low=fnum(lo, 9),
                                       ci_high=fnum(hi, 9), p_bootstrap=bootstrap_p(dd)))
                for r, pa in zip(rows_k, holm([r["p_bootstrap"] for r in rows_k])):
                    r["p_holm"] = fnum(pa, 9)
                    r["significant_holm_0.05"] = fnum(pa <= FAMILY_LEVEL)
                    r["p_bootstrap"] = fnum(r["p_bootstrap"], 9)
                ad_rows += rows_k
    for h in HASHES:
        for k in SCOPES:
            floor_rows.append(dict(
                hash=h, scope=k, FNR_at_0=fnum(float(fnr_pt[h][k][0]), 9), FNR_at_0_ci_low=fnum(fnr_ci[h][k][0][0], 9),
                FNR_at_0_ci_high=fnum(fnr_ci[h][k][1][0], 9),
                FPR_at_0_all_benign=fnum(float(fpr_of[h][0]), 9),
                FPR_at_0_all_benign_ci_low=fnum(view_fpr_ci["all_benign"][h][0][0], 9),
                FPR_at_0_all_benign_ci_high=fnum(view_fpr_ci["all_benign"][h][1][0], 9),
                FPR_at_0_without_rotations=fnum(float(fprnr_of[h][0]), 9),
                FPR_at_0_without_rotations_ci_low=fnum(view_fpr_ci["without_rotations"][h][0][0], 9),
                FPR_at_0_without_rotations_ci_high=fnum(view_fpr_ci["without_rotations"][h][1][0], 9)))
    curve_alphas = np.arange(0, int(round(CURVE_ALPHA_MAX * 1000)) + 1) / 1000.0
    curve_rows, alpha_plot = [], {v: {h: {} for h in HASHES} for v in VIEWS}
    for v in VIEWS:
        for h in HASHES:
            taus_c = np.array([tau_high_of(view_fpr[v][h], float(al)) for al in curve_alphas])
            alpha_plot[v][h]["tau"] = taus_c
            alpha_plot[v][h]["alpha_floor"] = float(view_fpr[v][h][0])
            for k in SCOPES:
                alpha_plot[v][h][k] = dict(fnr=fnr_pt[h][k][taus_c], lo=fnr_ci[h][k][0][taus_c],
                                           hi=fnr_ci[h][k][1][taus_c], floor=float(fnr_pt[h][k][0]))
            for i, al in enumerate(curve_alphas):
                t = int(taus_c[i])
                row = dict(view=v, alpha=fnum(float(al), 4), hash=h, tau=t, FPR_in_view=fnum(float(view_fpr[v][h][t]), 9))
                for k in SCOPES:
                    row[f"FNR_{k}"] = fnum(float(fnr_pt[h][k][t]), 9)
                    row[f"FNR_{k}_ci_low"] = fnum(float(fnr_ci[h][k][0][t]), 9)
                    row[f"FNR_{k}_ci_high"] = fnum(float(fnr_ci[h][k][1][t]), 9)
                curve_rows.append(row)
    for v in VIEWS:
        for h in SHOW_ORDER:
            ex = {r["scope"]: float(r["FNR"]) for r in a_rows if r["view"] == v and r["alpha"] == ALPHA and r["hash"] == h}
            print(f"  17b {v:17s} {h}: at alpha = 5%: " + ", ".join(f"{k} {100 * ex[k]:.1f}%" for k in SCOPES)
                  + f"; FPR(0) = {view_fpr[v][h][0]:.3f}")

    # ---- write
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "step17_error_rates_by_hash.csv": (list(rate_rows[0]), rate_rows),
        "step19_flag_rate_by_cell.csv": (list(flag_rows[0]), flag_rows),
        "step19_edit_types_paired.csv": (list(paired_rows[0]), paired_rows),
        "step20_hash_summary.csv": (list(summary_rows[0]), summary_rows),
        "step20_paired_differences.csv": (list(diff_rows[0]), diff_rows),
        "step20_mcnemar.csv": (list(mc_rows[0]), mc_rows),
        "step17_fpr_without_rotations.csv": (list(nr_rate_rows[0]), nr_rate_rows),
        "step19_flag_rate_by_cell_without_rotations.csv": (list(nr_flag_rows[0]), nr_flag_rows),
        "step20_hash_summary_without_rotations.csv": (list(nr_summary_rows[0]), nr_summary_rows),
        "step20_paired_differences_without_rotations.csv": (list(nr_diff_rows[0]), nr_diff_rows),
        "step17b_fnr_by_alpha.csv": (list(a_rows[0]), a_rows),
        "step17b_flag_rate_by_cell_alpha.csv": (list(ac_rows[0]), ac_rows),
        "step17b_paired_differences.csv": (list(ad_rows[0]), ad_rows),
        "step17b_fnr_vs_alpha_curve.csv": (list(curve_rows[0]), curve_rows),
        "step17b_floor.csv": (list(floor_rows[0]), floor_rows),
    }
    for name, (fields, rows) in tables.items():
        write_csv(out / name, fields, rows)
    figures = [] if a.no_figures else make_figures(out, hash_rates, tau, ceiling, area_plot, len(ids),
                                                  nr=dict(tau=tau_nr, fpr=fprnr_ci, cell_rate=nr_cell_rate,
                                                          cells=cells, col=col, mask=mask, stratum=stratum),
                                                  alpha_plot=alpha_plot, curve_alphas=curve_alphas)

    outputs = list(tables) + figures
    meta = dict(
        settings=dict(script_version=SCRIPT_VERSION, in_dir=str(in_dir), pinned_dir=str(pin_dir), analysis_dir=str(an_dir),
                      out_dir=str(out), seed=seed, alpha=ALPHA, beta=BETA, min_per_cell=a.min_per_cell,
                      resamples=a.resamples, bootstrap_seed=boot_seed,
                      bootstrap_seed_derivation=f"derive_seed(master seed, '{BOOTSTRAP_LABEL}'), as step 4",
                      ci_level=CI_LEVEL, holm_level=FAMILY_LEVEL, alpha_grid=list(ALPHA_GRID),
                      curve_alpha_max=CURVE_ALPHA_MAX,
                      figures=not a.no_figures, allow_unpinned=a.allow_unpinned,
                      protocol_values=a.resamples == N_RESAMPLES and a.min_per_cell == MIN_PER_CELL),
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        script_sha256=sha256_file(Path(__file__)),
        environment=env, unpinned_packages=[dict(package=k, pinned=v, found=f) for k, v, f in diffs],
        inputs=dict(step3=dict(run_metadata_sha256=sha256_file(in_dir / "run_metadata.json"), verified_sha256=sums,
                               script_version=(step3.get("settings") or {}).get("script_version")),
                    step3b=dict(run_metadata_sha256=sha256_file(pin_dir / "run_metadata.json"), verified_sha256=pin_sums,
                                script_version=(step3b.get("settings") or {}).get("script_version")),
                    step4=dict(run_metadata_sha256=sha256_file(an_dir / "run_metadata.json"), verified_sha256=an_sums,
                               script_version=s4.get("script_version"), script_sha256=step4.get("script_sha256")),
                    check="SHA-256 of each file recomputed against the record of the step that wrote it; step 3b and "
                          "step 4 used this step-3 run, step 4 this step-3b run",
                    originals=len(ids),
                    originals_by_step2_label={hf: sum(1 for i in ids if half_of[i] == hf) for hf in HALVES}),
        recomputed_from_step4=checks,
        definitions=DEFINITIONS,
        cells=[dict(cell=c, stratum=stratum[c], usable_originals=total_ok[c], in_averages=c in included) for c in cells],
        tau_high=tau,
        tau_high_without_rotations=tau_nr,
        tau_by_alpha={v: {h: {str(al): tau_high_of(view_fpr[v][h], al) for al in ALPHA_GRID} for h in HASHES}
                      for v in VIEWS},
        rotation_cells_left_out=rotations_left_out,
        results={h: dict(FPR_at_0=float(fpr_of[h][0]), FNR_at_0=float(fnr_of[h][0]),
                         FNR_at_tau_high=float(fnr_of[h][tau[h]]), detection_at_tau_high=det_point[h], auc_pooled=boot[h]["auc_point"],
                         FPR_at_tau_high_without_rotations=float(fpr_of[h][tau_nr[h]]),
                         FPR_without_rotations_at_tau_high_without_rotations=float(fprnr_of[h][tau_nr[h]]),
                         detection_at_tau_high_without_rotations=nr_det_point[h]) for h in HASHES},
        outputs_sha256={name: sha256_file(out / name) for name in outputs},
        seconds=round(time.time() - t0, 1))
    tmp = out / "run_metadata.json.part"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, out / "run_metadata.json")
    print(f"Done: {len(tables)} tables, {len(figures)} figures; {meta['seconds']} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
