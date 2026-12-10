# P1S5 Analysis P2: Hash Comparison (steps 17, 17b, 19 and 20)

Analysis P2's hash comparison for the Distance-vs-Accuracy experiment (protocol v4.6; version 1.3.0), on **all 2,000 originals**,
for aHash, dHash, pHash and wHash (ImageHash 4.3.2, 64 bits).

- **Step 17, error rates against t, the four hashes together.** The false positive rate FPR(t) (benign copies
  flagged, d > t) and the false negative rate FNR(t) (altered copies accepted, d ≤ t) for t = 0–64, with equal
  weight per cell and 95% bootstrap intervals, for the four hashes side by side: one table, one figure of the curves
  (full range and a zoom on 0–16, with each hash's τ_high and the axis ceiling of Analysis P1), and one figure of FNR
  against FPR, which compares the hashes at equal false-alarm levels. The values are step 13's (P1S4), recomputed
  here and required to be identical.
- **β as a reference in the FNR figures (1.3.0, protocol v4.6).** The figures of FNR draw β = 5% (the target of τ_low, the largest t with FNR(t) ≤ β) as a horizontal reference line, mark FNR(0), the lowest FNR any threshold gives, and state τ_low, or that it is undefined when FNR(0) > β. On the 1 December data τ_low is undefined for all four hashes (FNR(0) is 8.3, 23.4, 31.1 and 13.6% for pHash, aHash, wHash and dHash), so no vertical τ_low line exists. This changes figures only: every table is byte-identical to 1.2.0.
- **Step 18** (map of the two-threshold sweep) and the **two-threshold sweep** itself were dropped in protocol v4.2
  (3 December 2026). The FNR-against-FPR figure of step 17 shows the trade-off between the two errors.
- **Step 17b, FNR against the false-alarm budget α (1.2.0, protocol v4.5).** For each α of a grid fixed in advance
  (1, 2, 5, 10, 20, 30, 40 and 50%), τ(α) is the smallest t with FPR(t) ≤ α (the rule of τ_high at another α),
  read in two views: the FPR over all 24 benign cells (the protocol's) and over the 21 cells without rotations.
  At each τ(α): the FNR (and detection = 1 − FNR) of all edits and of each edit type (splice, removal, copy-move,
  each the equal-weight mean of its 5 cells), with 95% bootstrap intervals; the share flagged per cell with exact
  intervals; the paired differences between the hashes (Holm over the 6 pairs); the floor FNR(0) that no threshold
  can go below, and FPR(0), the α from which τ(α) = 0. Curves for α = 0–95% (steps of 0.1%) are written as data
  and drawn, in English and Spanish, one figure per scope. At α = 5% the script requires the results of step 20 and
  stops on any difference.
- **Step 19, break down.** At each hash's own τ_high (the same false-alarm budget for every hash): the share
  flagged in every cell (false positives in benign cells, detection in editing cells), with exact intervals, from
  which the size of edit detected is read (the logistic fit and its area detected 90% of the time were dropped in
  protocol v4.4 and are no longer computed); the three edit types compared on the originals that have all three
  copies (paired). **Q4** (image characteristics) is not in this version: its inputs will come from a separate step.
- **Step 20, compare the hashes (paired).** Detection at τ_high and pooled AUC per hash; their differences for the
  6 pairs of hashes with a paired bootstrap and Holm's correction; per cell, exact McNemar tests for each pair
  (Holm). Cochran's Q was dropped in protocol v4.4 and is no longer computed.
- **τ_high without rotations (1.1.0, protocol v4.3).** At τ_high, the three rotation cells (1°, 2°, 5°) use 92–99.5%
  of the false-alarm budget in the 1 December 2026 run. A second reference threshold is therefore reported next to
  the protocol's: τ_high computed from the FPR over the other 21 benign cells. At it: the FPR over all benign cells
  and without rotations, detection, the share flagged per cell (rotation cells included) and the paired detection
  differences. The protocol's τ_high and every 1.0.0 table are unchanged (byte-identical on the same inputs).

It reads exactly **three inputs**, the outputs of the steps before it:
- step 3 (`P1S3_Hash_Distances`): `distances.csv` (every copy's distance and mask share), `cell_counts.csv`;
  `hashes.csv` and `reference_pairs.csv` are checksummed only;
- step 3b (`P1S3b_Pinned_Reference`): `pinned_distances.csv`, `pinned_reference.csv`;
- step 4 (`P1S4_Analysis_P1_Error_curves`, 2.0.1 or 2.1.0): `reference_points.json` (τ_high), `step11_ceiling.csv`,
  `step12_auc.csv`, `step13_error_curves.csv`.

## Where this script sits in the experiment

The steps of the experiment protocol (version 4.5, 10 December 2026; step 18 dropped; design approved 29 October 2026). Each script reads only the output of the scripts before it.

```mermaid
flowchart TB
  subgraph A["A. Fix the protocol before any data exists"]
    direction LR
    S1["1. Criteria table from the literature<br/><i>document</i>"]
    S2["2. Pre-register the protocol<br/><i>document</i>"]
    S1 --> S2
  end
  subgraph B["B. Build the dataset"]
    direction LR
    S3["3. Select 2,000 originals<br/>from COCO train + val<br/><b>P1S1</b>"]
    S4["4. Partition 1,000 / 1,000<br/><i>keeps splice donors and<br/>reference pairs within a group</i><br/><b>P1S2</b>"]
    S5["5. Catalogues<br/>24 benign + 15 altering cells<br/><b>P1S2</b>"]
    S6["6. Generate and store<br/>every copy<br/><b>P1S2</b>"]
    S7["7. Visual QA<br/>contact sheets<br/><b>P1S2</b><br/><i>sheets made by P1S2;<br/>inspection by the researcher</i>"]
    S3 --> S4 --> S5 --> S6 --> S7
  end
  subgraph C["C. Hash and measure"]
    direction LR
    S8["8. Hash: aHash, dHash,<br/>pHash, wHash<br/><b>P1S3</b>"]
    S9["9. Distances to the original<br/>and unrelated pairs<br/><b>P1S3</b>"]
    S10["10. Sanity checks<br/>and counts per cell<br/><b>P1S3</b>"]
    S9b["9b. Pinned photograph:<br/>distance to every original<br/><b>P1S3b</b>"]
    S8 --> S9 --> S10 --> S9b
  end
  subgraph D["D. Analysis P1: axis ceiling, all 2,000 originals"]
    direction LR
    S11["11a. Axis ceiling: unrelated pairs,<br/>pinned photograph, 32 bits<br/><b>P1S4</b>"]
  end
  subgraph E["E. Analysis P2: error curves and hash comparison, all 2,000 originals"]
    direction LR
    S11b["11b. Describe the<br/>copy distances<br/><b>P1S4</b>"]
    S11c["11c. Benign transformations<br/>per original: hashes, distance<br/>to original and to reference<br/><b>P1S4b</b>"]
    S11d["11d. Content-altering<br/>transformations per original:<br/>same, plus mask share<br/><b>P1S4b</b>"]
    S12["12. Separation P0<br/>Wilcoxon, AUC<br/><b>P1S4</b>"]
    S13["13. Error curves<br/>FPR, FNR, BER<br/>and reference points<br/><b>P1S4</b>"]
    S14["14. Uncertainty<br/>bootstrap, beta-binomial<br/><b>P1S4</b>"]
    S15["15. Cell check<br/><b>P1S4</b>"]
    S16["16. Held-out validation<br/><i>not used for now</i>"]
    S17["17. Error rates against t,<br/>four hashes together;<br/>FNR against FPR<br/><b>P1S5</b>"]
    S17b["17b. FNR against the<br/>false-alarm budget α<br/><b>P1S5</b>"]
    S19["19. Break down by edit,<br/>area and cell<br/><b>P1S5</b><br/><i>Q4 not yet</i>"]
    S20["20. Compare hashes<br/>(paired)<br/><b>P1S5</b>"]
    S11b --> S11c --> S11d --> S12 --> S13 --> S14 --> S15 --> S16 --> S17 --> S17b --> S19 --> S20
  end
  subgraph F["F. Report"]
    direction LR
    S21["21. Report per hash"]
  end
  A --> B --> C --> D --> E --> F
  classDef this fill:#0b5cad,stroke:#0b5cad,color:#ffffff,stroke-width:3px
  classDef other fill:#cfe3f7,stroke:#0b5cad,color:#0b2a4a
  classDef manual fill:#eeeeee,stroke:#888888,color:#333333
  classDef pending fill:#ffffff,stroke:#999999,color:#555555,stroke-dasharray:4 3
  class S17,S17b,S19,S20 this
  class S3,S4,S5,S6,S7,S8,S9,S10,S9b,S11,S11b,S11c,S11d,S12,S13,S14,S15 other
  class S1,S2 manual
  class S16,S21 pending
```

**Dark blue:** this repository (P1S5), protocol steps 17, 17b, 19 and 20. **Light blue:** the other finished scripts (P1S1 · P1S1_COCO_Dataset_Retriever, step 3; P1S2 · P1S2_Copy_Generator, steps 4–7; P1S3 · P1S3_Hash_Distances, steps 8–10; P1S3b · P1S3b_Pinned_Reference, step 9b; P1S4 · P1S4_Analysis_P1_Error_curves, steps 11a–15; P1S4b · P1S4b_Benign_Transformation_Analysis, steps 11c–11d). **Grey:** protocol documents, not scripts. **Dashed:** steps not used for now, or not started.

## What it does

1. **Checks the three inputs**, and writes nothing if any check fails:
   - every file read must match the SHA-256 recorded by the step that wrote it;
   - step 3's sanity checks and step 3b's checks must be recorded as passed;
   - step 3b must have used this step 3's `hashes.csv`; every file step 4 verified must be the file given here, and
     step 4 must have verified the four step-3 files and `pinned_distances.csv` (P1S4 2.0.1 did not read
     `pinned_reference.csv`); step 4 must have used α = β = 5%, the same master seed, bootstrap seed, number of resamples and minimum per cell, and
     the same cells in the averages;
   - package versions must equal the pins (`--allow-unpinned` for test runs only; recorded).
2. **Recomputes what it builds on and requires equality with step 4**: τ_high of every hash, the error curves
   FPR(t) and FNR(t) with their 95% bootstrap intervals, the pooled AUC and its interval, and the pinned
   photograph's mean distance. It uses step 4's resamples (seed derived from the master seed and the label
   `phase1_bootstrap`), so its intervals are comparable with step 4's.
3. **Computes steps 17, 17b, 19 and 20** and writes the tables, the figures and `run_metadata.json`.

## Definitions

Every definition is written into `run_metadata.json` (`definitions`). The main ones:

| Term | Definition |
| --- | --- |
| Cell rate | Denominator = originals with a usable copy in the cell; cells with ≥ 400 usable originals enter the averages with equal weight |
| FPR(t), FNR(t) | Step 13's definitions: FPR(t) = mean over included benign cells of the share with d > t; FNR(t) = mean over included editing cells of the share with d ≤ t |
| FNR against FPR | For each hash, the 65 points (FPR(t), FNR(t)) joined in order of t; at the same FPR, the lower curve accepts fewer altered copies |
| Detection | A copy is flagged if d > τ_high of its hash (step 4); τ_high is held fixed in the bootstrap |
| τ(α), step 17b (1.2.0) | Smallest t with FPR(t) ≤ α (ties to the smallest t, tolerance 1e-12), α in the fixed grid 1, 2, 5, 10, 20, 30, 40, 50%; two views of the FPR (24 benign cells; 21 without rotations); held fixed in the bootstrap; at α = 5% equal to step 20's τ_high |
| Scopes, step 17b | all_edits (15 cells) and splice, removal, copy-move (5 cells each); equal weight per cell; per-type scopes unpaired and descriptive |
| Floor | FNR(0): edits whose hash does not change; FPR(0): the α from which τ(α) = 0 and the FNR stops falling |
| Paired difference | Hash A − hash B on the same resamples; p = min(1, 2 (min(#Δ ≤ 0, #Δ ≥ 0) + 1) / (B + 1)); Holm over the 6 pairs |
| McNemar | Per cell, flagged at each hash's τ_high; exact two-sided, Holm over the 6 pairs within a cell |
| τ_high without rotations (1.1.0) | Smallest t with FPR(t) ≤ 5%, the FPR taken over the included benign cells other than rotate_1, rotate_2 and rotate_5; FNR unchanged. McNemar stays at the protocol's τ_high only |

## Output

| File | Contents |
| --- | --- |
| `step17_error_rates_by_hash.csv` | One row per t = 0–64: `FPR_<hash>`, `FPR_<hash>_ci_low`, `FPR_<hash>_ci_high`, then the same for FNR, hashes in the order pHash, aHash, wHash, dHash (25 columns) |
| `step19_flag_rate_by_cell.csv` | Per hash and cell: share flagged at τ_high with an exact interval, mean mask share; equal-weight rows per edit type and for the benign cells |
| `step19_edit_types_paired.csv` | Per hash and target area: the originals with all three edit types and the share flagged for each type; marked descriptive below 400 originals |
| `step20_hash_summary.csv` | Per hash: τ_high, FPR and detection at τ_high, pooled AUC, with 95% intervals |
| `step20_paired_differences.csv` | Per metric and pair of hashes: difference, 95% interval, bootstrap p, Holm-adjusted p |
| `step20_mcnemar.csv` | Per cell and pair of hashes: discordant counts, exact p, Holm-adjusted p |
| `figures/step17_error_rates_vs_t.png` | FPR(t) and FNR(t) of the four hashes: t = 0–64 and a zoom on 0–16, 95% bands, each hash's τ_high, the 5% line, the 32-bit line and the band of mean unrelated-photograph distances |
| `figures/step17_fnr_vs_fpr.png` | FNR against FPR, one curve per hash, τ_high marked (diamond) and, from 1.1.0, τ_high without rotations (open square), with their FPR and FNR in the legend |
| `figures/step19_<hash>_detection_by_area.png` | Share flagged per editing cell against its mean mask share (no fit; 1.2.0); from 1.1.0 also the share flagged at τ_high without rotations (open dots) |
| `step17_fpr_without_rotations.csv` | (1.1.0) One row per t = 0–64: FPR(t) without the rotation cells, per hash, with its 95% interval |
| `step19_flag_rate_by_cell_without_rotations.csv` | (1.1.0) Per hash and cell: share flagged at τ_high without rotations, exact interval, whether the cell is a rotation; equal-weight rows per edit type and for the benign cells with and without rotations |
| `step20_hash_summary_without_rotations.csv` | (1.1.0) Per hash: both τ_high; at τ_high without rotations, the FPR over all benign cells and without rotations and the detection, with 95% intervals |
| `step20_paired_differences_without_rotations.csv` | (1.1.0) Detection differences at τ_high without rotations for the 6 pairs, 95% interval, bootstrap p, Holm |
| `figures/step17_tau_high_with_without_rotations.png` | (1.1.0) Per hash, t = 0–16: FPR with and without the rotation cells, FNR, and both τ_high as reference lines |
| `step17b_fnr_by_alpha.csv` | (1.2.0) Per view, α of the grid, hash and scope: τ(α), the FPR at it (both views) and the FNR and detection with 95% intervals (256 rows) |
| `step17b_flag_rate_by_cell_alpha.csv` | (1.2.0) Per view, α, hash and cell (39): share flagged at τ(α), exact interval (2,496 rows) |
| `step17b_paired_differences.csv` | (1.2.0) Per view, α and scope, the 6 pairs: difference in detection, 95% interval, bootstrap p, Holm over the 6 pairs (384 rows) |
| `step17b_fnr_vs_alpha_curve.csv` | (1.2.0) α = 0–95% in steps of 0.1%: τ(α) and the FNR of each scope with its interval, per view and hash (7,608 rows); the data of the figures |
| `step17b_floor.csv` | (1.2.0) Per hash and scope: FNR(0) with its interval; FPR(0) over all benign cells and without rotations |
| `figures/step17b_fnr_vs_alpha_<scope>.png`, `figures/es/…` | (1.2.0) FNR against α, four hashes, two panels (24 cells / 21 cells without rotations), bands 95% bootstrap, dots on the grid, ▲ where τ(α) reaches 0; English and Spanish |
| `run_metadata.json` | Settings, definitions, versions, SHA-256 of inputs, of this script and of every output; the step-4 values recomputed and found equal |

Generated data never enters this repository (`.gitignore`).

## Usage

```
python3 analysis_p2_hash_comparison.py --in ~/DVA_hashes --pinned ~/DVA_pinned --analysis ~/DVA_analysis_p1 \
    --out ~/DVA_analysis_p2
```

`--resamples` and `--min-per-cell` default to the protocol values (2,000 and 400) and must equal the values step 4
used. `--no-figures` skips the PNG files. On the reference machine (Mac Pro) a full run takes about a minute and
needs under 2 GB of memory (measured in the cloud on the 1 Dec 2026 data: 75 s).

## Tests

```
python -m unittest discover -s tests -v
```

39 offline tests on synthetic data (28 in 1.0.0, 34 in 1.1.0): no network, no images, no real data. `tests/make_sample.py` builds folders in
the layout of steps 3, 3b and 4. Its step-4 folder is computed with this script's own functions, so the tests
check this script's logic; equality with the real step 4 (P1S4) is checked at run time (step 2 of "What it
does"). Before release the script was run in the cloud on the 1 December 2026 full-run data with P1S4 2.0.1's
output: every recomputed step-4 value was equal, and an independent check written with pandas and statsmodels
found no mismatch in any table. Version 1.1.0 was run on the same data in the cloud on 4 December 2026: the eight
1.0.0 tables were byte-identical to the 1.0.0 run on the Mac Pro, and the new tables were checked independently. Version 1.2.0 was run in the cloud on the same data: the four tables staged for comparison (steps 17 and 20) were byte-identical to the 1.1.0 run on the Mac Pro, and α = 5% of step 17b reproduced step 20. Version 1.3.0 was run in the cloud on the same data on 10 December 2026: all 15 tables were byte-identical to the 1.2.0 run (figures only changed); 40 tests pass; the run on the Mac Pro is still to do. Version 1.2.0 was run on the Mac Pro on 10 December 2026 with `run_hash_comparison_v1.2.0.sh` (39 tests passed; the checksums of all 30 output files in `run_metadata.json` matched; the ten tables kept from 1.1.0 were byte-identical to the 1.1.0 run, and all 15 tables were byte-identical to the cloud run).

## Requirements

CPython 3.12 and the pins in `requirements.txt` (numpy 2.5.3, SciPy 1.18.1, matplotlib 3.11.2): the same as step 4.

## Licence

MIT. Copyright (c) 2026 Jose Luis del Valle.
