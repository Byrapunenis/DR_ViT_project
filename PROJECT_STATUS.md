# Project status

## Completed

- APTOS 2019 labels and 3,662 PNG images are present and all image paths resolve.
- IDRiD disease-grading labels and 516 images are present and all image paths resolve.
- 81 IDRiD segmentation images have lesion masks available.
- Graham-normalized 224 px and 384 px caches exist for APTOS and IDRiD.
- A reproducible APTOS 70/15/15 split has been generated and saved in
  `outputs/shared/splits.csv`.
- The IDRiD manifest has been saved in `outputs/shared/idrid_manifest.csv`.
- The preprocessing, split, training, evaluation, and attention-rollout implementation is present.
- Resume/checkpoint support, 3-seed orchestration, threshold tuning, bootstrap CIs, confusion matrices,
  training curves, and lesion-overlap analysis are implemented.
- Existing preparation outputs have been preserved; no real model checkpoint was created or overwritten.
- Standalone launcher and diagnostic scripts were removed at the user's request.

## Existing experimental state

No trained ViT-B/16 `best.pt`, `predictions.csv`, `results_per_seed.csv`, or real `results_summary.csv`
exists in `outputs/runs/` or `outputs/`. The existing `train_log.txt` contains only dataset discovery,
preprocessing, duplicate removal, and split generation. It does not contain a completed training or
evaluation run.

The APTOS near-duplicate procedure removed 301 matching-grade duplicates and 838 conflicting-grade
images, leaving 2,523 split images. This split is intentionally preserved and reused on later runs.

## Issues corrected during takeover

- Split files are now validated for required columns, duplicate ids, APTOS membership, grades, and split names.
- External and existing splits now always regenerate `outputs/shared/idrid_manifest.csv`.
- IDRiD segmentation discovery no longer hides errors behind a broad exception in `load_data()`.
- Resume checkpoints now restore NumPy, Python, and CUDA RNG state in addition to PyTorch RNG state.
- Evaluation now reports bootstrap CIs for both APTOS test and IDRiD, not IDRiD only.
- Focused unit tests and reproducible smoke commands were added.

## Methodological and implementation issues to resolve

1. Real 3-seed ViT-B/16 training has not been run.
2. The proposal/README discrepancy for the loss should be resolved: the implementation currently uses smooth
   L1 unless `LOSS=mse`, while one design mention says MSE. Record the final preregistered choice.
3. The near-duplicate threshold should be confirmed by a visual review of `outputs/dup_pairs.png` after the
   duplicate diagnostic is run. Conflicting duplicate groups were fully excluded rather than adjudicated.
4. Threshold tuning uses APTOS validation and is frozen before APTOS test and IDRiD evaluation. This is
   documented, but independent confirmation of its impact is needed.
5. The IDRiD holdout must remain completely untrained and threshold-independent.
6. Report confidence intervals across seeds as well as bootstrap CIs where more than one seed is available.
7. Add a non-ViT or baseline run only if the original proposal requires one; do not report it from smoke data.
8. Confirm the final epoch budget and early-stopping settings with the project collaborator.
9. Add dataset and split checksums or provenance metadata for stronger reproducibility.
10. Run real GPU training and verify checkpoint integrity, prediction counts, metrics, figures, and
    attention/lesion overlap outputs.

## Remaining task checklist

- [ ] Review all near-duplicate thresholds and document the final decision.
- [ ] Freeze and document the final loss, resolution, augmentation, epoch budget, and hyperparameters.
- [ ] Add a data/checksum manifest for APTOS and IDRiD.
- [ ] Add seed/cross-validation analysis across 3 real seeds.
- [ ] Train and save the real ViT-B/16 checkpoints without overwriting prior checkpoints.
- [ ] Verify APTOS validation, test, and IDRiD prediction row counts.
- [ ] Generate per-seed and aggregate result tables and figures.
- [ ] Compute and report bootstrap CIs and seed-level uncertainty.
- [ ] Run attention rollout for all eligible real checkpoints.
- [ ] Verify lesion-overlap measurements against the 81 IDRiD masks.
- [ ] Compare the final implementation against the original written proposal.
- [ ] Add a final methods/results section and reproducible command log.
- [ ] Archive the exact environment/dependency versions and hardware used for real runs.

