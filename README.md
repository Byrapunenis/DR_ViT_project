# Cross-dataset DR grading: EfficientNet-B3 (Mathew) vs ViT-B/16 (Saketh)

One shared codebase for both proposals: train on APTOS 2019, then test on IDRiD with **no retraining and no threshold tuning on IDRiD**.

## 1. Unified protocol: identical for every model

| Item | Shared setting | Where |
|---|---|---|
| Training data | APTOS 2019, 3,662 images, 70/15/15 train/val/test, stratified by grade, **one fixed split** (`splits/aptos_splits.csv`, seed 2019) | `dr/splits.py` |
| Near-duplicates | perceptual hash (pHash, Hamming ≤ 1); **kept, grouped**, a group never crosses subsets | `dr/splits.py` |
| Unseen test | IDRiD, all 516 grading images; also reported on the official 103-image test set | `dr/data.py` |
| Preprocessing | crop to circular retina → square → resize → Graham (4·img − 4·Gauss(σ=r/30) + 128, inner 90%) | `dr/preprocess.py` |
| Output / loss | 1 linear unit, smooth L1; 4 thresholds tuned for val QWK (APTOS val only) | `dr/models.py`, `dr/thresholds.py` |
| Class imbalance | **weighted sampler**, P(image) ∝ 1/√(grade frequency) | `dr/data.py` |
| Budget | max **30 epochs**, batch 16, 1-epoch linear warmup → cosine, gradient clipping at norm 1.0, early stop after 5 epochs w/o val-QWK gain | `dr/config.py` |
| Seeds | 3 (0, 1, 2) per fine-tuned model; report **mean ± std** | `dr/aggregate.py` |
| Primary metric | QWK, κ = 1 − ΣwᵢⱼOᵢⱼ / ΣwᵢⱼEᵢⱼ, wᵢⱼ = (i−j)²/(K−1)² | `dr/metrics.py` |
| Secondary metrics | accuracy, per-class recall, confusion matrix, AUC referable DR (grades 2–4 vs 0–1) | `dr/metrics.py` |
| Robustness | generalisation gap = QWK(APTOS test) − QWK(IDRiD) | `dr/evaluate.py` |
| ROC curves | referable-DR ROC per set, saved per run and plotted (mean ± std over seeds) | `dr/evaluate.py`, `dr/figures.py` |
| Paired comparisons | same-seed differences A − B (QWK, accuracy, AUC, gap); paired bootstrap 95% CI on the same resampled images | `dr/compare.py` |
| Uncertainty | percentile bootstrap 95% CI (2,000 resamples) on IDRiD (all 516 and official test) | `dr/metrics.py` |
| Classical baselines | frozen ImageNet ResNet-50 → StandardScaler → PCA(128) → multinomial LR / linear SVM / kNN | `dr/baselines.py` |
| Explainability | Grad-CAM (CNNs, final conv block) / attention rollout (ViTs, 12 layers, 14×14) | `dr/explain.py` |
| Lesion overlap | common 512×512 grid, union of MA/HE/EX/SE masks, 81 IDRiD Part A images: top-5% share, mass on lesions, enrichment (mass ÷ lesion area share), patch AUC (16-px patches), pointing hit, chance level | `dr/explain.py` |

### Model-specific settings (each as in its own proposal)

| | EfficientNet-B3 | ResNet-50 | ViT-B/16 | DeiT-S (fallback) |
|---|---|---|---|---|
| timm weights | `efficientnet_b3.ra2_in1k` | `resnet50.tv_in1k` | `vit_base_patch16_224.augreg_in21k` | `deit_small_patch16_224.fb_in1k` |
| Input | 384 | 384 | 224 | 224 |
| LR (backbone / head) | 1e-4 / 1e-3 | 1e-4 / 1e-3 | 3e-5 / 3e-5 | 3e-5 / 3e-5 |
| Weight decay | 0.01 | 0.01 | 0.05 | 0.05 |
| Extra regularisation | — | — | stochastic depth 0.1, RandAugment(2, 9) | same |
| Ablations | no-Graham; softmax head | — | — | — |

## 2. Inconsistencies found between the proposals, and how they were resolved

| # | Mathew's text | Saketh's text | Resolution |
|---|---|---|---|
| 1 | imbalance via weighted **sampling** | weighting the **loss**, "matching the EfficientNet-B3 setup" | **Sampler** for both → Saketh §3.2 should say "sample each image with weight ∝ inverse √ frequency" |
| 2 | near-duplicates grouped so copies don't straddle splits | near-duplicates **removed** | **Grouped, all 3,662 kept** → Saketh §4.1 "removed before splitting" → "grouped so copies stay in one subset" |
| 3 | batch 16, 1-epoch warmup, patience 5, no epoch count | none given | both: 30 epochs max, batch 16, 1-epoch warmup, patience 5 (add to Saketh §3.2, add "30 epochs" to both) |
| 4 | reports IDRiD official test set too | not mentioned | both report all-516 **and** official-103 |
| 5 | seeds; mean ± std not stated | mean ± std | both report mean ± std |
| 6 | "share of strongest activation inside lesions" | "overlap between masks and highlighted regions" | one shared set of metrics (table above) |
| 7 | — | "no threshold tuning on IDRiD" | applies to both (code never sees IDRiD before evaluation) |

Also worth fixing in Mathew's paper: ref [4] (Fang, Kornblith & Schmidt 2023) is cited for the APTOS winning score of 0.936; check that this is the right source.

### Near-duplicate threshold (important)

With union-find, a loose pHash threshold chains *different* images together through intermediate neighbours:

| Hamming ≤ | images in duplicate groups | largest group |
|---|---|---|
| 0–1 | 295 (143 groups) | 4 |
| 2–3 | 581 | 27 |
| 4 | 1,414 | 187 (173 of them grade 0) |
| 6 | 2,362 | **1,589** |

≤ 1 keeps the true duplicates and stops the chaining. (An earlier pipeline used ≤ 6 and *removed* duplicates, which dropped ~1,100 APTOS images.)

### Defaults I picked where neither proposal specifies (change in `dr/config.py`)

- Grade thresholds: coordinate-ascent search (step 0.01) starting from [0.5, 1.5, 2.5, 3.5]; re-tuned on validation each epoch; the thresholds from the best epoch are saved with the checkpoint.
- ViT head LR = backbone LR (the proposal gives a single LR).
- No weight decay on biases/norm layers.
- Augmentation magnitudes: rotation ±180°, scale 0.9–1.1, brightness/contrast ±0.2, flips H+V.
- Classical baselines: hyper-parameters (C, k) chosen by val QWK; linear SVM = `LinearSVC` (liblinear; libsvm did not converge in 30+ min) with Platt-scaled probabilities via 5-fold `CalibratedClassifierCV` (for the AUC).
- Softmax ablation: AUC score = P(grade ≥ 2); Grad-CAM target = predicted-class logit.
- Grad-CAM layer: EfficientNet `bn2` (1536-ch output of conv_head), ResNet `layer4`.
- DeiT-S is run only if ViT-B/16 overfits substantially (judge from `history.csv`).

## 3. Running it

All code and settings are Python. Settings live in **`dr/config.py`**: `BASE` holds the shared protocol and `EXPERIMENTS` holds the per-model differences. Any setting can be overridden from the command line with `--set key=value`.

Local CUDA environment (kept outside OneDrive): `C:\Users\saket\.venvs\dr_vit` (torch 2.14.1 + CUDA 12.6). GPU settings measured on the RTX 4070 are in `dr/hardware.py`: fp16, cuDNN autotuning off, 6/3 loader workers.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest -q                        # protocol unit tests

python -m dr.pipeline prepare              # index -> 3 preprocessed caches -> shared split (once)
python -m dr.pipeline run vit_b16          # ViT-B/16 x 3 seeds: train -> evaluate -> explain
python -m dr.pipeline run all              # all 5 fine-tuned configs x 3 seeds (--include-deit adds DeiT-S)
python -m dr.pipeline baselines            # classical baselines
python -m dr.pipeline report               # results/summary.md, paired comparisons, figures
python -m dr.pipeline everything           # run all + baselines + report

# IU Research Computing (one GPU job per model x seed, plus baselines)
python -m dr.pipeline slurm all --account <allocation> --setup "module load python/gpu && source .venv/bin/activate" \
    --set paths.aptos_root=/N/.../aptos paths.idrid_root=/N/.../idrid paths.index_dir=/N/.../derived/index paths.cache_dir=/N/.../derived/cache
```

Single steps: `python -m dr.train --config vit_b16 --seed 0`, `python -m dr.evaluate --run runs/vit_b16/seed0`, `python -m dr.explain --run runs/vit_b16/seed0`.

Experiment names: `effnet_b3`, `resnet50`, `effnet_b3_no_graham`, `effnet_b3_softmax`, `vit_b16`, `deit_s`, `baselines`.

Smoke test without pretrained downloads: `--set model.pretrained=false train.epochs=1 train.num_workers=0`.

Outputs per run (`runs/<model>/seed<k>/`): `best.pt`, `config.json`, `thresholds.json`, `history.csv`, `metrics.json`, `preds_<set>.csv`, `roc_<set>.csv`, `explain/` (overlays, `lesion_overlap.csv`, worst-graded IDRiD maps).
Study-level outputs (`results/`): `summary.md`, `summary.csv`, `per_run.csv`, `paired_comparisons_*.csv`, `lesion_overlap_*.csv`, `figures/` (ROC, confusion matrices, training curves).
