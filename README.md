# ViT-B/16 for diabetic retinopathy grading (APTOS 2019 → IDRiD)

Saketh Byrapuneni · CSCI-B365 project with Mathew Maplet

```
DR_ViT_project/
├── vit/                ← one file per stage
│   ├── config.py       settings (epochs, seeds, batch size, loss), folders, GPU detection
│   ├── data.py         finds APTOS and IDRiD in data/
│   ├── preprocess.py   retina crop + Graham normalization, cached at 224 and 384 px
│   ├── splits.py       near-duplicate removal + 70/15/15 stratified split (shared with Mathew)
│   ├── dataset.py      PyTorch dataset, augmentation, data loaders
│   ├── model.py        ViT-B/16 / DeiT-S, weighted smooth L1 loss, optimizer groups, prediction
│   ├── metrics.py      QWK, threshold tuning, accuracy/recall/AUC, bootstrap CIs
│   ├── train.py        training loop with checkpoint/resume over 3 seeds
│   ├── evaluate.py     APTOS vs IDRiD results, generalization gap, confusion matrices, curves
│   └── attention.py    attention rollout maps + overlap with IDRiD lesion masks
├── requirements.txt    ← packages installed in .venv
├── .venv/              ← Python environment (PyTorch with CUDA for the RTX 4070)
├── data/               ← aptos/ (train.csv, train_images/) and idrid/ (B. Disease Grading, A. Segmentation)
└── outputs/            ← created when you run it
```

Defaults are in `vit/config.py`: `EPOCHS` (agree on this with Mathew), `LOSS`, and `SPLITS_CSV`
(set it if Mathew already made a split).

## Outputs

* `outputs/shared/splits.csv`, `outputs/shared/idrid_manifest.csv`: **send these to Mathew**, plus
  `outputs/cache/graham_384/` if he wants the preprocessed 384 px images
* `outputs/runs/<model>_seed<k>/`: `best.pt`, `history.csv`, `thresholds.json`, `predictions.csv`
* `outputs/results_per_seed.csv`, `outputs/results_summary.csv`, `outputs/lesion_overlap_*.csv`
* `outputs/figures/`: confusion matrices, training curves, attention-rollout overlays

## Reinstalling on another computer

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
Data: APTOS 2019 from the Kaggle competition (`train.csv` + `train_images/`) into `data/aptos/`; IDRiD
"B. Disease Grading" and "A. Segmentation" from IEEE DataPort unzipped into `data/idrid/`.

## Status

See `PROJECT_STATUS.md` for the completed-component inventory, methodological issues, and remaining checklist.
