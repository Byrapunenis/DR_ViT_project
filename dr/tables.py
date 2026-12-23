"""LaTeX (booktabs) + CSV tables for the paper, built from results/ and runs/.

    python -m dr.tables            # writes results/tables/*.tex and *.csv

Tables (file name -> LaTeX label):
  table2_main_comparison  tab:main            APTOS test / full IDRiD QWK + accuracy, gap (incl. baselines)
  table3_grade_counts     tab:counts          grade counts of the APTOS split and IDRiD
  table4_official_test    tab:official        official IDRiD test subset (n=103)
  table6_lesion_overlap   tab:lesion          heatmap-lesion overlap, all models, mean +- SD over seeds
  bootstrap_ci_table      tab:bootstrap_ci    per-seed estimates with 95% percentile bootstrap CIs
  per_class_recall_table  tab:per_class_recall per-grade recall on APTOS test and IDRiD

The APTOS-test CI is computed here from runs/<model>/seed<k>/preds_aptos_test.csv with the same
bootstrap_ci function and seed as evaluate.py uses for IDRiD (evaluate.py only bootstraps IDRiD).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .metrics import bootstrap_ci

MODELS = ["vit_b16", "effnet_b3", "effnet_b3_no_graham", "effnet_b3_softmax", "resnet50"]
NAMES = {
    "vit_b16": "ViT-B/16",
    "effnet_b3": "EfficientNet-B3",
    "effnet_b3_no_graham": "EfficientNet-B3 no Graham",
    "effnet_b3_softmax": "EfficientNet-B3 softmax",
    "resnet50": "ResNet-50",
    "baseline_logreg": "Baseline: logistic regression",  # frozen ResNet-50 features, PCA-128
    "baseline_linear_svm": "Baseline: linear SVM",
    "baseline_knn": "Baseline: $k$NN",
}
BASELINES = ["baseline_logreg", "baseline_linear_svm", "baseline_knn"]
METHOD = {"vit_b16": "attention rollout"}  # all others: Grad-CAM


def pm(values, nd=4) -> str:
    v = np.asarray(values, float)
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{v.mean():.{nd}f} $\\pm$ {v.std(ddof=1):.{nd}f}"


def ci(est, lo, hi, nd=3) -> str:
    return f"{est:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def latex(df: pd.DataFrame, caption: str, label: str, align: str, notes: str = "", wide: bool = False) -> str:
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(df.columns) + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        if row.iloc[0] == "\\midrule":
            lines.append("\\midrule")
            continue
        lines.append(" & ".join(str(x) for x in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines.append(f"\\par\\smallskip\\footnotesize {notes}")
    lines.append(f"\\end{{{env}}}")
    return "\n".join(lines) + "\n"


def write(out: Path, stem: str, display: pd.DataFrame, raw: pd.DataFrame, **kw):
    (out / f"{stem}.tex").write_text(latex(display, **kw), encoding="utf-8")
    raw.to_csv(out / f"{stem}.csv", index=False)


def plain(df: pd.DataFrame) -> pd.DataFrame:
    """CSV copy of a display table: LaTeX markup removed, separator rows dropped."""
    df = df[df.iloc[:, 0] != "\\midrule"].copy()
    return df.apply(lambda c: c.astype(str).str.replace(" $\\pm$ ", " ± ", regex=False)
                    .str.replace("$k$", "k", regex=False))


def main_table(pr: pd.DataFrame, out: Path):
    rows = []
    for m in MODELS + ["\\midrule"] + BASELINES:
        if m == "\\midrule":
            rows.append(["\\midrule"] + [""] * 5)
            continue
        d = pr[pr.model == m]
        rows.append([NAMES[m], pm(d["aptos_test/qwk"]), pm(d["aptos_test/accuracy"]),
                     pm(d["idrid_all/qwk"]), pm(d["idrid_all/accuracy"]), pm(d["gap_qwk"])])
    df = pd.DataFrame(rows, columns=["Model", "APTOS QWK", "APTOS Acc.", "IDRiD QWK", "IDRiD Acc.", "Gap"])
    write(out, "table2_main_comparison", df, plain(df), align="lccccc", label="tab:main",
          caption="Main model comparison, mean $\\pm$ sample SD across three seeds "
                  "(baselines: frozen ImageNet ResNet-50 features, PCA to 128, one deterministic run). APTOS is the held-out test split ($n=550$); "
                  "IDRiD is all 516 graded images. Gap is APTOS test QWK minus IDRiD QWK.")


def counts_table(cfg: dict, out: Path):
    from .data import load_split_frames
    frames = load_split_frames(cfg)
    cols = {"Train": frames["aptos_train"], "Val.": frames["aptos_val"], "Test": frames["aptos_test"],
            "IDRiD": frames["idrid_all"], "Official": frames["idrid_official_test"]}
    rows = []
    for g in range(5):
        rows.append([str(g)] + [int((f.grade == g).sum()) for f in cols.values()])
    rows.append(["Total"] + [len(f) for f in cols.values()])
    df = pd.DataFrame(rows, columns=["Grade"] + list(cols))
    write(out, "table3_grade_counts", df, df, align="lrrrrr", label="tab:counts",
          caption="Grade counts. APTOS (all 3{,}662 images kept) is split 70/15/15 with near-duplicate "
                  "groups (pHash Hamming $\\le 1$) kept inside one subset; IDRiD is used only for testing "
                  "(all 516 graded images, and the official 103-image test subset).")


def official_table(pr: pd.DataFrame, out: Path):
    rows = []
    for m in MODELS + ["\\midrule"] + BASELINES:
        if m == "\\midrule":
            rows.append(["\\midrule", "", "", ""])
            continue
        d = pr[pr.model == m]
        rows.append([NAMES[m], pm(d["idrid_official_test/qwk"]), pm(d["idrid_official_test/accuracy"]),
                     pm(d["idrid_official_test/auc_referable"])])
    df = pd.DataFrame(rows, columns=["Model", "QWK", "Accuracy", "AUC"])
    write(out, "table4_official_test", df, plain(df), align="lccc", label="tab:official",
          caption="Official IDRiD test subset ($n=103$), mean $\\pm$ sample SD across three seeds. "
                  "AUC is for referable DR (grade $\\ge 2$).")


def lesion_table(lo: pd.DataFrame, out: Path):
    chance = lo.chance_share.mean()
    metrics = [("top_share_in_lesion", "Top-5\\% share in lesions"), ("mass_on_lesion", "Mass on lesions"), ("enrichment", "Enrichment"),
               ("patch_auc", "Patch AUC"), ("pointing_hit", "Pointing hit")]
    rows, raw = [], []
    for m in MODELS:
        d = lo[lo.model == m]
        rows.append([NAMES[m], METHOD.get(m, "Grad-CAM")] + [pm(d[c], 3) for c, _ in metrics])
        raw.append([NAMES[m], METHOD.get(m, "Grad-CAM")] +
                   [f"{d[c].mean():.4f} ± {d[c].std(ddof=1):.4f}" for c, _ in metrics])
    cols = ["Model", "Map"] + [n for _, n in metrics]
    df = pd.DataFrame(rows, columns=cols)
    raw = pd.DataFrame(raw, columns=["Model", "Map"] + [n.replace("\\%", "%") for _, n in metrics])
    write(out, "table6_lesion_overlap", df, raw, align="llccccc", label="tab:lesion", wide=True,
          caption="Heatmap--lesion overlap on the 81 IDRiD segmentation images (lesions = union of "
                  f"MA, HE, EX, SE masks). Per-image means, then mean $\\pm$ sample SD across three seeds. "
                  f"Lesions cover {100 * chance:.1f}\\% of the retina (the chance share of a uniform map); enrichment is mass on lesions divided "
                  f"by chance (1 = no better than uniform); patch AUC uses 16-px patches (0.5 = chance).")


def bootstrap_table(pr: pd.DataFrame, cfg: dict, runs: Path, out: Path):
    ecfg = cfg["eval"]
    rows, raw = [], []
    for m in MODELS:
        for _, r in pr[pr.model == m].sort_values("seed").iterrows():
            seed = int(r.seed)
            p = pd.read_csv(runs / m / f"seed{seed}" / "preds_aptos_test.csv")
            a = bootstrap_ci(p.grade, p.pred, p.referable_score, ecfg["bootstrap_resamples"],
                             ecfg["ci_level"], ecfg["num_grades"], ecfg["referable_min_grade"], seed)
            cells = [ci(r["aptos_test/qwk"], *a["qwk"])]
            for c in ["qwk", "accuracy", "auc_referable"]:
                cells.append(ci(r[f"idrid_all/{c}"], r[f"idrid_all/{c}_ci_lo"], r[f"idrid_all/{c}_ci_hi"]))
            rows.append([NAMES[m], seed] + cells)
            raw.append([m, seed, r["aptos_test/qwk"], *a["qwk"]] +
                       sum([[r[f"idrid_all/{c}"], r[f"idrid_all/{c}_ci_lo"], r[f"idrid_all/{c}_ci_hi"]]
                            for c in ["qwk", "accuracy", "auc_referable"]], []))
    df = pd.DataFrame(rows, columns=["Model", "Seed", "APTOS QWK", "IDRiD QWK", "IDRiD Acc.", "IDRiD AUC"])
    rawcols = ["model", "seed", "aptos_qwk", "aptos_qwk_lo", "aptos_qwk_hi"] + \
        [f"idrid_{c}{s}" for c in ["qwk", "accuracy", "auc"] for s in ["", "_lo", "_hi"]]
    write(out, "bootstrap_ci_table", df, pd.DataFrame(raw, columns=rawcols), align="llcccc",
          label="tab:bootstrap_ci",
          caption=f"Per-seed point estimates with percentile bootstrap 95\\% confidence intervals "
                  f"({ecfg['bootstrap_resamples']} image-level resamples).")


def recall_table(pr: pd.DataFrame, out: Path):
    rows = []
    for m in MODELS:
        d = pr[pr.model == m]
        for ds, label in [("aptos_test", "APTOS test"), ("idrid_all", "IDRiD")]:
            rows.append([NAMES[m], label] + [pm(d[f"{ds}/recall_{g}"], 3) for g in range(5)])
    df = pd.DataFrame(rows, columns=["Model", "Dataset", "G0", "G1", "G2", "G3", "G4"])
    write(out, "per_class_recall_table", df, plain(df), align="llccccc", label="tab:per_class_recall",
          caption="Per-grade recall, mean $\\pm$ sample SD across three seeds.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    res, runs = Path(args.results), Path(args.runs)
    out = res / "tables"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("effnet_b3")
    pr = pd.read_csv(res / "per_run.csv")
    lo = pd.read_csv(res / "lesion_overlap_per_run.csv")
    main_table(pr, out)
    counts_table(cfg, out)
    official_table(pr, out)
    lesion_table(lo, out)
    bootstrap_table(pr, cfg, runs, out)
    recall_table(pr, out)
    print(f"wrote {len(list(out.glob('*.tex')))} tables to {out}")


if __name__ == "__main__":
    main()
