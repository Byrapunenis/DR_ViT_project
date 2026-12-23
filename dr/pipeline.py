"""One entry point for the whole study (replaces shell/Slurm scripts).

    python -m dr.pipeline prepare                       # index -> 3 preprocessed caches -> shared split (once)
    python -m dr.pipeline run vit_b16 --seeds 0 1 2     # train -> evaluate -> explain
    python -m dr.pipeline run all                       # every fine-tuned model x 3 seeds
    python -m dr.pipeline baselines                     # classical baselines
    python -m dr.pipeline report                        # aggregate + paired comparisons + figures
    python -m dr.pipeline everything                    # run all + baselines + report
    python -m dr.pipeline slurm all --account r00000    # IU Research Computing: one GPU job per model x seed

Any extra "--set key=value" overrides are passed to every step (e.g. --set paths.aptos_root=/N/...).
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys

from .config import FINE_TUNED, load_config

CACHE_VARIANTS = [(384, True), (384, False), (224, True)]  # EffNet/ResNet/baselines, no-Graham ablation, ViT


def sh(module: str, *args: str, overrides: list[str]) -> None:
    # -u: unbuffered output, so the log shows each step's progress live
    cmd = [sys.executable, "-u", "-m", module, *args] + (["--set", *overrides] if overrides else [])
    print(">>", " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_dir(name: str, seed: int, overrides: list[str]) -> str:
    cfg = load_config(name, overrides)
    return f"{cfg['paths']['out_dir']}/{name}/seed{seed}"


def prepare(ov):
    sh("dr.data_index", overrides=ov)
    for size, graham in CACHE_VARIANTS:
        sh("dr.preprocess", "--size", str(size), "--graham" if graham else "--no-graham", overrides=ov)
    sh("dr.splits", overrides=ov)


def run_one(name: str, seed: int, ov):
    sh("dr.train", "--config", name, "--seed", str(seed), overrides=ov)
    rd = run_dir(name, seed, ov)
    sh("dr.evaluate", "--run", rd, overrides=[])
    sh("dr.explain", "--run", rd, overrides=[])


def report(ov):
    sh("dr.aggregate", overrides=ov)
    sh("dr.compare", overrides=ov)
    sh("dr.figures", overrides=ov)


def slurm_submit(models, seeds, account, partition, hours, setup, ov):
    def submit(job, cmd, gpu=True, t=hours):
        wrap = f"{setup} && {cmd}" if setup else cmd
        args = ["sbatch", "-J", job, "-A", account, "-p", partition, "--cpus-per-task=8", "--mem=48G",
                f"--time={t}:00:00", "-o", f"logs/{job}-%j.out", "--wrap", wrap]
        if gpu:
            args.insert(-2, "--gpus-per-node=1")
        print(">>", " ".join(shlex.quote(a) for a in args))
        subprocess.run(args, check=True)

    import os
    os.makedirs("logs", exist_ok=True)
    extra = (" " + " ".join(["--set"] + [shlex.quote(o) for o in ov])) if ov else ""
    py = "python -m dr.pipeline"
    for m in models:
        for s in seeds:
            submit(f"dr-{m}-s{s}", f"{py} run {m} --seeds {s}{extra}")
    submit("dr-baselines", f"{py} baselines{extra}", t=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "run", "baselines", "report", "everything", "slurm"])
    ap.add_argument("models", nargs="*", default=["all"], help="experiment names, or 'all'")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--include-deit", action="store_true", help="also run DeiT-S (if ViT-B/16 overfits)")
    ap.add_argument("--account", default=None, help="IU RT allocation (slurm)")
    ap.add_argument("--partition", default="gpu")
    ap.add_argument("--hours", type=int, default=12)
    ap.add_argument("--setup", default="module load python/gpu",
                    help="shell command run before each Slurm job (modules / venv activation)")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    a = ap.parse_args()

    models = FINE_TUNED + (["deit_s"] if a.include_deit else []) if a.models in (["all"], []) else a.models
    seeds = a.seeds or load_config("base")["train"]["seeds"]
    ov = a.overrides

    if a.step == "prepare":
        prepare(ov)
    elif a.step == "run":
        for m in models:
            for s in seeds:
                run_one(m, s, ov)
    elif a.step == "baselines":
        sh("dr.baselines", overrides=ov)
    elif a.step == "report":
        report(ov)
    elif a.step == "everything":
        for m in models:
            for s in seeds:
                run_one(m, s, ov)
        sh("dr.baselines", overrides=ov)
        report(ov)
    elif a.step == "slurm":
        if not a.account:
            ap.error("--account (your IU allocation) is required for slurm")
        slurm_submit(models, seeds, a.account, a.partition, a.hours, a.setup, ov)


if __name__ == "__main__":
    main()
