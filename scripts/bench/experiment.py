"""Batch runner for the manuscript models. Run from any directory."""

import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import subprocess

from settings import BASELINES, NATIVE, FOLDS, PATHS, ROOT

HERE = Path(__file__).resolve().parent


def train(dataset, model, seed, fold, gpu, stages):
    native = model in NATIVE
    engine = "native" if native else ("tf" if model in ("arcnet", "wavelet") else "torch")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONHASHSEED=str(seed),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        KERAS_BACKEND="tensorflow",
        TF_ENABLE_ONEDNN_OPTS="0",
        CUDNN_DETERMINISTIC="1",
        ARC_RUNTIME_CONFIG=str(PATHS["baseline_runtime"]),
        PYTHONPATH=os.pathsep.join(map(str, [ROOT / "src", PATHS["baseline_engine"]])),
    )
    if "portable_arrays" in PATHS:
        env["ARC_PORTABLE_ARRAYS"] = str(PATHS["portable_arrays"])
    folder = PATHS["output"] / "logs" / dataset / model / f"s{seed}_f{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in ["calibrated"] if native else stages:
            args = (
                ["native.py", dataset, model, seed, fold]
                if native
                else ["baseline.py", dataset, "original", model, seed, fold, stage]
            )
            stage_engine = "torch" if stage == "corrected" else engine
            cmd = [str(PATHS[f"python_{stage_engine}"]), "-u", str(HERE / args[0]), *map(str, args[1:])]
            log = folder / f"{stage}.log"
            print(f"{dataset} {model} seed={seed} fold={fold} {stage} → {log}", flush=True)
            with log.open("a") as stream:
                subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["list", "plan", "audit", "run", "evaluate"])
    p.add_argument("--models", nargs="+", choices=(*NATIVE, *BASELINES, "all"), default=["full"])
    p.add_argument("--datasets", nargs="+", choices=FOLDS, default=list(FOLDS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--folds", nargs="+", type=int)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument(
        "--stages", nargs="+", choices=["outer", "inner_0", "inner_1"], default=["outer"]
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument(
        "--runs-root", type=Path, help="Evaluate an existing native or baseline runs directory"
    )
    p.add_argument(
        "--corrected",
        action="store_true",
        help="Seven baselines: train both inner folds and fit the gated head, or evaluate corrected predictions",
    )
    p.add_argument("--csv", type=Path, help="Save seed metrics plus a companion mean/SD CSV")
    args = p.parse_args()
    if args.gpu < 0:
        p.error("GPU index must be nonnegative")
    if args.csv and args.action != "evaluate":
        p.error("--csv requires evaluate")
    if args.corrected and (not set(args.models) <= set(BASELINES)):
        p.error("--corrected applies only to explicit baseline models")
    if args.corrected:
        args.stages = ["outer", "inner_0", "inner_1", "corrected"]
    if args.action == "list":
        print("CNN–SNN:", *NATIVE, "\nBaselines:", *BASELINES)
        return
    models = (*NATIVE, *BASELINES) if "all" in args.models else args.models
    if args.action == "evaluate" and args.folds:
        p.error("Evaluation requires all held-out folds")
    if not 0 < args.threshold < 1 or min(args.seeds) < 0:
        p.error("Expected a probability threshold in (0,1) and nonnegative seeds")
    jobs = []
    results = []
    for ds, model in itertools.product(args.datasets, models):
        folds = args.folds or range(FOLDS[ds])
        if any(f not in range(FOLDS[ds]) for f in folds):
            p.error(f"Invalid fold for {ds}")
        if args.action in ("audit", "run"):
            from cohort import load

            y, _, roles = load(ds, model)
            if args.action == "run":
                jobs.extend(itertools.product([ds], [model], args.seeds, folds))
                continue
            print(ds, model, "source rows", len(y), "held-out rows", [len(te) for _, te in roles])
        elif args.action == "evaluate":
            from evaluate import evaluate

            root = args.runs_root or PATHS["output"] / (
                "native/runs" if model in NATIVE else "baseline"
            )
            for seed in args.seeds:
                metrics = evaluate(ds, model, seed, root, args.threshold, args.corrected)
                row = dict(
                    dataset=ds,
                    model=model,
                    seed=seed,
                    corrected=args.corrected,
                    threshold=args.threshold,
                    **metrics,
                )
                results.append(row)
                print(json.dumps(row))
        else:
            jobs.extend(itertools.product([ds], [model], args.seeds, folds))
    if args.csv:
        import pandas as pd

        args.csv.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(results)
        frame.to_csv(args.csv, index=False)
        keys = ["dataset", "model", "corrected", "threshold"]
        measures = ["Accuracy", "BAcc_condition", "BAcc_pooled", "Recall", "FPR", "F1", "ROC_AUC"]
        summary = frame.groupby(keys)[measures].agg(["mean", "std"])
        summary.columns = ["_".join(column) for column in summary.columns]
        summary.to_csv(args.csv.with_name(args.csv.stem + "_summary.csv"))
    for job in jobs:
        if args.action == "plan":
            print(*job)
        else:
            train(*job, args.gpu, args.stages)


if __name__ == "__main__":
    main()
