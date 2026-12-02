"""Import original-window outer checkpoints and evaluate complete seeds of four baselines."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit

from settings import ROOT, PATHS, FOLDS
import sys

sys.path.insert(0, str(ROOT / "src"))
from arc_model.evaluation.cycle_metrics import cycle_metrics

MODELS = {"arcnet": "ArcNet", "arc1": "Arc-1DCNN", "rwham": "RWHAM", "wavelet": "Wavelet ResNet50"}


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def copy_file(src, dst, expected=None):
    checksum = expected or digest(src)
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
            with src.open("rb") as inp:
                shutil.copyfileobj(inp, tmp)
            tmp.flush()
            if digest(Path(tmp.name)) != checksum:
                raise ValueError(f"Source checksum mismatch: {src}")
            import os

            os.link(tmp.name, dst)
    elif digest(dst) != checksum:
        raise ValueError(f"Changed destination: {dst}")
    return checksum


def paths(archive, ds, model, seed, fold):
    if ds == "self" and model == "arcnet":
        d = (
            archive.parent
            / "supplementary_ablations_20261130/arcnet_nondet_cuda_20261201/runs/fixed_arcnet"
            / f"s{seed}/fold_{fold}"
        )
        return d / "outer", d / "outer_eval/held_predictions.npz"
    if ds == "public" and seed == 0:
        src = (
            "public_hzy_arc_repaired_seed0_20261117_v1"
            if model in ("arcnet", "arc1")
            else "public_seven_hzy_current_seed0_20261116_v1"
        )
        d = archive.parent / src / "runs/public" / model / f"fold_{fold}"
        return d / "outer", d / "test/baseline_control.npz"
    d = archive / "runs" / ds / "original" / model / f"s{seed}/f{fold}/outer"
    return d / "fit", d / "held_predictions.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive",
        type=Path,
        default=PATHS["source_archive"] / "paper_seed012_completion_20261201",
    )
    p.add_argument("--output", type=Path, default=ROOT / "outputs/user_four_baselines")
    args = p.parse_args()
    rows = []
    files = []
    unavailable = []
    for model in MODELS:
        for source in (
            args.archive
            / "code/arc_bench/models/baselines"
            / {"arc1": "arc1dcnn", "wavelet": "wavelet_resnet50"}.get(model, model)
        ).glob("*.py"):
            target = PATHS["baseline_engine"] / source.relative_to(args.archive / "code")
            if digest(source) != digest(target):
                raise ValueError(f"Model code mismatch: {source}")
        for ds, folds in FOLDS.items():
            data = args.archive / "data" / ds / "original" / model
            y = np.load(data / "labels.npy")
            groups = np.load(data / "groups.npy")
            for seed in range(3):
                scores = np.full(len(y), np.nan)
                base = Path(ds) / "original" / model / f"s{seed}"
                for f in range(folds):
                    fit, pred = paths(args.archive, ds, model, seed, f)
                    if not pred.exists():
                        continue
                    receipt = fit / "COMPLETE.json"
                    hashes = json.loads(receipt.read_text())["files"] if receipt.exists() else {}
                    dest = args.output / base / f"f{f}/outer"
                    weights = fit / (
                        "model.keras" if model in ("arcnet", "wavelet") else "model.pt"
                    )
                    for src in [
                        weights,
                        *(fit.glob("preprocessing.npz")),
                        *(fit.glob("COMPLETE.json")),
                        pred,
                    ]:
                        out = dest / ("held_predictions.npz" if src == pred else "fit/" + src.name)
                        h = copy_file(src, out, hashes.get(src.name))
                        files.append((str(src), str(out.relative_to(args.output)), h))
                    with np.load(pred) as z, np.load(data / f"roles_f{f}.npz") as roles:
                        ids = z["indices"]
                        np.testing.assert_array_equal(ids, roles["outer_test"])
                        np.testing.assert_array_equal(z["labels"], y[ids])
                        if np.isfinite(scores[ids]).any():
                            raise ValueError("Overlapping held folds")
                        scores[ids] = (
                            z["probability"]
                            if "probability" in z
                            else expit(z["margin"].astype(float))
                        )
                if not np.isfinite(scores).all():
                    continue
                result = args.archive / "results" / base
                arms = {"original": scores}
                if (result / "COMPLETE.json").exists():
                    meta = json.loads((result / "COMPLETE.json").read_text())
                    out = args.output / base / "oof_scores.npz"
                    h = copy_file(result / out.name, out, meta["artifacts"][out.name])
                    files.append((str(result / out.name), str(out.relative_to(args.output)), h))
                    with np.load(out) as z:
                        np.testing.assert_array_equal(y, z["labels"])
                        np.testing.assert_allclose(scores, z["raw"], atol=1e-7, rtol=1e-7)
                        arms["corrected"] = z["corrected"]
                    for name, expected in meta["artifacts"].items():
                        if name == out.name:
                            continue
                        try:
                            (result / name).stat()
                        except (PermissionError, FileNotFoundError) as error:
                            unavailable.append((str(result / name), type(error).__name__, expected))
                            continue
                        local = args.output / base / "heads" / name
                        h = copy_file(result / name, local, expected)
                        files.append((str(result / name), str(local.relative_to(args.output)), h))
                    for f in range(folds):
                        with np.load(data / f"roles_f{f}.npz") as roles:
                            ids = roles["outer_test"]
                        local = args.output / base / f"f{f}/corrected/held_predictions.npz"
                        local.parent.mkdir(parents=True, exist_ok=True)
                        with tempfile.NamedTemporaryFile(dir=local.parent, delete=False) as tmp:
                            np.savez_compressed(
                                tmp, indices=ids, labels=y[ids], probability=arms["corrected"][ids]
                            )
                        Path(tmp.name).replace(local)
                for arm, prob in arms.items():
                    for threshold in (0.5, 0.8):
                        score = cycle_metrics(y, prob, groups, threshold)
                        rows.append(
                            dict(
                                dataset=ds,
                                model=model,
                                seed=seed,
                                arm=arm,
                                threshold=threshold,
                                **score,
                            )
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "metrics.csv", index=False)
    pd.DataFrame(files, columns=["source", "local", "sha256"]).to_csv(
        args.output / "files.csv", index=False
    )
    pd.DataFrame(unavailable, columns=["source", "reason", "expected_sha256"]).to_csv(
        args.output / "unavailable_heads.csv", index=False
    )
    print(frame.groupby(["dataset", "model", "arm"]).seed.nunique())


if __name__ == "__main__":
    main()
