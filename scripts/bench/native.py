# ruff: noqa: E402
"""Train one native ablation fold with its matching inner-fold calibration."""

import fcntl
import functools
import json
import sys

import numpy as np
import pandas as pd
import torch
import yaml

from settings import PATHS, ROOT

OUT = PATHS["output"] / "native"
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase_hierarchy_20261105 as outer
import run_folded_calibration_20261105 as inner
from arc_model.implementations.dynamic_state_net import native_dynamic_summary
from variants import make_model

CH6 = PATHS["self_native"]
CACHE = PATHS["self_frontends"]
PUBLIC = PATHS["public_native"]
cfg = yaml.safe_load(outer.CFG.read_text())
fronts = {"fixed": "fixed20", "sogi": "sogi"}


def frontend(arm):
    return fronts.get(arm.split("_rep")[0], "realtime")


@functools.lru_cache(maxsize=2)
def inputs(ds, front):
    if ds == "public":
        t = pd.read_csv(PUBLIC / "cycles.csv")
        return (
            t,
            np.load(PUBLIC / "keep.npy"),
            np.load(PUBLIC / f"{front}_raw.npy", mmap_mode="r")[:, :, :5],
            np.load(PUBLIC / f"{front}_mask.npy"),
        )
    t = pd.read_csv(CH6 / "cycles.csv")
    if front == "realtime":
        x = np.load(CH6 / "cnn_snn_2m_control.npy", mmap_mode="r")
        mask = np.ones(x.shape[:2], np.float32)
    else:
        loc = CACHE / ("self462_fixed_20ms" if front == "fixed20" else "self462_sogi_pll")
        assert t.equals(pd.read_csv(loc / "cycles.csv"))
        x, mask = [np.load(loc / n, mmap_mode="r") for n in ("x.npy", "mask.npy")]
    return t, np.arange(len(t)), x, mask


def roles(ds, f):
    if ds == "public":
        with np.load(PUBLIC / f"roles_f{f}.npz") as z:
            return z["outer_train"], z["test"]
    folds = inputs(ds, "realtime")[0].fold.values
    return np.flatnonzero(folds != f), np.flatnonzero(folds == f)


def ensure_summary(ds, front):
    folder = OUT / "summary" / front
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / f"{ds}_dynamic36.npy"
    with (folder / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = dict(
            frontend=front,
            config=cfg,
            paths={k: str(PATHS[k]) for k in ("self_native", "self_frontends", "public_native")},
        )
        receipt = folder / "protocol.json"
        if receipt.exists() and json.loads(receipt.read_text()) != protocol:
            raise ValueError("Input profile changed. Choose a new output directory.")
        outer.save(receipt, protocol)
        if not dst.exists():
            _, _, x, m = inputs(ds, front)
            data = np.empty((len(x), 36), np.float32)
            for i in range(0, len(x), 512):
                sl = slice(i, i + 512)
                data[sl] = native_dynamic_summary(
                    torch.from_numpy(np.array(x[sl])), torch.from_numpy(np.array(m[sl]))
                ).numpy()
            assert np.isfinite(data).all()
            with dst.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, data)
            dst.with_suffix(".tmp").replace(dst)
    return dst


def run(ds, arm, seed, fold):
    front = frontend(arm)
    summary = ensure_summary(ds, front)
    base = OUT / "runs" / ds / arm
    base.mkdir(exist_ok=True, parents=True)
    target = base / f"s{seed}_f{fold}"
    outer.OUT = summary.parent
    outer.destination = lambda j: target / "outer"
    inner.destination = lambda j: target / "calibration"
    inner.parent_folder = outer.destination
    inner.DYNAMIC = summary.parent
    outer.host_data = inner.host_data = lambda name: inputs(ds, front)
    outer.roles = inner.roles = roles
    outer.make_model = lambda _: make_model(arm)
    # Inner trainer and fold replay import their network factory locally.
    import arc_model.implementations.dynamic_state_net as model_module

    model_module.DynamicStateNet = lambda _: make_model(arm)
    nd = "_rep" in arm
    torch.backends.cuda.matmul.allow_tf32 = nd
    torch.backends.cudnn.allow_tf32 = nd
    torch.backends.cudnn.deterministic = not nd
    torch.backends.cudnn.benchmark = nd
    job = dict(dataset=ds, arm="gain_phase", fold=fold, seed=seed)
    with (base / f"s{seed}_f{fold}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Job already running: {target}")
        if (target / "DONE.json").exists():
            return
        outer.run_job(job, cfg)
        inner.run_job(job, cfg)
        result = json.loads((target / "outer/COMPLETE.json").read_text())
        outer.save(
            target / "DONE.json",
            dict(
                arm=arm,
                params=result["parameters"],
                dataset=ds,
                fold=fold,
                seed=seed,
                nondeterministic_tf32=nd,
            ),
        )


if __name__ == "__main__":
    ds, arm, seed, fold = sys.argv[1:]
    torch.set_num_threads(2)
    table, _, _, _ = inputs(ds, frontend(arm))
    tr, te = roles(ds, int(fold))
    for col in ("condition_key", "record_id"):
        if set(table.iloc[tr][col]) & set(table.iloc[te][col]):
            raise ValueError(f"Fold leakage in {col}")
    run(ds, arm, int(seed), int(fold))
