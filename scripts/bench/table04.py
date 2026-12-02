"""Retrain and evaluate the independent six-arm Table 04 protocol."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import time
import numpy as np

from settings import PATHS, ROOT
from cohort import load

TABLE3_SRC = ROOT / "src"
sys.path.insert(0, str(TABLE3_SRC))

SEEDS = (0, 1, 2)
ALL_EXPS = (
    "rcr_pll",
    "fixed_20ms",
    "no_36d",
    "avgpool",
    "true_single_cycle_no_history",
    "sogi_pll",
)


def batches(ids, size: int):
    import torch

    parts = list(ids.split(size))
    if len(parts) > 1 and len(parts[-1]) == 1:
        parts[-2] = torch.cat(parts[-2:])
        parts.pop()
    return parts


def summary_statistics(summary: np.ndarray, tr: np.ndarray):
    mean = np.zeros(36, dtype=np.float32)
    std = np.ones(36, dtype=np.float32)
    for lag in range(4):
        valid = tr[summary[tr, 32 + lag] > 0.5]
        cols = slice(8 * lag, 8 * (lag + 1))
        if len(valid):
            mean[cols] = summary[valid, cols].mean(0, dtype=np.float64)
            std[cols] = np.maximum(summary[valid, cols].std(0, dtype=np.float64), 1e-6)
    return mean, std


def inner_roles(train: np.ndarray, groups: np.ndarray, fold: int):
    keys = np.unique(groups[train])
    order = np.random.default_rng(205110 + fold).permutation(keys)
    output = []
    for i in range(2):
        selected = set(order[i::2].tolist())
        val = train[np.isin(groups[train], list(selected))]
        tr = np.setdiff1d(train, val)
        assert not (set(groups[tr]) & set(groups[val]))
        output.append((tr, val))
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in output])), train)
    return output


ARMS = {
    "rcr_pll": "full",
    "fixed_20ms": "fixed",
    "sogi_pll": "sogi",
    "no_36d": "no_summary",
    "true_single_cycle_no_history": "single",
    "avgpool": "avgpool",
}


def load_dataset(dataset, exp):
    from native import ensure_summary, inputs, roles

    front = {"fixed_20ms": "fixed20", "sogi_pll": "sogi"}.get(exp, "realtime")
    table, keep, x, mask = inputs(dataset, front if dataset == "self" else "realtime")
    splits = [roles(dataset, f) for f in range(5 if dataset == "public" else 4)]
    groups = table.condition_key.to_numpy(dtype=str)
    y = table.label.to_numpy(dtype=np.int64)
    if dataset == "public":
        splits = [(np.searchsorted(keep, tr), np.searchsorted(keep, te)) for tr, te in splits]
        y, groups = y[keep], groups[keep]
        if front != "realtime":
            with np.load(
                PATHS["table04_public"] / f"public13_{exp}_hzy_summary.npz", allow_pickle=True
            ) as z:
                np.testing.assert_array_equal(z["y"], y)
                np.testing.assert_array_equal(z["groups"].astype(str), groups)
                for f, (_, te) in enumerate(splits):
                    np.testing.assert_array_equal(np.flatnonzero(z["folds"] == f), te)
                return z["x"], z["mask"], z["summary"], y, groups, splits
        return x[keep], mask[keep], np.load(ensure_summary(dataset, front))[keep], y, groups, splits
    return x, mask, np.load(ensure_summary(dataset, front), mmap_mode="r"), y, groups, splits


def train_and_predict_one(
    x, mask, summary, y, groups, tr, te, exp: str, fit_seed: int, device, epochs: int = 50
):
    import torch
    from torch.nn import functional as F

    from arc_model.implementations.phase_hierarchy_net.augmentation import augment_standardized
    from arc_model.implementations.phase_event_snn.data import (
        condition_class_weights,
        training_statistics,
    )

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(fit_seed)
    torch.cuda.manual_seed_all(fit_seed)

    x_tr_np = np.array(x[tr], dtype=np.float32, copy=True)
    m_tr_np = np.array(mask[tr], dtype=np.float32, copy=True)
    s_tr_np = np.array(summary[tr], dtype=np.float32, copy=True)

    mean5, std5 = training_statistics(x_tr_np, np.arange(len(tr), dtype=np.int64))
    mean36, std36 = summary_statistics(s_tr_np, np.arange(len(tr), dtype=np.int64))

    # CRITICAL: condition_class_weights returns full-dataset-length array; slice by [tr]!
    w_full = condition_class_weights(y, groups, tr)
    w_tr_np = w_full[tr]
    assert len(w_tr_np) == len(tr), f"Weight shape mismatch: {len(w_tr_np)} != {len(tr)}"
    assert abs(float(w_tr_np.mean()) - 1.0) < 1e-3, (
        f"Unexpected train weight mean: {w_tr_np.mean()}"
    )

    w_tr = torch.as_tensor(w_tr_np, dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(y[tr], dtype=torch.float32, device=device)

    x_tr_std = (x_tr_np - mean5[None, None, :, None]) / std5[None, None, :, None]
    del x_tr_np
    x_tr = torch.as_tensor(x_tr_std, dtype=torch.float32, device=device)
    m_tr = torch.as_tensor(m_tr_np, dtype=torch.float32, device=device)
    s_tr = torch.as_tensor(s_tr_np, dtype=torch.float32, device=device)
    del x_tr_std, m_tr_np, s_tr_np

    from variants import make_model

    model = make_model(ARMS[exp]).to(device)
    model.set_statistics(mean5, std5, mean36, std36)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
    gen = torch.Generator(device=device).manual_seed(fit_seed + 90000)
    auggen = torch.Generator(device=device).manual_seed(fit_seed + 191105)
    m_t = torch.as_tensor(mean5, device=device)
    s_t = torch.as_tensor(std5, device=device)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=gen, device=device)
        for batch in batches(perm, 512):
            opt.zero_grad(set_to_none=True)
            bx = augment_standardized(x_tr[batch], m_t, s_t, auggen)
            logits, activity = model(bx, m_tr[batch], return_activity=True, summary=s_tr[batch])
            loss = (
                F.binary_cross_entropy_with_logits(logits, y_tr[batch], reduction="none")
                * w_tr[batch]
            ).mean() + 0.001 * activity
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

    del x_tr, m_tr, s_tr, y_tr, w_tr
    gc.collect()
    torch.cuda.empty_cache()

    model.eval()
    preds = []
    bs_eval = 2048
    with torch.inference_mode():
        for i in range(0, len(te), bs_eval):
            idx = te[i : i + bs_eval]
            xb = np.array(x[idx], dtype=np.float32, copy=True)
            mb = np.array(mask[idx], dtype=np.float32, copy=True)
            sb = np.array(summary[idx], dtype=np.float32, copy=True)
            xb = (xb - mean5[None, None, :, None]) / std5[None, None, :, None]
            logits = model(
                torch.as_tensor(xb, dtype=torch.float32, device=device),
                torch.as_tensor(mb, dtype=torch.float32, device=device),
                summary=torch.as_tensor(sb, dtype=torch.float32, device=device),
            )
            preds.append(logits.cpu().numpy())
    raw_te = np.concatenate(preds).astype(np.float64)
    return raw_te, model


def run_worker(out_dir: Path, dataset: str, exp: str, seed: int, fold: int) -> None:
    import torch

    from arc_model.implementations.folded_calibration import fit_affine, fold_to_readout

    job_dir = out_dir / "runs" / dataset / exp / f"s{seed}" / f"f{fold}"
    done = job_dir / "DONE.json"
    if done.exists():
        return
    job_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "A CUDA device is required for this training protocol"
    device = torch.device("cuda:0")
    t0 = time.perf_counter()

    x, mask, summary, y, groups, splits = load_dataset(dataset, exp)
    tr, te = splits[fold]
    assert not (set(groups[tr]) & set(groups[te])), "Group leakage detected!"

    # 1. Inner 2-fold OOF
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for inner_idx, (inner_tr, inner_val) in enumerate(inner_roles(tr, groups, fold)):
        inner_seed = 100000 + 1000 * seed + 10 * fold + inner_idx
        p_val, _ = train_and_predict_one(
            x, mask, summary, y, groups, inner_tr, inner_val, exp, inner_seed, device, epochs=50
        )
        oof[inner_val] = p_val
    assert np.isfinite(oof[tr]).all() and not np.isfinite(oof[te]).any()

    cal_aff = fit_affine(oof[tr], y[tr], groups[tr])
    assert cal_aff["success"], cal_aff

    # 2. Outer fit
    outer_seed = 1000 * seed + fold
    raw_te, outer_model = train_and_predict_one(
        x, mask, summary, y, groups, tr, te, exp, outer_seed, device, epochs=50
    )
    params = sum(p.numel() for p in outer_model.parameters() if p.requires_grad)

    fold_to_readout(outer_model, cal_aff["scale"], cal_aff["bias"])
    cal_te = cal_aff["scale"] * raw_te + cal_aff["bias"]
    torch.save(outer_model.state_dict(), job_dir / "folded_model.pt")
    np.savez_compressed(job_dir / "inner_oof.npz", indices=tr, labels=y[tr], logits=oof[tr])

    np.savez(
        job_dir / "preds.npz",
        indices=te.astype(np.int64),
        labels=y[te].astype(np.int64),
        raw_logits=raw_te.astype(np.float64),
        folded_affine=cal_te.astype(np.float64),
    )
    done.write_text(
        json.dumps(
            dict(
                status="complete",
                dataset=dataset,
                exp=exp,
                seed=seed,
                fold=fold,
                params=int(params),
                n_test=int(len(te)),
                aff_scale=float(cal_aff["scale"]),
                aff_bias=float(cal_aff["bias"]),
                seconds=round(time.perf_counter() - t0, 2),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[T4-IND] DONE {dataset}/{exp}/s{seed}/f{fold} (params={params}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def summarize(out_dir: Path) -> None:
    from scipy.special import expit

    from arc_model.evaluation.cycle_metrics import cycle_metrics

    summary_rows = []
    csv_rows = []

    for dataset, n_folds in (("public", 5), ("self", 4)):
        for exp in ALL_EXPS:
            _, _, _, expected_y, groups_all, splits = load_dataset(dataset, exp)
            per_seed = []
            params = None
            for seed in SEEDS:
                ys, gs, logits = [], [], []
                for f in range(n_folds):
                    jdir = out_dir / "runs" / dataset / exp / f"s{seed}" / f"f{f}"
                    if params is None:
                        params = json.loads((jdir / "DONE.json").read_text(encoding="utf-8"))[
                            "params"
                        ]
                    z = np.load(jdir / "preds.npz")
                    idx = z["indices"]
                    np.testing.assert_array_equal(idx, splits[f][1])
                    np.testing.assert_array_equal(z["labels"], expected_y[idx])
                    ys.append(z["labels"])
                    gs.append(groups_all[idx])
                    logits.append(z["folded_affine"])
                y_cat = np.concatenate(ys)
                g_cat = np.concatenate(gs)
                l_cat = np.concatenate(logits)
                m = cycle_metrics(y_cat, expit(l_cat), g_cat)
                per_seed.append(
                    dict(
                        seed=seed,
                        n=int(len(y_cat)),
                        acc=float(m["Accuracy"]) * 100.0,
                        bacc=float(m["BAcc_condition"]) * 100.0,
                        rec=float(m["Recall"]) * 100.0,
                        fpr=float(m["FPR"]) * 100.0,
                        f1=float(m["F1"]) * 100.0,
                    )
                )
            rec = dict(
                dataset=dataset, exp=exp, params=params, n=per_seed[0]["n"], per_seed=per_seed
            )
            c_row = dict(dataset=dataset, exp=exp, params=params, n=per_seed[0]["n"])
            for k in ("acc", "bacc", "rec", "fpr", "f1"):
                vals = [s[k] for s in per_seed]
                mu = float(np.mean(vals))
                sd1 = float(np.std(vals, ddof=1))
                rec[f"{k}_mean"] = round(mu, 2)
                rec[f"{k}_std_ddof1"] = round(sd1, 2)
                c_row[f"{k}_mean"] = f"{mu:.2f}"
                c_row[f"{k}_std_ddof1"] = f"{sd1:.2f}"
            summary_rows.append(rec)
            csv_rows.append(c_row)
            print(
                f"[SUMMARY] {dataset:6s} {exp:28s} (p={params}): "
                f"Acc={rec['acc_mean']:.2f}±{rec['acc_std_ddof1']:.2f} "
                f"BAcc={rec['bacc_mean']:.2f}±{rec['bacc_std_ddof1']:.2f} "
                f"Rec={rec['rec_mean']:.2f}±{rec['rec_std_ddof1']:.2f} "
                f"FPR={rec['fpr_mean']:.2f}±{rec['fpr_std_ddof1']:.2f} "
                f"F1={rec['f1_mean']:.2f}±{rec['f1_std_ddof1']:.2f}",
                flush=True,
            )

    (out_dir / "SUMMARY.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "TABLE04_INDEPENDENT.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PATHS["output"] / "table04"))
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--dataset")
    ap.add_argument("--exp")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        summarize(out_dir)
        return

    if args.worker:
        if (
            args.exp not in ALL_EXPS
            or args.dataset not in ("public", "self")
            or args.seed not in SEEDS
            or args.fold not in range(5 if args.dataset == "public" else 4)
        ):
            ap.error("Select a valid --dataset, --exp, --seed and --fold for a worker")
        run_worker(out_dir, args.dataset, args.exp, args.seed, args.fold)
        return

    t0 = time.perf_counter()
    for dataset in ("self", "public"):
        load(dataset, "full")

    jobs = []
    for exp in ALL_EXPS:
        for seed in SEEDS:
            for fold in range(5):
                jobs.append(("public", exp, seed, fold))
    for exp in ALL_EXPS:
        for seed in SEEDS:
            for fold in range(4):
                jobs.append(("self", exp, seed, fold))

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    gpu_q: Queue[str] = Queue()
    for g in gpus:
        gpu_q.put(g)

    def launch(job):
        ds, exp, seed, fold = job
        gpu = gpu_q.get()
        try:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["OMP_NUM_THREADS"] = "4"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--out",
                str(out_dir),
                "--worker",
                "--dataset",
                ds,
                "--exp",
                exp,
                "--seed",
                str(seed),
                "--fold",
                str(fold),
            ]
            subprocess.run(cmd, env=env, check=True)
        finally:
            gpu_q.put(gpu)

    print(f"[T4-IND] Launching {len(jobs)} jobs across GPUs {gpus}...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(launch, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    summarize(out_dir)
    elapsed = round(time.perf_counter() - t0, 2)
    (out_dir / "COMPLETE.json").write_text(
        json.dumps({"status": "complete", "total_jobs": len(jobs), "seconds": elapsed}, indent=2),
        encoding="utf-8",
    )
    print(f"[T4-IND] ALL COMPLETE in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
