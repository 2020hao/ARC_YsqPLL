"""Rebuild the independent Table 04 fixed and SOGI inputs in retained anchor order."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from settings import ROOT

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/paper_baselines")]


def sogi_track_5khz(ref_5k: np.ndarray, fs_ref: int = 5000) -> np.ndarray:
    """Causal frequency-adaptive SOGI-PLL at 5 kHz (matches cutting_ablation/sogi_windows.py)."""
    low = ref_5k.astype(np.float64)
    scale = max(float(np.sqrt(np.mean(low * low))), 1e-12)
    low = low / scale
    dt = 1.0 / fs_ref
    gain = float(np.sqrt(2.0))
    zeta = float(1.0 / np.sqrt(2.0))
    wc = 2.0 * np.pi * 10.0
    kp = 2.0 * zeta * wc
    ki = wc * wc
    omega_min, omega_max = 2.0 * np.pi * 45.0, 2.0 * np.pi * 55.0
    theta = np.empty(len(low), dtype=np.float64)
    theta[0] = 0.0
    alpha = beta = integrator = 0.0
    for k in range(len(low) - 1):
        phase = np.arctan2(alpha, -beta)
        error = (phase - theta[k] + np.pi) % (2.0 * np.pi) - np.pi
        integrator = float(
            np.clip(integrator + ki * error * dt, -2.0 * np.pi * 5.0, 2.0 * np.pi * 5.0)
        )
        omega = 2.0 * np.pi * 50.0 + integrator + kp * error
        limited = float(np.clip(omega, omega_min, omega_max))
        theta[k + 1] = theta[k] + limited * dt
        x = low[k]
        da = gain * limited * (x - alpha) - limited * beta
        db = limited * alpha
        amid = alpha + 0.5 * dt * da
        bmid = beta + 0.5 * dt * db
        alpha += dt * (gain * limited * (x - amid) - limited * bmid)
        beta += dt * limited * amid
    return theta


def prepare_public_frontend_cache(ref_name, windows, recordings, cache_path):
    from scipy.signal import butter, firwin, sosfilt, upfirdn
    from arc_bench.data.public_zenodo import FS, load_current
    from arc_model.implementations.dynamic_state_net.summary import native_dynamic_summary
    import torch

    parent = [json.loads(line) for line in windows.read_text().splitlines()]
    by_rec = {}
    for idx, w in enumerate(parent):
        by_rec.setdefault(w["source_group"], []).append((idx, w))

    xs, masks, ys, groups, folds = [], [], [], [], []
    indices = []
    eps = 1e-20
    for fname in sorted(by_rec.keys()):
        raw, _ = load_current(recordings / fname)
        n = len(raw)
        down = FS // 50000  # 20 for 1 MHz
        low = upfirdn(
            firwin(int(FS * 0.0004) + 1, 20000, fs=FS, window=("kaiser", 7.5)), raw, down=down
        )[: (n + down - 1) // down]
        shape = sosfilt(butter(4, 1000, fs=50000, output="sos"), low)
        sh_prefix = np.r_[0.0, np.cumsum(shape)] / 50000.0
        sh_t = np.arange(len(sh_prefix)) / 50000.0
        ref_5k = sosfilt(butter(2, 800, fs=50000, output="sos"), low)[::10]

        hf_prefixes = []
        for band in ((10000, 100000), (100000, 400000)):
            yb = sosfilt(butter(3, band, fs=FS, btype="bandpass", output="sos"), raw)
            hf_prefixes.append(np.r_[0.0, np.cumsum(yb * yb)] / FS)

        # Build cycle list
        entries = []
        if ref_name == "sogi_pll":
            ph = sogi_track_5khz(ref_5k, 5000)
            tx = np.arange(len(ph)) / 5000.0
            turns = (
                np.arange(np.ceil(ph[0] / (2 * np.pi)), np.floor(ph[-1] / (2 * np.pi)) + 1)
                * 2
                * np.pi
            )
            bounds = np.interp(turns, ph, tx)
            for a, b in zip(bounds[:-1], bounds[1:]):
                if not (1.0 / 55.0 <= b - a <= 1.0 / 45.0):
                    continue
                av = min(int(np.searchsorted(tx, b, side="left")), len(tx) - 1)
                grid = np.interp(
                    np.linspace(
                        np.interp(a, tx[: av + 1], ph[: av + 1]),
                        np.interp(b, tx[: av + 1], ph[: av + 1]),
                        65,
                    ),
                    ph[: av + 1],
                    tx[: av + 1],
                )
                edges = np.ceil(grid * FS).astype(np.int64)
                edges[0] = int(np.ceil(a * FS))
                edges[-1] = int(np.ceil(b * FS))
                if (np.diff(edges) > 0).all() and edges[-1] <= n:
                    entries.append(
                        dict(
                            a=int(edges[0]),
                            b=int(edges[-1]),
                            av=int(round(tx[av] * FS)),
                            edges=edges,
                        )
                    )
        else:
            step = FS // 50  # 20,000 samples
            for a in range(0, n - step + 1, step):
                edges = np.rint(np.linspace(a, a + step, 65)).astype(np.int64)
                entries.append(dict(a=a, b=a + step, av=a + step, edges=edges))

        # Build per-cycle 3-channel profiles & 9-cycle history
        profs = []
        probs = []
        for e in entries:
            edges = e["edges"]
            dt = np.diff(edges / FS)
            sh_bin = np.diff(np.interp(edges / FS, sh_t, sh_prefix)) / dt
            p1 = np.maximum(np.diff(hf_prefixes[0][edges]) / dt, eps)
            p2 = np.maximum(np.diff(hf_prefixes[1][edges]) / dt, eps)
            pr = np.vstack([sh_bin, np.log10(p1), np.log10(p2)]).astype(np.float32)
            pb = np.vstack([p1 / np.maximum(p1.sum(), eps), p2 / np.maximum(p2.sum(), eps)]).astype(
                np.float32
            )
            profs.append(pr)
            probs.append(pb)

        ends = np.array([e["b"] for e in entries], dtype=np.int64)
        avails = np.array([e["av"] for e in entries], dtype=np.int64)

        for idx, w in by_rec[fname]:
            anchor = int(w["original_start_sample"]) + int(w["duration_samples"])
            elig = np.flatnonzero((avails <= anchor) & (ends <= anchor))
            if len(elig) == 0:
                continue
            pick = int(elig[-1])
            # Gather contiguous history up to 9 cycles
            chain = [pick]
            cur = pick
            while len(chain) < 9 and cur > 0 and entries[cur - 1]["b"] == entries[cur]["a"]:
                cur -= 1
                chain.append(cur)
            chain.reverse()
            k = len(chain)
            x9 = np.zeros((9, 5, 64), dtype=np.float32)
            m9 = np.zeros(9, dtype=np.float32)
            for idx_pos, ci in enumerate(chain):
                slot = 9 - k + idx_pos
                x9[slot, :3] = profs[ci]
                if idx_pos > 0:
                    x9[slot, 3:5] = probs[ci] - probs[chain[idx_pos - 1]]
                m9[slot] = 1.0
            indices.append(idx)
            xs.append(x9)
            masks.append(m9)
            ys.append(int(w["label"]))
            groups.append(str(w["condition_key"]))
            folds.append(int(w["outer_test_fold"]))

    order = np.argsort(indices)
    np.testing.assert_array_equal(np.asarray(indices)[order], np.arange(1357))
    x_arr = np.asarray(xs, dtype=np.float32)[order]
    m_arr = np.asarray(masks, dtype=np.float32)[order]
    y_arr = np.asarray(ys, dtype=np.int64)[order]
    g_arr = np.asarray(groups, dtype=str)[order]
    f_arr = np.asarray(folds, dtype=np.int64)[order]
    s_arr = native_dynamic_summary(torch.from_numpy(x_arr), torch.from_numpy(m_arr)).numpy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, x=x_arr, mask=m_arr, summary=s_arr, y=y_arr, groups=g_arr, folds=f_arr)
    print(f"[M3] Prepared public13_{ref_name}: shape={x_arr.shape}", flush=True)
    return cache_path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("windows", "recordings", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    for name in ("fixed_20ms", "sogi_pll"):
        prepare_public_frontend_cache(
            name, a.windows, a.recordings, a.out / f"public13_{name}_hzy_summary.npz"
        )
