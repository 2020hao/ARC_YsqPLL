# ruff: noqa: E402
"""Rebuild retained backbone inputs from reviewed windows and original current."""

import argparse
import hashlib
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.signal import firwin, kaiserord, upfirdn
from settings import BASELINES, ROOT

sys.path[:0] = [
    str(ROOT / "third_party/paper_baselines"),
    str(ROOT / "scripts/reproduction"),
    str(ROOT / "scripts"),
    str(ROOT / "src"),
]
from arc_bench.data import public_zenodo, rcr_prepare
from arc_bench.data.rcr_assemble import fusion
from arc_bench.data.seed0_correction import seal
from arc_bench.engines import seed0_backbones
from arc_bench.io import rows, sha, write
from public_data import baseline_windows


def sources(folder):
    result = {}
    for p in folder.rglob("NET9770_114*.bin"):
        if p.name in result:
            raise ValueError(f"Ambiguous BIN name: {p.name}")
        result[p.name] = p
    return result


def record_arrays(dataset, model, raw, origin, windows):
    if dataset == "public" and model in ("fenet", "hydra", "fusion"):
        table = pd.DataFrame(windows).rename(
            columns={"hzy_start_seconds": "start_seconds", "hzy_end_seconds": "end_seconds"}
        )
        wave, fenet, temporal, spectrum = baseline_windows(raw, origin, table)
        if model == "fenet":
            return {"fenet_250k": fenet}
        if model == "hydra":
            return {"hydra_50k": wave}
        return {"fusion_temporal": temporal, "fusion_spectrum": spectrum}
    if dataset == "public":
        signals = public_zenodo.streams(raw)
        waves = [public_zenodo.crop(model, w["original_start_sample"], signals) for w in windows]
    else:
        signals = rcr_prepare.streams(raw)
        waves = [rcr_prepare.waveform(model, w["start_sample"], signals) for w in windows]
    waves = np.stack(waves)
    if model == "fusion":
        temporal, spectrum = fusion(waves)
        return {"fusion_temporal": temporal, "fusion_spectrum": spectrum}
    name = {
        "arcnet": "inputs",
        "arc1": "raw_100khz",
        "rwham": "raw_100khz",
        "wavelet": "waves",
        "fenet": "fenet_250k",
        "hydra": "hydra_50k",
    }[model]
    return {name: waves}


def dynamic_rows(dataset, raw, origin, windows):
    import torch
    from arc_bench.data.corrected_seven import record_dynamics
    from arc_bench.models.core.arc_ysqpll._source_dynamic_state_net_summary import (
        native_dynamic_summary,
    )

    scale = 2 if dataset == "self" else 1
    if scale == 2:
        count, beta = kaiserord(80, 0.1)
        taps = firwin(count + 1 - count % 2, 450000, fs=2000000, window=("kaiser", beta))
        raw = upfirdn(taps, raw, down=2)[: (len(raw) + 1) // 2]
    anchors = [w["decision_sample"] // scale for w in windows]
    result = {}
    for anchor, event in record_dynamics(raw, origin, anchors):
        if event is None:
            raise ValueError(f"Missing annotated event at sample {anchor}")
        with torch.no_grad():
            v = native_dynamic_summary(
                torch.from_numpy(event["input"][None]), torch.from_numpy(event["mask"][None])
            )[0].numpy()
        result[anchor] = (event, v)
    values = []
    for anchor, w in zip(anchors, windows):
        event, v = result[anchor]
        if (scale * event["start_sample"], scale * event["stop_sample_exclusive"]) != (
            w["dynamic_start_sample"],
            w["dynamic_stop_sample"],
        ):
            raise ValueError(f"Changed dynamic support at sample {anchor}")
        values.append(v)
    return np.stack(values)


def build(args, model, src, dest, stage, roster, bins):
    ref = json.loads((ROOT / "releases/reproduction/baseline_inputs.json").read_text())[
        f"{args.dataset}/original/{model}"
    ]
    if sha(src / "READY.json") != ref["ready"]:
        raise ValueError(f"Unrecognized window protocol: {src}")
    original = json.loads((src / "READY.json").read_text())
    for name, expected in original["files"].items():
        if sha(src / name) != expected:
            raise ValueError(f"Changed protocol: {src / name}")
    windows = rows(src / "windows.jsonl")
    if args.dataset == "public" and model == "hydra":
        times = args.protocol / "protocol/hydra_times.json"
        if sha(times) != ref["times_sha256"]:
            raise ValueError("Public HYDRA timestamp protocol changed")
        pairs = json.loads(times.read_text())
        for w in windows:
            start, end = pairs[w["parent_sample_id"]]
            w["hzy_start_seconds"], w["hzy_end_seconds"] = float.fromhex(start), float.fromhex(end)
    by_record = defaultdict(list)
    for i, w in enumerate(windows):
        if w["global_index"] != i:
            raise ValueError("Window order differs from frozen indices")
        by_record[w["record_id"]].append(i)
    stage.mkdir()
    for p in src.iterdir():
        if p.is_file() and p.name not in (
            "arrays.json",
            "source_indices.npy",
            "READY.json",
            "dynamic.npy",
        ):
            shutil.copyfile(p, stage / p.name)
    inputs = stage / "inputs"
    inputs.mkdir()
    arrays = {}
    expected = np.load(src / "dynamic.npy", mmap_mode="r")
    dynamic = np.lib.format.open_memmap(
        stage / "dynamic.npy", mode="w+", dtype=np.float32, shape=expected.shape
    )
    for rid, ids in by_record.items():
        items = [windows[i] for i in ids]
        if args.dataset == "self":
            from struct import unpack

            p = bins[Path(roster.loc[rid, "bin_114"]).name]
            with p.open("rb") as f:
                dev, _, ch, fs, n = unpack("<32sQIIQ", f.read(56))
            if (dev.rstrip(b"\0"), ch, fs, p.stat().st_size) != (
                b"NET9770_114",
                8,
                2000000,
                56 + n * 64,
            ):
                raise ValueError(f"Invalid BIN: {p}")
            raw = np.memmap(p, dtype="<f8", offset=56, mode="r", shape=(n, 8))[:, 6].copy()
            origin = 0
        else:
            raw, origin = public_zenodo.load_current(args.raw / items[0]["source_group"])
        values = dynamic_rows(args.dataset, raw, origin, items)
        np.testing.assert_allclose(values, expected[ids], rtol=2e-5, atol=2e-6, err_msg=str(rid))
        dynamic[ids] = values
        for name, block in record_arrays(args.dataset, model, raw, origin, items).items():
            if name not in arrays:
                arrays[name] = np.lib.format.open_memmap(
                    inputs / (name + ".npy"),
                    mode="w+",
                    dtype=block.dtype,
                    shape=(len(windows), *block.shape[1:]),
                )
            arrays[name][ids] = block
    dynamic.flush()
    specs = {}
    for name, array in arrays.items():
        array.flush()
        path = inputs / (name + ".npy")
        specs[name] = dict(path=str(path), sha256=sha(path), shape=list(array.shape))
    write(stage / "arrays.json", specs)
    np.save(stage / "source_indices.npy", np.arange(len(windows)))
    # The public historical FENet backbone consumes RGB maps. Use its public transform.
    if args.dataset == "public" and model == "fenet":
        from arc_model.representations.mbwvd_torch import transform
        from matplotlib import colormaps
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        rgb = np.lib.format.open_memmap(
            inputs / "hzy_rgb.npy", mode="w+", dtype=np.float32, shape=(len(windows), 3, 100, 100)
        )
        for a in range(0, len(windows), 64):
            z, *_ = transform(np.array(arrays["fenet_250k"][a : a + 64], copy=True))
            lo, hi = z.min((1, 2), keepdims=True), z.max((1, 2), keepdims=True)
            rgb[a : a + len(z)] = colormaps["jet"]((z - lo) / np.maximum(hi - lo, 1e-20))[
                ..., :3
            ].transpose(0, 3, 1, 2)
        rgb.flush()
        specs["hzy_rgb"] = dict(
            path=str(inputs / "hzy_rgb.npy"),
            sha256=sha(inputs / "hzy_rgb.npy"),
            shape=list(rgb.shape),
        )
        write(stage / "arrays.json", specs)
    for name, expected_hash in ref["arrays"].items():
        h = hashlib.sha256()
        data = np.load(specs[name]["path"], mmap_mode="r")
        for start in range(0, len(data), 256):
            h.update(np.ascontiguousarray(data[start : start + 256]).tobytes())
        if h.hexdigest() != expected_hash:
            raise ValueError(
                f"{args.dataset}/{model}/{name}: raw rebuild differs from frozen inputs. Use the verified data package for archive parity."
            )
    seal(stage, dict(retained_windows=len(windows)))
    if model in ("fenet", "hydra", "wavelet", "rwham"):
        seed0_backbones.prepare(stage, model)
    for spec in specs.values():
        spec["path"] = str(dest / "inputs" / Path(spec["path"]).name)
    write(stage / "arrays.json", specs)
    seal(stage, dict(retained_windows=len(windows)))
    if (stage / "features/READY.json").is_file():
        receipt_path = stage / "features/READY.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["data_sha256"] = sha(stage / "READY.json")
        receipt["archived_x_sha256"] = ref.get("feature_x")
        receipt["matches_archived_x"] = receipt["files"].get("x.npy") == ref.get("feature_x")
        write(receipt_path, receipt)
        if not receipt["matches_archived_x"]:
            print(
                f"{args.dataset}/{model}: recomputed feature cache differs from archive; "
                "use the verified frozen package for exact feature replay",
                flush=True,
            )
    stage.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["public", "self"])
    p.add_argument("--models", nargs="+", choices=BASELINES, default=BASELINES)
    for key in ("protocol", "raw", "output", "runtime"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    os.environ["ARC_RUNTIME_CONFIG"] = str(a.runtime.resolve())
    os.environ.pop("ARC_PORTABLE_ARRAYS", None)
    a.output = a.output.resolve()
    roster = pd.read_csv(a.protocol / "protocol/self462_manifest.csv").set_index("id")
    bins = sources(a.raw) if a.dataset == "self" else {}
    for model in a.models:
        rel = Path(a.dataset) / "original" / model
        dest = a.output / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            build(a, model, a.protocol / "baseline" / rel, dest, Path(work) / "stage", roster, bins)
        print("Prepared", dest, flush=True)


if __name__ == "__main__":
    main()
