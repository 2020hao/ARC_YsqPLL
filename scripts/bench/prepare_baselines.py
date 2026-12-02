from pathlib import Path
import sys
import numpy as np

from settings import PATHS

sys.path.insert(0, str(PATHS["baseline_engine"]))
from arc_bench.io import read, rows, sha, write, write_rows
from arc_bench.data.corrected_seven import isolation_groups
from arc_bench.data.seed0_correction import seal
from arc_bench.engines.seed0_correction_protocol import inner_splits, partition

ROOT = PATHS["output"] / "prepared"
A = PATHS["source_archive"]
SR = PATHS["self_baseline_source"]
OLD = A / "self_seven_corrections_seed1_20261112_v1/data/self"
S = A / "supplementary_ablations_20261130"
PUBLIC = A / "public_seven_hzy_current_seed0_20261116_v1/data/public"
REPAIRED = A / "public_hzy_arc_repaired_seed0_20261117_v1/data/public"
MODELS = ("arcnet", "arc1", "rwham", "wavelet", "fenet", "hydra", "fusion")
GROUP = dict(
    arcnet="local20",
    arc1="local20",
    rwham="local20",
    wavelet="local100",
    fenet="repository20",
    hydra="repository20",
    fusion="repository20",
)
EXPECTED = dict(
    arcnet=139096,
    arc1=139096,
    rwham=139096,
    wavelet=27390,
    fenet=133364,
    hydra=133364,
    fusion=133364,
)


def original_self(model):
    d = ROOT / "data/self/original" / model
    if (d / "READY.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    roster = rows(SR / "cohort/record_manifest.jsonl")
    assert len(roster) == 462 and all(r["channel_index"] == 6 for r in roster)
    tv = [row for row in roster if row["target"] == "电视"]
    assert len(tv) == 12
    old = OLD / model
    windows = rows(old / "windows.jsonl")
    n = len(windows)
    tv_features = []
    addition = []
    for record in tv:
        root = SR / "extracted/prepared" / record["record_id"] / GROUP[model]
        ws = rows(root / "windows.jsonl")
        assert all(
            w["record_id"] == record["record_id"]
            and w["outer_test_fold"] == record["outer_test_fold"]
            and w["condition_key"] == record["condition_key"]
            for w in ws
        )
        addition += ws
        with np.load(root / "inputs.npz") as z:
            tv_features.append({k: z[k] for k in z.files})
    specs = {}
    offsets = []
    for f in sorted((SR / "input_arrays" / model).glob("*.npy")):
        a = np.load(f, mmap_mode="r")
        tail = np.concatenate([x[f.stem] for x in tv_features])
        np.testing.assert_array_equal(a[-len(tail) :], tail)
        offsets.append(len(a) - len(tail))
        specs[f.stem] = dict(path=str(f), sha256=sha(f), shape=list(a.shape), dtype=str(a.dtype))
    assert specs and len(set(offsets)) == 1
    offset = offsets[0]
    source = np.load(old / "source_indices.npy")
    if model == "wavelet":
        # prepare_self_seed0_inputs.py already assembled waves in retained-window order.
        ref = read(SR / "feature_extension/wavelet/arrays.json")["waves"]
        assert specs["waves"]["sha256"] == ref["sha256"] and offset == n and len(addition) == 712
        source = np.arange(n)
    assert source.max() < offset and len(source) == n
    tv_source_index = max(offset, max(w["source_global_index"] for w in windows) + 1)
    for i, w in enumerate(addition):
        w.update(global_index=n + i, source_global_index=tv_source_index + i)
    windows += addition
    y = np.array([w["label"] for w in windows])
    g = np.array([w["condition_key"] for w in windows])
    records = np.array([w["record_id"] for w in windows])
    groups = isolation_groups(windows, roster)
    folds = np.array([w["outer_test_fold"] for w in windows])
    assert (len(y), len(set(records)), len(set(g))) == (EXPECTED[model], 462, 156)
    for name, a in [
        ("labels", y),
        ("groups", g),
        ("records", records),
        ("isolation_groups", groups),
    ]:
        np.testing.assert_array_equal(a[:n], np.load(old / f"{name}.npy"))
        np.save(d / f"{name}.npy", a)
    np.save(d / "source_indices.npy", np.r_[source, np.arange(offset, offset + len(addition))])
    np.save(
        d / "dynamic.npy",
        np.concatenate([np.load(old / "dynamic.npy"), *(a["dynamic"] for a in tv_features)]),
    )
    write_rows(d / "windows.jsonl", windows)
    write(d / "arrays.json", specs)
    if model in ("fenet", "fusion"):
        write(d / "BACKBONE_CONFIG.json", read(PUBLIC / model / "BACKBONE_CONFIG.json"))
    for f in range(4):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        partition(tr, te, groups, records)
        i0, i1 = inner_splits(tr, y, groups, records, f)
        with np.load(old / f"roles_f{f}.npz") as z:
            np.testing.assert_array_equal(te[te < n], z["test"])
        np.savez(
            d / f"roles_f{f}.npz",
            outer_train=tr,
            outer_test=te,
            inner_0_train=i0[0],
            inner_0_val=i0[1],
            inner_1_train=i1[0],
            inner_1_val=i1[1],
        )
    if model == "arcnet":
        v4 = S / "arcnet_nondet_cuda_20261201/data_fixed_arcnet"
        for k in ("labels", "groups", "records", "source_indices", "dynamic"):
            np.testing.assert_array_equal(np.load(d / f"{k}.npy"), np.load(v4 / f"{k}.npy"))
    seal(
        d,
        dict(retained_windows=len(y), previous_windows=n, television_windows=len(addition)),
        dict(
            channel=6,
            record_count=462,
            condition_count=156,
            source_binding_sha256=sha(old / "READY.json"),
        ),
    )
    print("SELF ORIGINAL VERIFIED", model, len(y), flush=True)


def original_public(model, regens):
    base = (REPAIRED if model in ("arcnet", "arc1") else PUBLIC) / model
    d = ROOT / "data/public/original" / model
    if (d / "READY.json").is_file():
        return
    d.mkdir(parents=True, exist_ok=True)
    proof = read(base / "READY.json")
    for k, v in proof["files"].items():
        assert sha(base / k) == v, (model, k)
    for k in ["labels", "groups", "records", "isolation_groups", "source_indices", "dynamic"]:
        x = d / f"{k}.npy"
        if not x.exists():
            x.symlink_to(base / f"{k}.npy")
    for k in ("windows.jsonl", "BACKBONE_CONFIG.json", "HZY_PUBLIC.json"):
        x = d / k
        if (base / k).exists() and not x.exists():
            x.symlink_to(base / k)
    if (base / "features").is_dir() and not (d / "features").exists():
        (d / "features").symlink_to(base / "features", target_is_directory=True)
        feature = d / "features/READY.json"
        for k, v in read(feature).get("files", {}).items():
            assert sha(d / "features" / k) == v, (model, k)
    specs = read(base / "arrays.json")
    for k, v in specs.items():
        path = Path(v["path"])
        if not path.is_file():
            path = regens[model, k]
        assert sha(path) == v["sha256"], (model, k, str(path))
        v["path"] = str(path)
    write(d / "arrays.json", specs)
    for f in range(5):
        with np.load(base / f"roles_f{f}.npz") as z:
            np.savez(
                d / f"roles_f{f}.npz",
                outer_train=z["outer_train"],
                outer_test=z["test"],
                inner_0_train=z["inner0_train"],
                inner_0_val=z["inner0_held"],
                inner_1_train=z["inner1_train"],
                inner_1_val=z["inner1_held"],
            )
    seal(d, proof["coverage"], dict(channel="C3", source_ready_sha256=sha(base / "READY.json")))
    print("PUBLIC ORIGINAL VERIFIED", model, len(np.load(d / "labels.npy")), flush=True)


def recover_public_arrays(models):
    from arc_bench.data.public_zenodo import load_current, streams, crop
    from collections import defaultdict

    inputs = {}
    request = defaultdict(list)
    for m in models:
        if m not in ("arcnet", "arc1", "rwham", "wavelet"):
            continue
        src = (REPAIRED if m in ("arcnet", "arc1") else PUBLIC) / m
        spec = read(src / "arrays.json")
        key = next(iter(spec))
        if Path(spec[key]["path"]).is_file():
            continue
        expected = spec[key]
        ix = np.load(src / "source_indices.npy")
        assert np.array_equal(np.sort(ix), np.arange(expected["shape"][0]))
        target = ROOT / "restored_public_inputs" / m / f"{key}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        x = np.empty(expected["shape"], dtype=np.float32)
        inputs[m, key] = (target, x, expected["sha256"])
        for row, idx in zip(rows(src / "windows.jsonl"), ix):
            source = row["source_group"]
            request[source].append((m, key, idx, row["original_start_sample"]))
    raw = A / "public_rcr_start_seven_seed0_20261130/raw"
    for source, req in request.items():
        current, origin = load_current(raw / source)
        signal = streams(current)
        for model, key, idx, start in req:
            inputs[model, key][1][idx] = crop(model, start, signal)
    paths = {}
    for key, (path, values, digest) in inputs.items():
        np.save(path, values)
        assert sha(path) == digest, (key, "restored raw input hash differs")
        paths[key] = path
    return paths


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Rebuild baseline input bindings from the reviewed source archive."
    )
    p.add_argument("dataset", choices=["public", "self"])
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = p.parse_args()
    import os

    os.environ.setdefault("ARC_RUNTIME_CONFIG", str(PATHS["baseline_runtime"]))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    recovered = recover_public_arrays(args.models) if args.dataset == "public" else {}
    for model in args.models:
        if args.dataset == "public":
            original_public(model, recovered)
        else:
            original_self(model)

        data = ROOT / "data" / args.dataset / "original" / model
        if (
            model in ("rwham", "wavelet", "hydra", "fenet")
            and not (data / "features/READY.json").exists()
        ):
            from arc_bench.engines import seed0_backbones

            seed0_backbones.prepare(data, model)
