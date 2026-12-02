"""Export portable paper inputs and reviewed annotations alongside the private dataset."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from settings import BASELINES, PATHS


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(root, annotations, candidates, corrected_cache):
    hashes = {}

    def copy(source, relative, expected=None):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative not in hashes:
            shutil.copyfile(source, target)
            hashes[relative] = digest(target)
        if expected and hashes[relative] != expected:
            raise ValueError(f"Source identity mismatch: {source}")

    for name in ("public_annotations.csv", "self462_manifest.csv"):
        copy(annotations / name, "protocol/" + name)
    copy(candidates, "protocol/ch6_candidates.csv")
    pub = PATHS["public_native"]
    for f in [
        "cycles.csv",
        "keep.npy",
        *(f"roles_f{i}.npz" for i in range(5)),
        *(
            f"{front}_{part}.npy"
            for front in ("realtime", "fixed20", "sogi")
            for part in ("raw", "mask")
        ),
    ]:
        copy(pub / f, "public/" + f)
    for f in ("cycles.csv", "cnn_snn_2m_control.npy"):
        copy(PATHS["self_native"] / f, "self/" + f)
    for fe in ("fixed_20ms", "sogi_pll"):
        for f in ("cycles.csv", "x.npy", "mask.npy"):
            rel = f"self462_{fe}/{f}"
            copy(PATHS["self_frontends"] / rel, "frontends/" + rel)
        name = f"public13_{fe}_hzy_summary.npz"
        copy(corrected_cache / name, "table04/" + name)
    for ds in ("public", "self"):
        for model in BASELINES:
            rel = f"{ds}/original/{model}"
            src = PATHS["baseline_inputs"] / rel
            prefix = "baseline/" + rel + "/"
            ready = json.loads((src / "READY.json").read_text())
            for name, sha in ready["files"].items():
                copy(src / name, prefix + name, sha)
            copy(src / "READY.json", prefix + "READY.json")
            for name in ("HZY_PUBLIC.json", "BACKBONE_CONFIG.json"):
                if (src / name).exists():
                    copy(src / name, prefix + name)
            feat = src / "features"
            if (feat / "READY.json").exists():
                copy(feat / "READY.json", prefix + "features/READY.json")
                for name, sha in json.loads((feat / "READY.json").read_text())["files"].items():
                    copy(feat / name, prefix + "features/" + name, sha)
            for spec in json.loads((src / "arrays.json").read_text()).values():
                sha = spec["sha256"]
                copy(Path(spec["path"]), f"arrays/{sha}.npy", sha)
    (root / "SHA256.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("annotations", "candidates", "corrected-cache", "destination"):
        p.add_argument("--" + opt, required=True, type=Path)
    a = p.parse_args()
    if a.destination.exists():
        p.error("Choose a new destination")
    a.destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.destination.parent) as tmp:
        data = Path(tmp) / "dataset"
        export(data, a.annotations, a.candidates, a.corrected_cache)
        data.rename(a.destination)
