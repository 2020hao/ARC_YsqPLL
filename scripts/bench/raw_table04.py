"""Rebuild the six-arm Table 04 dataset from the reviewed protocol and raw BIN/DAT."""

import argparse
import json
import hashlib
import numpy as np
import subprocess
import sys
from pathlib import Path

from settings import ROOT
from export_dataset import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "bin-root", "dat-root", "work"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--workers", default=4, type=int)
    a = p.parse_args()
    protocol, work = a.protocol.resolve(), a.work.resolve()
    refs = json.loads((ROOT / "releases/reproduction/native_inputs.json").read_text())
    for name, sha in refs["protocol"].items():
        if digest(protocol / name) != sha:
            raise ValueError(f"Wrong annotation file: {name}")
    work.mkdir(parents=True, exist_ok=False)
    bench = ROOT / "scripts/bench"

    def run(script, *args):
        subprocess.run([sys.executable, str(script), *map(str, args)], check=True)

    run(
        ROOT / "scripts/reproduction/public_data.py",
        "--recordings",
        a.dat_root,
        "--annotations",
        protocol / "public_annotations.csv",
        "--output",
        work / "public",
    )
    run(
        bench / "public_table04_frontends.py",
        "--recordings",
        a.dat_root,
        "--windows",
        protocol / "public_windows.jsonl",
        "--out",
        work / "table04",
    )
    run(
        bench / "ch6/self462_extract_20261105.py",
        "--manifest",
        protocol / "self462_manifest.csv",
        "--recordings-root",
        a.bin_root,
        "--workers",
        a.workers,
        "--output",
        work / "extracted",
    )
    run(
        bench / "ch6/assemble_ch6.py",
        "--source",
        protocol / "ch6_candidates.csv",
        "--extracted",
        work / "extracted",
        "--output",
        work / "self",
    )
    run(
        bench / "ch6/assemble_frontends.py",
        "--cycles",
        work / "self/cycles.csv",
        "--extracted",
        work / "extracted",
        "--output",
        work / "frontends",
    )
    for name, sha in refs["arrays"].items():
        if digest(work / name) != sha:
            raise ValueError(f"Rebuilt tensor differs from the frozen data: {name}")
    for section, folder, suffix in [
        ("public_folds", "public", ".npz"),
        ("public_table04", "table04", ""),
    ]:
        for name, specs in refs[section].items():
            with np.load(work / folder / (name + suffix)) as arrays:
                for key, expected in specs.items():
                    if (
                        hashlib.sha256(np.ascontiguousarray(arrays[key]).tobytes()).hexdigest()
                        != expected
                    ):
                        raise ValueError(f"Changed {name}/{key}")
    profile = {
        k: str(work / v)
        for k, v in dict(
            public_native="public",
            self_native="self",
            self_frontends="frontends",
            table04_public="table04",
            output="runs",
        ).items()
    }
    (work / "profile.json").write_text(json.dumps(profile, indent=2))
    print(work / "profile.json")


if __name__ == "__main__":
    main()
