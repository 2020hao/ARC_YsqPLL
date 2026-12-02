"""Extract the small Table 04 annotations or the seven baseline window protocols."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from export_dataset import digest
from settings import ROOT


def export_hydra_times(annotations, target):
    import pandas as pd

    # Preserve the decimal-to-binary conversion in the original HYDRA dataset build.
    table = pd.read_csv(annotations)
    entries = {
        r.sample_id: [r.start_seconds.hex(), r.end_seconds.hex()]
        for r in table.itertuples()
        if r.retain == 1
    }
    target.write_text(json.dumps(entries, sort_keys=True))
    ref = json.loads((ROOT / "releases/reproduction/baseline_inputs.json").read_text())
    if digest(target) != ref["public/original/hydra"]["times_sha256"]:
        raise ValueError("Use the data preparation environment (pandas 2.3.1) for HYDRA timestamps")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["table04", "baselines"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output folder")
    manifest = a.data / "SHA256.json"
    if digest(manifest) != (ROOT / "releases/reproduction/dataset.sha256").read_text().split()[0]:
        p.error("Unexpected dataset version")
    hashes = json.loads(manifest.read_text())
    if a.kind == "table04":
        names = {k: Path(k).name for k in hashes if k.startswith("protocol/")}
        names["baseline/public/original/arcnet/windows.jsonl"] = "public_windows.jsonl"
    else:
        names = {
            k: k
            for k in hashes
            if (k.startswith("baseline/") and "/features/" not in k)
            or k in ("protocol/self462_manifest.csv", "protocol/public_annotations.csv")
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage = Path(tmp) / "protocol"
        for name, rel in names.items():
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.data / name, dst)
            if digest(dst) != hashes[name]:
                raise ValueError(f"Changed protocol file: {name}")
        if a.kind == "baselines":
            export_hydra_times(
                stage / "protocol/public_annotations.csv", stage / "protocol/hydra_times.json"
            )
        stage.rename(a.out)


if __name__ == "__main__":
    main()
