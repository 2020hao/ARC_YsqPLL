"""Verify a relocated private data package and configure this checkout."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from export_dataset import digest
from settings import ROOT


def verify(folder, manifest):
    for name, expected in manifest.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or digest(path) != expected:
            raise ValueError(f"Data integrity check failed: {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="Complete verified package")
    inputs.add_argument(
        "--raw-baselines", type=Path, help="Directory for regenerated seven-baseline inputs"
    )
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--torch-python", default=sys.executable, type=Path)
    p.add_argument("--tf-python", type=Path)
    p.add_argument("--gpu", type=int, nargs="+", help="Physical GPUs for baseline training")
    a = p.parse_args()
    folder, work = (a.data or a.raw_baselines).resolve(), a.work.resolve()
    if a.data:
        manifest = folder / "SHA256.json"
        lock = ROOT / "releases/reproduction/dataset.sha256"
        if digest(manifest) != lock.read_text().split()[0]:
            p.error("The data manifest differs from the published experiment version")
        verify(folder, json.loads(manifest.read_text()))
    work.mkdir(parents=True, exist_ok=True)
    profile = dict(
        public_native=folder / "public",
        self_native=folder / "self",
        self_frontends=folder / "frontends",
        table04_public=folder / "table04",
        baseline_inputs=folder / "baseline",
        portable_arrays=folder / "arrays",
        baseline_engine=ROOT / "third_party/paper_baselines",
        baseline_runtime=work / "runtime.json",
        output=work / "runs",
        python_native=sys.executable,
        python_torch=a.torch_python.absolute(),
        python_tf=a.tf_python.absolute() if a.tf_python else sys.executable,
    )
    if a.raw_baselines:
        for key in (
            "public_native",
            "self_native",
            "self_frontends",
            "table04_public",
            "portable_arrays",
        ):
            del profile[key]
        profile["baseline_inputs"] = folder
    dest = work / "profile.json"
    config = json.dumps({k: str(v) for k, v in profile.items()}, indent=2)
    if dest.exists() and dest.read_text() != config:
        p.error("Use a new work directory for a different configuration")
    if a.gpu is not None:
        uuids = {
            str(i): subprocess.check_output(
                ["nvidia-smi", "-i", str(i), "--query-gpu=uuid", "--format=csv,noheader"], text=True
            ).strip()
            for i in a.gpu
        }
        (work / "runtime.json").write_text(
            json.dumps(
                dict(server_hostname=platform.node(), allowed_gpu_indices=a.gpu, gpu_uuids=uuids),
                indent=2,
            )
        )
    dest.write_text(config)
    print(dest)


if __name__ == "__main__":
    main()
