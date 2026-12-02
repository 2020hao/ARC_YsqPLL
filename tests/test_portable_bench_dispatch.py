"""TensorFlow backbones and their PyTorch correction must run in separate environments."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_tensorflow_correction_uses_torch(tmp_path):
    collector = tmp_path / "record"
    for name in ("tf", "torch"):
        file = tmp_path / name
        file.write_text('#!/bin/sh\necho "$0 ${8}" >> "' + str(collector) + '"\n')
        file.chmod(0o755)
    profile = dict(
        output=str(tmp_path),
        baseline_engine="third_party/paper_baselines",
        baseline_runtime=str(tmp_path / "runtime.json"),
        python_tf=str(tmp_path / "tf"),
        python_torch=str(tmp_path / "torch"),
    )
    config = tmp_path / "profile.json"
    config.write_text(json.dumps(profile))
    subprocess.run(
        [
            sys.executable,
            "-c",
            'from experiment import train; train("public","arcnet",0,0,0,["outer","corrected"])',
        ],
        cwd=ROOT / "scripts/bench",
        env=dict(os.environ, ARC_BENCH_PROFILE=str(config)),
        check=True,
    )
    assert collector.read_text().splitlines() == [
        f"{tmp_path / 'tf'} outer",
        f"{tmp_path / 'torch'} corrected",
    ]
