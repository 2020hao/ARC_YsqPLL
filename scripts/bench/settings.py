"""Shared run layout. Relative paths in a profile are relative to the checkout."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE = Path(os.environ.get("ARC_BENCH_PROFILE", ROOT / "configs/bench/server.json"))
PATHS = {key: (ROOT / value).absolute() for key, value in json.loads(PROFILE.read_text()).items()}
NATIVE = (
    "full",
    "fixed",
    "no_summary",
    "avgpool",
    "single",
    "sogi",
    "tcn",
    "gru",
    "sogi_rep1",
    "sogi_rep2",
    "sogi_rep3",
)
BASELINES = ("arcnet", "arc1", "rwham", "wavelet", "fenet", "hydra", "fusion")
FOLDS = {"self": 4, "public": 5}
