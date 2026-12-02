"""Materialize alternate frontends on the same CH6 identities as the RCR model."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from assemble_ch6 import match


def assemble(cycles, extracted, root, name, filename):
    table = pd.read_csv(cycles)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / name
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root) as work:
        stage = Path(work) / name
        stage.mkdir()
        x = np.lib.format.open_memmap(
            stage / "x.npy", "w+", np.float32, shape=(len(table), 9, 5, 64)
        )
        mask = np.lib.format.open_memmap(
            stage / "mask.npy", "w+", np.float32, shape=(len(table), 9)
        )
        for record_id, rows in table.groupby("record_id", sort=False):
            file = extracted / "records" / str(record_id) / filename
            positions, anchors = match(rows, file)
            np.testing.assert_array_equal(positions, np.arange(len(rows)))
            with np.load(file) as record:
                history = record["hist"][anchors]
                valid = history >= 0
                block = record["base"][np.maximum(history, 0)] * valid[:, :, None, None]
                block[:, 0, 3:5] = 0
                x[rows.index], mask[rows.index] = block, valid
        del x, mask
        import shutil

        shutil.copyfile(cycles, stage / "cycles.csv")
        stage.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cycles", "extracted", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    for name, file in [("self462_fixed_20ms", "fixed.npz"), ("self462_sogi_pll", "sogi.npz")]:
        assemble(args.cycles, args.extracted, args.output, name, file)
