"""Bind CH6 RCR profiles to the original self462 Table III recording folds.

The frozen CH0 candidate list supplies identities, labels and split membership
only. Every model input is regenerated from the NET9770_114 CH6 waveform.
An anchor without nine eligible CH6 cycles is dropped from *all* nine arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def match(record: pd.DataFrame, extracted: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(extracted) as z:
        anchors = np.round(z["anchor"], 8)
        labels = z["label"]
    if len(np.unique(anchors)) != len(anchors) or not np.all(anchors[:-1] < anchors[1:]):
        raise ValueError(f"Unsorted or duplicated CH6 anchors: {extracted}")
    expected = np.round(record.anchor_seconds.to_numpy(dtype=np.float64), 8)
    pos = np.searchsorted(anchors, expected)
    found = pos < len(anchors)
    found[found] &= anchors[pos[found]] == expected[found]
    source_rows = np.flatnonzero(found)
    ch6_rows = pos[found]
    if not np.array_equal(record.label.to_numpy()[source_rows], labels[ch6_rows]):
        raise ValueError(f"Label mismatch: {extracted}")
    return source_rows, ch6_rows


def assemble(source: Path, extracted: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a prepared cohort: {output}")
    old = pd.read_csv(source)
    if (len(old), old.record_id.nunique(), old.condition_key.nunique(), old.fold.nunique()) != (
        125051,
        462,
        156,
        4,
    ):
        raise ValueError("The frozen CH0 Table III identity list changed")
    manifest = json.loads((extracted / "PREPARED.json").read_text())
    if manifest.get("status") != "complete" or len(manifest.get("records", [])) != 462:
        raise ValueError("CH6 extraction is incomplete")
    receipts = {r["id"]: r for r in manifest["records"]}
    if set(receipts) != set(old.record_id):
        raise ValueError("The CH6 and frozen CH0 record sets differ")
    chosen: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    kept_old_rows: list[np.ndarray] = []
    audit = []
    for record_id, record in old.groupby("record_id", sort=False):
        receipt = receipts[record_id]
        if receipt.get("channel_index") != 6 or "CH6_sha256" not in receipt:
            raise ValueError(f"Not a verified CH6 extraction: {record_id}")
        file = extracted / "records" / record_id / "rcr.npz"
        old_pos, ch6_pos = match(record, file)
        if len(old_pos) == 0:
            raise ValueError(f"No common CH6 windows: {record_id}")
        old_indices = record.index.to_numpy()[old_pos]
        chosen.append((record_id, old_indices, ch6_pos, old_pos))
        kept_old_rows.append(old_indices)
        audit.append(
            {
                "record_id": record_id,
                "original_windows": len(record),
                "retained_windows": len(old_pos),
                "excluded_windows": len(record) - len(old_pos),
                "ch6_signal_sha256": receipt["CH6_sha256"],
            }
        )
    indices = np.sort(np.concatenate(kept_old_rows))
    table = old.loc[indices].reset_index(drop=True)
    if table.record_id.nunique() != 462 or table.condition_key.nunique() != 156:
        raise ValueError("Record or condition coverage changed")
    if set(table.label) != {0, 1}:
        raise ValueError("A class vanished")
    for fold in range(4):
        tr = table[table.fold != fold]
        te = table[table.fold == fold]
        for column in ("record_id", "condition_key", "source_group"):
            if set(tr[column]) & set(te[column]):
                raise ValueError(f"Split leakage in fold {fold}: {column}")
    output.mkdir(parents=True)
    table.to_csv(output / "cycles.csv", index=False)
    np.save(output / "reviewed.npy", np.arange(len(table), dtype=np.int64))
    splits = [
        {
            "train": np.flatnonzero(table.fold.to_numpy() != fold).tolist(),
            "test": np.flatnonzero(table.fold.to_numpy() == fold).tolist(),
        }
        for fold in range(4)
    ]
    (output / "splits.json").write_text(json.dumps(splits), encoding="utf8")
    x = np.lib.format.open_memmap(
        output / "cnn_snn_2m_control.npy", mode="w+", dtype=np.float32, shape=(len(table), 9, 5, 64)
    )
    new_position = {int(old_index): i for i, old_index in enumerate(indices)}
    for record_id, old_indices, ch6_pos, _ in chosen:
        with np.load(extracted / "records" / record_id / "rcr.npz") as z:
            history = z["hist"][ch6_pos]
            block = z["base"][history].astype(np.float32, copy=False)
        if block.shape != (len(old_indices), 9, 5, 64) or not np.isfinite(block).all():
            raise ValueError(f"Invalid CH6 profile tensor: {record_id}")
        block[:, 0, 3:5] = 0  # Original first-cycle difference convention.
        x[[new_position[int(i)] for i in old_indices]] = block
    x.flush()
    del x
    pd.DataFrame(audit).to_csv(output / "coverage_by_record.csv", index=False)
    files = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
    complete = {
        "status": "complete",
        "channel_index": 6,
        "source_rate": 2_000_000,
        "records": 462,
        "conditions": 156,
        "folds": 4,
        "original_candidate_windows": len(old),
        "retained_windows": len(table),
        "excluded_due_to_CH6_history": len(old) - len(table),
        "normal": int((table.label == 0).sum()),
        "arc": int((table.label == 1).sum()),
        "source_cycles_sha256": digest(source),
        "extraction_complete_sha256": digest(extracted / "PREPARED.json"),
        "identity_rule": "Original CH0 candidate anchors and grouped folds; regenerate the five profile channels from CH6; intersect eligible nine-cycle anchors for all arms.",
        "files": files,
    }
    (output / "DATA_COMPLETE.json").write_text(
        json.dumps(complete, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(
        json.dumps(
            {
                k: complete[k]
                for k in ("status", "records", "retained_windows", "excluded_due_to_CH6_history")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--extracted", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assemble(a.source, a.extracted, a.output)
