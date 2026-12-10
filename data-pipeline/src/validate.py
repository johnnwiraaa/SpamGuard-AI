"""Stage 2: cek kualitas data bersih. Gagal (exit 1) kalau ada aturan yang dilanggar,
jadi `dvc repro` berhenti sebelum data jelek sampai ke tahap split/training."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml


def run_checks(df: pd.DataFrame, min_length: int) -> dict[str, bool]:
    return {
        "columns_are_text_label": list(df.columns) == ["text", "label"],
        "no_missing_values": not df.isna().any().any(),
        "labels_are_binary": set(df["label"].unique()) <= {0, 1},
        "both_classes_present": df["label"].nunique() == 2,
        "no_duplicate_text": not df["text"].str.lower().duplicated().any(),
        "min_length_respected": bool((df["text"].str.len() >= min_length).all()),
        "no_leading_trailing_space": bool((df["text"] == df["text"].str.strip()).all()),
    }


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    df = pd.read_csv(params["data"]["cleaned"], keep_default_na=False)

    checks = run_checks(df, params["clean"]["min_length"])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/validation.json").write_text(json.dumps(checks, indent=2))

    for name, ok in checks.items():
        print(f"[{'OK' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
