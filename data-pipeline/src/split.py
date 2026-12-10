"""Stage 3: bagi data bersih jadi train/val/test.

- Stratified: proporsi spam sama di tiap split.
- Group-aware: pesan yang hanya beda angka/tanda baca (mis. template spam yang sama dengan
  nomor berbeda) dianggap satu grup dan selalu masuk split yang sama, supaya tidak bocor
  dari train ke val/test dan skor model tidak terlihat lebih bagus dari kenyataannya.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPLITS = ("train", "val", "test")


def group_key(text: pd.Series) -> pd.Series:
    """Huruf saja, lowercase: 'WIN $500 now!!' dan 'win $900 now' -> 'win now'."""
    key = text.str.lower().str.replace(r"[^a-z]+", " ", regex=True).str.strip()
    # Pesan tanpa huruf sama sekali jadi grupnya sendiri.
    return key.where(key != "", "__nokey__" + text)


def group_split(df: pd.DataFrame, val_size: float, test_size: float, seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    df = df.assign(_group=group_key(df["text"]))
    groups = df.groupby("_group").agg(size=("label", "size"), label=("label", lambda s: s.mode()[0]))

    assignment: dict[str, str] = {}
    for _, g in groups.groupby("label"):
        g = g.iloc[rng.permutation(len(g))]
        frac = g["size"].cumsum() / g["size"].sum()
        names = np.select([frac <= test_size, frac <= test_size + val_size], ["test", "val"], "train")
        assignment.update(zip(g.index, names))

    df["_split"] = df["_group"].map(assignment)
    out = {}
    for name in SPLITS:
        part = df[df["_split"] == name].drop(columns=["_group", "_split"])
        out[name] = part.sample(frac=1, random_state=seed).reset_index(drop=True)
    return out


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    df = pd.read_csv(params["data"]["cleaned"], keep_default_na=False)

    splits = group_split(df, **params["split"])

    keys = {name: set(group_key(part["text"])) for name, part in splits.items()}
    leaks = {f"{a}-{b}": len(keys[a] & keys[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    if any(leaks.values()):
        raise SystemExit(f"Leakage antar split: {leaks}")

    stats = {}
    for name, part in splits.items():
        part.to_csv(params["data"][name], index=False)
        stats[f"{name}_rows"] = len(part)
        stats[f"{name}_spam_ratio"] = round(float(part["label"].mean()), 4)
    stats["leaked_groups"] = sum(leaks.values())

    Path("reports").mkdir(exist_ok=True)
    Path("reports/split.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
