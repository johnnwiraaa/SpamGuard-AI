"""Stage 1: bersihkan dataset SMS mentah.

Input : data/raw/super_sms_dataset.csv  (kolom: SMSes, Labels)
Output: data/processed/sms_clean.csv    (kolom: text, label)
        reports/clean_report.json       (berapa baris dibuang di tiap langkah)
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Rapikan satu pesan tanpa menghilangkan ciri spam (URL, angka, huruf besar)."""
    text = html.unescape(text)                     # &amp; -> &
    text = unicodedata.normalize("NFKC", text)     # samakan bentuk unicode
    text = text.replace("�", "")              # karakter rusak hasil decode
    text = "".join(ch for ch in text if ch.isprintable() or ch.isspace())
    return WHITESPACE.sub(" ", text).strip()


def dedupe_key(text: str, lowercase: bool) -> str:
    return text.lower() if lowercase else text


def clean(df: pd.DataFrame, min_length: int, dedupe_lowercase: bool) -> tuple[pd.DataFrame, dict]:
    report: dict[str, int] = {"rows_in": len(df)}

    df = df.rename(columns={"SMSes": "text", "Labels": "label"})[["text", "label"]]

    before = len(df)
    df = df.dropna(subset=["text", "label"])
    report["dropped_missing"] = before - len(df)

    before = len(df)
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    report["dropped_invalid_label"] = before - len(df)

    df["text"] = df["text"].astype(str).map(clean_text)

    before = len(df)
    df = df[df["text"].str.len() >= min_length]
    report["dropped_too_short"] = before - len(df)

    key = df["text"].map(lambda t: dedupe_key(t, dedupe_lowercase))

    # Teks sama tapi label beda = ambigu, buang semuanya.
    n_labels = df.groupby(key)["label"].transform("nunique")
    before = len(df)
    df, key = df[n_labels == 1], key[n_labels == 1]
    report["dropped_conflicting_label"] = before - len(df)

    before = len(df)
    df = df[~key.duplicated(keep="first")]
    report["dropped_duplicates"] = before - len(df)

    df = df.reset_index(drop=True)
    report["rows_out"] = len(df)
    report["spam"] = int((df["label"] == 1).sum())
    report["ham"] = int((df["label"] == 0).sum())
    return df, report


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    raw = pd.read_csv(params["data"]["raw"], encoding_errors="replace")

    df, report = clean(raw, **params["clean"])

    out = Path(params["data"]["cleaned"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    Path("reports").mkdir(exist_ok=True)
    Path("reports/clean_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
