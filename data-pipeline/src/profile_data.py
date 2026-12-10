"""Stage 4: profil data untuk fine-tuning DistilRoBERTa & DeBERTa-v3-xsmall.

- Panjang token per tokenizer -> dasar memilih `max_length` (berapa % pesan terpotong).
- Cek shortcut gaya tulisan: pesan huruf kecil semua tanpa tanda baca jauh lebih sering spam,
  jadi model bisa belajar "gaya" alih-alih isi. Angka ini dipakai untuk evaluasi per-subset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from transformers import AutoTokenizer


def lowercase_no_punct(text: pd.Series) -> pd.Series:
    return (text == text.str.lower()) & ~text.str.contains(r"[.,!?']", regex=True)


def token_stats(texts: list[str], model: str, max_length: int) -> dict:
    tok = AutoTokenizer.from_pretrained(model)
    ids = tok(texts, add_special_tokens=True)["input_ids"]
    n = np.array([len(x) for x in ids])
    return {
        "tokenizer": type(tok).__name__,
        "p50": int(np.percentile(n, 50)),
        "p95": int(np.percentile(n, 95)),
        "p99": int(np.percentile(n, 99)),
        "max": int(n.max()),
        "max_length": max_length,
        "pct_truncated": round(float((n > max_length).mean() * 100), 3),
        "pct_with_unk": round(float(np.mean([tok.unk_token_id in x for x in ids]) * 100), 3),
    }


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text())
    cfg = params["profile"]
    splits = {s: pd.read_csv(params["data"][s], keep_default_na=False) for s in ("train", "val", "test")}
    all_text = pd.concat(splits.values())["text"].tolist()

    report: dict = {"tokens": {m: token_stats(all_text, m, cfg["max_length"]) for m in cfg["models"]}}

    style = {}
    for name, part in splits.items():
        mask = lowercase_no_punct(part["text"])
        style[name] = {
            "pct_lowercase_no_punct": round(float(mask.mean() * 100), 2),
            "spam_ratio_lowercase_no_punct": round(float(part.loc[mask, "label"].mean()), 4),
            "spam_ratio_other": round(float(part.loc[~mask, "label"].mean()), 4),
        }
    report["style_shortcut"] = style

    for model, stats in report["tokens"].items():
        if stats["pct_truncated"] > cfg["max_truncated_pct"]:
            raise SystemExit(f"{model}: {stats['pct_truncated']}% terpotong > batas {cfg['max_truncated_pct']}%")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/profile.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
