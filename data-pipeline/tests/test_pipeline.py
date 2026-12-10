import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clean import clean, clean_text  # noqa: E402
from profile_data import lowercase_no_punct  # noqa: E402
from split import group_key, group_split  # noqa: E402
from validate import run_checks  # noqa: E402


def test_clean_text_normalizes():
    assert clean_text("  Hi&amp;bye \n\t there� ") == "Hi&bye there"


def test_clean_drops_bad_rows():
    raw = pd.DataFrame({
        "SMSes": ["Win cash now", "win  CASH now", None, "ok", "x", "same", "same", "fine"],
        "Labels": [1, 1, 0, 0, 0, 0, 1, None],
    })
    df, report = clean(raw, min_length=2, dedupe_lowercase=True)
    assert df["text"].tolist() == ["Win cash now", "ok"]
    assert report["dropped_missing"] == 2
    assert report["dropped_too_short"] == 1
    assert report["dropped_conflicting_label"] == 2
    assert report["dropped_duplicates"] == 1
    assert all(run_checks(df, min_length=2).values())


def test_validate_catches_single_class():
    df = pd.DataFrame({"text": ["a1", "b2"], "label": [0, 0]})
    assert run_checks(df, min_length=2)["both_classes_present"] is False


def _words(i: int) -> str:
    # teks unik berupa huruf (group_key hanya melihat huruf)
    return " ".join("abcdefghij"[int(d)] for d in f"{i:04d}")


def test_split_is_stratified():
    df = pd.DataFrame({"text": [_words(i) for i in range(1000)], "label": [1] * 300 + [0] * 700})
    s = group_split(df, val_size=0.1, test_size=0.1, seed=1)
    assert sum(len(p) for p in s.values()) == 1000
    for part in s.values():
        assert abs(part["label"].mean() - 0.3) < 0.02
    assert abs(len(s["test"]) - 100) <= 2 and abs(len(s["val"]) - 100) <= 2


def test_near_duplicates_stay_in_same_split():
    base = [_words(i) for i in range(200)]
    # versi yang hanya beda angka/tanda baca harus ikut grup aslinya
    texts = base + [f"{t} 12345!!" for t in base]
    df = pd.DataFrame({"text": texts, "label": [i % 2 for i in range(200)] * 2})
    s = group_split(df, val_size=0.1, test_size=0.1, seed=3)
    keys = {n: set(group_key(p["text"])) for n, p in s.items()}
    assert keys["train"].isdisjoint(keys["test"])
    assert keys["train"].isdisjoint(keys["val"])
    assert keys["val"].isdisjoint(keys["test"])


def test_style_shortcut_detector():
    s = pd.Series(["win cash now", "Win cash now.", "ok then"])
    assert lowercase_no_punct(s).tolist() == [True, False, True]
