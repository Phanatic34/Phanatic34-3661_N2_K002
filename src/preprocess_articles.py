"""Preprocess labeled CSVs: dedupe, keyword filter, clean, tokenize (jieba + stopwords)."""

from __future__ import annotations

import src.thread_limits  # noqa: F401

import argparse
import re
import sys
from pathlib import Path

import jieba
import pandas as pd

from src.config import DATA_LABELED, DATA_PROCESSED, ensure_dirs, output_reports_dir

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
DATE_PATTERNS = [
    re.compile(r"\d{4}年\d{1,2}月\d{1,2}日"),
    re.compile(r"\d{4}/\d{1,2}/\d{1,2}"),
    re.compile(r"\d{4}-\d{1,2}-\d{1,2}"),
    re.compile(r"\d{1,2}月\d{1,2}日"),
    re.compile(r"\b20\d{2}\b"),
    re.compile(r"\b19\d{2}\b"),
]
# Lines that look like numbered list noise only
NUMERIC_LIST_LINE = re.compile(r"^\s*[\d]+[\.\)、．]\s*")
NOISE_TOKENS = re.compile(r"^[0-9\.\-\+/]+$")

# Must appear in combined text (before tokenization) to keep row
KEYWORDS_BY_COMPANY_ID: dict[int, list[str]] = {
    3661: [
        "世芯",
        "世芯-KY",
        "世芯KY",
        "世芯－KY",
        "Alchip Technologies",
        "Alchip Taiwan",
        "Alchip",
        "3661",
        "3661.TW",
    ],
    2382: [
        "廣達",
        "廣達電",
        "廣達電腦",
        "2382",
        "2382.TW",
        "Quanta",
        "Quanta Computer",
        "Quanta Computer Inc.",
    ],
    3231: [
        "緯創",
        "緯創資通",
        "3231",
        "3231.TW",
        "Wistron",
        "Wistron Corp",
        "Wistron Corporation",
    ],
}

JIEBA_CUSTOM_BY_COMPANY_ID: dict[int, list[str]] = {
    3661: [
        "世芯",
        "世芯-KY",
        "世芯KY",
        "Alchip",
        "CoWoS",
        "先進封裝",
        "AI晶片",
        "ASIC",
        "AI伺服器",
        "輝達",
        "NVIDIA",
        "設計服務",
        "矽智財",
        "晶圓代工",
    ],
    2382: [
        "廣達",
        "廣達電",
        "廣達電腦",
        "Quanta",
        "Quanta Computer",
        "2382",
        "2382.TW",
    ],
    3231: [
        "緯創",
        "緯創資通",
        "Wistron",
        "Wistron Corp",
        "Wistron Corporation",
        "3231",
        "3231.TW",
    ],
}

MAX_CHARS = 5000
MIN_CHARS = 50


def register_jieba_custom(words: list[str]) -> None:
    for w in words:
        jieba.add_word(w, freq=10**6)


def load_stopwords(path: Path) -> set[str]:
    protected = {
        "世芯",
        "cowos",
        "asic",
        "輝達",
        "ai晶片",
        "nvidia",
        "alchip",
        "廣達",
        "quanta",
        "緯創",
        "wistron",
    }
    words: set[str] = set()
    if not path.is_file():
        return words
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if not w or w.startswith("#"):
            continue
        wl = w.lower()
        if wl in protected or w in protected:
            continue
        words.add(w.lower())
        words.add(w)
    return words


def combined_text_for_filter(row: pd.Series) -> str:
    t = str(row.get("title", "") or "")
    c = str(row.get("content", "") or "")
    raw = str(row.get("clean_raw_text", "") or "")
    if t or c:
        return (t + " " + c).strip()
    return raw.strip()


def row_matches_keyword(text: str, keywords: list[str]) -> bool:
    if not text:
        return False
    tl = text.lower()
    for kw in keywords:
        # For latin keywords, match case-insensitively.
        if any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in kw):
            if kw.lower() in tl:
                return True
        else:
            if kw in text:
                return True
    return False


def strip_numeric_list_noise(text: str) -> str:
    out_lines: list[str] = []
    for line in text.splitlines():
        if NUMERIC_LIST_LINE.match(line) and len(line.strip()) < 80:
            continue
        out_lines.append(line)
    return " ".join(out_lines)


def clean_for_length(text: str) -> tuple[str, bool]:
    """Return (cleaned_text, was_truncated)."""
    if not isinstance(text, str):
        text = ""
    text = text.replace("\r", " ").replace("\n", " ")
    text = URL_RE.sub(" ", text)
    for pat in DATE_PATTERNS:
        text = pat.sub(" ", text)
    text = strip_numeric_list_noise(text)
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    truncated = len(text) > MAX_CHARS
    if truncated:
        text = text[:MAX_CHARS]
    return text, truncated


def tokenize_cleaned(text: str, stop: set[str]) -> tuple[str, str]:
    if not text:
        return "", ""
    toks: list[str] = []
    for w in jieba.cut(text, cut_all=False):
        w = w.strip()
        if len(w) < 2:
            continue
        if w.lower() in stop or w in stop:
            continue
        if NOISE_TOKENS.match(w):
            continue
        toks.append(w)
    token_str = " ".join(toks)
    return token_str, token_str


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--company-id", type=int, default=3661)
    args = parser.parse_args()
    cid = int(args.company_id)
    ensure_dirs()
    out_dir = output_reports_dir(cid)
    out_dir.mkdir(parents=True, exist_ok=True)

    keywords = KEYWORDS_BY_COMPANY_ID.get(cid)
    if not keywords:
        print(
            f"[preprocess_articles] Missing keyword list for company_id={cid}.",
            file=sys.stderr,
        )
        return 1

    register_jieba_custom(JIEBA_CUSTOM_BY_COMPANY_ID.get(cid, keywords))

    stop_path = DATA_PROCESSED / "stopwords.txt"
    stop = load_stopwords(stop_path)
    print(f"[preprocess_articles] Loaded {len(stop)} stopword entries from {stop_path}")

    labeled_files = sorted(DATA_LABELED.glob(f"articles_{cid}_N*_K*_labeled.csv"))
    if not labeled_files:
        print(f"[preprocess_articles] No labeled CSVs in {DATA_LABELED}", file=sys.stderr)
        return 1

    summary_rows: list[dict] = []

    for lp in labeled_files:
        dataset_name = lp.name.replace("_labeled.csv", "")
        print(f"[preprocess_articles] Processing {lp.name} …")
        df = pd.read_csv(lp)
        if "clean_raw_text" not in df.columns:
            print(f"[preprocess_articles] Missing clean_raw_text in {lp}", file=sys.stderr)
            return 1

        rows_before = len(df)

        # A: dedupe by clean_raw_text (first wins)
        crt = df["clean_raw_text"].fillna("").astype(str)
        dup_mask = crt.duplicated(keep="first")
        duplicates_removed = int(dup_mask.sum())
        df = df.loc[~dup_mask].reset_index(drop=True)
        print(f"[preprocess_articles]   duplicates_removed={duplicates_removed}")

        # C: keyword filter on combined title+content / clean_raw_text
        comb = df.apply(combined_text_for_filter, axis=1)
        kw_mask = comb.map(lambda t: row_matches_keyword(str(t), keywords))
        irrelevant_removed = int((~kw_mask).sum())
        df = df.loc[kw_mask].reset_index(drop=True)
        print(f"[preprocess_articles]   irrelevant_removed={irrelevant_removed}")

        long_truncated = 0
        short_removed = 0
        recs: list[dict] = []
        for _, row in df.iterrows():
            base = str(row.get("clean_raw_text", "") or "")
            if not base.strip():
                base = combined_text_for_filter(row)
            cleaned, trunc = clean_for_length(base)
            if trunc:
                long_truncated += 1
            if len(cleaned) < MIN_CHARS:
                short_removed += 1
                continue
            c, tok = tokenize_cleaned(cleaned, stop)
            if not str(tok).strip():
                continue
            r = row.to_dict()
            r["clean_text"] = c
            r["tokens"] = tok
            recs.append(r)

        df = pd.DataFrame(recs)
        if df.empty:
            print("[preprocess_articles]   Warning: no rows left after cleaning.", file=sys.stderr)
            rows_after = 0
            up_count = down_count = 0
        else:
            rows_after = len(df)
            up_count = int((df["label"].astype(str).str.lower() == "up").sum())
            down_count = int((df["label"].astype(str).str.lower() == "down").sum())
        print(f"[preprocess_articles]   short_removed={short_removed} long_truncated={long_truncated}")
        print(f"[preprocess_articles]   rows_after={rows_after}")

        summary_rows.append(
            {
                "dataset_name": dataset_name,
                "rows_before": rows_before,
                "duplicates_removed": duplicates_removed,
                "short_removed": short_removed,
                "irrelevant_removed": irrelevant_removed,
                "long_truncated": long_truncated,
                "rows_after": rows_after,
                "up_count": up_count,
                "down_count": down_count,
            }
        )

        out = DATA_PROCESSED / lp.name.replace("_labeled.csv", "_processed.csv")
        cols = ["no", "article_date", "clean_text", "tokens", "label", "return_N"]
        miss = [c for c in cols if c not in df.columns]
        if miss:
            print(f"[preprocess_articles] Missing columns {miss} in {lp}", file=sys.stderr)
            return 1
        if not df.empty:
            df[cols].to_csv(out, index=False, encoding="utf-8-sig")
            print(f"[preprocess_articles] Wrote {len(df)} rows -> {out}")
        else:
            pd.DataFrame(columns=cols).to_csv(out, index=False, encoding="utf-8-sig")
            print(f"[preprocess_articles] Wrote empty {out}", file=sys.stderr)

    summ_path = out_dir / "preprocess_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summ_path, index=False, encoding="utf-8-sig")
    print(f"[preprocess_articles] Wrote {summ_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
