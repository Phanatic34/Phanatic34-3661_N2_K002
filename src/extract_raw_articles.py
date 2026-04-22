"""Extract company-related articles from bda2026.stock_text into CSV."""

from __future__ import annotations

import src.thread_limits  # noqa: F401

import argparse
import sys

import pandas as pd

from src.config import (
    COMPANY_ID,
    DATA_RAW,
    POST_TIME_END_EXCLUSIVE,
    POST_TIME_START,
    QUERIES,
    ensure_dirs,
)
from src.db import get_engine


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract raw articles for company keyword set.")
    parser.add_argument("--company-id", type=int, default=COMPANY_ID)
    args = parser.parse_args()
    cid = int(args.company_id)

    ensure_dirs()
    sql_path = QUERIES / f"extract_articles_{cid}_raw.sql"
    if not sql_path.is_file():
        print(f"[extract_raw_articles] Missing SQL file: {sql_path}", file=sys.stderr)
        return 1

    sql = sql_path.read_text(encoding="utf-8")
    # Strip trailing semicolon for some drivers if needed
    sql = sql.strip().rstrip(";")

    print(f"[extract_raw_articles] Connecting to MySQL (company_id context={cid}) …")
    engine = get_engine()
    print(
        f"[extract_raw_articles] Running extraction (window {POST_TIME_START} .. "
        f"{POST_TIME_END_EXCLUSIVE}) …"
    )
    df = pd.read_sql(sql, engine)
    if df.empty:
        print("[extract_raw_articles] Warning: query returned zero rows.", file=sys.stderr)

    need_cols = [
        "no",
        "post_time",
        "article_date",
        "title",
        "content",
        "clean_raw_text",
        "s_name",
        "page_url",
    ]
    for c in need_cols:
        if c not in df.columns:
            print(f"[extract_raw_articles] Missing column {c!r} in result.", file=sys.stderr)
            return 1

    if "clean_raw_text" in df.columns:
        df["clean_raw_text"] = (
            df["clean_raw_text"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        )

    out = DATA_RAW / f"articles_{cid}_raw.csv"
    df[need_cols].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[extract_raw_articles] Wrote {len(df)} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
