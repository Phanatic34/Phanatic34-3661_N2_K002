"""Label only the selected dataset: 3661 N=2 K=0.02.

Reads:
- data/raw/articles_3661_raw.csv (created by src.extract_raw_articles)

Loads prices from MySQL via src.db + src.utils.load_prices

Writes:
- data/labeled/articles_3661_N2_K002_labeled.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.db import get_engine
from src.utils import load_prices, return_n_for_article_date, ternary_label


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--company-id", type=int, default=3661)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--k", type=float, default=0.02)
    args = p.parse_args()

    cid = int(args.company_id)
    n = int(args.n)
    k = float(args.k)

    root = Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / f"articles_{cid}_raw.csv"
    out_path = root / "data" / "labeled" / f"articles_{cid}_N{n}_K002_labeled.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    art = pd.read_csv(raw_path)
    art["post_time"] = pd.to_datetime(art["post_time"])
    art["article_date"] = pd.to_datetime(art["article_date"]).dt.normalize()

    engine = get_engine()
    prices = load_prices(engine, cid)

    rows: list[dict] = []
    for _, r in art.iterrows():
        d = pd.Timestamp(r["article_date"]).normalize()
        pack = return_n_for_article_date(d, prices, n)
        if pack is None:
            continue
        base_td, fut_td, bc, fc, ret = pack
        lab = ternary_label(float(ret), k)
        if lab == "neutral":
            continue
        rows.append(
            {
                "no": r["no"],
                "article_date": d,
                "post_time": r["post_time"],
                "title": r.get("title", ""),
                "content": r.get("content", ""),
                "clean_raw_text": r.get("clean_raw_text", ""),
                "base_trade_date": base_td,
                "future_trade_date": fut_td,
                "base_close": bc,
                "future_close": fc,
                "return_N": float(ret),
                "label": lab,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[label_selected] wrote {len(df)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

