from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot(csv_path: Path, png_path: Path, title: str) -> None:
    df = pd.read_csv(csv_path)
    if "month" not in df.columns or "accuracy" not in df.columns:
        raise ValueError("CSV must contain columns: month, accuracy")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["month"], df["accuracy"], marker="o", linewidth=2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Month")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
        tick.set_ha("right")
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", required=True)
    args = p.parse_args()

    plot(Path(args.csv), Path(args.out), args.title)
    print(f"[plot_monthly_from_csv] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

