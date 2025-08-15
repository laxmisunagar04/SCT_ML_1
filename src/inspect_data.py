
"""
inspect_data.py — Beginner-friendly, one-shot data inspection script.

Usage:
    python src/inspect_data.py --data data/house_prices_sample.csv --outdir artifacts/explore

What it does:
  1) Loads the CSV
  2) Prints: head (first rows), dtypes/nulls (info), summary statistics (describe),
     missing values per column, number of duplicate rows, and correlation matrix
  3) Saves quick plots (histograms for each numeric column + scatter vs target)
"""

import argparse
from pathlib import Path
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def save_text(text, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)

def main():
    parser = argparse.ArgumentParser(description="Run a quick data health check on a CSV file.")
    parser.add_argument("--data", required=True, help="Path to CSV file")
    parser.add_argument("--target", default="price", help="Target column name (default: price)")
    parser.add_argument("--outdir", default="artifacts/explore", help="Folder to save plots/text outputs")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) Load
    df = pd.read_csv(args.data)

    # 2) Head
    head_txt = df.head(10).to_string(index=False)
    print("\n=== HEAD (first 10 rows) ===")
    print(head_txt)
    save_text(head_txt, outdir / "head.txt")

    # 3) Info (capture to string)
    buf = io.StringIO()
    df.info(buf=buf)
    info_txt = buf.getvalue()
    print("\n=== INFO (dtypes & non-null counts) ===")
    print(info_txt)
    save_text(info_txt, outdir / "info.txt")

    # 4) Describe
    desc = df.describe(include='all')
    desc_txt = desc.to_string()
    print("\n=== DESCRIBE (summary statistics) ===")
    print(desc_txt)
    save_text(desc_txt, outdir / "describe.txt")

    # 5) Missing values
    missing = df.isna().sum().sort_values(ascending=False)
    missing_txt = missing.to_string()
    print("\n=== MISSING VALUES PER COLUMN ===")
    print(missing_txt)
    save_text(missing_txt, outdir / "missing_values.txt")

    # 6) Duplicates
    dup_count = int(df.duplicated().sum())
    dup_txt = f"Duplicate rows: {dup_count}"
    print("\n=== DUPLICATES ===")
    print(dup_txt)
    save_text(dup_txt, outdir / "duplicates.txt")

    # 7) Correlation matrix (numeric only)
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        corr = num_df.corr(numeric_only=True)
        corr_txt = corr.to_string()
        print("\n=== CORRELATION MATRIX (numeric) ===")
        print(corr_txt)
        save_text(corr_txt, outdir / "correlation_matrix.txt")
    else:
        print("\n(No numeric columns found for correlation.)")

    # 8) Plots
    # Histograms
    for col in num_df.columns:
        plt.figure()
        df[col].hist(bins=30)
        plt.title(f"Histogram: {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.savefig(outdir / f"hist_{col}.png", bbox_inches="tight")
        plt.close()

    # Scatter vs target (if target exists and is numeric)
    if args.target in df.columns and np.issubdtype(df[args.target].dtype, np.number):
        for col in num_df.columns:
            if col == args.target: 
                continue
            plt.figure()
            plt.scatter(df[col], df[args.target], alpha=0.6)
            plt.xlabel(col)
            plt.ylabel(args.target)
            plt.title(f"{args.target} vs {col}")
            plt.savefig(outdir / f"scatter_{args.target}_vs_{col}.png", bbox_inches="tight")
            plt.close()

    print(f"\nAll summaries saved to: {outdir.resolve()}")
    print("Done.")

if __name__ == "__main__":
    main()
