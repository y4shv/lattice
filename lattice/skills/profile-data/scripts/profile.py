"""Print a Markdown profile of a tabular dataset."""
import argparse
import sys

import pandas as pd


def load(path):
    p = path.lower()
    if p.endswith((".parquet", ".pq")):
        return pd.read_parquet(path)
    if p.endswith((".jsonl", ".ndjson")):
        return pd.read_json(path, lines=True)
    if p.endswith(".json"):
        return pd.read_json(path)
    if p.endswith((".tsv", ".tab")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--target", help="Target column, for balance and leakage hints")
    args = ap.parse_args()

    df = load(args.path)
    print(f"# Profile of `{args.path}`\n")
    print(f"- Rows: {len(df):,}\n- Columns: {df.shape[1]}\n- Duplicate rows: {df.duplicated().sum():,}\n")

    print("## Columns\n\n| column | dtype | missing | unique |\n|---|---|---|---|")
    for c in df.columns:
        print(f"| {c} | {df[c].dtype} | {df[c].isna().sum():,} ({df[c].isna().mean():.1%}) | {df[c].nunique():,} |")

    num = df.select_dtypes("number")
    if not num.empty:
        print("\n## Numeric summary\n")
        print(num.describe().T.round(4).to_markdown())

    cat = df.select_dtypes(exclude="number")
    for c in cat.columns[:10]:
        print(f"\n### Top values of `{c}`\n")
        print(df[c].value_counts().head(8).to_markdown())

    if args.target:
        if args.target not in df.columns:
            sys.exit(f"Target column '{args.target}' not found")
        y = df[args.target]
        print(f"\n## Target `{args.target}`\n")
        if y.nunique() <= 20:
            print(y.value_counts(normalize=True).round(4).to_markdown())
        else:
            print(y.describe().round(4).to_markdown())
        yn = pd.to_numeric(y, errors="coerce") if y.dtype != object else pd.Series(y.astype("category").cat.codes)
        corr = num.drop(columns=[args.target], errors="ignore").corrwith(yn).abs().sort_values(ascending=False)
        hints = corr[corr > 0.95]
        if len(hints):
            print("\n**Possible leakage** (|correlation| > 0.95 with the target):")
            for name, value in hints.items():
                print(f"- `{name}`: {value:.3f}")


if __name__ == "__main__":
    main()
