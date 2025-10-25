import argparse
import glob
import json
from pathlib import Path

import pandas as pd


def load_jsons(patterns):
    rows = []
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            try:
                rows.append(json.load(open(p, "r", encoding="utf-8")))
            except Exception:
                pass
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench_glob", default="**/*benchmark*.json")
    parser.add_argument("--acc_glob", default="**/*accuracy*.json")
    parser.add_argument("--cost_glob", default="**/*cost*.json")
    parser.add_argument("--out_csv", default="reports/summary.csv")
    parser.add_argument("--out_md", default="reports/summary.md")
    args = parser.parse_args()

    Path("reports").mkdir(parents=True, exist_ok=True)

    bench = pd.DataFrame(load_jsons([args.bench_glob]))
    acc = pd.DataFrame(load_jsons([args.acc_glob]))
    cost = pd.DataFrame(load_jsons([args.cost_glob]))

    # Merge on plan/model if available; otherwise keep separate and write multiple sheets-equivalent
    df = bench
    if not acc.empty:
        # acc uses 'model' as identifier in our evaluator; rename for join when possible
        if 'plan' in bench.columns and 'model' in acc.columns:
            df = df.merge(acc.rename(columns={'model': 'plan'}), how='left', on='plan')
        else:
            df = df
    if not cost.empty:
        if 'plan' in df.columns and 'plan' in cost.columns:
            df = df.merge(cost, how='left', on='plan', suffixes=("", "_cost"))

    df.to_csv(args.out_csv, index=False)

    # Simple Markdown table
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("# Summary Report\n\n")
        if not df.empty:
            f.write(df.to_markdown(index=False))
        else:
            f.write("No results found. Run benchmarks and evaluations first.")

    print(f"Wrote {args.out_csv} and {args.out_md}")


if __name__ == "__main__":
    main()
import argparse
import glob
import json
import os
from typing import List

import pandas as pd


def collect_json(patterns: List[str]) -> List[dict]:
    records = []
    for pat in patterns:
        for path in glob.glob(pat):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    records.append(json.load(f))
            except Exception:
                pass
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench_glob", default="**/*benchmark*.json", help="Glob for benchmark JSONs")
    parser.add_argument("--acc_glob", default="**/*accuracy*.json", help="Glob for accuracy JSONs")
    parser.add_argument("--cost_glob", default="**/*cost*.json", help="Glob for cost JSONs")
    parser.add_argument("--out_csv", default="reports/summary.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    bench = collect_json([args.bench_glob])
    acc = collect_json([args.acc_glob])
    cost = collect_json([args.cost_glob])

    df_bench = pd.DataFrame(bench)
    df_acc = pd.DataFrame(acc)
    df_cost = pd.DataFrame(cost)

    # Merge on model/plan keys where possible
    df = df_bench.merge(df_cost, how="outer", on=["plan", "avg_ms"], suffixes=("_bench", "_cost"))
    if not df_acc.empty:
        # If accuracy keyed by model path, try to merge approximately
        df = df.merge(df_acc, how="left", left_on="plan", right_on="model")

    df.to_csv(args.out_csv, index=False)
    print(f"Wrote summary to {args.out_csv}")


if __name__ == "__main__":
    main()
