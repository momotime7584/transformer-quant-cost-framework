import argparse
import json
from typing import Optional

import yaml


def estimate_cost(latency_ms: float, cost_per_hour_usd: float, parallelism: int = 1) -> float:
    sec_per_req = latency_ms / 1000.0
    sec_for_1000 = sec_per_req * (1000 / max(1, parallelism))
    hour_for_1000 = sec_for_1000 / 3600.0
    usd_per_1000 = hour_for_1000 * cost_per_hour_usd
    return float(usd_per_1000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench_json", required=True, help="Path to benchmark JSON (contains avg_ms)")
    parser.add_argument("--cost_yaml", required=True, help="Path to cost_config.yaml")
    parser.add_argument("--gpu", default=None, help="GPU key in config (overrides default_gpu)")
    parser.add_argument("--parallelism", type=int, default=None, help="Override parallelism")
    parser.add_argument("--out", default="cost_result.json")
    args = parser.parse_args()

    with open(args.bench_json, "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(args.cost_yaml, "r", encoding="utf-8") as f:
        cost_conf = yaml.safe_load(f)

    gpu_key: str = args.gpu or cost_conf.get("default_gpu")
    cost_per_hour_usd: Optional[float] = cost_conf.get("gpu_hourly_usd", {}).get(gpu_key)
    if cost_per_hour_usd is None:
        raise SystemExit(f"GPU key '{gpu_key}' not found in cost_config.yaml")
    parallelism = args.parallelism or int(cost_conf.get("cost_calculation", {}).get("parallelism", 1))

    latency_ms = float(bench.get("avg_ms"))
    usd_per_1000 = estimate_cost(latency_ms, cost_per_hour_usd, parallelism)
    out = {
        "plan": bench.get("plan"),
        "gpu": gpu_key,
        "avg_ms": latency_ms,
        "parallelism": parallelism,
        "usd_per_1000": usd_per_1000,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
