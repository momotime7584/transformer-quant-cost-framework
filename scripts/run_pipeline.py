import argparse
import json
from pathlib import Path

import yaml

from trt_pipeline.export_to_onnx import export_to_onnx
from evaluation.benchmark_latency import main as bench_main  # not ideal, but reuse via CLI style
from evaluation.estimate_cost import main as cost_main


def run_export(cfg):
    export = cfg["export"]
    paths = cfg["paths"]
    export_to_onnx(
        model_path_pt=paths["fp16_pt"],
        onnx_out=paths["onnx_fp16"],
        seq_len=export["seq_len"],
        batch_size=export["batch_size"],
        model_name=cfg.get("model_name", "distilbert-base-uncased"),
    )


def run_bench(engine_path: str, batch: int, seq_len: int, out_json: str):
    import sys
    sys.argv = [
        "bench", "--engine", engine_path, "--batch", str(batch),
        "--seq_len", str(seq_len), "--out", out_json,
    ]
    bench_main()


def run_cost(bench_json: str, cost_yaml: str, gpu: str, out_json: str):
    import sys
    argv = ["cost", "--bench_json", bench_json, "--cost_yaml", cost_yaml, "--out", out_json]
    if gpu:
        argv.extend(["--gpu", gpu])
    sys.argv = argv
    cost_main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_yaml", default="config/model_config.yaml")
    parser.add_argument("--cost_yaml", default="config/cost_config.yaml")
    parser.add_argument("--runtime_yaml", default="config/runtime_config.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.model_yaml, "r", encoding="utf-8"))
    runtime = yaml.safe_load(open(args.runtime_yaml, "r", encoding="utf-8"))

    # 1) Export FP16 to ONNX (if not exists)
    Path(cfg["paths"]["onnx_fp16"]).parent.mkdir(parents=True, exist_ok=True)
    if not Path(cfg["paths"]["onnx_fp16"]).exists():
        run_export(cfg)

    # 2) Benchmark ONNX (ORT)
    Path("reports").mkdir(parents=True, exist_ok=True)
    bench_out = "reports/fp16_onnx_benchmark_result.json"
    run_bench(cfg["paths"]["onnx_fp16"], runtime["batch_size"], runtime["seq_len"], bench_out)

    # 3) Compute cost
    cost_out = "reports/fp16_onnx_cost_result.json"
    gpu = yaml.safe_load(open(args.cost_yaml)) .get("default_gpu")
    run_cost(bench_out, args.cost_yaml, gpu, cost_out)

    print("Pipeline done.")
    print(json.dumps({"bench_json": bench_out, "cost_json": cost_out}, indent=2))


if __name__ == "__main__":
    main()
