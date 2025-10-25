import argparse
import json
import time
from statistics import mean

import numpy as np

from trt_pipeline.trt_utils import gpu_mem_used_mb, get_logger
from trt_pipeline.ort_runner import load_engine as load_ort_engine
try:
    from trt_pipeline.run_tensorrt import load_engine as load_trt_engine
except Exception:
    load_trt_engine = None


def measure_latency(engine_runner, input_ids: np.ndarray, attention_mask: np.ndarray, n_warmup=20, n_runs=100):
    latencies = []
    for _ in range(n_warmup):
        try:
            _ = engine_runner(input_ids, attention_mask)
        except NotImplementedError:
            break

    for _ in range(n_runs):
        t0 = time.time()
        try:
            _ = engine_runner(input_ids, attention_mask)
        except NotImplementedError:
            break
        t1 = time.time()
        latencies.append((t1 - t0) * 1000.0)

    if not latencies:
        return None, None
    latencies.sort()
    avg = mean(latencies)
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    return avg, p95


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, help="Path to engine (.plan or .onnx)")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", type=str, default="benchmark_result.json")
    args = parser.parse_args()

    logger = get_logger(__name__)
    # Pick runner by extension
    if args.engine.endswith('.plan'):
        if load_trt_engine is None:
            raise SystemExit("TensorRT unavailable but .plan provided. Install TRT or pass an .onnx file.")
        runner = load_trt_engine(args.engine)
    elif args.engine.endswith('.onnx'):
        runner = load_ort_engine(args.engine)
    else:
        raise SystemExit("Unsupported engine file. Use .plan (TRT) or .onnx (ORT).")

    input_ids = np.random.randint(10, 20000, size=(args.batch, args.seq_len), dtype=np.int32)
    attention_mask = np.ones_like(input_ids, dtype=np.int32)

    mem_before = gpu_mem_used_mb()
    avg, p95 = measure_latency(runner, input_ids, attention_mask, args.warmup, args.runs)
    mem_after = gpu_mem_used_mb()

    result = {
        "plan": args.engine,
        "batch": args.batch,
        "seq_len": args.seq_len,
        "avg_ms": avg,
        "p95_ms": p95,
        "peak_mem_mb": max(mem_before, mem_after),
        "timestamp": time.time(),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    logger.info("Saved benchmark result to %s", args.out)


if __name__ == "__main__":
    main()
