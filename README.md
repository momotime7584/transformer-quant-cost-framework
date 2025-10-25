# Transformer Quantization Cost Framework

End-to-end framework to quantize Transformer models, build TensorRT engines, benchmark latency/memory, measure accuracy, and convert performance into dollars per 1k requests. Includes a FastAPI service and deployment scaffolding.

## Highlights
- Compare FP16 vs INT8 (vanilla), SmoothQuant INT8, and GPTQ weight-only.
- Build optimized TensorRT engines with mixed precision where needed.
- Benchmark latency, p95, throughput, and peak VRAM.
- Convert latency/throughput into cost using configurable GPU hourly rates.
- Serve engines behind a unified API and ship with container/K8s scaffolding.

## Folder structure
```
transformer-quant-cost-framework/
├── README.md
├── requirements.txt
├── config/
│   ├── model_config.yaml
│   ├── cost_config.yaml
│   └── runtime_config.yaml
├── data/
│   ├── calib_samples.jsonl
│   └── eval_dataset.jsonl
├── models/
│   ├── fp16/.gitkeep
│   ├── smoothquant/.gitkeep
│   ├── gptq/.gitkeep
│   ├── onnx/.gitkeep
│   └── trt_engines/.gitkeep
├── quant_methods/
│   ├── smoothquant.py
│   ├── gptq.py
│   └── trt_calibrator.py
├── trt_pipeline/
│   ├── export_to_onnx.py
│   ├── build_tensorrt_engine.py
│   ├── run_tensorrt.py
│   └── trt_utils.py
├── evaluation/
│   ├── eval_accuracy.py
│   ├── benchmark_latency.py
│   ├── estimate_cost.py
│   └── make_report.py
├── service/
│   ├── api_server.py
│   ├── engine_loader.py
│   ├── dockerfile
│   └── k8s_deploy.yaml
└── notebooks/
    ├── 01_calibration_inspection.ipynb
    ├── 02_latency_vs_accuracy.ipynb
    └── 03_cost_curve.ipynb
```

## Quickstart
1) Prepare environment and data
- Install Python 3.10+ and a CUDA-enabled PyTorch + TensorRT environment.
- Fill `data/calib_samples.jsonl` and `data/eval_dataset.jsonl` with your texts/labels.

2) Export to ONNX
- Use `trt_pipeline/export_to_onnx.py` to export FP16 and quantized variants to ONNX. Fixed seq_len (e.g., 128) is recommended for best TensorRT optimizations.

3) Build TensorRT engines
- Use `trt_pipeline/build_tensorrt_engine.py` to build FP16 and INT8 engines. Attach a calibrator for INT8 and keep sensitive layers in FP16/FP32 (mixed precision).

4) Benchmark and evaluate
- Run `evaluation/benchmark_latency.py` to measure avg/p95 latency, throughput, and peak VRAM.
- Run `evaluation/eval_accuracy.py` to compute accuracy/F1/perplexity on the eval set.

5) Convert to cost and report
- Run `evaluation/estimate_cost.py` to compute $/1k requests using `config/cost_config.yaml`.
- Aggregate with `evaluation/make_report.py` and visualize in `notebooks/`.

6) Serve
- Start `service/api_server.py` to expose `/infer?engine={fp16|int8|sq|gptq}` via FastAPI.

## Notes
- SmoothQuant preconditions activations to stabilize INT8. GPTQ focuses on weight-only quant, often yielding smaller accuracy loss.
- Calibration quality matters. Use representative texts for the target domain.
- Mixed precision is key: keep softmax/layernorm/attention score sensitive ops in higher precision.

## Disclaimer
This repo provides runnable scaffolding. You’ll need NVIDIA drivers, CUDA, TensorRT, PyTorch builds, and appropriate GPUs for actual engine builds and measurements.