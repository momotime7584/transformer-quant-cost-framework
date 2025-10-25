from typing import Any

import numpy as np

try:
    from trt_pipeline.run_tensorrt import load_engine as load_trt_engine
except Exception:  # pragma: no cover
    load_trt_engine = None


def load_engine(path: str) -> Any:
    if path.endswith(".plan"):
        if load_trt_engine is None:
            raise RuntimeError("TensorRT engine requested but runtime not available")
        return load_trt_engine(path)
    raise ValueError(f"Unknown engine type for path: {path}")


def run_inference(runner: Any, text: str) -> dict:
    # In a real implementation, tokenize text -> input_ids/attention_mask
    # Here we produce dummy inputs to illustrate.
    batch, seq_len = 1, 128
    input_ids = np.random.randint(10, 20000, size=(batch, seq_len), dtype=np.int32)
    attention_mask = np.ones_like(input_ids, dtype=np.int32)
    try:
        output = runner(input_ids, attention_mask)
    except NotImplementedError:
        output = None
    return {"logits": None if output is None else "..."}
