from typing import Any

import numpy as np
import onnxruntime as ort


class ORTRunner:
    def __init__(self, onnx_path: str):
        providers = [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
            "CPUExecutionProvider",
        ]
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        inputs = self.session.get_inputs()
        self.input_names = [i.name for i in inputs]
        outputs = self.session.get_outputs()
        self.output_names = [o.name for o in outputs]

    def __call__(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> Any:
        feeds = {
            self.input_names[0]: input_ids.astype(np.int64),
            self.input_names[1]: attention_mask.astype(np.int64),
        }
        return self.session.run(self.output_names, feeds)


def load_engine(onnx_path: str) -> ORTRunner:
    return ORTRunner(onnx_path)
