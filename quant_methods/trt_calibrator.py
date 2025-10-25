import logging
import json
from typing import List, Optional

import numpy as np

try:
    import tensorrt as trt
except Exception:  # pragma: no cover - optional dependency at scaffold time
    trt = None


logger = logging.getLogger(__name__)


class BertCalibrator:
    """
    Skeleton INT8 calibrator for TensorRT. Wraps TRT APIs if available.
    """

    def __init__(self, calib_file: str, batch_size: int, seq_len: int, cache_path: Optional[str] = None):
        if trt is None:
            raise RuntimeError("TensorRT not available; install TensorRT to use the calibrator.")
        self.cache_path = cache_path
        self.batch_size = batch_size
        self.seq_len = seq_len
        with open(calib_file, "r", encoding="utf-8") as f:
            # Accept lines with either {'input_ids': [...]} or {'text': '...'}
            # For 'text', a real impl should tokenize; this skeleton assumes pre-tokenized for simplicity.
            self.samples: List[List[int]] = []
            for line in f:
                obj = json.loads(line)
                if "input_ids" in obj:
                    self.samples.append(obj["input_ids"])
                elif "text" in obj:
                    # Placeholder: map to dummy ids
                    self.samples.append([101] + [999] * (seq_len - 2) + [102])
        self.current = 0

        # TensorRT calibrator base
        class _Calib(trt.IInt8EntropyCalibrator2):
            def __init__(s):  # noqa: N805
                super().__init__()

        self._base = _Calib()

    # Expose required TRT calibrator methods via composition
    def get_batch_size(self):  # TensorRT calls
        return self.batch_size

    def get_batch(self, names):  # TensorRT calls
        if self.current + self.batch_size > len(self.samples):
            return None
        batch = self.samples[self.current:self.current + self.batch_size]
        self.current += self.batch_size
        # Allocate and return device pointers in a real implementation.
        # Skeleton returns CPU numpy arrays for illustration only.
        arr = np.array(batch, dtype=np.int32)
        return [arr]

    def read_calibration_cache(self):  # TensorRT calls
        if not self.cache_path:
            return None
        try:
            with open(self.cache_path, "rb") as f:
                cache = f.read()
                logger.info("Loaded calibration cache from %s", self.cache_path)
                return cache
        except FileNotFoundError:
            return None

    def write_calibration_cache(self, cache):  # TensorRT calls
        if not self.cache_path:
            return
        with open(self.cache_path, "wb") as f:
            f.write(cache)
        logger.info("Wrote calibration cache to %s", self.cache_path)
