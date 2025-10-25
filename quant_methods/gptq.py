import copy
import logging
from typing import Any

import torch


logger = logging.getLogger(__name__)


def apply_gptq(model: torch.nn.Module, calib_dataloader: Any, bitwidth: int = 8) -> torch.nn.Module:
    """
    Approximate GPTQ-style weight-only quantization (skeleton).

    Args:
        model: Transformer model (e.g., DistilBERT)
        calib_dataloader: representative inputs for Hessian approx/statistics
        bitwidth: number of bits for weights (commonly 8, 4)

    Returns:
        New model with quantized weights (skeleton: no-op) and attached metadata.
    """
    if bitwidth not in (4, 8):
        logger.warning("Unusual bitwidth %s; typically 4 or 8.", bitwidth)

    new_model = copy.deepcopy(model).eval()

    # Skeleton: In a full GPTQ, you'd collect a Hessian approximation per Linear layer
    # using calibration data, then solve for optimal rounding to int grid with per-channel scales.
    logger.info("Collecting layer statistics for GPTQ (skeleton)...")
    with torch.no_grad():
        for _ in range(2):
            for batch in calib_dataloader:
                _ = new_model(**batch)
                break

    # Attach simple metadata to indicate quantization intent
    setattr(new_model, "_gptq_bitwidth", bitwidth)
    logger.info("Applied GPTQ skeleton (no-op quantization) with bitwidth=%d.", bitwidth)
    return new_model
