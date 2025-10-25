import copy
import logging
from typing import Any

import torch


logger = logging.getLogger(__name__)


def apply_smoothquant(model: torch.nn.Module, calib_dataloader: Any, alpha: float = 0.5) -> torch.nn.Module:
    """
    Apply a simplified SmoothQuant-style preconditioning: shift a portion of activation scale
    into the weights to flatten activation ranges and stabilize INT8 calibration.

    Args:
        model: HuggingFace-style Transformer (e.g., DistilBERT)
        calib_dataloader: Iterable yielding dicts with 'input_ids' and 'attention_mask'
        alpha: Fraction of activation scale absorbed into weights (0..1)

    Returns:
        A new model with rescaled weights (shallow copy for skeleton).
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")

    new_model = copy.deepcopy(model).eval()
    logger.info("Collecting activation stats for SmoothQuant (skeleton)...")

    # Skeleton: gather per-channel activation stats per Linear layer
    # In a full implementation, you'd register forward hooks to record activation ranges
    # and then rescale weights accordingly.
    with torch.no_grad():
        for _ in range(2):  # few passes just to trigger hooks in real impl
            for batch in calib_dataloader:
                _ = new_model(**batch)
                break

    logger.info("Rescaling weights based on activation stats (skeleton, no-op).")
    # NOTE: This skeleton does not actually rescale. Insert logic per layer:
    # - For each Linear: compute s_act (per-channel), then W' = W * s_act^alpha and scale activations by s_act^(1-alpha)
    return new_model
