"""
Reproducibility utilities.
Sets seeds for Python, NumPy, PyTorch, and CUDA back-ends.
"""

import os
import random
from typing import Optional

import numpy as np
import torch

from utils.logger import get_logger

logger = get_logger(__name__)


def set_global_seed(seed: Optional[int] = None) -> int:
    """
    Set all random seeds for reproducibility.

    Args:
        seed: Integer seed. Falls back to ``config.RANDOM_SEED`` when *None*.

    Returns:
        The seed that was applied.
    """
    if seed is None:
        from config import RANDOM_SEED
        seed = RANDOM_SEED

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic algorithms (may reduce speed slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

    logger.info("Global seed set to %d", seed)
    return seed
