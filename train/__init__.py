"""Heterogeneous multi-GPU continued pretraining for Teutonic challengers.

Each GPU independently fine-tunes a copy of the king with a *different*
optimizer / regularizer / parameter-efficient method. After training, the
expert checkpoints are merged (TIES + DARE, val-weighted soup, Fisher) into
a single challenger that keeps the king's config.json byte-compatible.

Launch::

    python -m train --king /path/to/king --output /path/to/challenger \\
        --data /path/to/npy_shards --steps 1000 --gpus 0,1,2,3,4,5,6,7
"""

from .config import TrainConfig
from .launcher import launch

__all__ = ["TrainConfig", "launch"]
