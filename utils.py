"""Shared utilities for the drone-od-pipeline."""

import torch.nn as nn


def patch_aattn_compat(model: nn.Module) -> None:
    """Fix AAttn modules pickled before ultralytics added the all_head_dim attr.

    Older YOLO12 checkpoints (released with ultralytics < 8.4.x) were saved via
    pickle without the ``all_head_dim`` instance attribute that newer code expects
    in ``AAttn.forward``.  This one-liner adds the missing attribute in-place so
    the model can run on any recent ultralytics version.
    """
    for m in model.modules():
        if type(m).__name__ == "AAttn" and not hasattr(m, "all_head_dim"):
            m.all_head_dim = m.head_dim * m.num_heads
