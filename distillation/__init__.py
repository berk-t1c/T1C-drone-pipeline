from .losses import ChannelWiseDistillationLoss, LogitDistillationLoss
from .kd_trainer import KDDetectionTrainer

__all__ = [
    "ChannelWiseDistillationLoss",
    "LogitDistillationLoss",
    "KDDetectionTrainer",
]
