"""Knowledge distillation loss functions.

Implements two complementary distillation strategies:
- CWD (Channel-Wise Distillation): aligns intermediate feature maps
- Logit KD: matches soft classification distributions via KL divergence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelWiseDistillationLoss(nn.Module):
    """Channel-Wise Knowledge Distillation for dense prediction.

    Normalises each channel of the feature map into a soft probability map
    via softmax, then minimises the KL divergence between student and
    teacher distributions per channel.

    Reference: Shu et al., "Channel-wise Knowledge Distillation for Dense
    Prediction", ICCV 2021.
    """

    def __init__(self, tau: float = 1.0):
        super().__init__()
        self.tau = tau

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        assert student_feat.shape == teacher_feat.shape, (
            f"Feature shape mismatch: student {student_feat.shape} vs teacher {teacher_feat.shape}"
        )
        B, C, H, W = student_feat.shape
        N = H * W

        s = student_feat.view(B, C, N)
        t = teacher_feat.view(B, C, N)

        s_log = F.log_softmax(s / self.tau, dim=2)
        t_soft = F.softmax(t / self.tau, dim=2)

        loss = F.kl_div(s_log, t_soft, reduction="none").sum(dim=2).mean()
        return loss


class LogitDistillationLoss(nn.Module):
    """KL-divergence distillation on detection head classification logits.

    Applies temperature scaling to soften both student and teacher class
    probability distributions, then minimises KL(teacher || student).
    Scaled by T^2 so gradient magnitude stays consistent with hard-label loss.
    """

    def __init__(self, temperature: float = 4.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        T = self.temperature
        s_log = F.log_softmax(student_logits / T, dim=1)
        t_soft = F.softmax(teacher_logits / T, dim=1)
        return F.kl_div(s_log, t_soft, reduction="batchmean") * (T * T)
