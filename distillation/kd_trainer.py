"""Knowledge Distillation trainer for YOLO detection models.

Extends Ultralytics DetectionTrainer to inject feature-based (CWD) and
logit-based (KL-div) distillation losses while keeping the full training
infrastructure intact (augmentation, EMA, scheduling, checkpointing).

Architecture:
    - Teacher (frozen YOLO12x) runs in preprocess_batch; hooks capture
      P3/P4/P5 neck features and raw detection head outputs.
    - Student (trainable YOLO12s) runs normally via Ultralytics' training loop;
      hooks capture the same layers.
    - KDLoss wraps the original v8DetectionLoss, adds CWD feature loss and
      KL-div logit loss, and returns the combined gradient signal while
      keeping the standard 3-item loss breakdown for logging compatibility.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from copy import copy

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models import yolo
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.utils.torch_utils import ModelEMA, unwrap_model

from .losses import ChannelWiseDistillationLoss, LogitDistillationLoss
from utils import patch_aattn_compat


def _get_neck_layer_indices(model: nn.Module) -> list[int]:
    """Read the Detect head's input layer indices from the model graph.

    Works for any YOLO variant (v8/v10/v11/v12) -- no hardcoded indices.
    """
    detect_head = model.model[-1]
    if not hasattr(detect_head, "f"):
        raise RuntimeError(
            f"Detect head ({type(detect_head).__name__}) has no 'f' attribute; "
            "cannot determine neck feature layer indices automatically."
        )
    indices = detect_head.f
    if not isinstance(indices, (list, tuple)) or len(indices) == 0:
        raise RuntimeError(f"Detect.f has unexpected value: {indices}")
    LOGGER.info(f"Neck feature layers (from Detect.f): {indices}")
    return list(indices)


class FeatureHook:
    """Lightweight forward hook that captures a layer's output tensor."""

    def __init__(self):
        self.output: torch.Tensor | None = None
        self._handle = None

    def __call__(self, module, module_input, module_output):
        self.output = module_output

    def register(self, module: nn.Module) -> "FeatureHook":
        self._handle = module.register_forward_hook(self)
        return self

    def remove(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class KDLoss(nn.Module):
    """Wraps the standard detection loss with knowledge distillation losses.

    During training, adds:
        total = det_loss + alpha * feature_kd + beta * logit_kd

    During validation (self.training == False), returns only det_loss to stay
    compatible with Ultralytics' validator loss accumulation (expects 3 items).
    """

    def __init__(
        self,
        det_criterion,
        student_hooks: list[FeatureHook],
        teacher_hooks: list[FeatureHook],
        adaptation_layers: nn.ModuleList,
        alpha: float,
        beta: float,
        temperature: float,
    ):
        super().__init__()
        self.det_criterion = det_criterion
        self.student_hooks = student_hooks
        self.teacher_hooks = teacher_hooks
        self.adaptation = adaptation_layers
        self.alpha = alpha
        self.beta = beta

        self.cwd = ChannelWiseDistillationLoss(tau=1.0)
        self.logit_kd = LogitDistillationLoss(temperature=temperature)

        self.nc = det_criterion.nc
        self.reg_max = det_criterion.reg_max

        self._step = 0

    def forward(self, preds, batch):
        det_loss, det_items = self.det_criterion(preds, batch)

        if not self.training:
            return det_loss, det_items

        # det_loss is [box, cls, dfl] * batch_size.  Sum to scalar first so
        # KD terms aren't triple-counted when the trainer calls .sum().
        det_scalar = det_loss.sum()
        batch_size = preds["scores"].shape[0] if isinstance(preds, dict) else preds[1]["scores"].shape[0]

        # --- Feature KD (CWD on neck outputs) ---
        feat_loss = torch.tensor(0.0, device=det_loss.device, dtype=det_loss.dtype)
        for s_hook, t_hook, adapt in zip(
            self.student_hooks, self.teacher_hooks, self.adaptation
        ):
            s_feat = adapt(s_hook.output)
            t_feat = t_hook.output.detach()
            feat_loss = feat_loss + self.cwd(s_feat, t_feat)
        feat_loss = feat_loss / max(len(self.student_hooks), 1)

        # --- Logit KD (KL-div on classification head outputs) ---
        teacher_preds = batch.get("_teacher_preds")
        if teacher_preds is not None:
            s_cls = self._extract_cls_logits(preds)
            t_cls = self._extract_cls_logits(teacher_preds)
            logit_loss = self.logit_kd(s_cls, t_cls)
        else:
            logit_loss = torch.tensor(0.0, device=det_loss.device, dtype=det_loss.dtype)

        # Scale KD losses by batch_size to match v8DetectionLoss convention
        total = det_scalar + (self.alpha * feat_loss + self.beta * logit_loss) * batch_size

        self._step += 1
        if self._step % 100 == 0:
            LOGGER.info(
                f"[KD] det={det_scalar.item():.4f}  feat_kd={feat_loss.item():.4f}  "
                f"logit_kd={logit_loss.item():.4f}  total={total.item():.4f}"
            )

        return total, det_items

    @staticmethod
    def _extract_cls_logits(preds) -> torch.Tensor:
        """Pull raw classification logits from the detection head output.

        Handles both the dict format ({"boxes", "scores", "feats"}) used during
        training and the (inference_out, raw_dict) tuple used during val/export.
        """
        if isinstance(preds, dict):
            return preds["scores"]
        if isinstance(preds, (tuple, list)):
            return preds[1]["scores"]
        raise TypeError(f"Unexpected preds type: {type(preds)}")


class KDDetectionTrainer(DetectionTrainer):
    """DetectionTrainer extended with knowledge distillation.

    Hooks into the Ultralytics training pipeline at three points:
        1. _setup_train  -- loads teacher, registers hooks, wraps criterion
        2. preprocess_batch -- runs frozen teacher forward on each batch
        3. optimizer_step -- steps the adaptation-layer optimizer alongside main
    """

    def __init__(
        self,
        teacher_weights: str,
        alpha: float = 0.5,
        beta: float = 0.5,
        temperature: float = 4.0,
        cfg=DEFAULT_CFG,
        overrides: dict | None = None,
        _callbacks=None,
    ):
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)
        self.teacher_weights = teacher_weights
        self.kd_alpha = alpha
        self.kd_beta = beta
        self.kd_temperature = temperature

        self._kd_hooks: list[FeatureHook] = []

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_train(self):
        """Standard setup, then inject KD components and recreate EMA."""
        super()._setup_train()
        self._setup_kd()
        self.ema = ModelEMA(self.model)
        self.add_callback("on_train_epoch_end", self._step_kd_scheduler)

    def _setup_kd(self):
        device = self.device
        student = unwrap_model(self.model)
        patch_aattn_compat(student)

        # --- Load & freeze teacher ---
        LOGGER.info(f"Loading KD teacher from {self.teacher_weights}")
        teacher_yolo = YOLO(self.teacher_weights)
        self.teacher_model = teacher_yolo.model.to(device).eval()
        patch_aattn_compat(self.teacher_model)
        for p in self.teacher_model.parameters():
            p.requires_grad = False
        self._teacher_fp16 = device.type == "cuda"
        if self._teacher_fp16:
            self.teacher_model.half()
        n_params = sum(p.numel() for p in self.teacher_model.parameters())
        dtype_str = "FP16" if self._teacher_fp16 else "FP32"
        LOGGER.info(f"Teacher: {n_params:,} params (frozen, {dtype_str})")

        # --- Discover neck layer indices from the model graph ---
        neck_layers = _get_neck_layer_indices(student)
        teacher_neck = _get_neck_layer_indices(self.teacher_model)
        if len(neck_layers) != len(teacher_neck):
            raise RuntimeError(
                f"Student has {len(neck_layers)} neck outputs but teacher has "
                f"{len(teacher_neck)}; cannot pair them for feature KD."
            )

        # --- Feature hooks on neck outputs ---
        self.student_hooks = [
            FeatureHook().register(student.model[i]) for i in neck_layers
        ]
        self.teacher_hooks = [
            FeatureHook().register(self.teacher_model.model[i]) for i in teacher_neck
        ]
        self._kd_hooks = self.student_hooks + self.teacher_hooks

        # --- Probe channel dimensions with a dummy forward ---
        dummy = torch.zeros(1, 3, self.args.imgsz, self.args.imgsz, device=device)
        with torch.no_grad():
            was_training = student.training
            student.eval()
            student(dummy)
            if was_training:
                student.train()
            t_input = dummy.half() if self._teacher_fp16 else dummy
            self.teacher_model(t_input)

        s_channels = [h.output.shape[1] for h in self.student_hooks]
        t_channels = [h.output.shape[1] for h in self.teacher_hooks]
        LOGGER.info(f"Neck channels -- student: {s_channels}  teacher: {t_channels}")

        # --- 1x1 conv adaptation (student ch -> teacher ch) ---
        self.kd_adaptation = nn.ModuleList()
        for s_ch, t_ch in zip(s_channels, t_channels):
            if s_ch != t_ch:
                layer = nn.Sequential(
                    nn.Conv2d(s_ch, t_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(t_ch),
                )
            else:
                layer = nn.Identity()
            self.kd_adaptation.append(layer.to(device))

        # --- Separate optimizer + scheduler for adaptation layers ---
        adapt_params = [p for p in self.kd_adaptation.parameters() if p.requires_grad]
        if adapt_params:
            self.kd_optimizer = torch.optim.AdamW(
                adapt_params,
                lr=self.args.lr0,
                weight_decay=self.args.weight_decay,
            )
            self.kd_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.kd_optimizer,
                T_max=self.epochs,
                eta_min=self.args.lr0 * 0.01,
            )
        else:
            self.kd_optimizer = None
            self.kd_scheduler = None

        # --- Wrap detection criterion with KD loss ---
        if not hasattr(student, "criterion"):
            student.criterion = student.init_criterion()

        student.criterion = KDLoss(
            det_criterion=student.criterion,
            student_hooks=self.student_hooks,
            teacher_hooks=self.teacher_hooks,
            adaptation_layers=self.kd_adaptation,
            alpha=self.kd_alpha,
            beta=self.kd_beta,
            temperature=self.kd_temperature,
        )

        LOGGER.info(
            f"KD ready  alpha={self.kd_alpha}  beta={self.kd_beta}  T={self.kd_temperature}"
        )

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------

    def preprocess_batch(self, batch):
        """Preprocess images, then run frozen teacher to populate hooks."""
        batch = super().preprocess_batch(batch)

        detect_head = self.teacher_model.model[-1]
        detect_head.training = True
        imgs = batch["img"]
        if self._teacher_fp16:
            with torch.no_grad(), torch.amp.autocast(self.device.type):
                batch["_teacher_preds"] = self.teacher_model(imgs.half())
        else:
            with torch.no_grad():
                batch["_teacher_preds"] = self.teacher_model(imgs)
        detect_head.training = False

        return batch

    def optimizer_step(self):
        """Step both the main and adaptation-layer optimizers under AMP."""
        self.scaler.unscale_(self.optimizer)
        if self.kd_optimizer is not None:
            self.scaler.unscale_(self.kd_optimizer)

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        if self.kd_optimizer is not None:
            torch.nn.utils.clip_grad_norm_(
                self.kd_adaptation.parameters(), max_norm=10.0
            )

        self.scaler.step(self.optimizer)
        if self.kd_optimizer is not None:
            self.scaler.step(self.kd_optimizer)

        self.scaler.update()
        self.optimizer.zero_grad()
        if self.kd_optimizer is not None:
            self.kd_optimizer.zero_grad()

        if self.ema:
            self.ema.update(self.model)

    def _step_kd_scheduler(self, trainer):
        """Callback: step the adaptation LR scheduler at epoch end."""
        if self.kd_scheduler is not None:
            self.kd_scheduler.step()

    def get_validator(self):
        """Return validator with standard 3-item detection loss names."""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return yolo.detect.DetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )

    def teardown(self):
        """Clean up hooks to prevent memory leaks."""
        for hook in self._kd_hooks:
            hook.remove()
        self._kd_hooks.clear()
        LOGGER.info("KD hooks removed")

    def train(self):
        """Run training with guaranteed hook cleanup."""
        try:
            super().train()
        finally:
            self.teardown()
