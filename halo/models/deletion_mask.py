"""Deletion Tuning (arXiv 2611.10866): a frozen MLP gate projection times a learnable binary mask. Single-process
runs only: the mask logits are plain parameters, not sharded."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

MASK_FILE = "deletion_mask.npz"
_LOGIT_INIT_STD = 0.01


class DeletionMask(nn.Module):
    """One fp32 logit per weight: ``sigmoid(logit * sharpness)`` while training, ``logit > 0`` at eval. The sharpness
    rises linearly from ``sharpness[0]`` to ``sharpness[1]`` over ``total_steps`` optimizer steps."""

    def __init__(self, weight: torch.Tensor, sharpness: tuple[float, float], total_steps: int):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(weight.shape, dtype=torch.float32, device=weight.device) * _LOGIT_INIT_STD)
        self.sharpness = sharpness
        self.total_steps = total_steps
        self.current_step = 0

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if self.training:
            progress = min(self.current_step / self.total_steps, 1.0)
            sharpness = self.sharpness[0] + (self.sharpness[1] - self.sharpness[0]) * progress
            return weight * torch.sigmoid(self.logits * sharpness).to(weight.dtype)
        return weight * (self.logits > 0).to(weight.dtype)


def _target_linears(model: nn.Module, target: str) -> dict[str, nn.Linear]:
    return {name: m for name, m in model.named_modules() if isinstance(m, nn.Linear) and name.endswith(target)}


def _masks(model: nn.Module) -> dict[str, DeletionMask]:
    return {
        name.removesuffix(".parametrizations.weight.0"): m for name, m in model.named_modules() if isinstance(m, DeletionMask)
    }


def apply_deletion_mask(
    model: nn.Module,
    *,
    target: str,
    sharpness: tuple[float, float],
    total_steps: int,
    init_sparsity: float,
    prior_strength: float,
    activation_norms: dict[str, torch.Tensor] | None,
) -> int:
    """Freeze ``model`` and put a :class:`DeletionMask` on every ``nn.Linear`` whose name ends with ``target``. With
    ``activation_norms`` (module name to per-input-channel L2 norm), the lowest-scoring ``init_sparsity`` fraction of each
    ``|W| * norm`` (Wanda score) starts deleted and the rest kept, each shifted ``prior_strength`` logit standard
    deviations. Returns the number of masked layers."""
    for param in model.parameters():
        param.requires_grad_(False)
    linears = _target_linears(model, target)
    if not linears:
        raise ValueError(f"no nn.Linear name ends with {target!r}: nothing to mask")
    for name, linear in linears.items():
        mask = DeletionMask(linear.weight, sharpness, total_steps)
        if activation_norms is not None and prior_strength > 0:
            scores = linear.weight.detach().float().abs() * activation_norms[name].to(linear.weight.device).float()
            k = max(1, int(scores.numel() * init_sparsity))
            deleted = scores < scores.view(-1).kthvalue(k).values
            with torch.no_grad():
                shift = mask.logits.std() * prior_strength
                mask.logits += torch.where(deleted, -shift, shift)
        parametrize.register_parametrization(linear, "weight", mask, unsafe=True)
        linear.parametrizations.weight.original.requires_grad_(False)
    logger.info(f"deletion mask on {len(linears)} layers ({target}), init_sparsity={init_sparsity}")
    return len(linears)


def hard_masks(model: nn.Module) -> dict[str, torch.Tensor]:
    """Per masked layer, the bool keep-mask (True keeps), on the CPU."""
    return {name: (m.logits.detach() > 0).cpu() for name, m in _masks(model).items()}


def save_deletion_mask(model: nn.Module, output_dir: str | Path) -> dict[str, float]:
    """Write the bit-packed keep-masks to ``output_dir/MASK_FILE``; returns the deleted fraction per layer."""
    masks = hard_masks(model)
    packed = {name: np.packbits(mask.numpy().ravel()) for name, mask in masks.items()}
    shapes = {f"{name}.shape": np.array(mask.shape) for name, mask in masks.items()}
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(output_dir) / MASK_FILE, **packed, **shapes)
    return {name: 1.0 - float(mask.float().mean()) for name, mask in masks.items()}


def bake_deletion_mask(model: nn.Module, mask_file: str | Path | None = None) -> None:
    """Replace each masked layer's weight with ``weight * hard mask``: from ``mask_file`` when given (on a model with no
    parametrization), else from the trained logits. The model ends as plain ``nn.Linear`` layers."""
    if mask_file is not None:
        stored = np.load(mask_file)
        for name, linear in _target_linears(model, "").items():
            if name not in stored:
                continue
            shape = tuple(stored[f"{name}.shape"])
            keep = np.unpackbits(stored[name])[: int(np.prod(shape))].reshape(shape).astype(bool)
            with torch.no_grad():
                linear.weight *= torch.from_numpy(keep).to(linear.weight.device, linear.weight.dtype)
        return
    model.eval()
    for name in _masks(model):
        parametrize.remove_parametrizations(model.get_submodule(name), "weight", leave_parametrized=True)


class DeletionMaskCallback(TrainerCallback):
    """Sets each mask's schedule length from the run's step count, advances it after every optimizer step and writes
    the keep-masks to ``output_dir`` at the end."""

    def __init__(self, model: nn.Module, output_dir: str, weight_reg: float = 0.0):
        self.model = model
        self.output_dir = output_dir
        self.weight_reg = weight_reg

    def on_train_begin(self, args, state, control, **kwargs):
        for mask in _masks(self.model).values():
            mask.total_steps = max(state.max_steps, 1)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        """Adds the gradient of ``lambda * sum((W * soft_mask)^2)`` (W detached) to the mask logits, with lambda falling
        linearly from ``weight_reg`` to 0 over the run: it pushes large weights toward deletion."""
        if self.weight_reg <= 0:
            return
        for name, mask in _masks(self.model).items():
            if mask.logits.grad is None:
                continue
            progress = min(mask.current_step / mask.total_steps, 1.0)
            lam = self.weight_reg * (1.0 - progress)
            sharp = mask.sharpness[0] + (mask.sharpness[1] - mask.sharpness[0]) * progress
            weight = self.model.get_submodule(name).parametrizations.weight.original.detach().float()
            sig = torch.sigmoid(mask.logits.detach() * sharp)
            mask.logits.grad += lam * 2 * weight.pow(2) * sig * sharp * sig * (1 - sig)

    def on_step_end(self, args, state, control, **kwargs):
        for mask in _masks(self.model).values():
            mask.current_step += 1

    def on_train_end(self, args, state, control, **kwargs):
        deleted = save_deletion_mask(self.model, self.output_dir)
        total = sum(mask.numel() for mask in hard_masks(self.model).values())
        logger.info(f"deletion mask saved to {self.output_dir}: {sum(deleted.values()) / len(deleted):.6f} mean deleted fraction over {total:,d} weights")
