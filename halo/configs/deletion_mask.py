from dataclasses import dataclass, field

from halo.config_validation import ValidatedConfig


@dataclass
class DeletionMaskArguments(ValidatedConfig):
    """Train a Deletion Tuning mask over a frozen model instead of its weights (arXiv 2611.10866)."""

    deletion_mask: bool = field(
        default=False,
        metadata={"help": "Freeze the model and train a binary mask over the matching linear layers."},
    )
    deletion_mask_target: str = field(
        default="mlp.gate_proj", metadata={"help": "Name suffix of the linear layers the mask covers."}
    )
    deletion_mask_sharpness: list[float] = field(
        default_factory=lambda: [100.0, 1000.0],
        metadata={"help": "Start and end of the linear sharpness schedule of the soft mask."},
    )
    deletion_mask_init_sparsity: float = field(
        default=1 / 2048, metadata={"help": "Fraction of weights the Wanda prior starts deleted."}
    )
    deletion_mask_prior_strength: float = field(
        default=3.0, metadata={"help": "Logit shift of the Wanda prior, in standard deviations; 0 turns the prior off."}
    )
    deletion_mask_activation_norms: str | None = field(
        default=None,
        metadata={"help": "torch file mapping each target layer name to its per-input-channel activation L2 norm."},
    )
    deletion_mask_weight_reg: float = field(
        default=0.0,
        metadata={"help": "Weight of the sum((W * mask)^2) regularizer, decayed linearly to 0 over the run."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        if not self.deletion_mask:
            return
        if len(self.deletion_mask_sharpness) != 2 or min(self.deletion_mask_sharpness) <= 0:
            raise ValueError("deletion_mask_sharpness is [start, end], both positive.")
        if self.deletion_mask_prior_strength > 0 and self.deletion_mask_activation_norms is None:
            raise ValueError("deletion_mask_activation_norms is required while deletion_mask_prior_strength > 0.")
