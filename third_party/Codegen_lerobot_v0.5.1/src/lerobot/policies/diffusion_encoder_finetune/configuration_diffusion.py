from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamConfig
from lerobot.optim.schedulers import DiffuserSchedulerConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig as BaseDiffusionConfig


@PreTrainedConfig.register_subclass("diffusion_encoder_finetune")
@dataclass
class DiffusionConfig(BaseDiffusionConfig):
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MIN_MAX,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.ABSOLUTE_ACTION_MIN_MAX_V1,
        }
    )

    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    use_group_norm: bool = True
    visual_encoder_learning_rate: float | None = None

    @property
    def resolved_visual_encoder_learning_rate(self) -> float:
        if self.visual_encoder_learning_rate is None:
            return 0.1 * self.optimizer_lr
        return self.visual_encoder_learning_rate
