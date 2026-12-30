from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.diffusion_encoder_finetune.configuration_diffusion import (
    DiffusionConfig as BaseDiffusionEncoderFinetuneConfig,
)


@PreTrainedConfig.register_subclass("diffusion_encoder_finetune_v2")
@dataclass
class DiffusionConfig(BaseDiffusionEncoderFinetuneConfig):
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MIN_MAX,
            "STATE": NormalizationMode.ABSOLUTE_STATE_MIN_MAX_V1,
            "ACTION": NormalizationMode.ABSOLUTE_ACTION_MIN_MAX_V1,
        }
    )

