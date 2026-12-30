from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05_state_action_normalization.configuration_pi05_state_action_normalization import (
    PI05StateActionNormalizationConfig,
)


class PI05StateActionNormalizationPolicy(PI05Policy):
    config_class = PI05StateActionNormalizationConfig
    name = "pi05_state_action_normalization"
