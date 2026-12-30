import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import pytest

import openpi.models.pi0_config as _pi0_config


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def test_pi0_full_finetune():
    config = _pi0_config.Pi0Config()
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi0_config_normalizes_image_keys():
    config = _pi0_config.Pi0Config(image_keys=["base_0_rgb", "left_wrist_0_rgb"])
    assert config.image_keys == ("base_0_rgb", "left_wrist_0_rgb")


def test_pi0_config_rejects_bad_image_keys():
    with pytest.raises(ValueError, match="at least one"):
        _pi0_config.Pi0Config(image_keys=())
    with pytest.raises(ValueError, match="unique"):
        _pi0_config.Pi0Config(image_keys=("base_0_rgb", "base_0_rgb"))


def test_continuous_state_input_requires_pi05():
    with pytest.raises(ValueError, match="only supported for Pi0.5"):
        _pi0_config.Pi0Config(continuous_state_input=True)


def test_pi05_continuous_state_projection_starts_as_zero_residual():
    config = _pi0_config.Pi0Config(
        pi05=True,
        continuous_state_input=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=8,
        action_horizon=4,
        max_token_len=8,
        image_keys=("base_0_rgb",),
    )
    model = config.create(jax.random.key(0))
    assert jnp.all(model.continuous_state_proj.kernel.value == 0)
    assert jnp.all(model.continuous_state_proj.bias.value == 0)

    observation = config.fake_obs(batch_size=2)
    noisy_actions = jnp.ones((2, config.action_horizon, config.action_dim))
    timestep = jnp.full((2,), 0.5)
    suffix = model.embed_suffix(observation, noisy_actions, timestep)[0]
    changed_observation = dataclasses.replace(
        observation,
        state=jnp.ones_like(observation.state),
    )
    changed_suffix = model.embed_suffix(changed_observation, noisy_actions, timestep)[0]
    assert jnp.array_equal(suffix, changed_suffix)

    def projected_state_sum(projection):
        return jnp.sum(projection(jnp.ones((2, config.action_dim))))

    grads = nnx.grad(projected_state_sum)(model.continuous_state_proj)
    assert jnp.any(grads.kernel.value != 0)


def test_pi0_gemma_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    state = _get_frozen_state(config)
    assert len(state) == 9
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    assert all("_1" not in p for p in state)


def test_pi0_action_expert_lora():
    config = _pi0_config.Pi0Config(action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # excluding embedder, rest of the params should be same as gemma_lora.
    assert len(state) == 8
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    # all frozen params should have _1 in their path since it's the action expert.
    assert all(any("_1" in p for p in path) for path in state)


def test_pi0_all_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # sum of gemma_lora and action_expert_lora's frozen params.
    assert len(state) == 17
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
