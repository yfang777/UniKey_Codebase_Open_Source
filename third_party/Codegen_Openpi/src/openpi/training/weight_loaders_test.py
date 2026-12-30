import numpy as np

from openpi.training.weight_loaders import CheckpointWeightLoader


def test_checkpoint_loader_initializes_allowed_continuous_state_projection(monkeypatch):
    loaded = {
        "action_in_proj": {"kernel": np.zeros((2, 2), dtype=np.float32)},
    }
    reference = {
        "action_in_proj": {"kernel": np.ones((2, 2), dtype=np.float32)},
        "continuous_state_proj": {
            "kernel": np.zeros((2, 2), dtype=np.float32),
            "bias": np.zeros((2,), dtype=np.float32),
        },
    }

    monkeypatch.setattr("openpi.training.weight_loaders.download.maybe_download", lambda path: path)
    monkeypatch.setattr(
        "openpi.training.weight_loaders._model.restore_params",
        lambda path, restore_type: loaded,
    )
    loader = CheckpointWeightLoader(
        "checkpoint/params",
        missing_regex=".*continuous_state_proj.*",
    )
    merged = loader.load(reference)

    assert np.array_equal(merged["action_in_proj"]["kernel"], loaded["action_in_proj"]["kernel"])
    assert np.array_equal(
        merged["continuous_state_proj"]["kernel"],
        reference["continuous_state_proj"]["kernel"],
    )
    assert np.array_equal(
        merged["continuous_state_proj"]["bias"],
        reference["continuous_state_proj"]["bias"],
    )
