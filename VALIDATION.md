# Validation

Smoke tests used a clean source tree with no sibling projects on Linux x86-64, Python 3.12, CPU PyTorch 2.9.1, MuJoCo 3.3.7, and EGL rendering. Both the standard and optional Pi05 environments passed dependency checks.

| Workflow | Observed result |
| --- | --- |
| Hang Mug demonstration | The task judge passed. The validator checked all 345 trajectory frames and 345 decoded frames from each camera. |
| ACT and diffusion | Each policy completed one CPU update on the demonstration and saved its checkpoint. |
| Automatic DAgger | The rollout diverged. The expert generated a 264-frame recovery, and ACT completed one update mixing 100 recovery frames with the original data. |
| Domain randomization | Two variants preserved all actions, keypoints and replay states. The validator decoded 690 frames per camera. Both views changed across variants. |
| Fine-tuning | ACT loaded the corrective checkpoint and completed a CPU update mixing randomized demonstrations and randomized recoveries. |
| Pi05 | The JAX data loader produced one batch with two 224 × 224 RGB images, a state vector, tokenized prompt, and a 16-step action sequence. |

These checks exercise the pipeline. They do not measure policy performance or cover full Pi05 training.

Run the [README examples](README.md) from the repository root. After generation, check the randomized videos and run the tests for all three tasks.

```bash
python -m policy.utils.validate_dataset data/randomized
python -m unittest discover -s tests -v
```

The scene tests compare the same seed with a different variant, check that the cameras and appearance change, and compare MuJoCo positions and velocities after ten simulation steps.
