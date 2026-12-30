# Training and configuration

Run commands from the repository root after [installation](../README.md#installation). Use a new output directory for each independent run. Generated MuJoCo scenes reference local assets by absolute path, so regenerate them if you move the checkout.

## Demonstrations

The task names are `hang_mug`, `arrange_table`, and `flip_then_arrange_shoe`. The [task configuration](../configurations/tasks.yaml) selects the robot, cameras, success judge, and [keypoint program](../assets/solution/) for each task. Pack Battery appears in the video only.

```bash
python -m policy.data_generation.data_generate \
  --task arrange_table --episodes 10 --workers 2 --seed 0 --output data/arrange_table
python -m policy.utils.validate_dataset data/arrange_table/dataset
```

The [solver](../keypoint_program_solver/README.md) replays recorded targets by default. Pass `--mode normal` to solve keypoint constraints. Each output contains the sampled scenes in `scenes/` and a LeRobot dataset in `dataset/`. Keep the scenes and replay states for domain randomization.

## ACT and Automatic DAgger

The README demo runs one initial training update and one corrective update under `outputs/demo_dagger/`. It checks that the pipeline runs. For a larger run, start with a frame budget. ACT and diffusion download the public ResNet-18 weights on first use and reuse the Torch cache.

```bash
python -m scripts.policy_training_dense_sampling \
  --task hang_mug --policy ACT --device cpu --seed 1 --save_dir outputs \
  --start_dataset_step_number 3000 --total_dataset_step_number 3000 \
  --incremental_dataset_step_number 1000 --start_training_steps 1000 \
  --datagen_workers 2 --training_workers 0 --only_generate_training
```

The generator keeps whole episodes, so the actual frame count may differ from the target. The corrective driver uses the target to locate the initial checkpoint. Keep the same task, policy, seed, and output root.

```bash
python -m scripts.policy_training_corrective \
  --task hang_mug --policy ACT --device cpu --seed 1 --save_dir outputs \
  --start_dataset_step_number 3000 --total_dataset_step_number 4000 \
  --incremental_dataset_step_number 1000 --incremental_training_steps 100 \
  --training_workers 0 --rollout_batch_size 1 --test_scene_count 1
```

The driver compares policy and expert keypoints, restores the simulator where they diverge, and asks the expert to complete the task. It fine-tunes on a mix of demonstrations and recoveries. See [correction settings](../configurations/corrective.yaml) for the distance threshold and clip length. The two drivers save under `outputs/hang_mug/dense_sample/` and `outputs/hang_mug/corrective/`.

## Domain randomization

The [replay command](../README.md#domain-randomization) accepts a demo dataset or a training dataset with `generation.info` and `meta/state_buffers/`, including corrective clips. Each variant samples lighting, surface colors and textures, and camera poses and focal lengths once per episode. The output records the seed, source episode, and variant. The source stays unchanged.

For a demo export, check the randomized videos and train on the new dataset directly.

```bash
python -m policy.utils.validate_dataset data/randomized
python -m policy.policy_training.train_act \
  --dataset data/randomized --output outputs/augmented_act --steps 100 --device cpu
```

To fine-tune an existing ACT policy, add `--checkpoint` followed by its `final/` directory. To mix in randomized recovery clips, add `--recovery` followed by their dataset directory.

## Other policies

- Use `--policy diffusion_encoder_v2` with the dense and corrective drivers for [diffusion](../configurations/policy/diffusion_encoder_v2.yaml). The standard install includes this policy.
- For [Pi05](../configurations/policy/Pi05.yaml), run `python -m pip install -r requirements-pi05.txt`. This adds the bundled OpenPI client, JAX implementation, and training dependencies. Full training needs an appropriate JAX accelerator installation, the PaliGemma tokenizer, and pretrained weights. The default checkpoint is `gs://openpi-assets/checkpoints/pi05_base/params`. Set `pretrained_policy_path` to use local weights. For one device, use `--fsdp_devices 1` with the dense driver and `OPENPI_FSDP_DEVICES=1` with the corrective driver.

The [third-party notices](../THIRD_PARTY_NOTICES.md) record both bundled revisions. No submodule initialization or private GitHub access is required.
