"""Run one small Hang Mug ACT training and automatic correction cycle."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo_dagger"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a fresh output directory. {args.output} already exists.")

    common = [
        "--task", "hang_mug", "--policy", "ACT", "--device", args.device,
        "--save_dir", str(args.output), "--seed", "1", "--training_workers", "0",
    ]
    subprocess.run([
        sys.executable, "-m", "scripts.policy_training_dense_sampling", *common,
        "--episodes", "1", "--start_training_steps", "1", "--datagen_workers", "1",
        "--only_generate_training",
    ], check=True)

    # Episode length depends on the simulated scene. Use the actual checkpoint step.
    manifest = args.output / "hang_mug/dense_sample/lerobot_dataset/episodes_1.json"
    start = json.loads(manifest.read_text())["dataset_step"]
    subprocess.run([
        sys.executable, "-m", "scripts.policy_training_corrective", *common,
        "--start_dataset_step_number", str(start), "--total_dataset_step_number", str(start + 100),
        "--incremental_dataset_step_number", "100", "--incremental_training_steps", "1",
        "--rollout_batch_size", "1", "--skip_evaluation",
    ], check=True)


if __name__ == "__main__":
    main()
