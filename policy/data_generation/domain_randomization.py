"""Replay a UniKey dataset with independently randomized visuals for each episode."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES

from keypoint_program_solver.env import ReKepEnv
from keypoint_program_solver.utils import CameraRenderers
from policy.data_generation.concatenate_dataset import load_source_dataset, source_data_path


def randomize_scene(model, seed):
    """Change only rendering parameters, once before the renderer uploads textures."""
    rng = np.random.default_rng(seed)
    for light in range(model.nlight):
        direction = model.light_dir[light] + rng.uniform(-0.35, 0.35, 3)
        model.light_dir[light] = direction / np.linalg.norm(direction)
        model.light_diffuse[light] *= rng.uniform(0.65, 1.2) * rng.uniform(0.85, 1.1, 3)
        model.light_specular[light] *= rng.uniform(0.2, 1.7)

    # All three scenes use textured objects or solid-color meshes against a wall and table.
    # Remap RGB intensities without changing UVs, alpha or the robot's appearance.
    for i in range(model.ntex):
        start = int(model.tex_adr[i])
        pixels = int(model.tex_height[i] * model.tex_width[i])
        channels = int(model.tex_nchannel[i])
        bitmap = model.tex_data[start:start + pixels * channels].reshape(pixels, channels)
        contrast = rng.uniform(0.75, 1.25)
        for channel in range(3):
            levels = (np.arange(256) - 128) * contrast + rng.uniform(80, 176)
            bitmap[:, channel] = levels.clip(0, 255).astype(np.uint8)[bitmap[:, channel]]

    robot = model.body("link_base").id
    for body in range(1, model.nbody):
        if model.body_rootid[body] == robot:
            continue
        tint = rng.uniform(0.55, 1.0, 3)
        for geom in np.flatnonzero(model.geom_bodyid == body):
            material = model.geom_matid[geom]
            # Explicit geom colors (e.g. the wall) override the material in MuJoCo.
            if material < 0 or not np.array_equal(model.geom_rgba[geom], [0.5, 0.5, 0.5, 1]):
                model.geom_rgba[geom, :3] *= tint
            if material >= 0:
                model.mat_rgba[material, :3] = tint
                model.mat_specular[material] = rng.uniform(0.0, 0.6)
                model.mat_shininess[material] = rng.uniform(0.1, 0.9)

    # Perturb each calibration in its parent frame, including the moving wrist camera.
    for i in range(model.ncam):
        model.cam_pos[i] += rng.uniform(-0.005, 0.005, 3)
        delta = Rotation.from_euler("xyz", rng.uniform(-1, 1, 3), degrees=True)
        pose = Rotation.from_quat(model.cam_quat[i], scalar_first=True)
        model.cam_quat[i] = (pose * delta).as_quat(scalar_first=True)
        model.cam_intrinsic[i, :2] *= rng.uniform(0.99, 1.01, 2)


def render_episode(writer, xml, seed, frames, states, task, features):
    model = mujoco.MjModel.from_xml_path(str(xml))
    randomize_scene(model, seed)
    data = mujoco.MjData(model)
    with closing(CameraRenderers(model)) as renderers:
        for row, state in zip(frames.to_dict("records"), states.itertuples(), strict=True):
            # New exports retain the pre-integration pose used by mj_step for the RGB frame.
            # Older datasets have only the full simulator state.
            if getattr(state, "render_qpos", None) is not None:
                data.qpos[:] = state.render_qpos
            else:
                buf = np.array(state.state_buf, dtype=np.float64, copy=True)
                mujoco.mj_setState(model, data, buf, ReKepEnv._full_state_mask())
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            record = {"task": task}
            for key, feature in features.items():
                if feature["dtype"] == "video":
                    camera = key.removeprefix("observation.images.")
                    renderer = renderers.for_camera(camera)
                    renderer.update_scene(data, camera=camera)
                    record[key] = renderer.render()
                else:
                    record[key] = np.asarray(row[key], dtype=feature["dtype"]).reshape(feature["shape"])
            writer.add_frame(record)
        writer.save_episode(parallel_encoding=False)


def replay(source, dest, seed, variants, *, output_parent):
    dataset = load_source_dataset(source)
    if dataset is None or dataset.state_buffers is None or len(dataset.tasks) != 1:
        raise ValueError("Expected a single-task UniKey dataset with replay states")
    task = dataset.tasks.index[0]
    # Demo exports use relative scene paths. Training and DAgger exports store XML paths.
    report = None
    if (source / "generation.json").exists():
        report = json.loads((source / "generation.json").read_text())
        scenes = {a["episode_index"]: a for a in report["attempts"] if a["success"]}
    else:
        scenes = {a["episode"]: a for a in json.loads((source / "generation.info").read_text())
                  if a["success"]}

    info = dataset.info
    features = {key: dict(dtype=spec["dtype"], shape=tuple(spec["shape"]), names=spec["names"])
                for key, spec in info["features"].items() if key not in DEFAULT_FEATURES}
    writer = LeRobotDataset.create(
        repo_id="unikey/randomized", root=dest, fps=info["fps"], features=features,
        robot_type=info["robot_type"], streaming_encoding=True, encoder_threads=1,
        encoder_queue_maxsize=4, vcodec="h264", video_backend="pyav",
    )
    # Keep episode boundaries aligned with the camera files for the UniKey validator.
    writer.meta.update_chunk_settings(video_files_size_in_mb=1e-6)
    records = []
    state_dir = dest / "meta/state_buffers/chunk-000"
    state_dir.mkdir(parents=True)
    last_path = None
    try:
        for _, episode in dataset.episodes.iterrows():
            idx = int(episode["episode_index"])
            scene = scenes[idx]
            xml = source.parent / scene["scene"] if report else Path(scene["xml"])
            path = source_data_path(dataset, episode)
            if path != last_path:
                table = pd.read_parquet(path)
                last_path = path
            frames = table[table.episode_index == idx].sort_values("frame_index")
            states = dataset.state_buffers
            states = states[states.episode_index == idx].sort_values("frame_index")
            expected = np.arange(int(episode["length"]))
            if not all(np.array_equal(part.frame_index, expected) for part in (frames, states)):
                raise ValueError(f"Misaligned trajectory and replay states for episode {idx}")

            for variant in range(variants):
                dr_seed = [seed, idx, variant]
                new_idx = len(records)
                render_episode(writer, xml, dr_seed, frames, states, task, features)
                states.assign(episode_index=new_idx).to_parquet(
                    state_dir / f"file-{new_idx:06d}.parquet", index=False)
                record = dict(scene, source_episode=idx, episode_index=new_idx,
                              domain_randomization_seed=dr_seed)
                if report:
                    record["scene"] = os.path.relpath(xml, output_parent)
                else:
                    record["episode"] = new_idx
                records.append(record)
    finally:
        writer.finalize()
    if report:
        manifest = dict(task=report["task"], mode="domain_randomization",
                        episodes=len(records), attempts=records)
        (dest / "generation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        (dest / "generation.info").write_text(json.dumps(records, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Dataset containing meta/state_buffers")
    parser.add_argument("--output", type=Path, required=True, help="New LeRobot dataset directory")
    parser.add_argument("--variants", type=int, default=1, help="Visual variants per source episode")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.variants < 1 or args.seed < 0:
        parser.error("--variants must be positive and --seed must be nonnegative")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "dataset"
        replay(args.source, dest, args.seed, args.variants, output_parent=args.output.parent)
        dest.rename(args.output)
    print(f"Saved randomized dataset to {args.output}")


if __name__ == "__main__":
    main()
