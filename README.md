# UniKey

**Keypoints as a Unified Interface for Scalable Data Generation and Policy Learning**

Yuan Fang¹, Yixuan Wang¹, Peng-Hao Hsu¹, Richard Cheng², Changxi Zheng¹, Katherine Liu², and Yunzhu Li¹<br>
¹ Columbia University · ² Toyota Research Institute

[Project website](https://yfang777.github.io/UniKey_Blog/) · [Paper](https://yfang777.github.io/UniKey_Blog/UniKey.pdf) · [Video](docs/hero.mp4) · [BibTeX](docs/unikey.bib)

<video src="docs/hero.mp4" poster="docs/hero.jpg" width="100%" controls muted loop playsinline aria-label="Four real-world robot rollouts with keypoint overlays"></video>

UniKey uses the same keypoint programs to generate expert demonstrations, detect policy errors, and plan recoveries. This release includes three MuJoCo tasks — Hang Mug, Arrange Table, and Flip and Arrange Shoe.

## Installation

Use Linux x86-64, Python 3.12, FFmpeg shared libraries, and an EGL-capable graphics driver. The CPU setup includes the bundled LeRobot fork.

```bash
git clone https://github.com/yfang777/UniKey_Codebase_Open_Source.git
cd UniKey_Codebase_Open_Source
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export MUJOCO_GL=egl
```

## Data Generation for Imitation Learning

Generate one successful Hang Mug demonstration and validate both camera streams and the 50 Hz trajectory.

```bash
python scripts/demo_hang_mug.py
python -m policy.utils.validate_dataset data/demo_hang_mug/dataset
```

## Automatic DAgger

Train an ACT policy on one demonstration. When the policy diverges, the expert takes over. UniKey then fine-tunes the policy on the demonstration and recovery.

```bash
python scripts/demo_automatic_dagger.py
```

## Domain Randomization

Replay the first demo with new lighting, object textures, backgrounds, and camera calibrations. Both variants keep the original actions.

```bash
python -m policy.data_generation.domain_randomization \
  --source data/demo_hang_mug/dataset --output data/randomized --variants 2 --seed 7
```

[Training and configuration](docs/training.md) · [Validation](VALIDATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
