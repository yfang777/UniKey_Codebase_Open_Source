# Third-party notices and asset provenance

- `keypoint_program_solver/` follows [ReKep](https://github.com/huangwl18/ReKep) and includes
  adapted solver/utility code. The upstream repository had no top-level license
  file when this release was prepared. No new license grant is asserted for
  those upstream portions.
- `keypoint_program_solver/transform_utils.py` identifies
  [OmniGibson](https://github.com/StanfordVL/OmniGibson) as its source.
  See the [MIT notice](#omnigibson).
- The robot description identifies UFACTORY's
  [xarm_description](https://github.com/xArm-Developer/xarm_ros/tree/master/xarm_description)
  source. See the [xArm notice](#xarm).
  Transforms, contacts, the gripper assembly, and camera mount were adapted for
  simulation. The source bundle did not record an upstream revision for every mesh.
- The mug, rack, bowl, fork, spoon, shoes, and tray use the meshes and textures
  bundled with Codegen_Datagen, including measured geometry, processed visual
  meshes, and convex collision parts. The release retains the task annotations
  and tray asset metadata. The source bundle does not specify a separate
  redistribution license for these task assets.
- `assets/objects/table/` contains generated wood/carpet textures
  from the project bundle, with no separately recorded license.
- The RGB ACT trainer, batch image resizing, and saved processor helpers in
  `policy/policy_training/` are adapted from Codegen_Datagen’s baseline and
  corrective RGB ACT training code.
- The visual augmentation in `policy/data_generation/` adapts the seeded
  appearance and camera randomization used in Codegen_Datagen.
- [MuJoCo](https://github.com/google-deepmind/mujoco) and
  [Pinocchio](https://github.com/stack-of-tasks/pinocchio) are installed separately
  under their respective licenses.

## Bundled packages

The source snapshots include the Python packages, their build metadata and notices.
They omit unrelated examples, CI, Git history and external submodules.
The OpenPI package metadata targets the UniKey JAX environment. Its model and
tokenizer modules defer optional Transformers imports until those backends are used.

| Source | Fork revision | Notices |
| --- | --- | --- |
| [LeRobot](https://github.com/huggingface/lerobot) with UniKey diffusion and video encoder changes | `ee666d9406af38f5f0ebf8d472eaf1ef313e509f` | [LeRobot](third_party/Codegen_lerobot_v0.5.1/LICENSE) |
| [OpenPI](https://github.com/Physical-Intelligence/openpi) and its client with UniKey Pi05 changes | `f0932d9c6f5dccd28851078c72da15f942080c1a` | [OpenPI](third_party/Codegen_Openpi/LICENSE), [Gemma](third_party/Codegen_Openpi/LICENSE_GEMMA.txt) |

## OmniGibson

```text
MIT License

Copyright (c) 2023 Stanford Vision and Learning Group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## xArm

```text
Copyright (c) 2018, UFACTORY Inc.

All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.
    * Neither the name of the copyright holder nor the names of its contributors
      may be used to endorse or promote products derived from this software
      without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
