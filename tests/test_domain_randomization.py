"""Check that visual variants reproduce across runs and leave dynamics intact."""

import copy
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
import yaml

from policy.data_generation.domain_randomization import randomize_scene
from policy.scene_generator.generator import make_generator


class DomainRandomizationTest(unittest.TestCase):
    def test_visuals_and_dynamics(self):
        config = yaml.safe_load(Path("configurations/tasks.yaml").read_text())
        for task in config["tasks"]:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                generator = make_generator(task, config)
                scene = generator.generate_scene(generator.sample_params(1, 0)[0], tmp, 0)
                original = mujoco.MjModel.from_xml_path(str(scene))
                first, repeat, other = (copy.copy(original) for _ in range(3))
                randomize_scene(first, [7, 0, 0])
                randomize_scene(repeat, [7, 0, 0])
                randomize_scene(other, [7, 0, 1])

                for key in ("cam_pos", "cam_quat", "cam_intrinsic", "light_diffuse",
                            "tex_data", "mat_rgba", "geom_rgba"):
                    value = getattr(first, key)
                    self.assertTrue(np.array_equal(value, getattr(repeat, key)), key)
                    self.assertFalse(np.array_equal(value, getattr(original, key)), key)
                    self.assertFalse(np.array_equal(value, getattr(other, key)), key)

                self.assertTrue(np.allclose(np.linalg.norm(first.cam_quat, axis=1), 1))
                robot = original.body_rootid[original.geom_bodyid] == original.body("link_base").id
                np.testing.assert_array_equal(first.geom_rgba[robot], original.geom_rgba[robot])
                a, b = mujoco.MjData(original), mujoco.MjData(first)
                mujoco.mj_step(original, a, nstep=10)
                mujoco.mj_step(first, b, nstep=10)
                np.testing.assert_array_equal(a.qpos, b.qpos)
                np.testing.assert_array_equal(a.qvel, b.qvel)
