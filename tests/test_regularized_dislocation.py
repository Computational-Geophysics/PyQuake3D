import unittest

import numpy as np
from regularized_greenfunctions_lib import dislocation_lib


class RegularizedDislocationTests(unittest.TestCase):
    def test_opening_self_stress_rotates_with_triangle(self):
        triangle = np.array([[-500., 0., -2000.], [700., 0., -2000.], [200., 0., -3200.]])
        angle = np.deg2rad(30.)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        opening = np.array([0., 0., 1.])

        def self_stress(vertices):
            centroid = vertices.mean(axis=0, keepdims=True)
            xx, yy, zz, xy, xz, yz = dislocation_lib.compute_dislocation_stresses(
                centroid, vertices[None, :, :], opening, nu=0.25, mu=30e9,
                eps_ratio=0.05, parallel=False,
            )[0, 0]
            return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

        aligned = self_stress(triangle)
        rotated = self_stress(triangle @ rotation.T)
        # The shear traction from pure opening vanishes by full-space reflection symmetry.
        np.testing.assert_allclose(aligned[[0, 2], 1], 0., atol=1e-2)
        np.testing.assert_allclose(rotated, rotation @ aligned @ rotation.T, rtol=1e-6, atol=1e-2)


if __name__ == '__main__':
    unittest.main()
