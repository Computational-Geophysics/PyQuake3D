from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import unittest

import numpy as np
import pyvista as pv

from pyquake3d.QDsim import QDsim
from pyquake3d.surface_output import YEAR


TRIANGLE = np.array([[[-6000., 0., -4000.], [6000., 0., -4000.], [0., 0., -12000.]]])
BASIS = np.array([[[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]]])


class SurfaceOutputTests(unittest.TestCase):
    def test_elastic_output_uses_actual_slip_and_outsteps(self):
        with TemporaryDirectory() as directory:
            sim = QDsim.__new__(QDsim)
            sim.Para0 = dict(outsteps=2, outputvtu=False, output_surface_displacement=True,
                             output_surface_velocity=True, output_surface_padding_km=8.)
            sim.nodelst = TRIANGLE[0]
            sim.elelst = np.array([[1, 2, 3]])
            sim.eleVec = BASIS.reshape(1, 9)
            sim.lambda_ = sim.mu = 30e9
            sim.halfspace_jud = True
            sim.mpioutdirectory = directory
            sim.slip1, sim.slip2 = np.array([5.]), np.array([2.])
            sim._prepare_surface_output()
            sim.slip1 += .3
            sim.slip2 += .2
            sim.slipv1, sim.slipv2 = np.array([.03]), np.array([.02])
            sim.slipvC = np.array([1000.])
            sim.time = YEAR
            sim._output_surface_at_step(1)
            folder = Path(directory) / 'out_surface'
            self.assertFalse(folder.exists())
            sim._output_surface_at_step(2)
            grid = pv.read(folder / 'step2.vtu')
            np.testing.assert_array_equal(grid.points[:, 2], 0.)
            np.testing.assert_array_equal(grid.field_data['TimeYears'], [1.])
            u = grid.point_data['total_displacement_m']
            self.assertGreater(np.max(np.abs(u)), 0.)
            np.testing.assert_allclose(grid.point_data['total_velocity_m_per_s'], u / 10., atol=1e-14)
            for i, axis in enumerate('XYZ'):
                np.testing.assert_array_equal(grid.point_data[f'total_displacement_{axis}_m'], u[:, i])
            self.assertEqual(ET.parse(folder / 'surface.pvd').find('.//DataSet').get('file'), 'step2.vtu')
