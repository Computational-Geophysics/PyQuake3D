"""Check published parameter aliases and elastic matrix products."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

from pyquake3d.config import readPara
from pyquake3d.Hmatrix import BlockTree
from pyquake3d.QDsim_gpu_mpi import QDsim_gpumpi, balance_gpu_assignment
from pyquake3d.QDsim import QDsim


class FaultBackends(unittest.TestCase):
    def test_published_ftc_parameters(self):
        path = Path(__file__).resolve().parents[1] / 'para/BP5-FTC/parameter.txt'
        original = readPara(str(path))
        text = path.read_text()
        for old, new in [('k_ref', 'k'), ('Q_app', 'Q'), ('T_ref', 'Tref')]:
            text = text.replace('FTC ' + old, 'FTC ' + new)
        with TemporaryDirectory() as folder:
            current = Path(folder) / 'parameter.txt'
            current.write_text(text)
            updated = readPara(str(current))
        for key in original:
            if key.startswith('FTC '):
                self.assertEqual(original[key], updated[key])

    def test_gpu_distribution(self):
        assignment, loads = balance_gpu_assignment([(0, 4), (1, 2), (2, 2)], 2)
        self.assertEqual([entry[0] for entry in loads], [4, 4])
        self.assertNotEqual(assignment[0], assignment[1])

    def test_dense_and_aca(self):
        rng = np.random.default_rng(25)
        rows, cols = np.array([2, 0]), np.array([1, 2, 3])
        a, b = rng.normal(size=(6, 2)), rng.normal(size=(2, 9))
        m = a @ b
        aca = SimpleNamespace(row_cluster=rows, col_cluster=cols, judaca=True, A=a, B=b)
        dense = SimpleNamespace(row_cluster=rows, col_cluster=cols, judaca=False)
        for k, name in enumerate(['A1', 'A2', 'B']):
            for l, source in enumerate('sd'):
                setattr(dense, 'Mf_' + name + source, m[k::3, l::3])
        u, v = rng.normal(size=(2, 4))
        expected = np.zeros((3, 4))
        expected[:, rows] = 2 * (m[:, 0::3] @ u[cols] + m[:, 1::3] @ v[cols]).reshape(2, 3).T
        sim = QDsim_gpumpi.__new__(QDsim_gpumpi)
        self.assertIs(QDsim_gpumpi.__base__, QDsim)
        sim.tree_block = BlockTree.__new__(BlockTree)
        sim.local_blocks = [aca, dense]
        sim.fix_Tn = False
        np.testing.assert_allclose(sim._stage_elastic_rates_local(u, v), expected[[2, 0, 1]])
        sim._ltm_block_rows = [np.arange(2)] * 2
        sim.local_index = rows
        np.testing.assert_allclose(sim._ltm_local_product(u, v, (2,)), expected[2:3, rows])
        sim.fix_Tn = True
        np.testing.assert_array_equal(sim._stage_elastic_rates_local(u, v)[0], 0.)
