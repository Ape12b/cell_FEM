"""Numerical smoke/invariant checks for the toy cell finite-element model.

The checks are independent of biological calibration and do not establish
predictive accuracy for real cells.
"""
import unittest

import numpy as np

from dycelfem import Cell, TissueSimulation, make_toy_wound_closure, polygon_area


def rectangle(x=0.0, y=0.0):
    return np.array([[x, y], [x + 2.0, y], [x + 2.0, y + 1.0], [x, y + 1.0]])


class CellMechanicsTests(unittest.TestCase):
    def test_polygon_area_orientation(self):
        boundary = rectangle()
        self.assertAlmostEqual(polygon_area(boundary), 2.0)
        self.assertAlmostEqual(polygon_area(boundary[::-1]), 2.0)

    def test_stiffness_symmetry_and_rigid_translation(self):
        cell = Cell(0, rectangle())
        stiffness = cell.stiffness_matrix()
        np.testing.assert_allclose(stiffness, stiffness.T, atol=1e-9)
        tx = np.tile([1.0, 0.0], len(cell.vertices))
        ty = np.tile([0.0, 1.0], len(cell.vertices))
        np.testing.assert_allclose(stiffness @ tx, 0.0, atol=1e-8)
        np.testing.assert_allclose(stiffness @ ty, 0.0, atol=1e-8)

    def test_division_conserves_polygon_area(self):
        cell = Cell(0, rectangle())
        a, b = cell.divide(1, 2)
        self.assertAlmostEqual(a.area + b.area, cell.area)
        self.assertEqual((a.identifier, b.identifier), (1, 2))

    def test_contact_action_reaction(self):
        a = Cell(0, rectangle())
        b = Cell(1, rectangle(2.1))
        simu = TissueSimulation([a, b], contact_distance=0.2)
        fa, fb = simu.contact_forces()
        self.assertGreater(np.linalg.norm(fa), 0.0)
        np.testing.assert_allclose(fa.sum(axis=0) + fb.sum(axis=0), 0.0, atol=1e-9)

    def test_toy_wound_closure_step(self):
        simu = make_toy_wound_closure()
        simu.step(0.05)
        self.assertAlmostEqual(simu.time, 0.05)
        self.assertEqual(len(simu.cells), 4)
        self.assertTrue(all(np.isfinite(c.vertices).all() and c.area > 0 for c in simu.cells))


if __name__ == "__main__":
    unittest.main()
