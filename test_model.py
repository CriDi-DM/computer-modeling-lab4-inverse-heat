import tempfile
import unittest
from pathlib import Path
import numpy as np
from model import (field, sensitivity, information, observations, TRUTH, TIMES,
                   fit_parameters, crank_nicolson, AMPLITUDE)
from surrogate import Surrogate, dataset


class HeatTests(unittest.TestCase):
    def test_initial_boundary_and_pde(self):
        x = np.linspace(0, 1, 101)
        np.testing.assert_allclose(field(TRUTH, x, 0.), np.sin(np.pi*x)+AMPLITUDE*np.sin(2*np.pi*x))
        np.testing.assert_allclose(field(TRUTH, [0., 1.], .5), 0., atol=1e-15)
        h, x, t = 1e-4, np.linspace(.1, .9, 30), .3
        ut = (field(TRUTH, x, t+h)-field(TRUTH, x, t-h))/(2*h)
        uxx = (field(TRUTH, x+h, t)-2*field(TRUTH, x, t)+field(TRUTH, x-h, t))/h**2
        np.testing.assert_allclose(ut, TRUTH[0]*uxx-TRUTH[1]*field(TRUTH, x, t), atol=1e-6)

    def test_sensitivities_match_finite_difference(self):
        x, t = observations([.25, .75])
        j = sensitivity(TRUTH, x, t)
        for k in range(2):
            p, q = TRUTH.copy(), TRUTH.copy()
            p[k] += 1e-6
            q[k] -= 1e-6
            np.testing.assert_allclose(j[:, k], (field(p, x, t)-field(q, x, t))/2e-6, rtol=1e-8, atol=1e-9)

    def test_identifiability_and_equal_budget(self):
        center = information(TRUTH, [.5, .5])
        spaced = information(TRUTH, [.25, .75])
        self.assertEqual(np.linalg.matrix_rank(center), 1)
        self.assertEqual(np.linalg.matrix_rank(spaced), 2)
        a, b = np.array([.1, .4]), np.array([.12, .4-.02*np.pi**2])
        np.testing.assert_allclose(field(a, .5, TIMES), field(b, .5, TIMES))
        self.assertEqual(len(observations([.5, .5])[0]), len(observations([.25, .75])[0]))

    def test_noiseless_inverse(self):
        sensors = [.25, .75]
        x, t = observations(sensors)
        fitted = fit_parameters(field(TRUTH, x, t), sensors)
        np.testing.assert_allclose(fitted.x, TRUTH, atol=1e-7)

    def test_independent_solver_converges(self):
        errors = []
        for nx in [21, 41, 81]:
            x, u = crank_nicolson(TRUTH, nx=nx)
            errors.append(np.max(np.abs(u-field(TRUTH, x, 1.2))))
        self.assertGreater(errors[0]/errors[1], 3.5)
        self.assertGreater(errors[1]/errors[2], 3.5)
        self.assertLess(errors[-1], 1e-4)

    def test_material_splits_are_disjoint_and_reproducible(self):
        a, y, group, split, materials = dataset()
        self.assertEqual(a.shape, (9600, 3))
        self.assertEqual(len(np.unique(materials, axis=0)), 600)
        for i in range(600):
            self.assertEqual(len(np.unique(split[group == i])), 1)
        np.testing.assert_array_equal(a, dataset()[0])
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(np.bincount(split).tolist(), [6400, 1600, 1600])

    def test_numeric_network_roundtrip_and_constraints(self):
        model = Surrogate([np.zeros((3, 4)), np.zeros((4, 2))],
                          [np.zeros(4), np.array([-1., -2.])],
                          np.zeros(3), np.ones(3), np.zeros(2), np.ones(2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'network.npz'
            model.save(path)
            loaded = Surrogate.load(path)
            x = np.linspace(0, 1, 11)
            np.testing.assert_array_equal(loaded(TRUTH, x, .3), model(TRUTH, x, .3))
            np.testing.assert_allclose(loaded(TRUTH, x, 0.), field(TRUTH, x, 0.))
            np.testing.assert_allclose(loaded(TRUTH, [0., 1.], .3), 0., atol=1e-15)
            with self.assertRaises(ValueError):
                loaded(TRUTH, x, 1.3)

    def test_invalid_inputs(self):
        for p, x, t in [([0, .1], .5, .1), (TRUTH, -1, .1), (TRUTH, .5, -1), (TRUTH, np.nan, .1)]:
            with self.assertRaises(ValueError):
                field(p, x, t)
        with self.assertRaises(ValueError):
            fit_parameters([1, 2], [.25, .75])
        with self.assertRaises(ValueError):
            crank_nicolson(TRUTH, nx=3)


if __name__ == '__main__':
    unittest.main()
