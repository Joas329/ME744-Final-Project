import unittest

import numpy as np
import torch

from ml_ekf.adaptive_q import NoiseNet, run_adaptive_q, training_pairs
from ml_ekf.compare import comparison
from ml_ekf.ekf import ServoArmModel
from ml_ekf.model_abstract import FEATURES, features_from_b1aug, label, run_b1aug


class TestAdaptiveQ(unittest.TestCase):
    def setUp(self):
        # Include an initial gap, a command change, a dropout and a later update.
        z = np.array([np.nan, 0.4, np.nan, np.nan, 0.8, np.nan])
        self.run = {"t": np.arange(len(z)) * 0.01, "dt": 0.01, "z": z,
                    "r_sub": np.repeat([[0.5], [0.5], [1.0], [1.0], [1.0], [1.0]], 10, axis=1)}
        self.q, self.R = [0, 10, 3.16e5], 0.01 ** 2

    def test_noise_changes_covariance_before_it_changes_state(self):
        net = NoiseNet()
        mu, sd = torch.zeros(len(FEATURES)), torch.ones(len(FEATURES))
        x_ref, P_ref = run_b1aug(self.run, self.q, self.R)
        x, P = run_adaptive_q(self.run, net, mu, sd, self.q, self.R)
        np.testing.assert_allclose(x, x_ref)
        np.testing.assert_allclose(P, P_ref)

        # Information available at replay contains no Gazebo truth fields.
        with torch.no_grad():
            net.layers[-1].bias.fill_(1.0)
        changed_x, changed_P = run_adaptive_q(self.run, net, mu, sd, self.q, self.R)
        np.testing.assert_allclose(changed_x[:4], x_ref[:4])
        self.assertGreater(changed_P[1, 2, 2], P_ref[1, 2, 2])
        self.assertGreater(abs(changed_x[4, 1] - x_ref[4, 1]), 1e-5)
        np.testing.assert_allclose(changed_P, changed_P.transpose(0, 2, 1), atol=1e-10)
        np.linalg.cholesky(changed_P)

    def test_training_targets_align_with_features_within_each_run(self):
        first = dict(self.run, theta_true=self.run["t"], omega_true=np.ones(6))
        second = dict(self.run, theta_true=-self.run["t"], omega_true=-np.ones(6))
        inputs, increments = training_pairs([first, second], self.q, self.R)
        for i, run in enumerate([first, second]):
            n = len(run["t"]) - 2  # two complete intervals per target
            rows = slice(i * n, (i + 1) * n)
            np.testing.assert_array_equal(inputs[rows], features_from_b1aug(run, self.q, self.R)[:n])
            expected = np.diff(label(run, ServoArmModel())[:n + 1])
            np.testing.assert_allclose(increments[rows] * np.sqrt(self.q[2] * run["dt"]), expected,
                                       rtol=1e-6)
        self.assertEqual(len(inputs), 2 * n)

    def test_legacy_noise_results_are_distinct_from_s4d(self):
        args = {"skip": 1, "sigma": 0.01, "q_omega": 10, "q_d": 3.16e5}
        metrics = dict.fromkeys(("rmse_theta_deg", "rmse_omega", "nll", "nees",
                                 "cov95_theta", "cov95_omega"), 1.0)
        row = {"runs": {"example": metrics}, "mean": metrics}
        gru = {"args": args, "results": {s: {"B1-aug": row, "B3": row} for s in ("test", "ood")}}
        legacy = {"args": args, "scale": 1, "val_nll": {}, "q_b1": 1000,
                  "results": {s: {"B1": row, "B1-aug": row, "B4": row} for s in ("test", "ood")}}
        self.assertEqual(comparison(gru, legacy).count("| Adaptive-Q |"), 2)
        with self.assertRaisesRegex(ValueError, "adaptive_q"):
            comparison(gru, {"args": args, "results": legacy["results"], "q_b4": self.q})
