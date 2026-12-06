"""RF-EKF live estimator: B1-aug + a random forest that predicts the acceleration the nominal servo model misses.

Same interface as LiveGRU (gru_live.py), so estimator.py can run it as kind "rf":
predict(r_sub) once per step, then update(z) if a reading arrived, else finish().

The model file is the joblib bundle saved at the end of rf_ekf.ipynb. It holds the trained forest and the
filter settings tuned on the validation split (q, noise bins, adaptive cap), so nothing is tuned here.
"""
import warnings
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import sklearn

from .ekf import EKF
from .model_abstract import B3Model, feature_row


class LiveRF:
    def __init__(self, path, x0=(0.0, 0.0, 0.0)):
        b = joblib.load(Path(path).expanduser())
        if b.get("sklearn_version") != sklearn.__version__:
            warnings.warn(f"forest saved with scikit-learn {b.get('sklearn_version')}, running {sklearn.__version__}; "
                          "install the same version if predictions look wrong")

        self.forest = b["forest"]
        self.forest.n_jobs = 1  # one row at a time: parallel workers only add overhead
        self.history_len = int(b["history"])  # feature rows the forest sees (newest last)
        self.tracking_col = int(b["tracking_col"])  # column of r - theta for the newest row
        self.cutoffs = np.asarray(b["cutoffs"], float)  # tracking-gap edges between the small / medium / large bins
        self.accel_mse = np.asarray(b["accel_mse"], float)  # forest's validation error variance in each bin
        self.max_scale = float(b["max_scale"])  # cap on the adaptive noise multiplier

        self.dt = float(b["dt"])
        self.G = np.array([0.5 * self.dt ** 2, self.dt, 0.0])  # how an acceleration error enters theta and omega
        self.model = B3Model()
        self.f = EKF(self.model, self.dt, b["q"], float(b["R"]), x0=x0)

        self.history = deque(maxlen=self.history_len)
        self.recent_nis = deque(maxlen=int(b["nis_window"]))  # recent squared normalized innovations
        self.scale = 1.0  # adaptive noise multiplier, 1 = no change
        self.innov, self.since, self.r_prev = 0.0, 0, None
        self._pending = None

    @property
    def x(self):
        return self.f.x

    @property
    def P(self):
        return self.f.P

    def _step(self, z):
        r_sub = self._pending
        self._pending = None
        r_prev = r_sub[0] if self.r_prev is None else self.r_prev

        # Features from what the filter knows now, stacked over the last few steps.
        row = feature_row(self.f.x, self.f.P, r_sub, r_prev, self.innov, self.since)
        if not self.history:
            self.history.extend([row] * (self.history_len - 1))  # at startup, repeat the first row
        self.history.append(row)
        window = np.concatenate(self.history)

        # Forest correction, and how much to trust it (noise bin by tracking gap, times the adaptive scale).
        self.model.a_extra = float(self.forest.predict(window[None, :])[0])
        group = np.searchsorted(self.cutoffs, abs(window[self.tracking_col]), side="right")

        self.f.predict(r_sub)
        self.f.P = self.f.P + self.scale * self.accel_mse[group] * np.outer(self.G, self.G)

        if z is not None:
            y, S = self.f.update(z)
            self.innov, self.since = y / np.sqrt(S), 0
            # Squared normalized innovations average 1 when the filter is well calibrated;
            # if recent ones are larger, the forest is off, so inflate its noise (up to the cap).
            self.recent_nis.append(float(y ** 2 / S))
            self.scale = float(np.clip(np.mean(self.recent_nis), 1.0, self.max_scale))
        else:
            self.since += 1
        self.r_prev = r_sub[-1]

    def predict(self, r_sub):
        if self._pending is not None:
            self._step(None)  # previous step had no reading
        self._pending = np.asarray(r_sub, float)

    def update(self, z):
        self._step(float(z))

    def finish(self):
        if self._pending is not None:
            self._step(None)
