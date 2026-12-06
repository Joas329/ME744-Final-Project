# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Joaquin Philco <joaquinphilco@hotmail.com>

import numpy as np
import torch

from ..ekf import EKF
from pathlib import Path
from .gru import GRUCorrector
from .model_abstract import B3Model, feature_row

class LiveGRU:
    def __init__(self, path, x0=(0.0, 0.0, 0.0)):
        ck = torch.load(Path(path).expanduser(), weights_only=False)
        self.net = GRUCorrector(len(ck["features"]), ck["hidden"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.mu, self.sd, self.s_y = np.asarray(ck["mu"]), np.asarray(ck["sd"]), float(ck["y_scale"])
        self.q, self.R = ck["q_b3"], ck["sigma"] ** 2
        self.dt = 0.01
        self.G = np.array([0.5 * self.dt ** 2, self.dt, 0.0])
        self.model = B3Model()
        self.f = EKF(self.model, self.dt, self.q, self.R, x0=x0)
        self.h, self.innov, self.since, self.r_prev = None, 0.0, 0, None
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
        phi = feature_row(self.f.x, self.f.P, r_sub, r_prev, self.innov, self.since)
        with torch.no_grad():
            mu, lv, self.h = self.net(torch.from_numpy(((phi - self.mu) / self.sd).astype(np.float32))[None, None], self.h)
        self.model.a_extra = mu.item() * self.s_y
        self.f.predict(r_sub)
        self.f.P = self.f.P + float(torch.exp(lv).item()) * self.s_y ** 2 * np.outer(self.G, self.G)
        if z is not None:
            y, S = self.f.update(z)
            self.innov, self.since = y / np.sqrt(S), 0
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
