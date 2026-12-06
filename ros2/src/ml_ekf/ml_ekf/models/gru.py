# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Joaquin Philco <joaquinphilco@hotmail.com>

import torch

from torch import nn
# Shared parts live in model_abstract.py. They are re-exported here so older imports (from .gru import ...) keep working.
from .model_abstract import (Z95, FEATURES, load, load_splits, label, feature_row, features_from_b1aug, train_net, B3Model,
                             run_b3, run_b1aug, run_b1, score, common_args, run_pipeline)

# B3 = B1-aug + a GRU that predicts the acceleration the nominal servo model misses.

# ******************************************** #
#  **************** Network GRU *************** #
# ******************************************** #
class GRUCorrector(nn.Module):
    def __init__(self, n_in: int, hidden: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 2)
        self.hidden = hidden

    def forward(self, x, h=None):
        y, h = self.gru(x, h)
        output = self.out(y)
        return output[..., 0], output[..., 1].clamp(-8, 6), h

def train_gru(X_train, y_train, X_val, y_val, epochs: int, chunk: int, hidden: int, lr: float, device, seed: int, log=print):
    # Kept for older scripts: build a GRU and train it with the shared loop.
    torch.manual_seed(seed)
    net = GRUCorrector(X_train[0].shape[1], hidden)
    return train_net(net, lambda n: torch.optim.Adam(n.parameters(), lr=lr), X_train, y_train, X_val, y_val, epochs, chunk, device, seed, log)

# *************** #
# ****  main **** #
# *************** #
def main() -> None:
    ap = common_args("Train and score B3 (GRU dynamics correction on B1-aug).", out="~/ml_ekf_runs/gru_dyn", lr=1e-3)
    ap.add_argument("--hidden", type=int, default=32)
    a = ap.parse_args()

    def build_net(n_in, dt):
        return GRUCorrector(n_in, a.hidden)

    def make_optimizer(net):
        return torch.optim.Adam(net.parameters(), lr=a.lr) # Optimzer Adam, learning rate = lr

    run_pipeline(a, tag="b3", name="B3", build_net=build_net, make_optimizer=make_optimizer,
                 checkpoint_file="gru.pt", q_key="q_b3", extra_ckpt={"hidden": a.hidden})

if __name__ == "__main__":
    main()
