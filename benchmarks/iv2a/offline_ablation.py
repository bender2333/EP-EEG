#!/usr/bin/env python3
"""Offline 2x2 ablation: classifier architecture and drive learning rule."""
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from tc_linear_output import screen, EquilibriumDecoder as Original, TCFormerDrive as OriginalDrive
import tc_linear_output as core

class Drive(OriginalDrive):
    def __init__(self, upstream, seed, _):
        super().__init__(upstream, seed, None)
        if ARGS.method.startswith("dense-"):
            # Only replace the native grouped classifier, not the preceding TCN.
            old = self.net.tcn_head.classifier
            self.net.tcn_head.classifier = nn.Sequential(nn.Flatten(1), nn.Linear(old.linear.in_channels, 4))

class Decoder(Original):
    def training_step(self, x, labels, method, beta=0.02):
        d, w = self.drive(x), self.weights()
        y = F.one_hot(labels, self.classes).to(d)
        with torch.no_grad():
            free, r = self.solve(d, w)
            plus, pr = self.solve(d, w, initial=free, y=y, beta=beta)
            minus, mr = self.solve(d, w, initial=free, y=y, beta=-beta)
        # Same local recurrence update in all four arms; detach its input.
        local = (self.energy(plus, d.detach(), w) - self.energy(minus, d.detach(), w)) / (2*beta)
        if method.endswith("-ep"):
            drive_loss = (self.energy(plus, d, w.detach()) - self.energy(minus, d, w.detach())) / (2*beta)
        else:
            state, rr = self.solve(d, w.detach())
            r = torch.maximum(r, rr)
            drive_loss = F.cross_entropy(state, labels)
        return local + drive_loss, torch.maximum(r, torch.maximum(pr, mr))

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    for k in ("upstream", "data", "output", "protocol"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--subject", type=int, choices=range(1,10), required=True)
    p.add_argument("--method", choices=("native-ep","native-bp","dense-ep","dense-bp"), required=True)
    ARGS = p.parse_args()
    cfg = json.loads(ARGS.protocol.read_text())
    assert core.sha256(Path(__file__)) == cfg["script_sha256"]
    assert core.sha256(Path(core.__file__)) == cfg["screen_sha256"]
    assert core.sha256(Path(core.sys.modules["baseline"].__file__)) == cfg["baseline_sha256"]
    assert core.git_sha(ARGS.upstream) == cfg["upstream"]
    filename = f"A{ARGS.subject:02d}T.mat"
    assert core.sha256(ARGS.data/filename) == cfg["train_data"][filename]
    ARGS.seed, ARGS.epochs, ARGS.batch, ARGS.threads = (cfg[k] for k in ("seed","epochs","batch","threads"))
    core.EquilibriumDecoder, core.TCFormerDrive = Decoder, Drive
    # Scope checkpoint identity/receipt to this executable, in addition to verified dependencies.
    core.__file__ = __file__
    screen(ARGS)
