"""TCFormer-inspired waveform model, exploratory T-only screening.

Uses centered equilibrium propagation in a contractive symmetric head. For EP,
autograd differentiates the input term of the *energy* with respect to the deep
front-end parameters, not classification loss through the relaxation process.
This is not a fully synaptically local implementation of the front end.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score
from torch import nn

from baseline import fit_scaler, git_sha, load_session, loader, scale_x, sha256


class WaveformDrive(nn.Module):
    def __init__(self, hidden=32, out=4):
        super().__init__()
        self.bank = nn.ModuleList(nn.Conv1d(1, 4, k, padding="same", bias=False) for k in (20, 32, 64))
        self.spatial = nn.Parameter(torch.empty(12, 2, 22))
        nn.init.normal_(self.spatial, std=22**-0.5)
        self.norm = nn.LayerNorm(24)
        self.attn = nn.MultiheadAttention(24, 4, batch_first=True)
        self.tcn = nn.Sequential(
            nn.Conv1d(24, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(24, 24, 3, dilation=2, padding=2),
        )
        self.drive = nn.Linear(48, hidden + out)
        with torch.no_grad():
            f = torch.tensor([7.0, 10.0, 16.0, 23.0]).view(-1, 1)
            for conv in self.bank:
                k = conv.kernel_size[0]
                t = torch.arange(k) - (k - 1) / 2
                w = torch.cos(2 * math.pi * f * t / 250) * torch.hann_window(k, periodic=False)
                w -= w.mean(dim=-1, keepdim=True)
                conv.weight.copy_(F.normalize(w, dim=-1).unsqueeze(1))

    def forward(self, x):
        b, c, t = x.shape
        x = x.reshape(b * c, 1, t)
        temporal = torch.cat([f(x) for f in self.bank], dim=1).reshape(b, c, 12, t)
        spatial = torch.einsum("bckt,kfc->bkft", temporal, self.spatial).reshape(b, 24, t)
        tokens = self.norm(torch.log1p(F.avg_pool1d(spatial.square(), 64, 32)).transpose(1, 2))
        attn, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        processed = self.tcn((tokens + attn).transpose(1, 2)).transpose(1, 2)
        return self.drive(torch.cat([tokens.mean(1), (processed + attn).mean(1)], dim=-1))


class EquilibriumDecoder(nn.Module):
    """Stationarity of E(r; x) = sum integral arctanh(r) - r·d(x) - ½ rᵀJr."""

    def __init__(self, hidden=32, classes=4, steps=24):
        super().__init__()
        size = hidden + classes
        self.classes = classes
        self.steps = steps
        self.output_scale = 4.0
        self.rec = nn.Parameter(torch.randn(size, size) * 0.03)
        self.drive = WaveformDrive(hidden, classes)
        self.register_buffer("offdiag", 1 - torch.eye(size))
        self.project()

    def weights(self):
        return (self.rec + self.rec.T) * (0.5 * self.offdiag)

    @torch.no_grad()
    def project(self):
        max_row = self.weights().abs().sum(1).max()
        self.rec.mul_(torch.clamp(0.75 / max_row.clamp_min(1e-12), max=1.0))

    def logits(self, r):
        return r[:, -self.classes:] * self.output_scale

    def solve(self, d, w, *, initial=None, y=None, beta=0.0):
        state = torch.zeros_like(d) if initial is None else initial
        for _ in range(self.steps):
            field = d + state @ w
            if y is not None:
                grad = self.output_scale * (self.logits(state).softmax(dim=-1) - y)
                field = field - beta * F.pad(grad, (d.shape[-1] - self.classes, 0))
            new_state = field.tanh()
            resid = (state - new_state).abs().amax(dim=-1)
            state = new_state
        return state, resid

    @staticmethod
    def parameter_energy(r, d, w):
        # The arctanh integral depends solely on r and contributes no partial theta gradient.
        return -(r * d).sum(-1).mean() - 0.5 * ((r @ w) * r).sum(-1).mean()

    def training_step(self, x, labels, method, beta=0.02):
        d = self.drive(x)
        w = self.weights()
        if method == "bp":
            free, residual = self.solve(d, w)
            return F.cross_entropy(self.logits(free), labels), residual
        y = F.one_hot(labels, self.classes).to(d)
        with torch.no_grad():
            free, residual = self.solve(d, w)
            plus, plus_r = self.solve(d, w, initial=free, y=y, beta=beta)
            minus, minus_r = self.solve(d, w, initial=free, y=y, beta=-beta)
            residual = torch.maximum(residual, torch.maximum(plus_r, minus_r))
        # Positive contrast sign for minimizing the task loss.
        return (self.parameter_energy(plus, d, w) - self.parameter_energy(minus, d, w)) / (2 * beta), residual


def screen(args):
    import mne
    from pytorch_lightning import seed_everything

    mne.set_log_level("WARNING")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfile = args.data / f"A{args.subject:02d}T.mat"
    pp = {"sfreq": 250, "start": 0.0, "stop": 0.0, "low_cut": None, "high_cut": None}
    # Deliberately no switch for E: selecting this model is a T-only operation.
    x, y = load_session(tfile, pp, range(4))
    val_x, val_y = load_session(tfile, pp, range(4, 6))
    scaler = fit_scaler(x)
    train = loader(scale_x(scaler, x), y, args.batch, train=True)
    val = loader(scale_x(scaler, val_x), val_y, args.batch, train=False)

    model = EquilibriumDecoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.001)
    started = time.monotonic()
    qualified, observed = 0, 0
    tol = 1e-5
    histories = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        refused_batches = 0
        for xb, yb in train:
            opt.zero_grad(set_to_none=True)
            loss, r = model.training_step(xb.to(device), yb.to(device), args.method)
            n_q = int((r.detach() <= tol).sum().item())
            qualified += n_q
            observed += len(yb)
            if n_q != len(yb):
                refused_batches += 1
                continue
            loss.backward()
            opt.step()
            model.project()
        if epoch == 1 or epoch == args.epochs or epoch % 10 == 0:
            model.eval()
            pred = []
            with torch.no_grad():
                for xb, _ in val:
                    free, _ = model.solve(model.drive(xb.to(device)), model.weights())
                    pred += model.logits(free).argmax(-1).cpu().tolist()
            histories.append({
                "epoch": epoch, "accuracy": accuracy_score(val_y, pred), "cohen_kappa": cohen_kappa_score(val_y, pred),
                "last_epoch_refused_batches": refused_batches, "cumulative_qualified": qualified / observed,
            })
            print(histories[-1], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    ident = f"t-screen-{args.method}-A{args.subject:02d}-s{args.seed}-e{args.epochs}"
    result = args.output / (ident + ".json")
    if result.exists():
        raise FileExistsError(result)
    ckpt = args.output / (ident + ".pt")
    torch.save(model.state_dict(), ckpt)
    receipt = {
        "method": args.method, "subject": args.subject, "seed": args.seed, "epochs": args.epochs,
        "split": "T runs 0–3 train; runs 4–5 validation", "source_sha256": sha256(tfile),
        "commit": git_sha(Path(__file__).resolve().parents[2]), "optimizer": "AdamW",
        "contraction_row_bound": 0.75, "observed_row_mass": float(model.weights().abs().sum(1).max().detach()),
        "training_wall_seconds": time.monotonic() - started, "device": str(device), "history": histories,
        "checkpoint_sha256": sha256(ckpt),
    }
    result.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--subject", type=int, choices=range(1, 10), required=True)
    p.add_argument("--seed", type=int, choices=range(5), required=True)
    p.add_argument("--method", choices=("ep", "bp"), required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--threads", type=int, default=2)
    screen(p.parse_args())
