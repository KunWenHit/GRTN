"""GRTN with one primary configuration and five single-change controls."""

import torch
from torch import nn
from .transport import PlainMessage, AffineMessage
from .graph import GraphBranch

CONTROLS = ("full", "attribute", "without-residual", "additive", "plain", "affine")


class GRTN(nn.Module):
    def __init__(self, features, multi, seed, control="full", hidden=64):
        super().__init__()
        if control not in CONTROLS:
            raise ValueError(control)
        f = features
        self.fusion = {"attribute": "attribute", "additive": "additive"}.get(control, "convex")
        self.enhanced = control != "without-residual"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1251)
            self.peer = nn.Sequential(
                nn.Linear(f, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 1)
            )
            nn.init.zeros_(self.peer[-1].weight)
            nn.init.zeros_(self.peer[-1].bias)
            torch.manual_seed(seed + 3107)
            self.context = Compact(f)
            if self.fusion != "attribute":
                torch.manual_seed(seed)
                self.graph = GraphBranch(f, hidden, seed, multi)
                if self.fusion == "convex":
                    self.bias = nn.Parameter(torch.tensor(0.0))
        self.record = False
        self.capture = False
        self.parts = []
        self.acc = {}
        with torch.random.fork_rng(devices=[]):
            if self.enhanced:
                torch.random.default_generator.manual_seed(seed + 193017)

                def branch(d):
                    return nn.Sequential(nn.Linear(d, 32), nn.LayerNorm(32), nn.GELU())

                self.own = branch(4 * f)
                self.relation = branch(5 * f + 72)
                self.projection = nn.Linear(131, 128)
                nn.init.zeros_(self.projection.weight)
                nn.init.zeros_(self.projection.bias)
            torch.random.default_generator.manual_seed(seed + 193018)
            if control == "plain":
                self.graph.bank = PlainMessage()
                self.graph.role = nn.Identity()
            elif control == "affine":
                self.graph.bank = AffineMessage(self.graph.bank)

    def clear(self):
        self.acc = {}
        self.parts = []

    def groups(self):
        return dict(
            head=[self.peer[-1].weight],
            projection=[self.projection.weight],
            bias=[self.projection.bias],
            own=list(self.own.parameters()),
            relation=list(self.relation.parameters()),
        )

    def forward(self, x, m, panel, features):
        ctx = self.context(m)
        h = self.peer[1](self.peer[0](x)) + ctx
        if self.enhanced:
            own, rel = features
            mask = rel[:, :, -1:]
            slots = torch.cat((self.relation(rel[:, :, :-1]) * mask, mask), 2)
            u = torch.cat((self.own(own), slots.flatten(1)), 1)
            res = self.projection(u)
            h = h + res
            if self.record:
                with torch.no_grad():
                    name = "train" if self.training else "val"
                    raw = torch.nn.functional.linear(u, self.projection.weight)
                    v = torch.stack(
                        [a.double().square().sum() for a in (ctx, raw, res)]
                        + [mask.double().sum(), mask.new_tensor(mask.numel()).double()]
                    )
                    self.acc[name] = self.acc.get(name, 0) + v
        s = self.peer[4](self.peer[3](self.peer[2](h))).flatten()
        if self.fusion == "attribute":
            return s
        r = self.graph(panel)[0]
        if self.capture:
            self.parts.append(torch.stack((s, r), 1).detach().cpu())
        if self.fusion == "additive":
            return s + r
        g = self.bias.sigmoid()
        return (1 - g) * s + g * r


def diagnostics(net):
    out = {}
    for part, t in net.acc.items():
        a, b, c, n, k = t.tolist()
        a, b, c = [w**0.5 for w in (a, b, c)]
        out[part] = dict(
            stat=a,
            linear=b,
            residual=c,
            rho=b / max(a, 1e-12),
            rho_bias=c / max(a, 1e-12),
            coverage=n / k,
            small=a < 1e-12,
        )
    if net.fusion == "convex":
        out["gate"] = float(net.bias.detach().sigmoid())
    return out


def norm(params):
    return (
        float(torch.stack([p.detach().double().square().sum() for p in params]).sum().sqrt())
        if params
        else None
    )


class Compact(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(3 * d + 1, 32), nn.LayerNorm(32), nn.GELU())
        self.fuse = nn.Linear(32, 128, bias=False)

    def forward(self, m):
        active = m[:, :, -1:]
        h = (self.project(m[:, :, :-1]) * active).sum(1) / active.sum(1).clamp_min(1)
        return self.fuse(h)
