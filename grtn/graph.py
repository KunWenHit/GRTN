"""Geometric messages on incoming arcs and ordered two-hop walks."""

import torch
from torch import nn
from torch.nn import functional as F
from .transport import RelationBank, TypedBank, weights


class NodeEncoder(nn.Module):
    def __init__(self, features, hidden, dropout):
        super().__init__()
        self.skip = nn.Linear(features, hidden, bias=False)
        self.encoder = nn.Sequential(
            nn.Linear(features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):
        return self.norm(self.skip(x) + self.encoder(x))


class PairAdapter(nn.Module):
    def __init__(self, hidden, sheaf, q, dropout):
        super().__init__()
        self.project = nn.ModuleList(
            [
                nn.ModuleList([nn.Linear(sheaf, q, bias=False), nn.Linear(sheaf, q, bias=False)])
                for _ in range(2)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(q * 2, hidden, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, messages, valid):
        interactions = []
        for i, (p, q) in enumerate(self.project):
            ordinary, delta = messages[2 * i : 2 * i + 2]
            interactions.append(p(ordinary) * q(delta))
        features = torch.cat(interactions, 1)
        devices = [features.device.index] if features.is_cuda else []
        # Preserve the original head's RNG stream, including at zero init.
        with torch.random.fork_rng(devices=devices):
            correction = self.output(self.dropout(features))
        correction = torch.where(valid[:, None], correction, torch.zeros_like(correction))
        return correction, features


class GraphBranch(nn.Module):
    def __init__(self, features, hidden, seed, multi):
        super().__init__()
        h, d, drop = hidden, 16, 0.3
        mode = "ROLE"
        role_features, count = 24, 4
        self.node = NodeEncoder(features, h, drop)
        self.stalk = nn.Linear(h, d)
        self.update = nn.Sequential(
            nn.Linear(h + 4 * d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h)
        )
        self.norm = nn.LayerNorm(h)
        self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 1))
        self.role = nn.Sequential(nn.Linear(role_features, 16), nn.LayerNorm(16), nn.GELU())
        self.bank = RelationBank(d, 16, count, mode)

        with torch.random.fork_rng(devices=[]):
            self.haf = PairAdapter(h, d, 4, drop)
        self.single = not multi
        with torch.random.fork_rng(devices=[]):
            self.bank = TypedBank(self.bank)
            if multi:
                torch.random.default_generator.manual_seed(74100 + seed)
                self.rel_gate = nn.Linear(h, 6)
                nn.init.zeros_(self.rel_gate.bias)
                self.logcount = nn.Parameter(torch.zeros(2, 3))
            torch.random.default_generator.manual_seed(74200 + seed)
            self.attr_head = nn.Sequential(
                nn.Linear(features, h // 2), nn.LayerNorm(h // 2), nn.GELU(), nn.Linear(h // 2, 1)
            )
            self.graph_gate = nn.Linear(features, 1)
            nn.init.zeros_(self.graph_gate.weight)
            nn.init.constant_(self.graph_gate.bias, 1.5)

        self.slope = nn.Parameter(torch.zeros(2, 3))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(75100 + seed)
            self.mix = nn.Linear(5 * d, 5)
            self.extra = nn.Linear(5 * d, h, bias=False)

    def forward(self, batch):
        logits, aux = self.by_relation(batch, False)
        x = batch["x"][batch["targets"]]
        self_logit = self.attr_head(x).flatten()
        gate = torch.sigmoid(self.graph_gate(x)).flatten()
        return self_logit + gate * logits, aux

    def by_relation(self, batch, capture):
        h = self.node(batch["x"])
        x = h[batch["targets"]]
        z = self.stalk(h)
        e = batch["ends"]
        one, a, b = batch["one_edge"], batch["path_a"], batch["path_b"]
        typ = batch["types"]
        s, t = self.bank.coefficients(
            self.role(batch["r"]), z, e, batch["swap"], typ, batch["groups"]
        )

        def send(value, arc):
            return self.bank.transport(value, s[arc], t[arc], batch["swap"][arc])

        z1 = z[e[one, 0]]
        z2 = z[e[a, 0]]
        delta1 = send(z1, one) - z1
        delta2 = send(send(z2, a), b) - z2
        # Gate receiving relations independently at each hop. Both path arcs
        # get their own typed coefficients. The final arc identifies the receiver bin.
        gl = None if self.single else self.rel_gate(x).reshape(len(x), 2, 3)
        m = []
        extra = []
        center = z[batch["targets"]]
        for i, (arcs, dst, ordinary, diff) in enumerate(
            ((one, batch["one_dst"], z1, delta1), (b, batch["path_dst"], z2, delta2))
        ):
            if self.single:
                # Single-relation graphs encode an untyped edge as 0. Each message
                # contributes once. Keep 0 in the bank instead of inventing types.
                n = x.new_zeros(len(x)).index_add_(0, dst, x.new_ones(len(dst)))
                w = n[dst].clamp_min(1).reciprocal().unsqueeze(1)
            else:
                sim = F.cosine_similarity(ordinary + diff, center[dst], dim=1, eps=1e-6)
                w = weights(typ[arcs], dst, gl[:, i], self.logcount[i], sim, self.slope[i])
            if capture and not self.training and not x.is_cuda:
                check = x.new_zeros(len(x)).index_add_(0, dst, w.flatten())
                assert torch.allclose(
                    check, (batch["counts"][:, 1 + 2 * i] > 0).to(x.dtype), atol=3e-5
                )
            for val in (ordinary, diff):
                m.append(val.new_zeros((len(x), val.shape[1])).index_add_(0, dst, val * w))
            # Signed mean versus the target, and unsigned energy before averaging.
            residual = (ordinary + diff) - center[dst]
            energy = ordinary.new_zeros(center.shape).index_add_(0, dst, residual.square() * w)
            supported = (batch["counts"][:, 1 + 2 * i] > 0)[:, None]
            extra.extend(
                [
                    (m[-2] + m[-1] - center) * supported,
                    (torch.sqrt(energy + 1.0e-6) - 1.0e-3) * supported,
                ]
            )
        valid = batch["counts"][:, 1] > 0
        update = self.update(torch.cat((x, *m), 1))
        correction, _ = self.haf(m, valid)
        stack = torch.stack([center, *extra], dim=1)
        mix = self.mix(stack.flatten(1)).softmax(1)
        correction = correction + self.extra((mix[:, :, None] * stack).flatten(1))
        out = torch.where(valid[:, None], self.norm(x + (update + correction)), x)
        return self.head(out).flatten(), {"coefficients": (s, t), "hidden": out}
