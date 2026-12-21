"""Endpoint-conditioned transport and its two operator controls."""

import torch
from torch import nn
import math
from torch.nn import functional as F


def cayley_action(x, p, q, coeff):
    # A=pqᵀ−qpᵀ and A³=−σ²A. The polynomial equals the exact Cayley solve.
    t = coeff[:, None] / 2
    pp, qq, pq = p.square().sum(), q.square().sum(), (p * q).sum()
    denom = 1 + t.square() * (pp * qq - pq.square()).clamp_min(0)
    ax = (x * q).sum(-1, keepdim=True) * p - (x * p).sum(-1, keepdim=True) * q
    aax = (ax * q).sum(-1, keepdim=True) * p - (ax * p).sum(-1, keepdim=True) * q
    return x + (2 * t * ax + 2 * t.square() * aax) / denom


class RelationBank(nn.Module):
    def __init__(self, stalk_dim, role_dim, count, mode):
        super().__init__()
        self.count, self.mode = count, mode
        context = 4 * role_dim + 2 * stalk_dim + 6
        self.source = nn.Sequential(nn.Linear(context, 24), nn.GELU(), nn.Linear(24, count))
        self.target = nn.Sequential(nn.Linear(context, 24), nn.GELU(), nn.Linear(24, count))
        self.p = nn.Parameter(torch.randn(count, stalk_dim) * 0.23)
        self.q = nn.Parameter(torch.randn(count, stalk_dim) * 0.23)

    def transport(self, x, s, t, reverse):
        a = torch.where(reverse[:, None], t, s)
        b = torch.where(reverse[:, None], s, t)
        for i in reversed(range(self.count)):
            x = cayley_action(x, self.p[i], self.q[i], a[:, i])
        for i in range(self.count):
            x = cayley_action(x, self.p[i], self.q[i], -b[:, i])
        return x

    def atoms(self):
        size = self.p.shape[1]
        identity = torch.eye(size, device=self.p.device)
        return torch.stack(
            [
                cayley_action(identity, p, q, identity.new_ones(size)).T
                for p, q in zip(self.p, self.q)
            ]
        )


class EndpointBank(nn.Module):
    """Both MLPs form one shared function, used in both endpoint orders."""

    def __init__(self, bank):
        super().__init__()
        assert bank.mode == "ROLE"
        self.count, self.mode = bank.count, bank.mode
        self.source, self.target = bank.source, bank.target
        self.p, self.q = bank.p, bank.q
        with torch.random.fork_rng(devices=[]):
            self.role_direction = nn.Linear(16, self.count, bias=False)

    def endpoint(self, a, b, zu, zv, ctx):
        v = torch.cat((a, b, a - b, a * b, zu, zv, ctx), dim=-1)
        return (self.source(v) + self.target(v)) * (1 / math.sqrt(2))

    def transport(self, x, s, t, reverse):
        # s and t are already in physical source -> receiver order.
        return RelationBank.transport(self, x, s, t, torch.zeros_like(reverse, dtype=torch.bool))

    atoms = RelationBank.atoms


class TypedBank(EndpointBank):
    def __init__(self, base):
        super().__init__(base)
        self.stalk_diff = nn.Linear(self.p.shape[1], self.count, bias=False)
        self.context_gain = nn.Linear(6, self.count)

    def coefficients(self, roles, stalk, ends, swap, types, groups):
        u, v = ends.unbind(1)
        a, b = roles[u], roles[v]
        zu, zv = stalk[u], stalk[v]
        bits = (types[:, None] & types.new_tensor([1, 2, 4])) != 0
        ctx = torch.cat([bits, F.one_hot(groups, 3)], dim=1).to(stalk.dtype)
        orient = self.role_direction(roles)
        h = self.stalk_diff(stalk)
        d = (orient[u] - orient[v]) + torch.tanh(self.context_gain(ctx)) * (h[u] - h[v])
        s = torch.tanh(self.endpoint(a, b, zu, zv, ctx) + d)
        t = torch.tanh(self.endpoint(b, a, zv, zu, ctx) - d)
        active = (types >= 0)[:, None]
        return torch.where(active, s, 0.0), torch.where(active, t, 0.0)


def weights(types, dst, logits, count_effect, similarity=None, slope=None):
    # Split one unit of support among the active bits of a multi-label arc.
    mask = ((types[:, None] & types.new_tensor([1, 2, 4])) != 0).to(logits.dtype)
    share = mask / mask.sum(1, keepdim=True).clamp_min(1)
    count = logits.new_zeros(logits.shape).index_add_(0, dst, share)
    score = logits + count_effect * torch.log1p(count)
    avail = count > 0
    alpha = score.masked_fill(~avail, -1e9).softmax(1) * avail
    if similarity is not None:
        # Preserve receiver relation mass. Each relation has its own bounded slope.
        share = share * torch.exp(similarity[:, None] * (2 * torch.tanh(slope))[None, :])
        count = logits.new_zeros(logits.shape).index_add_(0, dst, share)
    scale = alpha / count.clamp_min(1e-6)
    return (share * scale[dst]).sum(1, keepdim=True)


class PlainMessage(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 16, bias=False)

    def coefficients(self, r, z, e, swap, typ, groups):
        w = z.new_zeros((len(e), 1))
        return w, w

    def transport(self, x, s, t, reverse):
        return self.linear(x)


class AffineMessage(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.cond = bank
        del bank.p, bank.q
        self.update = nn.Linear(2 * bank.count, 16 * 17)
        nn.init.normal_(self.update.weight, std=0.01)
        nn.init.zeros_(self.update.bias)

    def coefficients(self, *args):
        return self.cond.coefficients(*args)

    def transport(self, x, s, t, reverse):
        # Condition each directed arc on its two endpoints, never on ID order.
        w = self.update(torch.cat((s, t), 1)).reshape(len(x), 16, 17)
        return x + (w[:, :, :16] * x[:, None, :]).sum(2) + w[:, :, 16]
