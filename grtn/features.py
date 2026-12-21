"""Distribution and relation statistics fitted on training IDs."""

import numpy as np
import torch
from types import SimpleNamespace
from scipy.sparse import csr_matrix
from .data import check as require, blocks


def stats(source, ids):
    # Two streaming passes over TRAIN only.
    def summed(mu):
        out = np.zeros(source.shape[1], dtype=np.float64)
        for sl in blocks(len(ids), 65536):
            part = source[ids[sl]].astype(np.float64)
            out += (part if mu is None else (part - mu) ** 2).sum(0)
        return out / len(ids)

    mu = summed(None)
    sd = np.sqrt(summed(mu))
    sd[sd < 1e-5] = 1.0
    return mu, sd


def transform(source, mu=None, sd=None):
    a = source.astype(np.float64)
    a = np.sign(a) * np.log1p(np.abs(a))
    if mu is None:
        return a
    return np.clip((a - mu) / sd, -8, 8).astype("f4")


def prepare(g, train, enabled):
    if not enabled:
        return g, None
    a = transform(g.x[train])
    mu, sd = stats(a, np.arange(len(a)))
    del a
    x = np.empty_like(g.x, subok=False)
    for sl in blocks(len(x)):
        x[sl] = transform(g.x[sl], mu, sd)
    require(np.isfinite(x).all(), "nonfinite input")
    x.flags.writeable = False
    return SimpleNamespace(x=x, edges=g.edges, multi=g.multi, types=g.types), (mu, sd)


def extra(g, scaled, ids):
    x = g.x
    n, f = x.shape
    q = np.empty((n, f), dtype="f8")
    for col in range(f):
        table = np.sort(x[ids, col])
        for sl in blocks(n):
            t = x[sl, col]
            q[sl, col] = (table.searchsorted(t, "left") + table.searchsorted(t, "right")) / len(
                ids
            ) - 1.0
    own = np.column_stack((scaled.x, q, q * q, x != 0)).astype("f4")
    role = np.asarray(g.roles, dtype="f8")
    require(role.shape == (n, 24), "role")
    slots = np.zeros((n, 3, 5 * f + 73), dtype="f4")
    for i, bit in enumerate((1, 2, 4) if g.multi else (0,)):
        u, v = g.edges
        if bit:
            active = (g.types & bit) != 0
            u, v = u[active], v[active]
        a = csr_matrix((np.ones(len(u)), (v, u)), shape=(n, n))
        count = np.bincount(v, minlength=n)
        yes = count > 0
        den = count.clip(min=1)[:, None]

        def moments(z):
            m = (a @ z) / den
            return m, np.sqrt(np.maximum(0, (a @ (z * z)) / den - m * m))

        mu, std = moments(q)
        rm, rs = moments(role)
        cont = np.column_stack((mu, np.abs(q - mu), std, rm, role - rm, rs))
        fit = ids[yes[ids]]
        if len(fit):
            avg, sd = stats(cont, fit)
            cont = np.clip((cont - avg) / sd, -8, 8)
        lt = np.zeros_like(q)
        eq = np.zeros_like(q)
        for sl in blocks(len(u), 32768):
            l, r = x[u[sl]], x[v[sl]]
            np.add.at(lt, v[sl], l < r)
            np.add.at(eq, v[sl], l == r)
        slots[:, i, :-1] = np.column_stack((cont, lt / den, eq / den))
        slots[:, i, -1] = yes
        slots[~yes, i] = 0
    require(np.isfinite(own).all() and np.isfinite(slots).all(), "nonfinite residual")
    return own, slots


def moments(g, train):
    n, f = g.x.shape
    X = np.asarray(g.x, dtype=np.float64)
    pieces = []
    for bit in (1, 2, 4) if g.multi else (0,):
        u, v = g.edges
        if bit:
            mask = (g.types & bit) != 0
            u, v = u[mask], v[mask]
        a = csr_matrix((np.ones(len(u)), (v, u)), shape=(n, n))
        deg = np.bincount(v, minlength=n)
        yes = deg > 0
        den = deg.clip(min=1)[:, None]
        mean = (a @ X) / den
        std = np.sqrt(np.maximum(0, (a @ (X * X)) / den - mean**2))
        rank = np.zeros_like(mean)
        for sl in blocks(len(u), 32768):
            neighbor, center = X[u[sl]], X[v[sl]]
            marks = (neighbor < center).astype(np.float64) + 0.5 * (neighbor == center)
            np.add.at(rank, v[sl], marks)
        raw = np.column_stack([mean - X, std, rank / den, np.log1p(deg)])
        raw[~yes] = 0
        mu, sd = stats(raw, train)
        values = np.clip((raw - mu) / sd, -8, 8).astype("f4")
        values[~yes] = 0
        pieces.append(np.column_stack((values, yes.astype("f4"))))
    z = np.stack(pieces, axis=1)
    require(np.isfinite(z).all(), "bad moments")
    return torch.from_numpy(z)
