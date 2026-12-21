"""Deterministic label-free sampling of incoming arcs and composed paths."""

import json, hashlib
import numpy as np
import torch
from .data import check
from .features import stats

ANCHOR = dict(seed=13, one_hop_per_group=6, max_paths_per_target=64)
CONFIG = dict(
    hidden_dim=64,
    sheaf_dim=16,
    dropout=0.3,
    operator_count=4,
    one_hop_per_group=12,
    max_paths_per_target=64,
    preprocessing="none",
)


FIELDS = [
    "x",
    "r",
    "targets",
    "ends",
    "one_edge",
    "one_dst",
    "path_a",
    "path_b",
    "path_dst",
    "types",
    "groups",
    "swap",
    "counts",
]


def require(value, message):
    if not value:
        raise ValueError(message)


def draw(size, cap, rng):
    return (
        np.arange(size, dtype=np.int64)
        if size <= cap
        else np.sort(rng.choice(size, cap, replace=False))
    )


def incoming(v, ptr):
    return slice(int(ptr[v]), int(ptr[v + 1]))


def sample(targets, edge, ptr, degree, group, cfg):
    one, two, counts = [], [], []
    for i, target in enumerate(targets):
        span = incoming(target, ptr)
        arcs = np.arange(span.start, span.stop, dtype=np.int64)
        require(
            np.all(edge[1, arcs] == target) and np.all(edge[0, arcs] != target),
            "Invalid receiver CSR",
        )
        source = edge[0, arcs]
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], int(target), 1337]))
        groups = group[arcs]
        chosen = [
            part[draw(len(part), cfg["one_hop_per_group"], rng)]
            for code in range(3)
            for part in [arcs[groups == code]]
        ]
        kept = np.concatenate(chosen)
        one.extend((i, int(a)) for a in kept)
        ends = np.cumsum(degree[source], dtype=np.int64)
        total = int(ends[-1]) if len(ends) else 0
        rank = draw(total, cfg["max_paths_per_target"], rng)
        second = np.searchsorted(ends, rank, side="right")
        before = np.r_[0, ends][second]
        first = ptr[source[second]] + rank - before
        for a, b in zip(first, arcs[second]):
            require(edge[1, a] == edge[0, b], "Path is not a directed composition")
            two.append((i, int(a), int(b)))
        counts.append((len(arcs), len(kept), total, len(rank)))
    return (
        np.asarray(one, dtype=np.int64).reshape(-1, 2),
        np.asarray(two, dtype=np.int64).reshape(-1, 3),
        np.asarray(counts),
    )


def reverse_arcs(edges, ptr, arcs, bits):
    output = []
    for u, v in edges[:, arcs].T:
        span = incoming(u, ptr)
        reverse = span.start + int(np.searchsorted(edges[0, span], v))
        require(
            reverse < span.stop and edges[0, reverse] == v and edges[1, reverse] == u,
            "Frozen undirected arc lacks historical reciprocal",
        )
        output.append(reverse)
    output = np.asarray(output, dtype=np.int64)
    require(np.array_equal(bits[output], bits[arcs]), "Reverse arc native types differ")
    return output


# The fixed byte prefix is part of the original PCG seed input.
def permutation(ds, seed, node, group, candidates):
    values = np.sort(np.asarray(candidates, dtype=np.int64))
    payload = json.dumps(
        [
            bytes.fromhex("50484153453237535f4e45535445445f5631").decode("ascii"),
            ds,
            int(seed),
            int(node),
            int(group),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    local_seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "little")
    return np.random.Generator(np.random.PCG64(local_seed)).permutation(values)


class Panels:
    def __init__(self, scope):
        g = scope.graph
        self.scope = scope
        self.x, self.roles, self.bits = g.x, g.roles, g.types
        self.edge, self.ptr, self.degree, self.groups = g.edges, g.ptr, g.degree, g.groups
        mu, sd = stats(self.roles, scope.train_ids)
        self.stats = dict(r_mean=mu, r_sd=sd)

    def make(self, part, lo, count, device="cpu"):
        check(part in ("train", "val") and lo >= 0 and count > 0, "invalid target range")
        ids = getattr(self.scope, part + "_ids")[lo : lo + count]
        check(len(ids) > 0, "empty panel")
        p = self.panel(self.scope.graph.ds, ids, CONFIG, ANCHOR)
        check(np.array_equal(p["x"][p["targets"]], self.x[ids]), "feature mapping")
        return {k: torch.as_tensor(p[k], device=device) for k in FIELDS}

    def panel(self, ds, ids, cfg, anchor):
        _, two, counts = sample(ids, self.edge, self.ptr, self.degree, self.groups, anchor)
        one = []
        for at, node in enumerate(ids):
            arcs = np.arange(self.ptr[node], self.ptr[node + 1])
            for group in range(3):
                one.extend(
                    (at, int(a))
                    for a in permutation(ds, 13, node, group, arcs[self.groups[arcs] == group])[
                        : cfg["one_hop_per_group"]
                    ]
                )
        one = np.asarray(one, np.int64).reshape(-1, 2)
        one = one[np.lexsort((one[:, 1], ids[one[:, 0]]))]
        counts[:, 1] = np.bincount(one[:, 0], minlength=len(ids))
        arcs = np.unique(np.r_[one[:, 1], two[:, 1], two[:, 2]])
        ends = self.edge[:, arcs].T
        nodes = np.unique(np.r_[ids, ends.ravel()])
        rev = reverse_arcs(self.edge, self.ptr, arcs, self.bits)
        swap = ends[:, 0] > ends[:, 1]
        context = np.where(swap, rev, arcs)
        return dict(
            nodes=nodes,
            original_targets=ids,
            arcs=arcs,
            x=self.x[nodes],
            r=np.clip(
                (self.roles[nodes] - self.stats["r_mean"]) / self.stats["r_sd"], -8, 8
            ).astype(np.float32),
            targets=np.searchsorted(nodes, ids),
            ends=np.searchsorted(nodes, ends),
            one_edge=np.searchsorted(arcs, one[:, 1]),
            one_dst=one[:, 0],
            path_a=np.searchsorted(arcs, two[:, 1]),
            path_b=np.searchsorted(arcs, two[:, 2]),
            path_dst=two[:, 0],
            types=self.bits[arcs].astype(np.int64),
            groups=self.groups[context].astype(np.int64),
            swap=swap,
            counts=counts,
        )
