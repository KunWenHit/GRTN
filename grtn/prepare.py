"""Rebuild label-free groups and role descriptors from packed incoming arcs."""

import argparse, ctypes
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from .data import blocks, check, load_array, digest, REFERENCE, SPEC


def robust(a, lo, hi):
    if hi - lo < 1e-10:
        return np.full_like(a, 0.5, dtype=np.float32)
    return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32)


def cosine_difference(a, b):
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    cos = np.einsum("ij,ij->i", a, b) / np.maximum(na * nb, 1e-12)
    return (1 - np.clip(cos, -1, 1)).astype(np.float32)


def partition(distance, lo, hi):
    return np.where(distance < lo, 0, np.where(distance > hi, 2, 1)).astype(np.uint8)


def score(raw_difference, degree_ratio, log_common, stats):
    return (
        robust(raw_difference, *stats["feature_difference"])
        + robust(degree_ratio, *stats["degree_ratio"])
        + 1
        - robust(log_common, *stats["log_common"])
    ) / 3


def minhash_signatures(U, hashes=8):
    n = U.shape[0]
    degree = np.diff(U.indptr)
    nonempty = degree > 0
    ids = np.arange(n, dtype=np.uint64)
    sig = np.empty((n, hashes), dtype=np.uint64)
    sig[:] = np.iinfo(np.uint64).max
    for j in range(hashes):
        with np.errstate(over="ignore"):
            h = ids + np.uint64(0x9E3779B97F4A7C15) * np.uint64(j + 1)
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
        values = h[U.indices]
        sig[nonempty, j] = np.minimum.reduceat(values, U.indptr[:-1][nonempty])
        print("MINHASH_COLUMN", j + 1, flush=True)
    return sig


def make_groups(x, edges, ptr, degree):
    n, f = x.shape
    rng = np.random.default_rng(0)
    projection = rng.standard_normal((f, 16)).astype(np.float32).astype(np.float64) / np.sqrt(f)
    mu = x.mean(0, dtype=np.float64)
    sd = x.std(0, dtype=np.float64)
    sd[sd < 1e-8] = 1
    z = ((x - mu) / sd).astype(np.float32) @ projection
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    # The normalized projection was stored in a float32 graph array before grouping.
    z = z.astype(np.float32)
    adj = csr_matrix((np.ones(edges.shape[1], dtype=np.uint8), edges[0], ptr), shape=(n, n))
    sig = minhash_signatures(adj)
    parts = np.empty((3, edges.shape[1]), dtype=np.float32)
    for sl in blocks(edges.shape[1]):
        u, v = edges[:, sl]
        parts[0, sl] = cosine_difference(z[u], z[v])
        parts[1, sl] = np.abs(np.log1p(degree[u]) - np.log1p(degree[v]))
        similarity = (sig[u] == sig[v]).mean(1)
        parts[2, sl] = np.log1p(similarity * (degree[u] + degree[v]) / (1 + similarity))
    stats = {
        name: np.quantile(values, [0.05, 0.95]).tolist()
        for name, values in zip(("feature_difference", "degree_ratio", "log_common"), parts)
    }
    distance = score(*parts, stats)
    return partition(distance, *np.quantile(distance, [0.3333, 1 - 0.3333]))


def make_roles(edges, ptr, degree, groups, bits, library):
    n = len(degree)
    gd = np.zeros((n, 3), dtype=np.int64)
    typed = np.zeros((n, 3), dtype=np.float64)
    for sl in blocks(edges.shape[1]):
        dst = edges[1, sl]
        np.add.at(gd, (dst, groups[sl]), 1)
        for i, mask in enumerate((1, 2, 4)):
            np.add.at(typed[:, i], dst, (bits[sl] & mask) != 0)
    check(np.array_equal(gd.sum(1), degree), "group degree mismatch")
    bins, index = np.unique(degree, return_inverse=True)
    bins = np.log1p(bins.astype(np.int64))
    attrs = np.ascontiguousarray(
        np.column_stack(
            (
                bins[index],
                np.log1p(gd.astype(float)),
                (gd > 0).sum(1) / 3,
                degree <= np.median(degree),
            )
        )
    )
    fn = ctypes.CDLL(str(library.resolve())).role
    i = ctypes.c_int64

    def vector(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")

    longs = vector(np.int64)
    doubles = vector(np.float64)
    fn.argtypes = [
        i,
        i,
        longs,
        longs,
        longs,
        longs,
        doubles,
        longs,
        i,
        doubles,
        vector(np.float32),
        ctypes.c_int,
    ]
    fn.restype = None
    raw = np.zeros((n, 16), np.float32)
    fn(
        n,
        n,
        np.arange(n, dtype=np.int64),
        np.ascontiguousarray(ptr, np.int64),
        np.ascontiguousarray(edges[0], np.int64),
        np.ascontiguousarray(degree, np.int64),
        attrs,
        np.ascontiguousarray(index, np.int64),
        len(bins),
        bins,
        raw,
        2,
    )
    denom = np.maximum(degree[:, None], 1)
    dist = gd / denom
    entropy = -(dist * np.log(np.maximum(dist, 1e-12))).sum(1)
    return np.c_[raw, np.log1p(degree.astype(np.int64)), dist, typed / denom, entropy].astype(
        np.float32
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SPEC, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--library", type=Path, default=Path("role.so"))
    args = parser.parse_args()
    folder = args.data / args.dataset
    expected = REFERENCE["graphs"][args.dataset]["hashes"]

    def read(key):
        return load_array(folder / (key + ".npy"), expected[key])

    def publish(key, values):
        path = folder / (key + ".npy")
        candidate = folder / (key + ".candidate.npy")
        np.save(candidate, values, allow_pickle=False)
        check(
            digest(candidate) == expected[key],
            f"{key} differs from reference. Inspect {candidate} or supply the registered array.",
        )
        candidate.replace(path)

    x, edges, ptr, degree, bits = map(read, ("x", "edges", "ptr", "degree", "types"))
    if not (folder / "groups.npy").exists():
        publish("groups", make_groups(x, edges, ptr, degree))
    groups = read("groups")
    if not (folder / "roles.npy").exists():
        publish("roles", make_roles(edges, ptr, degree, groups, bits, args.library))
    read("roles")
    print("Graph inputs verified", args.dataset)


if __name__ == "__main__":
    main()
