"""Pack isolated node features and native relations into receiver-sorted arcs."""

import argparse
from pathlib import Path
import numpy as np
from .data import SPEC, REFERENCE, check, digest, array_hash


def pack(n, relations):
    arc_keys, labels = [], []
    for i, edge in enumerate(relations):
        check(
            edge.ndim == 2 and edge.shape[0] == 2 and edge.dtype.kind in "iu",
            "expected integer arcs (2,E)",
        )
        check(edge.size > 0 and edge.min() >= 0 and edge.max() < n, "endpoint out of range")
        src, dst = edge.astype(np.int64, copy=False)
        keep = src != dst
        keys = dst[keep] * n + src[keep]
        arc_keys.append(keys)
        labels.append(np.full(keys.size, 1 << i if len(relations) > 1 else 0, dtype=np.uint8))
    keys = np.concatenate(arc_keys)
    attrs = np.concatenate(labels)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    packed = keys[first]
    bits = np.bitwise_or.reduceat(attrs[order], first)
    dst, src = np.divmod(packed, n)
    degree = np.bincount(dst, minlength=n).astype("i8")
    return dict(
        edges=np.stack([src, dst]),
        types=bits,
        degree=degree,
        ptr=np.r_[np.int64(0), degree.cumsum()],
    )


def pack_split(source, folder, dataset, budget):
    """Recreate the registered archive from four isolated training and validation arrays."""
    ref = next(r for r in REFERENCE["splits"] if (r["dataset"], r["budget"]) == (dataset, budget))
    dest = folder / budget
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "train_val.npz"
    if path.exists():
        check(digest(path) == ref["train_val_sha256"], "existing split differs from reference")
        return
    arrays = {}
    for part in ("train", "val"):
        ids = np.load(source / budget / (part + "_ids.npy"), allow_pickle=False)
        y = np.load(source / budget / (part + "_y.npy"), allow_pickle=False)
        check(ids.dtype.kind in "iu" and ids.shape == y.shape == (ref[part],), "invalid split")
        order = np.argsort(ids)
        sorted_ids = ids[order].astype(np.int64)
        check(array_hash(sorted_ids) == ref[part + "_ids_sha256"], "split membership mismatch")
        check(
            np.isin(y, [0, 1]).all() and int(y.sum()) == ref[part + "_pos"], "invalid class counts"
        )
        arrays[part + "_ids"] = sorted_ids
        arrays[part + "_y"] = y[order].astype(np.int64)
    temp = dest / "train_val.candidate.npz"
    np.savez_compressed(temp, **arrays)
    check(digest(temp) == ref["train_val_sha256"], "split serialization differs from reference")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", choices=SPEC, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--split-only",
        choices=("HIGH", "LOW"),
        help="Pack isolated split arrays instead of graph arcs",
    )
    args = parser.parse_args()
    if args.split_only:
        pack_split(args.source, args.data / args.dataset, args.dataset, args.split_only)
        return
    n, d, relations = SPEC[args.dataset]

    def load(name):
        return np.load(args.source / (name + ".npy"), allow_pickle=False, mmap_mode="r")

    x = np.ascontiguousarray(load("x"), dtype="f4")
    check(x.shape == (n, d) and np.isfinite(x).all(), "invalid X")
    arrays = pack(n, [load(rel) for rel in relations])
    arrays["x"] = x
    folder = args.data / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    for key, value in arrays.items():
        expected = REFERENCE["graphs"][args.dataset]["hashes"][key]
        path = folder / (key + ".npy")
        if path.exists():
            check(digest(path) == expected, f"unexpected existing {key}")
            continue
        temp = folder / (key + ".candidate.npy")
        np.save(temp, value, allow_pickle=False)
        check(digest(temp) == expected, f"{key} differs from the registered graph")
        temp.replace(path)
    print("Verified graph arrays", args.dataset)


if __name__ == "__main__":
    main()
