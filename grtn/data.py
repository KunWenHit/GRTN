"""Load the registered graph and isolated training and validation inputs."""

import json, hashlib
from pathlib import Path
import numpy as np

REFERENCE = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
SPEC = {
    "Amazon": (11944, 25, {"net_upu": 351216, "net_usu": 7132958, "net_uvu": 2073474}),
    "YelpChi": (45954, 32, {"net_rsr": 6805486, "net_rtr": 1147232, "net_rur": 98630}),
    "T-Finance": (39357, 10, {"edge": 42445086}),
    "T-Social": (5781065, 10, {"edge": 146211016}),
}
SEEDS = (952252, 700772, 855606, 148560, 242657, 441255, 640656, 285386, 834645, 625908)


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def blocks(n, size=262144):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def load_array(p, expected):
    check(digest(p) == expected, f"hash mismatch {p}")
    return np.load(p, mmap_mode="r", allow_pickle=False)


def split_sizes(ds, budget):
    check(ds in SPEC and budget in ("HIGH", "LOW"), "unknown dataset / budget")
    n = SPEC[ds][0] - (3305 if ds == "Amazon" else 0)
    fraction = 0.4 if budget == "HIGH" else (0.0001 if ds == "T-Social" else 0.01)
    nt = int(n * fraction)
    nv = n - nt - int(np.ceil(0.67 * (n - nt)))
    return nt, nv, fraction


class Scope:
    def __init__(self, graph, budget):
        ds = graph.ds
        nt, nv, fraction = split_sizes(ds, budget)

        base = graph.root / ds / budget
        rec = next(
            row for row in REFERENCE["splits"] if (row["dataset"], row["budget"]) == (ds, budget)
        )
        p = base / "train_val.npz"
        check(rec["split_seed"] == 2 and digest(p) == rec["train_val_sha256"], "split provenance")
        check(
            rec.get("dataset", ds) == ds and rec.get("budget", budget) == budget, "scope mismatch"
        )
        with np.load(p, allow_pickle=False) as z:
            check(
                set(z.files) == {"train_ids", "train_y", "val_ids", "val_y"},
                "unexpected capsule key",
            )
            seen = np.zeros(len(graph.x), dtype=bool)
            for k, n in (("train", nt), ("val", nv)):
                ids, y = z[k + "_ids"], z[k + "_y"]
                check(
                    ids.dtype.kind in "iu" and ids.shape == y.shape == (n,), "bad ID or label shape"
                )
                check(
                    ids.min() >= (3305 if ds == "Amazon" else 0) and ids.max() < len(seen),
                    "ineligible ID",
                )
                check(array_hash(ids) == rec[k + "_ids_sha256"], "wrong ID order or split")
                check(not seen[ids].any(), "overlapping labels")
                seen[ids] = True
                check(seen.sum() == (nt if k == "train" else nt + nv), "duplicate IDs")
                check(np.array_equal(np.unique(y), [0, 1]), "non-binary labels")
                ids.flags.writeable = y.flags.writeable = False
                setattr(self, k + "_ids", ids)
                setattr(self, k + "_y", y)
        check((nt, nv) == (rec["train"], rec["val"]), "unexpected split size")
        pos = int(self.train_y.sum())
        self.graph, self.budget = graph, budget
        self.pos_weight = (nt - pos) / pos
        self.info = dict(
            dataset=ds,
            budget=budget,
            fraction=fraction,
            split_seed=2,
            train=nt,
            val=nv,
            train_pos=pos,
            val_pos=int(self.val_y.sum()),
            pos_weight=self.pos_weight,
            train_val_sha256=rec["train_val_sha256"],
            train_ids_sha256=array_hash(self.train_ids),
            val_ids_sha256=array_hash(self.val_ids),
        )


class SharedGraph:
    """Single immutable float32 X and a lossless relation-bit view of the edges."""

    def __init__(self, ds, root):
        n, f, relations = SPEC[ds]
        self.ds, self.relations = ds, relations
        self.multi = len(relations) > 1

        self.root = Path(root)
        folder = self.root / ds
        self.hashes = REFERENCE["graphs"][ds]["hashes"]
        for name, h in self.hashes.items():
            setattr(self, name, load_array(folder / (name + ".npy"), h))
        check(
            self.x.shape == (n, f) and self.x.dtype == np.float32 and self.roles.shape == (n, 24),
            "input shape",
        )
        m = len(self.types)
        check(
            self.edges.shape == (2, m) and self.groups.shape == (m,) and self.ptr.shape == (n + 1,),
            "graph shape",
        )
        check(
            self.ptr[0] == 0
            and self.ptr[-1] == m
            and np.array_equal(np.diff(self.ptr), self.degree),
            "CSR",
        )
        hist = np.zeros(8, dtype=np.int64)
        for sl in blocks(m):
            u, v = self.edges[:, sl]
            check(
                u.min() >= 0 and v.min() >= 0 and max(u.max(), v.max()) < n and not (u == v).any(),
                "edge range or loop",
            )
            check(
                (v[1:] >= v[:-1]).all() and (sl.start == 0 or v[0] >= self.edges[1, sl.start - 1]),
                "CSR order",
            )
            check(self.groups[sl].max() <= 2 and self.types[sl].max() <= 7, "invalid edge fields")
            hist += np.bincount(self.types[sl], minlength=8)
        check((hist[0] == 0 if self.multi else hist[0] == m), "edge type convention")
        self.counts = {
            rel: int(hist[(np.arange(8) & (1 << i)) != 0].sum()) if self.multi else m
            for i, rel in enumerate(relations)
        }
        check(self.counts == relations, "unexpected native relation counts")


def put(path, record):
    pending = path.with_suffix(".pending")
    pending.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
    )
    pending.replace(path)
