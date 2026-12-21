"""CPU checks for the primary model, all controls and checkpoint recovery."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch
from .data import read, digest
from .features import extra, moments, prepare
from .model import CONTROLS, GRTN
from .sampling import Panels
from .selection import Selection
from .train import fit
from .pack import pack
from .prepare import make_groups


def fixture(multi=True):
    rng = np.random.default_rng(17)
    n = 12
    x = rng.integers(-3, 4, (n, 5)).astype("f4")
    x[:, 0] = 0
    v, u = np.nonzero(~np.eye(n, dtype=bool))
    degree = np.bincount(v, minlength=n)
    graph = SimpleNamespace(
        ds="YelpChi" if multi else "T-Finance",
        x=x,
        multi=multi,
        edges=np.stack([u, v]),
        types=(((u + v) % 7 + 1) if multi else np.zeros_like(v)).astype("u1"),
        degree=degree,
        ptr=np.r_[0, degree.cumsum()],
        groups=((u + v) % 3).astype("u1"),
        roles=rng.standard_normal((n, 24)).astype("f4"),
        hashes={},
    )
    return SimpleNamespace(
        graph=graph,
        info={"train_val_sha256": "synthetic"},
        train_y=np.array([0, 0, 0, 1, 0, 1]),
        train_ids=np.arange(6),
        val_ids=np.arange(6, 12),
        val_y=np.array([0, 1, 0, 1, 0, 0]),
        pos_weight=2.0,
    )


def batch(s):
    ids = s.train_ids
    g = s.graph
    scaled, _ = prepare(g, ids, True)
    panel = Panels(s).make("train", 0, 512)
    return (
        torch.tensor(g.x[ids]),
        moments(scaled, ids)[ids],
        panel,
        tuple(torch.tensor(a[ids]) for a in extra(g, scaled, ids)),
    )


def main():
    torch.set_num_threads(1)
    for multi in (True, False):
        s = fixture(multi)
        g = s.graph
        relations = [g.edges[:, (g.types & bit) != 0] for bit in (1, 2, 4)] if multi else [g.edges]
        arrays = pack(len(g.x), relations)
        for k, v in arrays.items():
            assert np.array_equal(v, getattr(g, k))
        groups = make_groups(g.x, g.edges, g.ptr, g.degree)
        assert len(groups) == len(g.types) and groups.max() <= 2
        inputs = batch(s)
        assert (inputs[3][0][:, 5] == 0).all()
        for control in CONTROLS:
            net = GRTN(5, multi, 952252, control)
            output = net(*inputs)
            assert output.shape == (6,) and torch.isfinite(output).all()
            output.sum().backward()
            assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            if control == "full":
                bank = net.graph.bank
                x = torch.randn(9, 16)
                a, b = torch.randn(2, 9, 4)
                flag = torch.zeros(9, dtype=torch.bool)
                y = bank.transport(x, a, b, flag)
                torch.testing.assert_close(y.norm(dim=1), x.norm(dim=1))
                torch.testing.assert_close(bank.transport(y, b, a, flag), x, atol=2e-5, rtol=2e-5)
                net.eval()
                net.capture = True
                z = net(*inputs)
                torch.testing.assert_close(z, net.parts[0].mean(1))
    select = Selection(s)
    prob = np.array([0, 1, 0, 1, 0, 0], float)
    row, improved = select.observe(1, s.val_ids, prob)
    assert improved and row["threshold"] == 0.05
    assert not select.observe(2, s.val_ids, prob)[1]
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        marker = out / "PAUSE"
        marker.touch()
        try:
            fit(s, 952252, "full", out, "cpu")
        except SystemExit as e:
            assert e.code == 75
        assert read(out / "progress.json")["epoch"] == 1
        marker.unlink()
        fit(s, 952252, "full", out, "cpu")
        report = read(out / "receipt.json")
        assert report["replay_exact"] and len(read(out / "history.json")) == 500
        assert all(digest(out / k) == v for k, v in report["hashes"].items())
    print("Synthetic checks passed")


if __name__ == "__main__":
    main()
