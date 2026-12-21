"""Train GRTN or a single registered ablation on a fixed split."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, random, time
from pathlib import Path
from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F
from .data import check as require, Scope, SharedGraph, SPEC, SEEDS, array_hash, digest, put
from .features import moments, prepare, extra
from .model import GRTN, CONTROLS, diagnostics, norm
from .sampling import Panels
from .selection import Selection


def writept(path, value):
    pending = path.with_suffix(".pending")
    torch.save(value, pending)
    pending.replace(path)


def fit(s, seed, control, out, device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    ds = s.graph.ds
    g, param = prepare(s.graph, s.train_ids, True)
    large = ds == "T-Social"
    x = torch.tensor(s.graph.x, device=device)
    m = moments(g, s.train_ids).to(device)
    ext = extra(s.graph, g, s.train_ids) if control != "without-residual" else ()
    features = tuple(torch.from_numpy(v) if large else torch.tensor(v, device=device) for v in ext)
    code = Path(__file__).parent
    config = dict(
        dataset=ds,
        scope=s.info,
        control=control,
        seed=seed,
        lr=0.01,
        device=str(device),
        graph=s.graph.hashes,
        implementation={f.name: digest(f) for f in sorted(code.glob("*.py"))},
        extra_sha=[array_hash(v) for v in ext],
        train_stats=[v.tolist() for v in param],
        moments_sha=array_hash(m.cpu().numpy()),
    )

    def make_model():
        return GRTN(x.size(1), g.multi, seed, control, hidden=10 if large else 64).to(device)

    net = make_model()
    lr = 0.01
    config["params"] = sum(z.numel() for z in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=0.0)
    sel = Selection(s)
    train_y = torch.tensor(s.train_y, device=device, dtype=torch.long)
    weight = x.new_tensor([1.0, s.pos_weight])
    den = weight[train_y].sum()
    ids = {
        k: torch.tensor(getattr(s, k + "_ids"), device=device, dtype=torch.long)
        for k in ["train", "val"]
    }

    panels = Panels(s) if control != "attribute" else None
    cache = {}

    def score(part, lo):
        require(part in ("train", "val"), "scope")
        choose = ids[part][lo : lo + 512]
        key = (part, lo)
        panel = None
        if panels is not None:
            if large:
                panel = panels.make(part, lo, 512, device)
            else:
                if key not in cache:
                    cache[key] = panels.make(part, lo, 512, device)
                panel = cache[key]
        ix = choose.cpu() if large else choose
        return net(x[choose], m[choose], panel, tuple(v[ix].to(device) for v in features))

    def reset(epoch, part):
        code = seed * 1013 + 2 * epoch + part
        random.seed(code)
        np.random.seed(code)
        torch.manual_seed(code)

    @torch.no_grad()
    def validation(epoch):
        net.eval()
        reset(epoch, 1)
        z = torch.cat([score("val", lo) for lo in range(0, len(s.val_ids), 512)])
        result = torch.stack([torch.zeros_like(z), z], 1).softmax(1)[:, 1].cpu()
        net.train()
        return result

    # deterministic per-epoch random streams allow exact restoration across time windows
    history = []
    initial = time.monotonic()
    backup = out / "last.pt"
    best = None
    if backup.exists():
        state = torch.load(backup, map_location="cpu", weights_only=True)
        require(state["config"] == config, "resume config drift")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
        best = state["best"]
        sel.best = best["metrics"]
        sel.last = len(history)
        del state
    else:
        put(out / "config.json", config)
    net.train()
    print("start", out.name, device, len(history), flush=True)
    for epoch in range(len(history) + 1, 501):
        reset(epoch, 0)
        net.clear()
        net.record = net.enhanced
        opt.zero_grad(set_to_none=True)
        total = x.new_zeros(())
        for lo in range(0, len(s.train_ids), 512):
            z = score("train", lo)
            logits = torch.stack([torch.zeros_like(z), z], 1)
            loss = (
                F.cross_entropy(logits, train_y[lo : lo + len(z)], weight=weight, reduction="sum")
                / den
            )
            loss.backward()
            total += loss.detach()
        p = validation(epoch)
        row, better = sel.observe(epoch, s.val_ids, p.numpy())
        if better:
            best = dict(
                metrics=sel.best,
                prob=p,
                state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            )
        require(torch.isfinite(total).item(), "nonfinite loss")
        diag = diagnostics(net)
        if net.enhanced:
            groups = net.groups()
            before = {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}
            diag["grad"] = {
                k: norm([p.grad for p in ps if p.grad is not None]) for k, ps in groups.items()
            }
            diag["missing"] = {k: sum(p.grad is None for p in ps) for k, ps in groups.items()}
        if epoch == 1:
            diag["active_params"] = sum(p.numel() for p in net.parameters() if p.grad is not None)
        opt.step()
        if net.enhanced:
            diag["change"] = {
                k: norm([p.detach() - old for p, old in zip(ps, before[k])])
                for k, ps in groups.items()
            }
        history.append(dict(**row, loss=float(total), diag=diag))
        elapsed = time.monotonic() - start
        pause = (out / "PAUSE").exists()
        if large or epoch % 10 == 0 or epoch in (1, 2, 3, 5) or pause:
            writept(
                backup,
                dict(
                    config=config,
                    history=history,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    best=best,
                ),
            )
            put(
                out / "progress.json",
                dict(
                    epoch=epoch,
                    best=sel.best,
                    elapsed=elapsed,
                    train_seconds=time.monotonic() - initial,
                    peak_mib=(
                        round(torch.cuda.max_memory_allocated() / 2**20) if device != "cpu" else 0
                    ),
                ),
            )
            if pause and epoch < 500:
                raise SystemExit(75)
    require(
        len(history) == 500
        and best["metrics"]["epoch"] == max(history, key=lambda r: r["Macro_F1"])["epoch"],
        "selection",
    )
    writept(out / "best.pt", best)
    del net
    net = make_model()
    net.train()
    checkpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(checkpt["state"], strict=True)
    net.capture = True
    p = validation(checkpt["metrics"]["epoch"])
    require(torch.equal(p, checkpt["prob"]), "restored validation drift")
    row, _ = Selection(s).observe(1, s.val_ids, p.numpy())
    row["epoch"] = checkpt["metrics"]["epoch"]
    require(row == sel.best, "metrics replay drift")

    def summary(p):
        hit = p.numpy().astype("f8") > row["threshold"]
        y = s.val_y
        return dict(
            fp=int((hit & (y == 0)).sum()),
            fn=int((~hit & (y == 1)).sum()),
            tp=int((hit & (y == 1)).sum()),
        )

    extra_log = dict(errors=summary(p))
    if net.parts:
        branches = torch.cat(net.parts)
        for name, z in zip(("attribute", "graph"), branches.T):
            prob = torch.stack((torch.zeros_like(z), z), 1).softmax(1)[:, 1]
            extra_log[name] = dict(
                errors=summary(prob), quantiles=np.quantile(z.numpy(), [0.05, 0.5, 0.95]).tolist()
            )
    ep = row["epoch"]
    extra_log["key_epochs"] = [h for h in history if h["epoch"] in (1, 2, 3, 5, 10, ep - 1, ep)]
    put(out / "history.json", history)
    hashes = {n: digest(out / n) for n in ["config.json", "history.json", "best.pt", "last.pt"]}
    put(
        out / "receipt.json",
        dict(
            control=control,
            seed=seed,
            epochs=500,
            validation=row,
            diagnostics=extra_log,
            elapsed_seconds=time.monotonic() - start,
            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
            replay_exact=True,
            train_val_sha256=s.info["train_val_sha256"],
            hashes=hashes,
            folds=0,
        ),
    )
    print("complete", out.name, row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SPEC, required=True)
    parser.add_argument("--budget", choices=("LOW", "HIGH"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--control", choices=CONTROLS, default="full")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    out = args.output / args.dataset / args.budget / args.control / str(args.seed)
    out.mkdir(exist_ok=True, parents=True)
    with FileLock(str(out / "worker.lock"), timeout=0):
        require(not (out / "receipt.json").exists(), "already complete")
        require(not (out / "PAUSE").exists(), "run paused")
        scope = Scope(SharedGraph(args.dataset, args.data), args.budget)
        fit(scope, args.seed, args.control, out, args.device)


if __name__ == "__main__":
    main()
