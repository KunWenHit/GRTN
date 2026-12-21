"""List, execute or score the remaining prespecified controls."""

import argparse, csv, json, sys, subprocess, statistics
from pathlib import Path
from grtn.data import read, digest, check, REFERENCE


ROOT = Path(__file__).resolve().parent
BATCHES = {
    "core": ["Amazon HIGH", "Amazon LOW", "YelpChi HIGH"],
    "finance": ["T-Finance HIGH"],
    "low": ["YelpChi LOW", "T-Finance LOW"],
}


def receipt(path, row):
    record = read(path / "receipt.json")
    config = read(path / "config.json")
    check(
        record["epochs"] == 500 and record["replay_exact"] and record["folds"] == 0,
        "receipt incomplete",
    )
    check(all(digest(path / f) == h for f, h in record["hashes"].items()), "artifact mismatch")
    check(
        all(config[f] == row[f] for f in ("dataset", "control"))
        and config["seed"] == int(row["seed"])
        and config["scope"]["budget"] == row["budget"],
        "job mismatch",
    )
    split = next(
        r
        for r in REFERENCE["splits"]
        if (r["dataset"], r["budget"]) == (row["dataset"], row["budget"])
    )
    check(record["train_val_sha256"] == split["train_val_sha256"], "split mismatch")
    check(
        config["implementation"] == {f.name: digest(f) for f in (ROOT / "grtn").glob("*.py")},
        "source mismatch",
    )
    return record["validation"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=BATCHES)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--run", action="store_true", help="execute missing jobs serially")
    args = parser.parse_args()
    with (ROOT / "results/remaining.csv").open(encoding="utf8") as f:
        jobs = list(csv.DictReader(f))
    with (ROOT / "results/validation.csv").open(encoding="utf8") as f:
        reference = {
            (r["dataset"], r["budget"], r["seed"]): r
            for r in csv.DictReader(f)
            if r["control"] == "full"
        }
    results = {}
    for group, scopes in BATCHES.items():
        if args.batch and group != args.batch:
            continue
        for r in jobs:
            ds, budget, control, seed = (r[k] for k in ("dataset", "budget", "control", "seed"))
            if ds + " " + budget not in scopes:
                continue
            check(control in ("attribute", "plain", "affine"), "unknown control")
            ref = reference[ds, budget, seed]
            path = args.output / ds / budget / control / seed
            cmd = [
                sys.executable,
                "-m",
                "grtn.train",
                "--dataset",
                ds,
                "--budget",
                budget,
                "--control",
                control,
                "--seed",
                seed,
                "--data",
                str(args.data),
                "--output",
                str(args.output),
            ]
            if not (path / "receipt.json").exists():
                print(group, subprocess.list2cmdline(cmd), flush=True)
                if not args.run:
                    continue
                code = subprocess.call(cmd)
                if code:
                    raise SystemExit(code)
            v = receipt(path, r)
            for key, metric in [("AUROC", "auroc_percent"), ("Macro_F1", "macro_f1_percent")]:
                diff = float(ref[metric]) - 100 * v[key]
                results.setdefault((ds, budget, control, key), []).append(diff)
    for (ds, budget, control, key), values in results.items():
        data = dict(dataset=ds, budget=budget, control=control, metric=key, paired_delta_pp=values)
        if len(values) == 3:
            wins = sum(x > 0 for x in values)
            data.update(
                mean=statistics.mean(values),
                sd=statistics.stdev(values),
                wins=wins,
                worst=min(values),
            )
            if (
                budget == "HIGH"
                and ds in ("Amazon", "T-Finance")
                and control in ("plain", "affine")
            ):
                data["supported"] = data["mean"] > 0 and wins >= 2 and min(values) > -2
        print(json.dumps(data))


if __name__ == "__main__":
    main()
