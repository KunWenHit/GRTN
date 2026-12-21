"""Rebuild the development tables and the remaining ablation list without PyTorch."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from itertools import product

ROOT = Path(__file__).resolve().parent
SCOPES = list(product(("YelpChi", "Amazon", "T-Finance"), ("HIGH", "LOW")))
SEEDS = (952252, 700772, 855606)
METRICS = ("auroc_percent", "macro_f1_percent")
CONTROLS = ("full", "without-residual", "additive", "attribute", "plain", "affine")


def original(budget):
    table = (ROOT / "docs" / (budget.lower() + ".md")).read_text(encoding="utf8")
    rows = [
        [x.strip() for x in r.strip("|").split("|")]
        for r in table.splitlines()
        if r.startswith("|")
    ][2:]
    assert len(rows) == 26 and all(len(r) == 10 for r in rows)
    return [max(float(r[c]) for r in rows if r[c] not in ("–", "-", "—")) for c in range(2, 10)]


def render():
    with (ROOT / "results/validation.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    values = {}
    for r in rows:
        scope = (r["dataset"], r["budget"])
        seed = int(r["seed"])
        control = r["control"]
        key = (*scope, control, seed)
        assert scope in SCOPES and seed in SEEDS and control in CONTROLS and key not in values
        assert 1 <= int(r["epoch"]) <= 500 and float(r["threshold"]) in [
            i / 20 for i in range(1, 20)
        ]
        values[key] = tuple(float(r[m]) for m in METRICS)
        assert all(0 <= v <= 100 for v in values[key])

    def pairs(ds, budget, control):
        return [values[ds, budget, control, s] for s in SEEDS]

    def fmt(pair):
        return " / ".join(f"{x:.3f}" for x in pair)

    lines = [
        "# 三图六档验证结果",
        "",
        "主模型固定采用全局凸融合。每个范围使用相同的三个初始化种子。下表给出均值 ± 样本标准差，单位为 %。差值按未舍入均值减去原表逐列最高值计算，单位为百分点。",
        "",
        "[HIGH 对照表](../docs/high.md) · [LOW 对照表](../docs/low.md) · [逐次验证记录](validation.csv)",
        "",
        "| 数据集 | 预算 | AUROC | Macro-F1 | 原表最高 AUC / F1 | 差值 AUC / F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ds, budget in SCOPES:
        idx = 2 * ("YelpChi", "Amazon", "T-Finance").index(ds)
        ref = original(budget)[idx : idx + 2]
        cols = list(zip(*pairs(ds, budget, "full")))
        scores = [f"{mean(v):.3f} ± {stdev(v):.3f}" for v in cols]
        diff = " / ".join(f"{mean(v)-baseline:+.3f}" for v, baseline in zip(cols, ref))
        lines.append(f"| {ds} | {budget} | {scores[0]} | {scores[1]} | {fmt(ref)} | {diff} |")
    lines += [
        "",
        "## 同种子配对消融",
        "",
        "每行差值均为主模型减去对照，正值表示主模型较高。胜次分别统计三个种子中两项指标严格为正的次数。",
        "",
        "| 数据集 | 预算 | 对照 | 对照均值 AUC / F1 | 平均差 | 差值样本 SD | 胜次 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    todo = ["dataset,budget,control,seed"]
    for ds, budget in SCOPES:
        full = pairs(ds, budget, "full")
        for control in CONTROLS[1:]:
            missing = [s for s in SEEDS if (ds, budget, control, s) not in values]
            if missing:
                todo.extend(f"{ds},{budget},{control},{s}" for s in missing)
                continue
            ref = pairs(ds, budget, control)
            delta = [tuple(a - b for a, b in zip(x, y)) for x, y in zip(full, ref)]
            av = fmt(map(mean, zip(*ref)))
            diff = fmt(map(mean, zip(*delta)))
            sd = fmt(map(stdev, zip(*delta)))
            wins = " / ".join(str(sum(x > 0 for x in col)) for col in zip(*delta))
            lines.append(f"| {ds} | {budget} | {control} | {av} | {diff} | {sd} | {wins} |")
    lines += [
        "",
        "## 结果范围",
        "",
        "三图六档共 18 次主模型训练、36 次去残差或直接相加对照和 3 次属性独训。每次训练 500 轮，按完整验证集 Macro-F1 选轮，AUROC 取同一轮。三个初始化共享固定划分，标准差反映训练随机性。",
        "",
        "YelpChi 两档和 T-Finance HIGH 的两项均值都高于参考列最大值。Amazon 两档的 Macro-F1 以及 T-Finance LOW 的 Macro-F1 仍有差距。已接受上述差距并锁定主模型。T-Social 和正式十种子结果待补。",
        "",
        "[训练与选模](../docs/protocol.md) · [剩余消融](remaining.csv)",
    ]
    assert len(values) == 57 and len(todo) == 52
    return {"summary.md": lines, "remaining.csv": todo}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, lines in render().items():
        out = ROOT / "results" / name
        content = "\n".join(lines) + "\n"
        if args.check:
            if out.read_text(encoding="utf8") != content:
                raise SystemExit(f"Mismatch in {name}")
        else:
            out.write_bytes(content.encode("utf8"))
        print(name, "OK")
