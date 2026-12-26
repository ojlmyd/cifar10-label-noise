"""用标准库核对 60 次记录、验证集选模和汇总值，并打印报告中的补充比较。"""

import argparse
import csv
import json
import math
import statistics
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ce", "label_smoothing", "gce", "sce")
SEEDS = (0, 1, 2)


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise SystemExit(f"核验失败，{message}")


def key(row):
    return row["method"], row["noise_type"], float(row["noise_rate"]), int(row["seed"])


def read_run(folder, method, noise, rate, seed):
    path = folder / f"{method}_{noise}_{rate:.2f}_seed{seed}"
    history = rows(path / "history.csv")
    require([int(r["epoch"]) for r in history] == list(range(1, 81)), path)
    require(all(math.isfinite(float(v)) for r in history for v in r.values()), path)
    best = min(history, key=lambda r: (-float(r["val_acc"]), float(r["val_loss"]), int(r["epoch"])))
    result = json.loads((path / "test_metrics.json").read_text(encoding="utf-8"))
    expected = method, noise, rate, seed
    require(key(result) == expected and result["epochs"] == 80, path)
    for label, ref in (("best", best), ("last", history[-1])):
        meta = json.loads((path / f"{label}.json").read_text(encoding="utf-8"))
        block = result[label]
        require(key(meta) == expected and all(block[k] == v for k, v in meta.items()), path)
        for col in ("epoch", "val_acc", "val_loss"):
            require(float(meta[col]) == float(ref[col]), f"{path} {label} {col}")
        for metric in ("accuracy", "macro_f1"):
            require(0 <= block[metric] <= 1, f"{path} {metric}")
    return result


def check_summary(folder, data):
    per_seed = rows(folder / "summary_by_seed.csv")
    summary = rows(folder / "summary_mean_std.csv")
    require(len(per_seed) == len(data) == 36 and {key(r) for r in per_seed} == set(data), folder)
    require(len(summary) == len({(r["method"], r["noise_type"], float(r["noise_rate"])) for r in summary}) == 12, folder)
    for row in per_seed:
        item = data[key(row)]
        for stage, metric in product(("best", "last"), ("accuracy", "macro_f1")):
            require(float(row[f"{stage}_{metric}"]) == item[stage][metric], (key(row), metric))
    for row in summary:
        group = row["method"], row["noise_type"], float(row["noise_rate"])
        require(row["n_seeds"] == "3" and row["std"] == "sample", group)
        for stage, metric in product(("best", "last"), ("accuracy", "macro_f1")):
            values = [data[group + (s,)][stage][metric] for s in SEEDS]
            for tag, func in (("mean", statistics.fmean), ("std", statistics.stdev)):
                field = f"{stage}_{metric}_{tag}"
                require(abs(float(row[field]) - func(values)) < 1e-12, (group, field))


def show_demo(root):
    """从已核验的逐轮日志读取录屏所用的两行，保持与报告图 3 相同的列序。"""
    history = rows(root / "main" / "ce_symmetric_0.40_seed0" / "history.csv")
    columns = ("train_noisy_acc", "train_clean_acc", "val_acc")
    print("\nCE  |  对称噪声 40%  |  训练种子 0")
    print(f"{'epoch':>5}" + "".join(f"{name:>18}" for name in columns))
    for row in history:
        if int(row["epoch"]) in (26, 80):
            print(f"{row['epoch']:>5}" + "".join(f"{float(row[name]):>18.2%}" for name in columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--demo", action="store_true", help="核验通过后展示 CE 第 26 和 80 轮的准确率")
    args = parser.parse_args()
    root = args.results
    main_data = {}
    for name, kind, rates in (("main", "symmetric", (0, .2, .4)), ("followup", "asymmetric", (.2, .4))):
        data = {k: read_run(root / name, *k) for k in product(METHODS, [kind], rates, SEEDS)}
        if name == "main":
            main_data = data
        else:
            data.update({k: v for k, v in main_data.items() if k[2] == 0})
        check_summary(root / name, data)
    print("60 次训练、4800 轮、选模与两套汇总表一致。非对称对照复用 12 次干净训练。")
    if args.demo:
        show_demo(root)
        return
    print("方法  主实验失败数  对称20%  非对称40%  差值（百分点）")
    for method in METHODS:
        failures = sum(v["best"]["accuracy"] < .2 for k, v in main_data.items() if k[0] == method)
        a = statistics.mean(main_data[method, "symmetric", .2, s]["best"]["accuracy"] for s in SEEDS)
        b = statistics.mean(data[method, "asymmetric", .4, s]["best"]["accuracy"] for s in SEEDS)
        print(f"{method}  {failures}/9  {a:.4f}  {b:.4f}  {(b-a)*100:+.2f}")
    pairs = [(main_data["gce", "symmetric", .4, s]["best"]["accuracy"],
              main_data["ce", "symmetric", .4, s]["best"]["accuracy"]) for s in SEEDS]
    for label, selected in (("全部", pairs), ("双方均未失败", [p for p in pairs if min(p) >= .2])):
        if selected:
            delta = statistics.mean(a - b for a, b in selected)
            print(f"40% 对称噪声，GCE 减 CE，{label} n={len(selected)}，{delta*100:+.2f} 个百分点")


if __name__ == "__main__":
    main()
