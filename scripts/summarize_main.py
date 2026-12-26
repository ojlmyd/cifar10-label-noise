"""汇总正式 36 次的测试准确率和 Macro-F1。

每个方法、每个对称噪声比例按 3 个种子计算均值和样本标准差。
最佳检查点和最后一轮分开。停在随机猜测的种子照常计入。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ROOT as PROJECT_ROOT
from src.outputs import add_run_options, output_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    args = parser.parse_args()
    cfg = output_config(args)
    epochs = int(cfg["train"]["epochs"])
    results = PROJECT_ROOT / cfg["paths"]["results_dir"] / "main"
    rows = [
        _load_cell(results, method, rate, seed, epochs, cfg)
        for rate in cfg["noise"]["main_rates"]
        for method in cfg["losses"]["methods"]
        for seed in cfg["train"]["seeds"]
    ]
    summary = [
        _summarize(rows, method, float(rate))
        for rate in cfg["noise"]["main_rates"]
        for method in cfg["losses"]["methods"]
    ]
    _write_csv(results / "summary_by_seed.csv", rows)
    _write_csv(results / "summary_mean_std.csv", summary)
    print(f"cells: {len(rows)}")
    print("checkpoint method noise_rate accuracy_mean accuracy_std macro_f1_mean macro_f1_std")
    for item in summary:
        for checkpoint in ("best", "last"):
            print(
                f"{checkpoint} {item['method']} {item['noise_rate']:.2f} "
                f"{item[f'{checkpoint}_accuracy_mean']:.4f} {item[f'{checkpoint}_accuracy_std']:.4f} "
                f"{item[f'{checkpoint}_macro_f1_mean']:.4f} {item[f'{checkpoint}_macro_f1_std']:.4f}"
            )


def _load_cell(results: Path, method: str, rate: float, seed: int, epochs: int, cfg: dict) -> dict:
    run_dir = results / f"{method}_symmetric_{float(rate):.2f}_seed{int(seed)}"
    history = run_dir / "history.csv"
    metrics_path = run_dir / "test_metrics.json"
    with history.open(encoding="utf-8", newline="") as handle:
        history_rows = sum(1 for _ in csv.DictReader(handle))
    if history_rows != epochs or not metrics_path.is_file():
        raise SystemExit(f"组合不完整: {run_dir.name}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    row = {
        "method": method,
        "noise_type": "symmetric",
        "noise_rate": float(rate),
        "seed": int(seed),
        "epochs": epochs,
        "batch_size": int(cfg["train"]["batch_size"]),
        "lr": float(cfg["train"]["lr"]),
    }
    for checkpoint in ("best", "last"):
        block = payload[checkpoint]
        row[f"{checkpoint}_epoch"] = int(block["epoch"])
        row[f"{checkpoint}_accuracy"] = float(block["accuracy"])
        row[f"{checkpoint}_macro_f1"] = float(block["macro_f1"])
    return row


def _summarize(rows: list[dict], method: str, rate: float) -> dict:
    group = [row for row in rows if row["method"] == method and row["noise_rate"] == rate]
    if len(group) != 3:
        raise SystemExit(f"种子数不是 3: {method} {rate}")
    item = {
        "method": method,
        "noise_type": "symmetric",
        "noise_rate": rate,
        "n_seeds": 3,
        "std": "sample",
    }
    for checkpoint in ("best", "last"):
        for metric in ("accuracy", "macro_f1"):
            values = [row[f"{checkpoint}_{metric}"] for row in group]
            item[f"{checkpoint}_{metric}_mean"] = statistics.fmean(values)
            item[f"{checkpoint}_{metric}_std"] = statistics.stdev(values)
    return item


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
