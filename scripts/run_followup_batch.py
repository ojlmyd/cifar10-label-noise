"""非对称噪声的 24 次。0% 复用主实验，不在这里重跑。

已完成的组合跳过，中断的组合用原种子整次重跑。
测试集只在最佳检查点和最后一轮上各评价一次。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ROOT as PROJECT_ROOT
from src.outputs import add_run_options, output_config


def main() -> None:
    parser = argparse.ArgumentParser(description="跑下一批尚未完成的非对称噪声训练")
    parser.add_argument("--limit", type=int, default=6, help="这一批最多新跑几次")
    add_run_options(parser, training=True, device=True)
    args = parser.parse_args()
    if args.limit < 1:
        raise SystemExit("一批至少跑 1 次。")

    cfg = output_config(args)
    epochs = int(cfg["train"]["epochs"])
    results = PROJECT_ROOT / cfg["paths"]["results_dir"] / "followup"
    cells = [
        (str(method), float(rate), int(seed))
        for rate in cfg["noise"]["followup_rates"]
        for method in cfg["losses"]["methods"]
        for seed in cfg["train"]["seeds"]
    ]
    if (results / "summary_by_seed.csv").exists() and not any(results.glob("*/best.pt")):
        raise SystemExit("当前目录只包含归档结果，重训请使用新的 --run 名称。")
    pending = [cell for cell in cells if not _complete(results, cell, epochs)]
    batch = pending[: args.limit]
    print(f"grid: {len(cells)}")
    print(f"already_complete: {len(cells) - len(pending)}")
    print(f"this_batch: {len(batch)}")
    print(f"remaining_after_batch: {max(0, len(pending) - len(batch))}")
    if not batch:
        print("followup_grid_complete: true")
        return

    from src.engine import TrainError, run_training

    for index, cell in enumerate(batch, start=1):
        method, rate, seed = cell
        run_dir = _run_dir(results, cell)
        print(f"run {index}/{len(batch)} {run_dir.name}", flush=True)
        try:
            if not _trained(run_dir, epochs):
                # 不完整的运行整体保留，避免新旧记录混用。
                if run_dir.exists():
                    from time import time_ns
                    run_dir.rename(run_dir.with_name(f".{run_dir.name}.partial-{time_ns()}"))
                run_training(
                    method=method,
                    noise_type="asymmetric",
                    noise_rate=rate,
                    seed=seed,
                    run_dir=run_dir,
                    run_epochs=epochs,
                    config=cfg,
                )
                marker = run_dir / "NOT_A_FINAL_RESULT.txt"
                if marker.exists():
                    marker.unlink()
            _write_test_metrics(run_dir, cell, epochs, cfg)
        except TrainError as exc:
            print(f"正式训练停止: {exc}")
            sys.exit(1)
        print(f"finished {run_dir.name}", flush=True)


def _write_test_metrics(run_dir: Path, cell: tuple[str, float, int], epochs: int, cfg: dict) -> None:
    method, rate, seed = cell
    from src.datasets import build_splits
    from src.engine import evaluate_checkpoint

    test_split = build_splits("asymmetric", rate, cfg, include_test=True)["test"]
    payload = {
        "method": method,
        "noise_type": "asymmetric",
        "noise_rate": rate,
        "seed": seed,
        "epochs": epochs,
        "test_set_read": True,
    }
    for name in ("best", "last"):
        checkpoint = json.loads((run_dir / f"{name}.json").read_text(encoding="utf-8"))
        scores = evaluate_checkpoint(run_dir / f"{name}.pt", test_split, cfg)
        payload[name] = {**checkpoint, **scores}
    (run_dir / "test_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    best = payload["best"]
    last = payload["last"]
    print(
        f"test best_acc={best['accuracy']:.4f} best_f1={best['macro_f1']:.4f} "
        f"last_acc={last['accuracy']:.4f} last_f1={last['macro_f1']:.4f}",
        flush=True,
    )


def _complete(results: Path, cell: tuple[str, float, int], epochs: int) -> bool:
    run_dir = _run_dir(results, cell)
    return _trained(run_dir, epochs) and (run_dir / "test_metrics.json").is_file()


def _trained(run_dir: Path, epochs: int) -> bool:
    return _history_rows(run_dir) == epochs and all(
        (run_dir / name).is_file() for name in ("best.pt", "last.pt", "best.json", "last.json")
    )


def _history_rows(run_dir: Path) -> int:
    history = run_dir / "history.csv"
    if not history.is_file():
        return 0
    with history.open(encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _run_dir(results: Path, cell: tuple[str, float, int]) -> Path:
    method, rate, seed = cell
    return results / f"{method}_asymmetric_{rate:.2f}_seed{seed}"


if __name__ == "__main__":
    main()
