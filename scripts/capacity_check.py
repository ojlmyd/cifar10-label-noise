"""容量检查：CE、40% 对称噪声、种子 0，跑完配置里的全部轮数。

不读取测试集，结果不进入 36 次正式表。已有完整记录时不会重训。
请求 cuda 但没有显卡时，训练停止。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ROOT as PROJECT_ROOT
from src.config import load_config
from src.engine import TrainError, run_training


def main() -> None:
    cfg = load_config()
    check = cfg["capacity_check"]
    epochs = int(cfg["train"]["epochs"])
    run_dir = PROJECT_ROOT / cfg["paths"]["results_dir"] / "capacity" / "ce_symmetric_0.40_seed0"
    history_path = run_dir / "history.csv"
    if history_path.is_file():
        with history_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) >= epochs:
            print("already_complete: true")
            _report(rows, check, run_dir, retrained=False)
            return
        print(f"发现未完成的记录，目前 {len(rows)} 轮。要重做就先删除这个目录：{run_dir}")
        sys.exit(1)

    try:
        summary = run_training(
            method=str(check["method"]),
            noise_type=str(check["noise_type"]),
            noise_rate=float(check["noise_rate"]),
            seed=int(check["seed"]),
            run_dir=run_dir,
            run_epochs=epochs,
            config=cfg,
        )
    except TrainError as exc:
        print(f"容量检查停止: {exc}")
        sys.exit(1)
    _report(summary["history"], check, run_dir, retrained=True)


def _report(rows: list[dict[str, str | float]], check: dict, run_dir: Path, retrained: bool) -> None:
    window = int(check["last_n_epochs"])
    if len(rows) <= window:
        raise SystemExit("轮数不足以检查最后一段是否还在上升。")
    end = float(rows[-1]["train_noisy_acc"])
    start = float(rows[-(window + 1)]["train_noisy_acc"])
    rise = end - start
    threshold = float(check["extend_if_noisy_train_acc_rises_more_than"])
    print("gpu_required_for_this_step: false")
    print(f"retrained: {retrained}")
    print("test_set_read: false")
    print(f"final_train_noisy_acc: {end:.4f}")
    print(f"noisy_acc_rise_over_last_{window}_epochs: {rise:.4f}")
    print(f"extend_epochs_to_{int(check['extend_epochs_to'])}: {rise > threshold}")
    print(f"run_dir: {run_dir}")


if __name__ == "__main__":
    main()
