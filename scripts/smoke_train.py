"""干净数据上训练两个 epoch。不使用测试集，结果不进入最终表。

这一步在 CPU 上运行。请求 cuda 但没有显卡时，训练会停止。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine import TrainError, smoke_run


def main() -> None:
    try:
        summary = smoke_run()
    except TrainError as exc:
        print(f"试跑停止: {exc}")
        sys.exit(1)
    print("gpu_required_for_this_step: false")
    print(f"device: {summary['device']}")
    print(f"test_set_read: {summary['test_set_read']}")
    print(f"loss_decreased: {summary['loss_decreased']}")
    print(f"seconds_per_epoch: {summary['seconds_per_epoch']:.1f}")
    print(f"best_epoch: {summary['best_epoch']}")
    print(f"run_dir: {summary['run_dir']}")
    for row in summary["history"]:
        print(
            f"epoch {int(row['epoch'])} lr={row['lr']:.6f} "
            f"train_loss={row['train_loss']:.4f} "
            f"train_noisy_acc={row['train_noisy_acc']:.4f} "
            f"train_clean_acc={row['train_clean_acc']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
