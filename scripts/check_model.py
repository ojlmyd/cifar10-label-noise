"""核对网络输出形状、参数量，以及检查点的并列规则。不训练。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.engine import TrainError, prefers, resolve_device
from src.models import main as model_main


def main() -> None:
    model_main()
    if not prefers({"val_acc": 0.5, "val_loss": 1.0}, None):
        raise SystemExit("第一条记录应被接受。")
    if not prefers({"val_acc": 0.6, "val_loss": 2.0}, {"val_acc": 0.5, "val_loss": 0.1}):
        raise SystemExit("验证准确率更高的记录应替换旧检查点。")
    if prefers({"val_acc": 0.5, "val_loss": 1.0}, {"val_acc": 0.5, "val_loss": 0.5}):
        raise SystemExit("准确率相同时，验证损失更高的记录不能替换旧检查点。")
    if prefers({"val_acc": 0.5, "val_loss": 0.5}, {"val_acc": 0.5, "val_loss": 0.5}):
        raise SystemExit("准确率和损失都相同时，应保留更早的轮次。")
    if torch.cuda.is_available():
        print("cuda_available: true")
    else:
        try:
            resolve_device({"device": {"requested": "cuda"}})
        except TrainError:
            print("cuda_unavailable_stops: true")
        else:
            raise SystemExit("没有显卡时，请求 cuda 必须停止，不能继续。")
    print("checkpoint_rule: ok")


if __name__ == "__main__":
    main()
