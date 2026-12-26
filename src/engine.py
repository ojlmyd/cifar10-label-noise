"""训练、验证和检查点。

试跑与容量检查只接收训练和验证数据。测试集由单独的评价函数读取，
而且只在调用方明确要求时读取。
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import ROOT, load_config
from src.datasets import CifarSplit, build_splits, build_transform
from src.losses import LossFn, build_loss
from src.metrics import accuracy, macro_f1
from src.models import build_model

HISTORY_FIELDS = (
    "epoch",
    "lr",
    "train_loss",
    "train_noisy_acc",
    "train_clean_acc",
    "val_loss",
    "val_acc",
)


class TrainError(RuntimeError):
    """训练设置偏离大纲，或请求的 GPU 不可用。"""


def resolve_device(config: dict[str, Any] | None = None) -> torch.device:
    cfg = config or load_config()
    requested = cfg["device"]["requested"]
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise TrainError("请求了 cuda，但没有可用的 NVIDIA GPU。训练停止，没有改用 CPU。")
        return torch.device("cuda")
    if requested != "cpu":
        raise TrainError(f"无法识别的设备 {requested}。")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prefers(candidate: dict[str, float], incumbent: dict[str, float] | None) -> bool:
    """验证准确率更高者优先；并列时验证损失更低；再并列时保留更早的轮次。"""
    if incumbent is None:
        return True
    if candidate["val_acc"] > incumbent["val_acc"]:
        return True
    if candidate["val_acc"] == incumbent["val_acc"] and candidate["val_loss"] < incumbent["val_loss"]:
        return True
    return False


def run_training(
    method: str,
    noise_type: str,
    noise_rate: float,
    seed: int,
    run_dir: Path,
    run_epochs: int | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """训练并保存曲线、最佳检查点和最后一轮。不读取测试集。"""
    cfg = config or load_config()
    device = resolve_device(cfg)
    epochs = int(run_epochs if run_epochs is not None else cfg["train"]["epochs"])
    if epochs < 1 or epochs > int(cfg["train"]["epochs"]):
        raise TrainError("试跑轮数必须落在 1 和配置轮数之间。正式训练使用配置里的轮数。")
    set_seed(seed)
    splits = build_splits(noise_type, noise_rate, cfg, include_test=False)
    train_eval = CifarSplit(
        "train",
        splits["train"].images,
        splits["train"].clean_labels,
        splits["train"].noisy_labels,
        splits["train"].indices,
        build_transform("val", cfg),
    )
    model = build_model(cfg).to(device)
    loss_fn = build_loss(method, cfg)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        momentum=float(cfg["train"]["momentum"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(cfg["train"]["epochs"]),
        eta_min=0.0,
    )
    train_loader = _loader(splits["train"], cfg, shuffle=True, seed=seed)
    train_eval_loader = _loader(train_eval, cfg, shuffle=False, seed=seed)
    val_loader = _loader(splits["val"], cfg, shuffle=False, seed=seed)

    run_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best: dict[str, float] | None = None
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = _train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        train_metrics = _evaluate(model, train_eval_loader, loss_fn, device)
        val_metrics = _evaluate(model, val_loader, loss_fn, device)
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "train_noisy_acc": train_metrics["noisy_acc"],
            "train_clean_acc": train_metrics["clean_acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["clean_acc"],
        }
        history.append(row)
        _save_checkpoint(run_dir / "last.pt", model, row, method, noise_type, noise_rate, seed)
        if prefers(row, best):
            best = row
            _save_checkpoint(run_dir / "best.pt", model, row, method, noise_type, noise_rate, seed)
        scheduler.step()
        print(
            f"epoch {epoch}/{epochs} loss={train_loss:.4f} "
            f"train_noisy_acc={row['train_noisy_acc']:.4f} "
            f"train_clean_acc={row['train_clean_acc']:.4f} "
            f"val_acc={row['val_acc']:.4f} seconds={time.perf_counter() - epoch_started:.1f}",
            flush=True,
        )
    _write_history(run_dir / "history.csv", history)
    (run_dir / "NOT_A_FINAL_RESULT.txt").write_text(
        "试跑或单次训练的原始记录。汇总表只使用正式 36 次网格的结果。\n",
        encoding="utf-8",
    )
    return {
        "device": str(device),
        "epochs": epochs,
        "elapsed_seconds": time.perf_counter() - started,
        "history": history,
        "best_epoch": int(best["epoch"]) if best else 0,
        "run_dir": str(run_dir),
        "test_set_read": False,
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    split: Dataset,
    config: dict[str, Any] | None = None,
) -> dict[str, float]:
    """在一个已经保存的检查点上计算 Accuracy 和 Macro-F1。"""
    cfg = config or load_config()
    device = resolve_device(cfg)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint)
    loader = _loader(split, cfg, shuffle=False, seed=0)
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for images, _noisy, clean, _index in loader:
            logits = model(images.to(device))
            predictions.append(logits.argmax(dim=1).cpu())
            targets.append(clean)
    predicted = torch.cat(predictions)
    target = torch.cat(targets)
    return {
        "accuracy": accuracy(predicted, target),
        "macro_f1": macro_f1(predicted, target, int(cfg["dataset"]["num_classes"])),
    }


def _train_one_epoch(model, loader, optimizer, loss_fn: LossFn, device: torch.device) -> float:
    model.train()
    total = 0.0
    seen = 0
    for images, noisy, _clean, _index in loader:
        images = images.to(device)
        noisy = noisy.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), noisy)
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * len(noisy)
        seen += len(noisy)
    return total / seen


def _evaluate(model, loader, loss_fn: LossFn, device: torch.device) -> dict[str, float]:
    """不做随机增强。损失按噪声标签计算；两种准确率分别对照噪声标签和真实标签。"""
    model.eval()
    total_loss = 0.0
    seen = 0
    noisy_correct = 0
    clean_correct = 0
    with torch.no_grad():
        for images, noisy, clean, _index in loader:
            images = images.to(device)
            noisy = noisy.to(device)
            clean = clean.to(device)
            logits = model(images)
            total_loss += float(loss_fn(logits, noisy).item()) * len(noisy)
            predicted = logits.argmax(dim=1)
            noisy_correct += int((predicted == noisy).sum().item())
            clean_correct += int((predicted == clean).sum().item())
            seen += len(noisy)
    return {
        "loss": total_loss / seen,
        "noisy_acc": noisy_correct / seen,
        "clean_acc": clean_correct / seen,
    }


def _loader(dataset: Dataset, cfg: dict[str, Any], shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def _save_checkpoint(
    path: Path,
    model,
    row: dict[str, float],
    method: str,
    noise_type: str,
    noise_rate: float,
    seed: int,
) -> None:
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "epoch": int(row["epoch"]),
                "val_acc": row["val_acc"],
                "val_loss": row["val_loss"],
                "method": method,
                "noise_type": noise_type,
                "noise_rate": noise_rate,
                "seed": seed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _write_history(path: Path, history: list[dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def smoke_run(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """干净数据上的两轮试跑。数字不进入最终表，也不读取测试集。"""
    cfg = config or load_config()
    run_dir = ROOT / cfg["paths"]["results_dir"] / "smoke" / "ce_symmetric_0.00_seed0"
    summary = run_training(
        method="ce",
        noise_type="symmetric",
        noise_rate=0.0,
        seed=0,
        run_dir=run_dir,
        run_epochs=2,
        config=cfg,
    )
    first, second = summary["history"]
    missing = [field for field in HISTORY_FIELDS if field not in first]
    if missing:
        raise TrainError(f"日志缺少字段 {missing}。")
    summary["loss_decreased"] = second["train_loss"] < first["train_loss"]
    summary["seconds_per_epoch"] = summary["elapsed_seconds"] / summary["epochs"]
    return summary
