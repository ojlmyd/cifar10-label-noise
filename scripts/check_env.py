"""核对本机环境，并确认冻结配置可以读入。

这一步不下载数据，也不训练。
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED = (
    "torch",
    "torchvision",
    "numpy",
    "matplotlib",
    "sklearn",
    "PIL",
    "yaml",
)


def main() -> None:
    print(f"python: {sys.version.split()[0]}")
    print(f"executable: {sys.executable}")
    for name in REQUIRED:
        module = importlib.import_module(name)
        print(f"{name}: {getattr(module, '__version__', 'ok')}")

    import torch

    cuda_ok = torch.cuda.is_available()
    print(f"cuda_available: {cuda_ok}")
    print("gpu_required_for_this_step: false")

    from src.config import load_config

    cfg = load_config()
    print(f"config: ok")
    print(f"device_requested: {cfg['device']['requested']}")
    print(f"main_runs: {len(cfg['noise']['main_rates']) * len(cfg['losses']['methods']) * len(cfg['train']['seeds'])}")


if __name__ == "__main__":
    main()
