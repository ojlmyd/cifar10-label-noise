"""检查数据加载的样本量、错误率和编号隔离。不使用 GPU，也不训练。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import main

if __name__ == "__main__":
    main()
