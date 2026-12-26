"""保留 results/ 中的实验记录，为独立重训和作图选择输出目录。"""

import argparse
import re
from pathlib import Path

from src.config import ROOT, load_config


def add_run_options(parser: argparse.ArgumentParser, *, training=False, device=False):
    parser.add_argument("--run", required=training, help="独立实验名，输出到 runs/<名称>/")
    if device:
        parser.add_argument("--device", choices=("cpu", "cuda"), help="默认使用配置指定的设备")


def output_config(args: argparse.Namespace) -> dict:
    cfg = load_config()
    if args.run is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run):
            raise SystemExit("实验名须以字母或数字开头，仅使用英文字母、数字、下划线或短横线。")
        cfg["paths"]["results_dir"] = f"runs/{args.run}/results"
    if getattr(args, "device", None):
        cfg["device"]["requested"] = args.device
    return cfg


def figures_dir(cfg: dict) -> Path:
    return (ROOT / cfg["paths"]["results_dir"]).parent / "figures"
