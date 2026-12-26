"""绘图时优先使用用户指定的字体，否则查找系统中文字体。"""

import os
from pathlib import Path

from matplotlib import font_manager, rcParams


def use_cjk_font():
    custom = os.environ.get("CJK_FONT")
    if custom:
        path = Path(custom).expanduser()
        if not path.is_file():
            raise SystemExit(f"CJK_FONT 指定的文件不存在，{path}")
        font_manager.fontManager.addfont(str(path))
        family = font_manager.FontProperties(fname=str(path)).get_name()
    else:
        installed = {f.name for f in font_manager.fontManager.ttflist}
        choices = ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
                   "PingFang SC", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK JP")
        family = next((name for name in choices if name in installed), None)
        if not family:
            raise SystemExit("请安装中文字体或将 CJK_FONT 设为中文字体文件的路径。")
    rcParams["font.family"] = family
    rcParams["axes.unicode_minus"] = False
