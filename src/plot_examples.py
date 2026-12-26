"""将误分类样本按原始像素嵌入 PDF，预测文字独立排版。"""

from pathlib import Path

import matplotlib.pyplot as plt


def save_sample_panel(images, predictions: list[str], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 4, figsize=(4.5, 2.56))
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, image, label in zip(axes.flat, images, predictions):
            ax.imshow(image, interpolation="none")
            ax.set_title(f"GCE 预测为{label}", fontsize=10, pad=3)
        fig.subplots_adjust(left=0, right=1, bottom=0.01, top=0.914,
                            wspace=0.105, hspace=0.30)
        fig.savefig(directory / "failure_examples.pdf", metadata={"CreationDate": None})
        fig.savefig(directory / "failure_examples.png", dpi=320)
        plt.close(fig)
