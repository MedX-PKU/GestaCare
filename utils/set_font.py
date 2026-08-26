"""
Matplotlib font setup utility.

统一绘图字体规则:
1. 字体统一使用 Arial regular。
2. 图中普通文字统一 8 号。
3. 坐标轴刻度文字统一 10 号。
4. 坐标轴名称统一 12 号。
"""

import warnings

import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager


FONT_NAME = "Arial"
FONT_STYLE = "normal"
FONT_WEIGHT = "normal"
DEFAULT_FONT_SIZE = 8
TICK_LABEL_FONT_SIZE = 10
AXIS_LABEL_FONT_SIZE = 12


def list_available_fonts(pattern=None):
    """
    列出 Matplotlib 可识别的字体名称，可按关键词过滤。
    """
    available_fonts = fontManager.get_font_names()
    if pattern:
        pattern_lower = pattern.lower()
        return sorted(font for font in available_fonts if pattern_lower in font.lower())
    return sorted(available_fonts)


def check_font_support():
    """
    检查 Arial 字体是否能被当前 Matplotlib 环境识别。
    """
    available = FONT_NAME in set(fontManager.get_font_names())
    print("=== 字体支持检查 ===")
    print(f"{FONT_NAME} regular: {'可用' if available else '不可用'}")
    if not available:
        print("请先在系统中安装 Arial 字体，否则 Matplotlib 可能会自动回退到其他字体。")
    return [FONT_NAME] if available else []


def _font_rcparams():
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT_NAME],
        "font.style": FONT_STYLE,
        "font.variant": "normal",
        "font.weight": FONT_WEIGHT,
        "font.stretch": "normal",
        "font.size": DEFAULT_FONT_SIZE,
        "axes.unicode_minus": False,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "axes.labelweight": FONT_WEIGHT,
        "axes.titlesize": DEFAULT_FONT_SIZE,
        "axes.titleweight": FONT_WEIGHT,
        "xtick.labelsize": TICK_LABEL_FONT_SIZE,
        "ytick.labelsize": TICK_LABEL_FONT_SIZE,
        "legend.fontsize": DEFAULT_FONT_SIZE,
        "legend.title_fontsize": DEFAULT_FONT_SIZE,
        "figure.titlesize": DEFAULT_FONT_SIZE,
        "figure.titleweight": FONT_WEIGHT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


def _apply_text_font(text, fontsize):
    if text is None:
        return
    text.set_fontfamily(FONT_NAME)
    text.set_fontstyle(FONT_STYLE)
    text.set_fontweight(FONT_WEIGHT)
    text.set_fontsize(fontsize)


def _apply_to_existing_figures():
    """
    将统一字体规则同步到已经创建的 Figure/Axes。
    """
    for fig_num in plt.get_fignums():
        fig = plt.figure(fig_num)

        for text in fig.texts:
            _apply_text_font(text, DEFAULT_FONT_SIZE)
        _apply_text_font(getattr(fig, "_suptitle", None), DEFAULT_FONT_SIZE)

        for ax in fig.axes:
            _apply_text_font(ax.title, DEFAULT_FONT_SIZE)
            _apply_text_font(ax.xaxis.label, AXIS_LABEL_FONT_SIZE)
            _apply_text_font(ax.yaxis.label, AXIS_LABEL_FONT_SIZE)

            for tick_label in ax.get_xticklabels():
                _apply_text_font(tick_label, TICK_LABEL_FONT_SIZE)
            for tick_label in ax.get_yticklabels():
                _apply_text_font(tick_label, TICK_LABEL_FONT_SIZE)

            zaxis = getattr(ax, "zaxis", None)
            if zaxis is not None:
                _apply_text_font(zaxis.label, AXIS_LABEL_FONT_SIZE)
                for tick_label in zaxis.get_ticklabels():
                    _apply_text_font(tick_label, TICK_LABEL_FONT_SIZE)

            for text in ax.texts:
                _apply_text_font(text, DEFAULT_FONT_SIZE)

            legend = ax.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    _apply_text_font(text, DEFAULT_FONT_SIZE)
                _apply_text_font(legend.get_title(), DEFAULT_FONT_SIZE)


def set_font(font_name=None, apply_to_existing=True):
    """
    设置 Matplotlib 全局字体规则。

    Args:
        font_name (str, optional): 保留该参数仅为兼容旧调用；传入其他字体时会被忽略。
        apply_to_existing (bool): 是否同步修改已创建图形中的文字对象。

    Returns:
        bool: 当前环境中 Arial 字体可用时返回 True，否则返回 False。
    """
    if font_name and font_name != FONT_NAME:
        warnings.warn(
            f"本项目绘图字体已统一为 {FONT_NAME} regular，传入的字体 '{font_name}' 已被忽略。"
        )

    plt.rcParams.update(_font_rcparams())

    if apply_to_existing:
        _apply_to_existing_figures()

    arial_available = FONT_NAME in set(fontManager.get_font_names())
    if not arial_available:
        warnings.warn(
            "Matplotlib 未识别到 Arial 字体；已写入 Arial 配置，但实际渲染时可能回退到其他字体。"
        )

    return arial_available


if __name__ == "__main__":
    check_font_support()
    set_font()

    import numpy as np

    x = np.linspace(0, 10, 100)
    y = np.sin(x)

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(x, y, label="sin(x)")
    ax.set_title("Title")
    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    ax.legend()
    fig.tight_layout()
    plt.close(fig)
