"""
本文件提供识别定位程序的显示窗口工具。

作用：
    当输出模式小于相机整帧尺寸（例如只使用中心的 128x128）时，按整数倍把显示窗口放大，
    并锁定宽高比，避免画面只有 128 像素见方而不便于观察。

约束：
    放大只作用于显示窗口，不改变图像本身，也不改变保存的视频尺寸与坐标取值范围。
"""

import cv2

# 显示窗口默认的目标宽度（像素）。窗口放大倍数按该宽度取整，保证既够大又不变形。
DEFAULT_TARGET_WIDTH = 640


def recommended_zoom(frame_width, target_width=DEFAULT_TARGET_WIDTH):
    r"""
    计算推荐显示倍数。

    参数:
        frame_width (int): 图像宽度（像素）。
        target_width (int): 期望的显示窗口宽度（像素）。

    返回:
        int: 整数放大倍数，最小为 1。

    说明:
        倍数取 $z=\max(1,\mathrm{round}(W_\text{target}/W_\text{frame}))$，
        其中 $W_\text{target}$ 是期望窗口宽度，$W_\text{frame}$ 是图像宽度。
        128 宽对应 5 倍（640 像素），256 宽对应 2 倍（512 像素），640 宽对应 1 倍。
    """
    if frame_width <= 0:
        return 1
    return max(1, int(round(float(target_width) / float(frame_width))))


def create_zoom_window(window_name, frame_width, frame_height, zoom=None,
                       target_width=DEFAULT_TARGET_WIDTH):
    """
    创建可自由缩放、且保持宽高比的显示窗口。

    参数:
        window_name (str): 窗口标题，后续 imshow 必须使用同名。
        frame_width (int): 图像宽度（像素）。
        frame_height (int): 图像高度（像素）。
        zoom (int | None): 放大倍数；为 None 时按 recommended_zoom 自动计算。
        target_width (int): 自动计算倍数时使用的目标窗口宽度。

    返回:
        int: 实际使用的放大倍数。

    副作用:
        创建并调整一个 OpenCV 窗口。窗口支持鼠标自由拖动缩放，且始终按原始宽高比显示。
    """
    scale = recommended_zoom(frame_width, target_width) if zoom is None else max(1, int(zoom))
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window_name, int(frame_width * scale), int(frame_height * scale))
    print(f"[显示] 窗口 {window_name}：{frame_width}x{frame_height} 按 {scale} 倍显示"
          f"（{int(frame_width * scale)}x{int(frame_height * scale)}，可自由缩放）")
    # 回读窗口实际显示区域，便于确认放大是否生效
    try:
        rect = cv2.getWindowImageRect(window_name)
        if rect and len(rect) == 4 and rect[2] > 0 and rect[3] > 0:
            print(f"[显示] 窗口实际显示区域：{rect[2]}x{rect[3]}")
    except Exception:
        pass
    return scale
