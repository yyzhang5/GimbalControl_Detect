##############################   相机实时采集/本地视频文件 进行白灯检测跟踪    #############################
##############################   能够显示检测帧率 绘制坐标曲线 保存跟踪视频    #############################
#############################   通过阈值检测白灯并实时通过串口发送目标位置   #############################
# YYZ 2025-04-01

# ---- 子目录模块路径引导 ----
# 相机 SDK 封装、串口通信、轨迹预测模块分别位于 Detect 的 Camera / Communication / Predict 子文件夹中，
# 这里先把它们加入模块搜索路径，后续按模块名导入才能生效。
# 注意：重命名这些子文件夹时，需同步修改此处与 .vscode/settings.json 的 extraPaths。
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _sub in ("Camera", "Communication", "Predict"):
    _sub_dir = os.path.join(_SCRIPT_DIR, _sub)
    if _sub_dir not in sys.path:
        sys.path.insert(0, _sub_dir)

from SCI_Write import sci_write                  # 串口发送函数
from Initial_SCi import initialize_serial_port   # 串口初始化函数

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from collections import deque
import time
import threading
import queue
import atexit
from datetime import datetime

# 如果需要使用相机 SDK 的采集，请使用 CCD_Track 中的 CameraCapture（已实现 get_frame）
try:
    from CCD_Track import CameraCapture
except Exception:
    CameraCapture = None

# 显示窗口工具（与 UAV_Detect.py 共用）：把小尺寸画面按整数倍放大显示，并锁定宽高比
from frame_view import create_zoom_window

# 工程根目录（本脚本位于 Detect 子目录中，视频/结果等路径统一以此为基准）
# 切换到该目录后，脚本内所有相对路径的行为与之前"在工程根目录下运行"完全一致
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

# 全局统计，用于在程序退出时打印最终平均 FPS（即便发生早期返回）
# 只保存聚合值，避免每帧复制整份耗时列表带来的固定开销
_FRAME_STATS = {"frames": 0, "total_interval": 0.0}

def _print_exit_stats():
    try: 
        if _FRAME_STATS["frames"] > 0:
            avg_frame_interval = _FRAME_STATS["total_interval"] / _FRAME_STATS["frames"]
            overall_fps = 1.0 / avg_frame_interval if avg_frame_interval > 0 else 0
            print(f"\n最终统计 - 已处理帧数：{_FRAME_STATS['frames']}, 平均帧间隔：{avg_frame_interval*1000:.2f}ms, 平均帧率：{overall_fps:.2f} FPS")
        else:
            print("\n最终统计：未处理任何帧，无法计算平均帧率")
    except Exception as e:
        print(f"打印最终统计时出错：{e}")

atexit.register(_print_exit_stats)


# ============================================================
#        串口通信开关（单独测试识别定位功能时置 False）
# ============================================================
# True : 打开 COM5 并按协议发送目标坐标 (u, v)
# False: 完全不使用串口（不打开、不发送），只做白灯识别定位 / 显示 / 画坐标曲线
ENABLE_SERIAL = True  #False


# ============================================================
#        输出模式设置（显示 / 保存视频 / 坐标曲线 / 串口发送）
# ============================================================
# 相机出厂分辨率
CAM_FULL_WIDTH  = 640
CAM_FULL_HEIGHT = 480

# 输出模式选择：'640x480' | '256x256' | '128x128'
# 显示画面、保存视频、坐标曲线、串口发送的 (u, v) 全部使用该模式的尺寸与坐标范围：
#   '640x480' -> u: 0~639, v: 0~479, 图像中心 (320, 240)
#   '256x256' -> u: 0~255, v: 0~255, 图像中心 (128, 128)
#   '128x128' -> u: 0~127, v: 0~127, 图像中心 ( 64,  64)
# 只需修改这一行即可切换工作范围
OUTPUT_MODE = '128x128'

_MODE_SIZES = {
    '640x480': (CAM_FULL_WIDTH, CAM_FULL_HEIGHT),
    '256x256': (256, 256),
    '128x128': (128, 128),
}

if OUTPUT_MODE not in _MODE_SIZES:
    raise ValueError(f"不支持的 OUTPUT_MODE={OUTPUT_MODE}，可选：{list(_MODE_SIZES.keys())}")

# 输出图像尺寸（显示 / 保存 / 坐标基准）
OUT_WIDTH, OUT_HEIGHT = _MODE_SIZES[OUTPUT_MODE]

# 输出图像中心点坐标（上/上位机脱靶量参考原点）
CENTER_U = OUT_WIDTH  // 2
CENTER_V = OUT_HEIGHT // 2

# 中心输出区域左上角在原始整帧中的偏移（640x480 模式为 0,0）
ROI_LEFT = (CAM_FULL_WIDTH  - OUT_WIDTH)  // 2
ROI_TOP  = (CAM_FULL_HEIGHT - OUT_HEIGHT) // 2

# ---------- 结果保存目录 ----------
# 运行结束后保存：坐标数据 CSV、坐标偏差图（u-CENTER_U、v-CENTER_V）
# 当前 128x128 模式下 CENTER_U=CENTER_V=64，即偏差图为 (u-64, v-64)
RESULT_DIR = PROJECT_ROOT / "result" / "circle"

# ---------- UI 自适应（随输出模式自动缩放，避免小图遮挡目标） ----------
# 与 UAV_Detect.py 使用同一套缩放规则：字号随 UI_SCALE 线性缩小，
# 128x128 模式下仍有 0.25 / 0.3 的下限，保证文字可读且不溢出画面。
UI_SCALE    = OUT_WIDTH / float(CAM_FULL_WIDTH)   # 640->1.0, 256->0.4, 128->0.2
FONT_SCALE  = max(0.25, 0.5 * UI_SCALE)           # 检测标注字号
INFO_SCALE  = max(0.3, 1.0 * UI_SCALE)            # 帧号 / FPS 字号
LINE_THICK  = max(1, int(round(2 * UI_SCALE)))    # 线宽
DOT_RADIUS  = max(2, int(round(5 * UI_SCALE)))    # 质心圆半径
TEXT_PAD    = max(1, int(round(6 * UI_SCALE)))    # 标签内边距

# ---------- 白灯检测面积阈值（像素） ----------
# 中心裁剪不改变像素尺度，灯斑面积不变，故 min_area 保持基准值；
# max_area 上限自动收敛到输出图像的总像素数。
MIN_AREA = 50
MAX_AREA = min(50000, OUT_WIDTH * OUT_HEIGHT)

# 单目标识别定位：每帧只保留面积最大的一个灯斑，
# 避免同一帧出现多个亮斑时坐标在多个目标之间跳动
MAX_TARGETS = 1

# ---------- 显示窗口 ----------
# None 表示按 640 像素宽自动取整数倍（128->5 倍，256->2 倍，640->1 倍）
# 放大只影响显示窗口，不改变坐标与保存的视频尺寸；窗口可自由拖动缩放且保持宽高比
DISPLAY_ZOOM = None
# False 表示不创建窗口，便于无界面测量帧率
SHOW_WINDOW = True

# ---------- 相机参数（仅 input_source='SDK' 时生效） ----------
# 目标采集帧率：相机会被限制到该值；实际达不到时程序会打印提示
SDK_TARGET_FPS = 100
# 像素格式：'BGR8' 让相机直接输出 BGR，颜色由相机自身处理；
# 不支持时自动保留原格式，由 SDK 转换兜底。也可填 'RGB8' / 'YUV422' / 'keep'
SDK_PIXEL_FORMAT = 'BGR8'
# 白平衡：'keep' 保持相机现有设置；'once' 自动计算一次后固定；'continuous' 持续自动。
# 蓝天为主的画面不建议持续自动白平衡，否则会被拉成灰白
SDK_WB_MODE = 'keep'
# 固定曝光时间（微秒）；None 表示不改动相机的曝光设置
SDK_EXPOSURE_US = None
# 连续多少秒取不到帧就重启采集流。USB 传输偶发中断时，重启可以把画面救回来，
# 避免程序停在最后一帧、看起来像卡死
SDK_STREAM_RESTART_SECONDS = 2.0
# 显示侧：多少秒没有新的检测结果就打印一次提示，说明程序还活着但没拿到新帧
STALL_WARNING_SECONDS = 5.0

# OpenCV 自身线程数。小图上 OpenCV 多线程反而增加调度开销，这里固定为单线程
CV_NUM_THREADS = 1
if CV_NUM_THREADS > 0:
    cv2.setNumThreads(CV_NUM_THREADS)


def crop_to_output(frame):
    """
    从整帧图像中截取中心 OUT_WIDTH x OUT_HEIGHT 区域。
    若图像尺寸已与输出尺寸一致（如 640x480 模式），则原样返回。
    """
    h, w = frame.shape[:2]
    if w == OUT_WIDTH and h == OUT_HEIGHT:
        return frame
    left = max(0, (w - OUT_WIDTH) // 2)
    top  = max(0, (h - OUT_HEIGHT) // 2)
    return frame[top:top + OUT_HEIGHT, left:left + OUT_WIDTH]


class WhiteLightDetector:
    """
    白灯阈值检测器
    通过亮度/颜色阈值分割检测白灯目标，并提取质心坐标
    """
    
    def __init__(self, brightness_threshold=180, min_area=50, max_area=50000, debug=False):
        """
        初始化白灯检测器
        
        Args:
            brightness_threshold (int): 亮度阈值，高于此值的像素视为白灯候选 (0-255)
            min_area (int): 最小目标面积（像素），过滤噪声
            max_area (int): 最大目标面积（像素），过滤过大区域
            debug (bool): 是否启用调试模式
        """
        self.brightness_threshold = brightness_threshold
        self.min_area = min_area
        self.max_area = max_area
        self.debug = debug

        # 启动时打印实际生效的参数，便于确认当前 OUTPUT_MODE 下的阈值与面积范围
        print(f"[检测器] 亮度阈值={self.brightness_threshold}，"
              f"面积范围={self.min_area}~{self.max_area} 像素，"
              f"单帧最多保留 {MAX_TARGETS} 个目标")
    
    def detect(self, image):
        """
        检测白灯目标，返回边界框和质心坐标
        
        Args:
            image: 输入图像 (BGR 格式)
            
        Returns:
            detections: 列表，每个元素为 (x1, y1, x2, y2, confidence, class_id, center_u, center_v)
        """
        try:
            # 转换为灰度图
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # 阈值分割 - 提取高亮度区域
            _, binary = cv2.threshold(gray, self.brightness_threshold, 255, cv2.THRESH_BINARY)
            
            # 形态学操作 - 去除噪声
            kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
            
            # 查找轮廓
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            detections = []
            
            for contour in contours:
                # 计算轮廓面积
                area = cv2.contourArea(contour)
                
                # 过滤面积过小或过大的轮廓
                if area < self.min_area or area > self.max_area:
                    continue
                
                # 计算外接矩形
                x, y, w, h = cv2.boundingRect(contour)
                
                # 计算质心（使用图像矩）
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    center_u = int(M["m10"] / M["m00"])
                    center_v = int(M["m01"] / M["m00"])
                else:
                    # 如果矩为 0，使用矩形中心
                    center_u = x + w // 2
                    center_v = y + h // 2
                
                # 置信度可以用面积归一化表示
                confidence = min(1.0, area / 1000)  # 简单归一化
                
                # 添加到检测结果 (格式与原有代码兼容)
                # (x1, y1, x2, y2, confidence, class_id, center_u, center_v)
                detections.append((x, y, x + w, y + h, confidence, 0, center_u, center_v))
            
            # 单目标识别定位：只保留面积最大的一个目标。
            # 不能按 confidence 排序：confidence = min(1.0, area/1000) 在面积 >= 1000 时
            # 全部被截断为 1.0，排序会退化成 findContours 的原始顺序，选中的不一定是最大灯斑。
            if len(detections) > MAX_TARGETS:
                detections = sorted(
                    detections,
                    key=lambda item: (item[2] - item[0]) * (item[3] - item[1]),
                    reverse=True
                )[:MAX_TARGETS]

            return detections
            
        except Exception as e:
            if self.debug:
                print(f"检测错误：{e}")
                import traceback
                traceback.print_exc()
            return []
    
    def draw_detections(self, image, detections, class_names=None, frame_info=None):
        """
        在图像上绘制检测框、质心、置信度与帧信息。

        参数:
            image (numpy.ndarray): 原始 BGR 图像。
            detections (list): 每个元素为 (x1, y1, x2, y2, 置信度, 类别号, 质心 u, 质心 v)。
            class_names (list | None): 类别名称表；为空时标签使用 "White Light"。
            frame_info (dict | None): 帧信息，支持键 'frame_count'（帧序号）与 'fps'（滑动平均帧率）。

        返回:
            tuple: (绘制后的图像, 检测列表)，检测列表保持原有 8 元组结构，
            供坐标记录与串口发送复用。

        说明:
            字号、线宽、质心圆半径与文字位置都随输出模式缩放（UI_SCALE），
            与 UAV_Detect.py 的绘制规则一致：128x128 小画面放大显示时，
            标注不会占满整个画面，标签也不会因贴近右边界而溢出。
        """
        image_copy = image.copy()
        
        for i, (x1, y1, x2, y2, confidence, class_id, center_u, center_v) in enumerate(detections):
            if self.debug:
                print(f"  检测 {i+1}: 置信度={confidence:.3f}, 位置=({x1},{y1},{x2},{y2}), 质心=({center_u},{center_v})")

            # 绘制边界框
            cv2.rectangle(image_copy, (x1, y1), (x2, y2), (0, 255, 0), LINE_THICK)
            
            # 绘制质心点
            cv2.circle(image_copy, (center_u, center_v), DOT_RADIUS, (0, 0, 255), -1)
            
            # 准备标签文本（名称支持外部传入，默认 White Light；不缩短，靠字号自适应避免溢出）
            if class_names and 0 <= class_id < len(class_names):
                label_name = class_names[class_id]
            else:
                label_name = "White Light"
            label = f"{label_name}: {confidence:.2f}"
            
            # 坐标信息文本（按需求注释：不再在画面上显示目标坐标）
            # coord_text = f"({center_u}, {center_v})"
            
            # 绘制标签背景：只覆盖标签一行文字（坐标文字已注释，不再占第二行）
            (label_w, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, LINE_THICK
            )
            text_width = label_w
            line_h = text_height + baseline
            # 标签整体右移会让文字超出画面右边界，这里把标签水平位置收进画面内
            label_x = min(max(0, x1), max(0, OUT_WIDTH - text_width - 1))
            cv2.rectangle(
                image_copy,
                (label_x, y1 - line_h - TEXT_PAD),
                (label_x + text_width, y1),
                (0, 255, 0),
                -1
            )
            
            # 绘制标签文字（上行）
            cv2.putText(
                image_copy,
                label,
                (label_x, y1 - TEXT_PAD // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (0, 0, 0),
                LINE_THICK
            )
            
            # ===== 按需求注释：不再实时显示识别定位到的目标坐标 (u, v) =====
            # cv2.putText(
            #     image_copy,
            #     coord_text,
            #     (label_x, y1 - TEXT_PAD // 2),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     FONT_SCALE,
            #     (255, 255, 255),
            #     LINE_THICK
            # )
        
        # 在图像左上角显示帧信息与帧率
        if frame_info:
            text_x = max(4, int(round(10 * UI_SCALE)))
            info_y = max(12, int(round(30 * UI_SCALE)))
            fps_y = max(24, int(round(70 * UI_SCALE)))
            info_text = f"Frame: {frame_info['frame_count']}, Detections: {len(detections)}"
            fps_text = f"FPS: {frame_info['fps']:.2f}" if frame_info.get('fps') is not None else None

            # 字号自适应：128x128 下按固定字号会把文字排到画面外，
            # 这里按实际文字宽度等比缩小，保证整行文字完整显示
            available_width = max(1, OUT_WIDTH - 2 * text_x)
            text_scale = INFO_SCALE
            for text in (info_text, fps_text):
                if not text:
                    continue
                (width_px, _), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, INFO_SCALE, LINE_THICK
                )
                if width_px > available_width:
                    text_scale = min(text_scale, INFO_SCALE * available_width / width_px)
            text_scale = max(0.15, text_scale)

            # 先画黑色描边再画彩色文字：检测标签也是绿色，文字压上去会看不清
            cv2.putText(image_copy, info_text, (text_x, info_y), cv2.FONT_HERSHEY_SIMPLEX,
                        text_scale, (0, 0, 0), LINE_THICK + 2)
            cv2.putText(image_copy, info_text, (text_x, info_y), cv2.FONT_HERSHEY_SIMPLEX,
                        text_scale, (255, 255, 255), LINE_THICK)
            if fps_text:
                cv2.putText(image_copy, fps_text, (text_x, fps_y), cv2.FONT_HERSHEY_SIMPLEX,
                            text_scale, (0, 0, 0), LINE_THICK + 2)
                cv2.putText(image_copy, fps_text, (text_x, fps_y), cv2.FONT_HERSHEY_SIMPLEX,
                            text_scale, (0, 255, 0), LINE_THICK)
        
        return image_copy, detections

class CoordinateTracker:
    """
    坐标跟踪器，用于记录和绘制坐标轨迹
    """
    def __init__(self, image_width=1920, image_height=1080):
        self.image_width = image_width
        self.image_height = image_height
        self.u_coordinates = []  # 存储 u 坐标历史
        self.v_coordinates = []  # 存储 v 坐标历史
        self.frame_numbers = []  # 存储帧号

    def add_coordinates(self, frame_count, detections):
        """
        添加当前帧的坐标信息

        说明：
            调用方只在检测到目标时才调用，因此这里不会写入 (0, 0)；
            未检测到的帧不进入曲线与 CSV，与 UAV_Detect.py 的记录方式一致。
        """
        if not detections:
            return

        # 取第一个检测目标的质心坐标
        self.u_coordinates.append(detections[0][6])
        self.v_coordinates.append(detections[0][7])
        self.frame_numbers.append(frame_count)
    
    def plot_deviations(self, save_path=None, center_u=CENTER_U, center_v=CENTER_V):
        """
        绘制坐标偏差曲线图：u - center_u、v - center_v

        说明：
            偏差以输出画面中心为原点，默认取 OUTPUT_MODE 对应的
            CENTER_U/CENTER_V；当前 128x128 模式下即 u-64、v-64。
        """
        if not self.u_coordinates:
            print("没有坐标数据可绘制")
            return

        du = [u - center_u for u in self.u_coordinates]
        dv = [v - center_v for v in self.v_coordinates]

        # 创建图表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 上下两图共用同一对称量程，便于直接比较 u / v 的抖动幅度
        max_abs = max(max(abs(d) for d in du), max(abs(d) for d in dv), 1)
        limit = max_abs * 1.2

        # u 方向偏差：u - center_u
        ax1.plot(self.frame_numbers, du, 'b-', linewidth=2, label=f'u - {center_u}')
        ax1.axhline(0, color='gray', linestyle='--', linewidth=1)
        ax1.set_xlabel('Frame Number')
        ax1.set_ylabel('u Deviation (pixels)')
        ax1.set_title(f'Target u Deviation Over Time (u - {center_u})')
        ax1.set_ylim(-limit, limit)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # v 方向偏差：v - center_v
        ax2.plot(self.frame_numbers, dv, 'r-', linewidth=2, label=f'v - {center_v}')
        ax2.axhline(0, color='gray', linestyle='--', linewidth=1)
        ax2.set_xlabel('Frame Number')
        ax2.set_ylabel('v Deviation (pixels)')
        ax2.set_title(f'Target v Deviation Over Time (v - {center_v})')
        ax2.set_ylim(-limit, limit)
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"坐标偏差曲线图已保存至：{save_path}")

        # 终端打印偏差统计，方便直接判断脱靶量水平
        count = len(du)
        mean_u = sum(du) / count
        mean_v = sum(dv) / count
        rms_u = (sum(d * d for d in du) / count) ** 0.5
        rms_v = (sum(d * d for d in dv) / count) ** 0.5
        print(f"坐标偏差统计（相对中心 ({center_u}, {center_v})，共 {count} 帧）：")
        print(f"  u - {center_u}：均值 {mean_u:+.2f}px，RMS {rms_u:.2f}px，最大 {max(abs(d) for d in du):.1f}px")
        print(f"  v - {center_v}：均值 {mean_v:+.2f}px，RMS {rms_v:.2f}px，最大 {max(abs(d) for d in dv):.1f}px")

        plt.show()
    
    def save_coordinates_to_file(self, file_path):
        """
        将坐标数据保存到文件
        """
        with open(file_path, 'w') as f:
            f.write("Frame,u_coordinate,v_coordinate\n")
            for frame, u, v in zip(self.frame_numbers, self.u_coordinates, self.v_coordinates):
                f.write(f"{frame},{u},{v}\n")
        print(f"坐标数据已保存至：{file_path}")


def process_video(input_source, output_path=None, brightness_threshold=180, debug=False, max_frames=None):
    """
    处理视频文件或相机实时流并进行白灯检测，增加坐标跟踪功能。

    Args:
        input_source: 视频文件路径或摄像头索引（int）或字符串 'camera'（等价于索引 0）。
        output_path: 可选的输出视频路径。
        brightness_threshold: 亮度阈值 (0-255)。
        debug: 是否打印调试信息。
        max_frames: 最大处理帧数。
    """
    # 支持三种输入来源：
    #  1) 整数 或 'camera' -> 使用 OpenCV 的 VideoCapture
    #  2) 字符串 'sdk' 或 'camera_sdk' -> 使用厂商 SDK（CCD_Track.CameraCapture）
    #  3) 其他字符串 -> 视作视频文件路径
    
    # ! 串口初始化函数调用（ENABLE_SERIAL=False 时跳过，便于单独测试识别定位）
    serial_port = None
    if ENABLE_SERIAL:
        serial_port = initialize_serial_port(port='COM5', baudrate=115200)
    
    # 串口状态检查
    if ENABLE_SERIAL and not serial_port:
        print("✗ 串口初始化失败，请检查 COM5 是否可用（或把 ENABLE_SERIAL 改为 False 单独测试识别定位）")
        return
    if ENABLE_SERIAL and not serial_port.is_open:
        print("✗ 串口 COM5 未成功打开")
        return
    
    if ENABLE_SERIAL:
        print(f"✓ 串口 COM5 初始化成功，波特率={serial_port.baudrate}")
    else:
        print("! 串口通信已关闭（ENABLE_SERIAL = False），仅进行白灯识别定位与显示")

    is_sdk = False
    if isinstance(input_source, str) and input_source.lower() in ('sdk', 'camera_sdk'):
        if CameraCapture is None:
            print("错误：未能导入 SDK CameraCapture 类，请确保 CCD_Track.py 可用。")
            return
        # 使用 SDK 采集
        cam = CameraCapture()
        ret = cam.enum_devices()
        if ret != 0:
            print("错误：枚举 SDK 设备失败")
            return
        ret = cam.open_first_device()
        if ret != 0:
            print("错误：打开 SDK 设备失败")
            return
        cam.set_continuous_mode()
        # 按 OUTPUT_MODE 配置相机：中心 ROI、像素格式、采集帧率、曝光。
        # 配置失败会打印原因并回退，此时仍由软件中心裁剪保证只使用中心区域。
        sdk_roi_ready = cam.apply_stream_config(
            out_width=OUT_WIDTH,
            out_height=OUT_HEIGHT,
            target_fps=SDK_TARGET_FPS,
            pixel_format=SDK_PIXEL_FORMAT,
            exposure_us=SDK_EXPOSURE_US,
            full_width=CAM_FULL_WIDTH,
            full_height=CAM_FULL_HEIGHT,
        )
        try:
            ret = cam.obj_cam_operation.obj_cam.MV_CC_StartGrabbing()
        except Exception as e:
            print(f"错误：无法调用 SDK StartGrabbing: {e}")
            return
        if ret != 0:
            print(f"错误：SDK StartGrabbing 返回错误：{hex(ret) if isinstance(ret,int) else ret}")
            return
        time.sleep(0.1)
        cam.is_grabbing = True
        # 白平衡与帧率只有在采集启动后才会生效或可读
        cam.apply_white_balance(SDK_WB_MODE)
        cam.report_frame_rate(SDK_TARGET_FPS)
        is_sdk = True
        is_camera = True
        cap = cam
    # 统一处理非 SDK 的输入源
    is_camera = False
    if is_sdk:
        pass
    elif isinstance(input_source, int) or (isinstance(input_source, str) and input_source.lower() == 'camera'):
        cam_index = int(input_source) if isinstance(input_source, int) else 0
        is_camera = True
        cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            print(f"错误：无法打开摄像头 (index={cam_index})")
            return
    else:
        # 当作文件路径处理
        video_path = str(input_source)
        try:
            video_path_expanded = str(Path(video_path).expanduser())
        except Exception:
            video_path_expanded = video_path

        abs_path = os.path.abspath(video_path_expanded)
        exists = os.path.exists(abs_path)
        if not exists:
            print(f"错误：视频文件不存在 {video_path}")
            return
        cap = cv2.VideoCapture(abs_path)
        if not cap.isOpened():
            print(f"错误：无法打开视频文件 {abs_path}")
            return
    
    try:
        # 初始化白灯检测器
        detector = WhiteLightDetector(brightness_threshold=brightness_threshold,
                                      min_area=MIN_AREA, max_area=MAX_AREA, debug=debug)
    except Exception as e:
        print(f"初始化检测器失败：{e}")
        return
    
    # 初始化坐标跟踪器（曲线图坐标范围随 OUTPUT_MODE 变化）
    coord_tracker = CoordinateTracker(image_width=OUT_WIDTH, image_height=OUT_HEIGHT)

    # 获取视频/摄像头信息
    fps = 0
    width = 0
    height = 0
    total_frames = -1
    if is_sdk:
        first_frame = cap.get_frame()
        if first_frame is None:
            print("错误：无法从 SDK 获取第一帧")
            try:
                cap.obj_cam_operation.obj_cam.MV_CC_StopGrabbing()
                cap.close_device()
            except Exception:
                pass
            return
        raw_height, raw_width = first_frame.shape[:2]
        first_frame = crop_to_output(first_frame)   # ← 按 OUTPUT_MODE 截取中心区域
        height, width = first_frame.shape[:2]       # ← 自动变为输出尺寸
        print(f"[相机] 首帧亮度：均值 {first_frame.mean():.1f}，最大值 {first_frame.max()}"
              f"（接近 0 说明画面没有进光，例如镜头被遮挡或环境过暗）")
        if not sdk_roi_ready:
            print("       相机无法设置到期望的中心区域，也无法确认它正在输出整帧，程序停止。")
            cap.stop_streaming()
            cap.close_device()
            return
        if (width, height) != (OUT_WIDTH, OUT_HEIGHT):
            print(f"[相机] 错误：相机实际输出 {raw_width}x{raw_height}，无法得到 {OUT_WIDTH}x{OUT_HEIGHT}。")
            print("       请确认 MVS 中的 Width/Height/OffsetX/OffsetY，"
                  "或把 OUTPUT_MODE 改为与相机输出一致的尺寸。")
            print("       程序停止，避免显示视场与坐标范围不一致。")
            cap.stop_streaming()
            cap.close_device()
            return
        total_frames = -1
        sdk_frame_ok = 0
        sdk_frame_fail = 0
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            fps = int(fps) if fps > 0 else 0
        except:
            fps = 0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # 输出尺寸由 OUTPUT_MODE 决定（与 crop_to_output 保持一致）
        width  = min(OUT_WIDTH,  src_w)
        height = min(OUT_HEIGHT, src_h)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_camera else -1

    print("输入源信息:")
    if is_sdk:
        print("  源：相机 SDK 实时流")
        if sdk_roi_ready:
            print(f"  中心区域：由相机 ROI 直接输出或整帧后软件裁剪（相机输出 {raw_width}x{raw_height}）")
        else:
            print(f"  中心区域：未能确定（相机输出 {raw_width}x{raw_height}）")
    elif is_camera:
        print(f"  源：摄像头 (OpenCV)，FPS 属性：{fps}")
        print(f"  中心区域：left={max(0, (src_w - OUT_WIDTH) // 2)}, "
              f"top={max(0, (src_h - OUT_HEIGHT) // 2)}，尺寸={OUT_WIDTH}x{OUT_HEIGHT}")
    else:
        print(f"  源：视频文件，FPS: {fps}，总帧数：{total_frames}，原始分辨率：{src_w}x{src_h}")
        if (src_w, src_h) != (CAM_FULL_WIDTH, CAM_FULL_HEIGHT):
            print(f"  提示：视频分辨率与相机整帧 {CAM_FULL_WIDTH}x{CAM_FULL_HEIGHT} 不同，仍按实际分辨率取中心区域")
        print(f"  中心区域：left={max(0, (src_w - OUT_WIDTH) // 2)}, "
              f"top={max(0, (src_h - OUT_HEIGHT) // 2)}，尺寸={OUT_WIDTH}x{OUT_HEIGHT}")
    # 与 UAV_Detect.py 一致：明确打印当前输出模式对应的坐标取值范围
    print(f"  输出模式：{OUTPUT_MODE}，输出尺寸：{width}x{height}，"
          f"坐标范围：u=0~{OUT_WIDTH - 1}, v=0~{OUT_HEIGHT - 1}")
    
    # 初始化视频写入器（如果指定了输出路径）
    video_writer = None
    if output_path:
        writer_fps = fps if (isinstance(fps, (int, float)) and fps > 0) else 25
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, writer_fps, (width, height))
        print(f"已初始化 VideoWriter: path={output_path}, writer_fps={writer_fps}, size=({width},{height})")
    
    frame_count = 0
    total_detections = 0
    frame_intervals = []  # ← 修改：使用帧间隔时间计算实际帧率
    print("开始处理视频 (线程化推理模式)...")

    # 线程与队列：采集线程 -> 推理线程 -> 主线程显示
    frame_queue = queue.Queue(maxsize=4)
    result_queue = queue.Queue(maxsize=2)
    stop_event = threading.Event()

    def read_frame_loop():
        nonlocal sdk_frame_ok, sdk_frame_fail, frame_count
        # 最近一次成功取帧的时刻，用于判断采集流是否中断
        last_frame_time = time.perf_counter()
        if is_sdk and 'first_frame' in locals() and first_frame is not None:
            try:
                frame_queue.put(first_frame, timeout=0.5)
            except Exception:
                pass

        while not stop_event.is_set():
            try:
                if isinstance(max_frames, int) and max_frames > 0 and frame_count >= max_frames:
                    if debug:
                        print(f"read_frame_loop: 达到 max_frames={max_frames}, 停止读取")
                    stop_event.set()
                    break

                if is_sdk:
                    frame = cap.get_frame()
                    ok = frame is not None
                    if ok:
                        sdk_frame_ok += 1
                        last_frame_time = time.perf_counter()
                        frame = crop_to_output(frame)   # ← 按 OUTPUT_MODE 截取中心区域
                    else:
                        sdk_frame_fail += 1
                        now = time.perf_counter()
                        # 连续一段时间没有出图就尝试重启采集流，避免界面停在最后一帧
                        if now - last_frame_time >= SDK_STREAM_RESTART_SECONDS:
                            print(f"[相机] 已 {now - last_frame_time:.1f}s 未取到帧（累计失败 {sdk_frame_fail} 次），"
                                  f"尝试重启采集流")
                            if cap.restart_streaming() == 0:
                                print("[相机] 采集流已重启")
                            else:
                                print(f"[相机] 采集流重启失败：返回码 {hex(cap.last_error) if cap.last_error else '未知'}")
                                time.sleep(0.5)
                            last_frame_time = time.perf_counter()
                        time.sleep(0.005)
                        continue
                else:
                    ret, frame = cap.read()
                    ok = ret and (frame is not None)
                    if not ok:
                        stop_event.set()
                        break
                    frame = crop_to_output(frame)       # ← 按 OUTPUT_MODE 截取中心区域

                try:
                    frame_queue.put(frame, timeout=0.2)
                except queue.Full:
                    pass
            except Exception:
                time.sleep(0.01)

    def infer_loop():
        nonlocal frame_count, total_detections
        last_frame_time = time.perf_counter()  # 上一帧完成时刻，用于统计实际帧间隔
        fps_stamps = deque()                   # 最近 1 秒内完成推理的时刻，用于滑动平均帧率
        
        while not stop_event.is_set():
            try:
                frame = frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            frame_count += 1
            
            # 计算帧间隔时间（实际帧率），并以聚合方式同步到退出统计
            current_time = time.perf_counter()
            frame_interval = current_time - last_frame_time
            last_frame_time = current_time
            if frame_interval > 0:
                frame_intervals.append(frame_interval)
                _FRAME_STATS["frames"] += 1
                _FRAME_STATS["total_interval"] += frame_interval
            
            start_time = time.perf_counter()
            try:
                detections = detector.detect(frame)
            except Exception as e:
                if debug:
                    print(f"推理错误：{e}")
                detections = []

            total_detections += len(detections)
            processing_time = time.perf_counter() - start_time

            # 滑动窗口帧率：统计最近 1 秒内完成的帧数，显示值稳定不跳动
            fps_stamps.append(current_time)
            while len(fps_stamps) > 1 and current_time - fps_stamps[0] > 1.0:
                fps_stamps.popleft()
            current_fps = 0.0
            if len(fps_stamps) > 1:
                current_fps = (len(fps_stamps) - 1) / (fps_stamps[-1] - fps_stamps[0])

            frame_info = {'frame_count': frame_count, 'fps': current_fps}
            try:
                result_frame, detections_with_coords = detector.draw_detections(frame, detections, frame_info=frame_info)
            except Exception as e:
                if debug:
                    print(f"绘制检测错误：{e}")
                result_frame = frame.copy()
                detections_with_coords = []

            # 记录坐标
            if detections_with_coords:
                coord_tracker.add_coordinates(frame_count, detections_with_coords)

            # ! 调用串口发送函数，发送目标坐标（u，v），及控制字 control
            # 只有检测到目标时才发送；未检测到目标则不发送（与 UAV_Detect.py 一致）
            if serial_port and serial_port.is_open and len(detections_with_coords) > 0:
                # 提取第一个目标的中心坐标
                center_u = detections_with_coords[0][6]  # u 坐标
                center_v = detections_with_coords[0][7]  # v 坐标

                # 发送坐标数据，控制字设为 1
                sci_write(serial_port, center_u, center_v, 1)

            # 只保留最新结果：显示跟不上时丢弃旧结果，避免反压阻塞推理线程
            result = (result_frame, detections_with_coords, processing_time)
            try:
                result_queue.put_nowait(result)
            except queue.Full:
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    result_queue.put_nowait(result)
                except queue.Full:
                    pass

            # 处理完当前帧后再判断是否达到最大帧数，保证实际处理帧数与 max_frames 一致
            if isinstance(max_frames, int) and max_frames > 0 and frame_count >= max_frames:
                if debug:
                    print(f"infer_loop: 达到最大帧数 {max_frames}，停止采集")
                stop_event.set()
                break

    # 启动线程
    clock_start = time.perf_counter()
    reader_thread = threading.Thread(target=read_frame_loop, daemon=True)
    infer_thread = threading.Thread(target=infer_loop, daemon=True)
    reader_thread.start()
    infer_thread.start()

    # 显示窗口：按输出模式整倍放大，并保持宽高比（放大不改变坐标与保存的视频尺寸）
    window_name = 'White Light Detection'
    if SHOW_WINDOW:
        create_zoom_window(window_name, width, height, DISPLAY_ZOOM)

    last_result = None
    last_result_time = time.perf_counter()
    interrupted = False
    try:
        while not stop_event.is_set():
            received = False
            try:
                last_result = result_queue.get(timeout=0.2)
                received = True
                last_result_time = time.perf_counter()
            except queue.Empty:
                # 长时间没有新结果时给出可见提示，避免界面停在最后一帧却看不出原因
                silent = time.perf_counter() - last_result_time
                if silent >= STALL_WARNING_SECONDS:
                    print(f"[显示] 已 {silent:.0f}s 没有新的检测结果（处理帧号停在 {frame_count}），"
                          f"程序仍在运行，请查看上方相机日志")
                    last_result_time = time.perf_counter()

            if SHOW_WINDOW:
                if last_result is not None:
                    cv2.imshow(window_name, last_result[0])
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    stop_event.set()
                    break
            else:
                time.sleep(0.001)

            # 只在拿到新结果时写视频，避免同一帧被重复写入
            if video_writer and received and last_result is not None:
                video_writer.write(last_result[0])

            if isinstance(max_frames, int) and max_frames > 0 and frame_count >= max_frames:
                if debug:
                    print(f"主循环检测到已处理帧数 {frame_count} >= max_frames {max_frames}, 退出")
                stop_event.set()
                break

    except KeyboardInterrupt:
        # 手动 Ctrl+C 停止：不向外抛出异常，继续走后面的资源释放与数据保存流程
        interrupted = True
        print("\n收到 Ctrl+C，正在停止采集并保存数据...")
    finally:
        stop_event.set()
        reader_thread.join(timeout=1)
        infer_thread.join(timeout=1)
        clock_elapsed = time.perf_counter() - clock_start
        
        #! 串口关闭
        if serial_port:
            try:
                serial_port.close()
                print("串口连接已关闭")
            except Exception as e:
                print(f"关闭串口时出错：{e}")
        
        # 使用帧间隔时间计算实际帧率。
        # Led 检测本身只有零点几毫秒，用纯推理耗时会得到失真的上千 FPS，
        # 因此保留帧间隔口径，反映包含采集与排队的真实吞吐。
        if frame_intervals:
            total_time = sum(frame_intervals)
            avg_frame_interval = total_time / len(frame_intervals)
            actual_fps = 1.0 / avg_frame_interval if avg_frame_interval > 0 else 0
            min_frame_interval = min(frame_intervals)
            max_frame_interval = max(frame_intervals)
            min_fps = 1.0 / max_frame_interval if max_frame_interval > 0 else 0
            max_fps = 1.0 / min_frame_interval if min_frame_interval > 0 else 0

            print(f"\n处理性能统计:")
            print(f"  总处理帧数: {frame_count}")
            print(f"  总处理时间: {total_time:.2f}s")
            print(f"  平均帧间隔: {avg_frame_interval*1000:.2f}ms")
            print(f"  最小帧间隔: {min_frame_interval*1000:.2f}ms (对应最高帧率 {max_fps:.2f} FPS)")
            print(f"  最大帧间隔: {max_frame_interval*1000:.2f}ms (对应最低帧率 {min_fps:.2f} FPS)")
            print(f"  平均帧率: {actual_fps:.2f} FPS")
            print(f"  端到端帧率: {frame_count / clock_elapsed:.2f} FPS"
                  f"（{frame_count} 帧 / {clock_elapsed:.2f}s，含采集与显示）")
        else:
            print(f"\n未处理任何帧，总耗时 {clock_elapsed:.2f}s")

    # 释放资源
    if is_sdk:
        try:
            # 必须直接停止底层采集，否则相机会保持出图状态，下次启动可能取不到帧
            stop_ret = cap.stop_streaming()
            if stop_ret != 0:
                print(f"[相机] 停止采集返回码: {hex(stop_ret)}")
            cap.close_device()
        except Exception as e:
            print(f"[相机] 释放相机时出错: {e}")
    else:
        cap.release()
    if video_writer:
        video_writer.release()
    cv2.destroyAllWindows()
    
    if interrupted:
        print(f"已手动停止！共处理 {frame_count} 帧，检测到 {total_detections} 个目标")
    else:
        print(f"视频处理完成！总共处理 {frame_count} 帧，检测到 {total_detections} 个目标")
    if output_path:
        print(f"结果视频已保存至：{output_path}")
    
    # 保存坐标数据与坐标偏差图（u-CENTER_U、v-CENTER_V，当前 128x128 模式即 u-64、v-64）
    # 统一保存到 D:\Bit study\Visual\CCD_Detect\result\circle
    # 手动 Ctrl+C 停止时也会走到这里，同样自动保存
    if coord_tracker.u_coordinates:
        result_dir = RESULT_DIR
        result_dir.mkdir(parents=True, exist_ok=True)
        # 与 UAV_Detect.py 一致用时间戳命名，多次运行不会覆盖历史结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 先写 CSV 再画图：plot_deviations 末尾的 plt.show() 会阻塞到窗口关闭，
        # 把 CSV 放前面可避免窗口未关时被 Ctrl+C 导致数据没写成
        coord_tracker.save_coordinates_to_file(str(result_dir / f"Data-{timestamp}.csv"))
        coord_tracker.plot_deviations(str(result_dir / f"Data-{timestamp}.png"))
        print(f"结果已保存至：{result_dir}")
    else:
        print("没有检测到目标，无法生成坐标数据与偏差图")
    if interrupted:
        print("（本次为 Ctrl+C 手动停止，已保存中断前采集到的数据）")


def main():
    """
    主函数
    """
    # 输入源设置
    input_source ='SDK'  # SDK 使用内置摄像头，或 'camera', 或 视频文件路径   'SDK'为相机实时采集 0 为电脑摄像头
    # input_source = r"D:\Bit study\Visual\CCD_Detect\videos\UAV_50mm.avi"  # 视频文件路径
    # output_path = r"D:\Bit study\Visual\CCD_Detect\videos\graduation\shiiyan3.mp4"   # None 表示不保存输出视频
    output_path = None   # None 表示不保存输出视频
    
    # 白灯检测参数
    brightness_threshold = 100  # 亮度阈值 (0-255)，越高检测越严格
    
    # 最大处理帧数
    max_frames = None
    
    print(f"运行设置：input_source={input_source}, OUTPUT_MODE={OUTPUT_MODE} "
          f"(输出 {OUT_WIDTH}x{OUT_HEIGHT}, 中心=({CENTER_U},{CENTER_V})), "
          f"brightness_threshold={brightness_threshold}, max_frames={max_frames}")
    print("=" * 60)

    # 处理输入源
    try:
        process_video(
            input_source=input_source,
            output_path=output_path,
            brightness_threshold=brightness_threshold,
            debug=False,  # 关闭调试模式
            max_frames=max_frames,
        )
    except KeyboardInterrupt:
        # 在绘图窗口等位置被 Ctrl+C 打断时的兜底，避免打印异常堆栈
        print("\n程序已手动中断。")


if __name__ == "__main__":
    main()



