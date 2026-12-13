# -*- coding: utf-8 -*-
import sys
import os
from pathlib import Path
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
from collections import deque

from CamOperation_class import CameraOperation
from MvCameraControl_class import *
from MvErrorDefine_const import *
from CameraParams_header import *

# 工程根目录（本脚本位于 Detect/Camera 子目录中，模型等路径统一以此为基准）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
os.chdir(PROJECT_ROOT)

# 常用像素格式的数值与可读名称对照，仅用于日志打印，
# 便于在真机上确认相机实际输出的格式是否符合预期。
PIXEL_TYPE_NAMES = {
    PixelType_Gvsp_Mono8: "Mono8",
    PixelType_Gvsp_BayerRG8: "BayerRG8",
    PixelType_Gvsp_BayerGR8: "BayerGR8",
    PixelType_Gvsp_BayerGB8: "BayerGB8",
    PixelType_Gvsp_BayerBG8: "BayerBG8",
    PixelType_Gvsp_RGB8_Packed: "RGB8",
    PixelType_Gvsp_BGR8_Packed: "BGR8",
    PixelType_Gvsp_YUV422_Packed: "YUV422",
    PixelType_Gvsp_YUV422_YUYV_Packed: "YUV422_YUYV",
}

# 允许通过名称设置的像素格式，键为可读名称，值为 SDK 枚举值。
PIXEL_FORMAT_VALUES = {
    "BGR8": PixelType_Gvsp_BGR8_Packed,
    "RGB8": PixelType_Gvsp_RGB8_Packed,
    "YUV422": PixelType_Gvsp_YUV422_Packed,
    "YUV422_YUYV": PixelType_Gvsp_YUV422_YUYV_Packed,
}


def pixel_type_name(pixel_type):
    """
    把 SDK 像素格式枚举值转成可读名称。

    参数:
        pixel_type (int): SDK 返回的像素格式枚举值。

    返回:
        str: 可读名称；未收录的格式返回十六进制字符串。
    """
    return PIXEL_TYPE_NAMES.get(pixel_type, f"0x{int(pixel_type):08X}")


class YOLOv8_Detector:
    """
    使用OpenCV DNN模块加载YOLOv8模型进行目标检测
    """

    def __init__(self, model_path, conf_threshold=0.25, iou_threshold=0.45, debug=False):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.debug = debug

        try:
            self.net = cv2.dnn.readNetFromONNX(model_path)
            print(f"模型加载成功: {model_path}")
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise e

        self.input_size = 640

    def preprocess(self, image):
        self.orig_height, self.orig_width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image,
            1/255.0,
            (self.input_size, self.input_size),
            swapRB=True,
            crop=False
        )
        return blob

    def postprocess(self, outputs):
        try:
            if isinstance(outputs, list):
                predictions = np.squeeze(outputs[0])
            else:
                predictions = np.squeeze(outputs)

            if predictions.size == 0:
                if self.debug:
                    print("警告: 模型输出为空")
                return []

            if predictions.shape[0] < predictions.shape[1]:
                predictions = predictions.T

            boxes = predictions[:, :4]
            confidences = predictions[:, 4]

            indices = np.where(confidences > self.conf_threshold)[0]
            if len(indices) == 0:
                if self.debug:
                    print("没有检测到满足置信度阈值的目标")
                return []

            valid_boxes = []
            valid_confidences = []

            for i in indices:
                if i >= len(boxes):
                    continue
                x, y, w, h = boxes[i]
                x1 = (x - w / 2) / self.input_size * self.orig_width
                y1 = (y - h / 2) / self.input_size * self.orig_height
                width = w / self.input_size * self.orig_width
                height = h / self.input_size * self.orig_height
                x1, y1, x2, y2 = int(x1), int(y1), int(x1 + width), int(y1 + height)
                if x2 > x1 and y2 > y1:
                    valid_boxes.append([x1, y1, x2, y2])
                    valid_confidences.append(float(confidences[i]))

            if len(valid_boxes) == 0:
                if self.debug:
                    print("没有有效的边界框")
                return []

            # NMS
            boxes_array = np.array(valid_boxes, dtype=np.float32)
            scores_array = np.array(valid_confidences, dtype=np.float32)
            boxes_for_nms = [[x1, y1, x2-x1, y2-y1] for x1, y1, x2, y2 in valid_boxes]
            indices_nms = cv2.dnn.NMSBoxes(boxes_for_nms, scores_array.tolist(), self.conf_threshold, self.iou_threshold)

            if indices_nms is not None and len(indices_nms) > 0:
                detections = []
                for i in indices_nms:
                    idx = int(i) if not isinstance(i, (list, np.ndarray)) else int(i[0])
                    if 0 <= idx < len(valid_boxes):
                        x1, y1, x2, y2 = valid_boxes[idx]
                        confidence = valid_confidences[idx]
                        detections.append((int(x1), int(y1), int(x2), int(y2), float(confidence), 0))
                return detections

            # 若NMS失败，返回所有检测框
            return [(int(x1), int(y1), int(x2), int(y2), float(confidence), 0) for x1, y1, x2, y2, confidence in zip(*valid_boxes, valid_confidences)]
        except Exception as e:
            if self.debug:
                print(f"后处理错误: {e}")
            return []

    def detect(self, image):
        try:
            if self.debug:
                print(f"输入图像形状: {image.shape}")
            blob = self.preprocess(image)
            self.net.setInput(blob)
            outputs = self.net.forward()
            if self.debug:
                print(f"模型输出形状: {outputs.shape}")
            detections = self.postprocess(outputs)
            if self.debug:
                print(f"检测到的目标数量: {len(detections)}")
            return detections
        except Exception as e:
            if self.debug:
                print(f"检测错误: {e}")
            return []

    def draw_detections(self, image, detections, class_names=None, frame_info=None):
        image_copy = image.copy()
        for i, (x1, y1, x2, y2, confidence, class_id) in enumerate(detections):
            center_u = (x1 + x2) // 2
            center_v = (y1 + y2) // 2
            cv2.rectangle(image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(image_copy, (center_u, center_v), 5, (0, 0, 255), -1)
            label = f"Target: {confidence:.2f}"
            coord_text = f"({center_u}, {center_v})"
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image_copy, (x1, y1 - text_height - baseline - 20), (x1 + text_width, y1), (0, 255, 0), -1)
            cv2.putText(image_copy, label, (x1, y1 - baseline - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(image_copy, coord_text, (x1, y1 - baseline + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if frame_info:
            info_text = f"Frame: {frame_info['frame_count']}, Detections: {len(detections)}"
            cv2.putText(image_copy, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return image_copy, [(x1, y1, x2, y2, conf, cls_id, (x1+x2)//2, (y1+y2)//2) for x1, y1, x2, y2, conf, cls_id in detections]


class CoordinateTracker:
    def __init__(self, max_points=1000):
        self.u_coordinates = deque(maxlen=max_points)
        self.v_coordinates = deque(maxlen=max_points)
        self.frame_numbers = deque(maxlen=max_points)
        self.timestamps = deque(maxlen=max_points)

    def add_coordinates(self, frame_count, timestamp, detections):
        if detections:
            center_u = detections[0][6]
            center_v = detections[0][7]
            self.u_coordinates.append(center_u)
            self.v_coordinates.append(center_v)
            self.frame_numbers.append(frame_count)
            self.timestamps.append(timestamp)

    def plot_coordinates(self, save_path=None):
        if not self.u_coordinates:
            print("没有坐标数据可绘制")
            return
        frames = np.array(self.frame_numbers)
        u_coords = np.array(self.u_coordinates)
        v_coords = np.array(self.v_coordinates)
        timestamps = np.array(self.timestamps)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        ax1.plot(frames, u_coords, 'b-', linewidth=2, label='u coordinate')
        ax1.set_xlabel('Frame Number')
        ax1.set_ylabel('u Coordinate (pixels)')
        ax1.set_title('Target u Coordinate Over Time')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax2.plot(frames, v_coords, 'r-', linewidth=2, label='v coordinate')
        ax2.set_xlabel('Frame Number')
        ax2.set_ylabel('v Coordinate (pixels)')
        ax2.set_title('Target v Coordinate Over Time')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"坐标曲线图已保存至: {save_path}")
        plt.show()

    def save_coordinates_to_file(self, file_path):
        with open(file_path, 'w') as f:
            f.write("Frame,Time,u_coordinate,v_coordinate\n")
            for frame, timestamp, u, v in zip(self.frame_numbers, self.timestamps, self.u_coordinates, self.v_coordinates):
                f.write(f"{frame},{timestamp:.6f},{u},{v}\n")
        print(f"坐标数据已保存至: {file_path}")


class CameraCapture:
    def __init__(self):
        self.deviceList = MV_CC_DEVICE_INFO_LIST()
        self.cam = MvCamera()
        self.obj_cam_operation = None
        self.is_open = False
        self.is_grabbing = False
        # 像素格式转换用的复用缓冲区：避免每帧重新分配内存，
        # 也避免每帧重复打印同一条转换失败信息。
        self.convert_buffer = None
        self.convert_buffer_view = None
        self.convert_failed_reported = False

        # 最近一次取帧的错误码，0 表示上次取帧成功；供上层做节流日志与自恢复判断
        self.last_error = 0
        self.error_reported = False
    def enum_devices(self):
        self.deviceList = MV_CC_DEVICE_INFO_LIST()
        n_layer_type = (MV_GIGE_DEVICE | MV_USB_DEVICE)
        ret = MvCamera.MV_CC_EnumDevices(n_layer_type, self.deviceList)
        # 增加诊断输出，便于定位枚举失败的原因
        try:
            print(f"MV_CC_EnumDevices 返回码: {ret}")
        except Exception:
            pass
        if ret != 0:
            try:
                print(f"枚举设备失败! 错误码: {hex(ret) if isinstance(ret,int) else ret}")
            except Exception:
                print(f"枚举设备失败! 返回码: {ret}")
            return ret
        # 当调用成功但未找到设备时，打印更明确的诊断信息
        try:
            devnum = getattr(self.deviceList, 'nDeviceNum', None)
        except Exception:
            devnum = None
        if not devnum:
            print("未找到设备 (deviceList.nDeviceNum == 0)。请检查：\n  - 相机是否已连接和供电\n  - USB/GIGE 连接是否正确\  - 驱动/SDK 是否安装并配置正确")
            # 也打印设备列表结构以便调试
            try:
                print(f"deviceList 内容: nDeviceNum={self.deviceList.nDeviceNum}")
            except Exception:
                pass
            return -1
        print(f"找到 {devnum} 个设备!")
        return 0

    def open_first_device(self):
        if self.deviceList.nDeviceNum <= 0:
            print("没有可使用的设备")
            return -1
        self.obj_cam_operation = CameraOperation(self.cam, self.deviceList, 0)
        ret = self.obj_cam_operation.Open_device()
        if ret != 0:
            print(f"打开设备失败，错误码: {hex(ret)}")
            return ret
        self.is_open = True
        print("设备已打开")
        return 0

    def set_continuous_mode(self):
        if not self.obj_cam_operation:
            return -1
        ret = self.obj_cam_operation.Set_trigger_mode(False)
        if ret != 0:
            print(f"设置连续模式失败，错误码: {hex(ret)}")
            return ret
        print("已设置为连续采集模式")
        return 0

    def start_grabbing(self, hwnd=None):
        if not self.obj_cam_operation or not self.is_open:
            return -1
        ret = self.obj_cam_operation.Start_grabbing(hwnd)
        if ret != 0:
            print(f"开始采集失败，错误码: {hex(ret)}")
            return ret
        self.is_grabbing = True
        print("开始图像采集")
        return 0

    def stop_grabbing(self):
        if not self.obj_cam_operation or not self.is_grabbing:
            return 0
        try:
            ret = self.obj_cam_operation.Stop_grabbing()
            if ret != 0:
                print(f"停止采集失败，错误码: {hex(ret)}")
                return ret
            self.is_grabbing = False
            print("已停止图像采集")
            return 0
        except Exception as e:
            print(f"停止采集时发生异常: {e}")
            self.is_grabbing = False
            return -1

    def close_device(self):
        if not self.obj_cam_operation:
            return 0
        # 关闭前必须先停止采集：相机带着采集状态被关闭时，下一次打开后宽度/高度等节点
        # 可能拒绝写入（返回 MV_E_PARAMETER），表现为配置不生效、视场与设置不一致。
        if self.is_grabbing:
            self.stop_streaming()
        try:
            self.obj_cam_operation.Close_device()
            print("设备已关闭")
        except Exception as e:
            print(f"关闭设备时发生异常: {e}")
            return -1
        self.is_open = False
        self.is_grabbing = False
        return 0

    def reopen_device(self):
        """
        关闭并重新打开相机，用于清除相机节点的异常状态。

        返回:
            int: 0 表示重新打开并设置为连续采集成功，其余为失败。

        说明:
            相机偶尔会进入“接受任何参数写入都返回错误”的状态，此时重新打开设备是
            最直接有效的恢复手段。重新打开后需要重新设置触发模式，因此这里一并完成。
        """
        print("[相机] 重新打开设备 ...")
        try:
            self.stop_streaming()
            self.close_device()
        except Exception as exc:
            print(f"[相机] 关闭设备时出错：{exc}")
        if self.enum_devices() != 0:
            return -1
        if self.open_first_device() != 0:
            return -1
        return self.set_continuous_mode()

    def _sdk_camera(self):
        """
        取出底层 SDK 相机对象。

        返回:
            MvCamera | None: 相机已打开时返回底层对象，否则返回 None。
        """
        if not self.obj_cam_operation:
            return None
        return self.obj_cam_operation.obj_cam

    def _check(self, action, ret, detail=""):
        """
        检查一次 SDK 调用的返回码，失败时打印错误，使问题可见。

        参数:
            action (str): 本次操作的中文描述，用于日志。
            ret (int): SDK 返回码，0 表示成功。
            detail (str): 附加说明，例如期望值。

        返回:
            bool: 是否成功。
        """
        if ret == 0:
            return True
        code = hex(ret) if isinstance(ret, int) else ret
        print(f"[相机] {action} 失败：返回码 {code}{detail}")
        return False

    def get_int_node(self, key, default=None):
        """
        读取相机整数型节点（如 Width、Height、OffsetX、WidthMax）。

        参数:
            key (str): 节点名称。
            default: 读取失败时的返回值。

        返回:
            int | None: 节点当前值。
        """
        cam = self._sdk_camera()
        if cam is None:
            return default
        st_value = MVCC_INTVALUE()
        if cam.MV_CC_GetIntValue(key, st_value) != 0:
            return default
        return int(st_value.nCurValue)

    def get_float_node(self, key, default=None):
        """
        读取相机浮点型节点（如 ExposureTime、AcquisitionFrameRate）。

        参数:
            key (str): 节点名称。
            default: 读取失败时的返回值。

        返回:
            float | None: 节点当前值。
        """
        cam = self._sdk_camera()
        if cam is None:
            return default
        st_value = MVCC_FLOATVALUE()
        if cam.MV_CC_GetFloatValue(key, st_value) != 0:
            return default
        return float(st_value.fCurValue)

    def get_enum_node(self, key, default=None):
        """
        读取相机枚举型节点（如 PixelFormat、BalanceWhiteAuto）。

        参数:
            key (str): 节点名称。
            default: 读取失败时的返回值。

        返回:
            int | None: 枚举当前值。
        """
        cam = self._sdk_camera()
        if cam is None:
            return default
        st_value = MVCC_ENUMVALUE()
        if cam.MV_CC_GetEnumValue(key, st_value) != 0:
            return default
        return int(st_value.nCurValue)

    def report_pixel_format(self):
        """
        打印相机当前的像素格式，便于确认画面颜色异常是否由格式引起。

        返回:
            int | None: 当前像素格式枚举值。
        """
        current = self.get_enum_node("PixelFormat")
        if current is None:
            print("[相机] 读取像素格式失败")
        else:
            print(f"[相机] 当前像素格式：{pixel_type_name(current)}（0x{current:08X}）")
        return current

    def set_pixel_format(self, name):
        """
        设置相机输出像素格式。

        参数:
            name (str | None): 目标格式名称，取值见 PIXEL_FORMAT_VALUES；None 或 'keep' 表示不修改。

        返回:
            bool: 是否设置成功。设置失败时会打印原因并保留相机原有格式。

        说明:
            优先让相机直接输出 BGR8，颜色由相机自身完成处理，程序无需再做格式转换；
            若相机不支持该格式，则保留原格式，由 get_frame 中的 SDK 转换兜底。
        """
        cam = self._sdk_camera()
        if cam is None or not name or name == "keep":
            self.report_pixel_format()
            return False
        if name not in PIXEL_FORMAT_VALUES:
            print(f"[相机] 不支持的像素格式名称：{name}，可用：{list(PIXEL_FORMAT_VALUES)}")
            self.report_pixel_format()
            return False
        ret = cam.MV_CC_SetEnumValue("PixelFormat", PIXEL_FORMAT_VALUES[name])
        if not self._check(f"设置像素格式 {name}", ret):
            print("[相机] 将保留相机原有像素格式，由 get_frame 内的 SDK 转换处理")
            self.report_pixel_format()
            return False
        print(f"[相机] 像素格式已设置为 {name}")
        self.report_pixel_format()
        return True

    def _write_roi(self, width, height, offset_x, offset_y):
        """
        写入相机的宽度、高度与偏移。

        参数:
            width (int): 目标宽度（像素）。
            height (int): 目标高度（像素）。
            offset_x (int): 目标水平偏移（像素）。
            offset_y (int): 目标垂直偏移（像素）。

        返回:
            bool: 所有写入是否全部成功。

        说明:
            偏移必须先清零再写宽高，否则大多数相机不允许把宽高改大；
            宽高写完之后才能写回目标偏移。
        """
        cam = self._sdk_camera()
        if cam is None:
            return False
        ok = self._check("设置 OffsetX=0", cam.MV_CC_SetIntValue("OffsetX", 0))
        ok = self._check("设置 OffsetY=0", cam.MV_CC_SetIntValue("OffsetY", 0)) and ok
        ok = self._check(f"设置 Width={width}", cam.MV_CC_SetIntValue("Width", width)) and ok
        ok = self._check(f"设置 Height={height}", cam.MV_CC_SetIntValue("Height", height)) and ok
        if ok and (offset_x or offset_y):
            ok = self._check(f"设置 OffsetX={offset_x}", cam.MV_CC_SetIntValue("OffsetX", offset_x)) and ok
            ok = self._check(f"设置 OffsetY={offset_y}", cam.MV_CC_SetIntValue("OffsetY", offset_y)) and ok
        return ok

    def _write_and_verify(self, width, height, offset_x, offset_y):
        """
        写入 ROI 并回读校验。

        参数:
            width (int): 目标宽度（像素）。
            height (int): 目标高度（像素）。
            offset_x (int): 目标水平偏移（像素）。
            offset_y (int): 目标垂直偏移（像素）。

        返回:
            bool: 回读的四项是否与期望一致。

        说明:
            以回读结果为准，不只看写入返回码：相机某些节点在“值本来就正确”时
            也会返回参数错误，此时配置实际已经生效。
        """
        self._write_roi(width, height, offset_x, offset_y)
        actual = (self.get_int_node("Width"), self.get_int_node("Height"),
                  self.get_int_node("OffsetX"), self.get_int_node("OffsetY"))
        expected = (width, height, offset_x, offset_y)
        if actual == expected:
            print(f"[相机] 相机 ROI：Width={width}, Height={height}, OffsetX={offset_x}, OffsetY={offset_y}")
            return True
        print(f"[相机] ROI 回读不一致：期望 {expected}，实际 {actual}")
        return False

    def apply_stream_config(self, out_width, out_height, target_fps=None, pixel_format=None,
                            exposure_us=None, full_width=640, full_height=480):
        """
        按输出模式配置相机的中心 ROI、采集帧率与曝光。

        参数:
            out_width (int): 期望输出的宽度（像素），即裁剪后的宽度。
            out_height (int): 期望输出的高度（像素）。
            target_fps (float | None): 目标采集帧率；None 表示不改动。
            pixel_format (str | None): 目标像素格式名称；None 或 'keep' 表示不改动。
            exposure_us (float | None): 固定曝光时间（微秒）；None 表示不改动。
            full_width (int): 相机整帧宽度基准值，读取不到 WidthMax 时使用。
            full_height (int): 相机整帧高度基准值，读取不到 HeightMax 时使用。

        返回:
            bool: 相机是否确实输出期望的中心区域。返回 False 时调用方应依赖软件中心裁剪。

        说明:
            相机整帧宽高记为 $W_\text{max}$、$H_\text{max}$，输出宽高记为 $W_\text{out}$、$H_\text{out}$，
            中心 ROI 的偏移为
            $$x_0=\\left\\lfloor (W_\\text{max}-W_\\text{out})/2 \\right\\rfloor,\\quad
              y_0=\\left\\lfloor (H_\\text{max}-H_\\text{out})/2 \\right\\rfloor .$$
            写入后必须回读校验：只要有一项与期望不符，就恢复整帧输出并打印原因，
            由主程序的软件中心裁剪兜底，避免出现“以为在用中心区域、实际用了左上角”的情况。

        副作用:
            修改相机 ROI、像素格式、采集帧率与曝光；不会启动采集。
        """
        cam = self._sdk_camera()
        if cam is None:
            print("[相机] 设备未打开，无法配置采集参数")
            return False

        print("---- 相机采集参数配置 ----")
        self.set_pixel_format(pixel_format)

        width_max = self.get_int_node("WidthMax", full_width) or full_width
        height_max = self.get_int_node("HeightMax", full_height) or full_height
        offset_x = max(0, (width_max - out_width) // 2)
        offset_y = max(0, (height_max - out_height) // 2)

        # 依次尝试：直接写目标区域 -> 先扩到整帧再写 -> 重新打开设备后再写。
        # 相机的宽度/高度节点偶尔会瞬时拒绝写入，短时间内重试几次通常就能成功。
        roi_ready = False
        for attempt in range(1, 4):
            if attempt > 1:
                time.sleep(0.15)
                print(f"[相机] 第 {attempt} 次尝试设置中心区域")
            roi_ready = self._write_and_verify(out_width, out_height, offset_x, offset_y)
            if roi_ready:
                break
            self._write_roi(width_max, height_max, 0, 0)
            roi_ready = self._write_and_verify(out_width, out_height, offset_x, offset_y)
            if roi_ready:
                break

        if not roi_ready:
            print("[相机] 仍不接受目标区域，尝试重新打开设备后重试")
            if self.reopen_device() == 0:
                # 重新打开后底层相机对象已被替换，必须重新取句柄与尺寸上限
                cam = self._sdk_camera()
                width_max = self.get_int_node("WidthMax", full_width) or full_width
                height_max = self.get_int_node("HeightMax", full_height) or full_height
                offset_x = max(0, (width_max - out_width) // 2)
                offset_y = max(0, (height_max - out_height) // 2)
                roi_ready = self._write_and_verify(out_width, out_height, offset_x, offset_y)
            else:
                print("[相机] 重新打开设备失败")

        # 以回读结果判定：只有“正好是期望区域”或“整帧输出（可软件取中心）”两种情况可以继续
        cam = self._sdk_camera()
        expected = (out_width, out_height, offset_x, offset_y)
        full_roi = (width_max, height_max, 0, 0)
        actual = (self.get_int_node("Width"), self.get_int_node("Height"),
                  self.get_int_node("OffsetX"), self.get_int_node("OffsetY"))
        if actual == expected:
            print(f"[相机] 中心区域已生效（整帧 {width_max}x{height_max} 内偏移 {offset_x},{offset_y}）")
            roi_ready = True
        elif actual == full_roi:
            print(f"[相机] 相机输出整帧 {width_max}x{height_max}，改由软件取中心区域")
            roi_ready = True
        else:
            print(f"[相机] 错误：相机当前 ROI 为 {actual}，既不是期望的 {expected}，也不是整帧 {full_roi}")
            print("[相机] 无法确定画面实际的取景区域，主程序会停止，避免视场与坐标不一致")
            roi_ready = False

        if cam is None:
            print("[相机] 相机句柄无效，无法继续配置采集参数")
            return False

        if target_fps:
            if self._check("开启采集帧率上限", cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)):
                self._check(f"设置 AcquisitionFrameRate={target_fps}",
                            cam.MV_CC_SetFloatValue("AcquisitionFrameRate", float(target_fps)))
                current = self.get_float_node("AcquisitionFrameRate")
                if current is not None:
                    print(f"[相机] 采集帧率上限：{current:.2f} FPS（目标 {target_fps} FPS）")

        if exposure_us:
            # 固定曝光：自动曝光会把曝光时间拉长，从而压低实际帧率
            self._check("关闭自动曝光", cam.MV_CC_SetEnumValue("ExposureAuto", 0))
            self._check(f"设置 ExposureTime={exposure_us}us",
                        cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us)))
            current_exposure = self.get_float_node("ExposureTime")
            if current_exposure is not None:
                print(f"[相机] 曝光时间：{current_exposure:.2f} us")

        return roi_ready

    def report_frame_rate(self, target_fps=None):
        """
        打印相机实际达到的采集帧率，并在低于目标时给出提示。

        参数:
            target_fps (float | None): 目标帧率，用于比较。

        返回:
            float | None: 实际帧率；相机未提供该节点时返回 None。

        说明:
            实际帧率由曝光时间与带宽共同决定。若明显低于目标，通常是曝光时间过长，
            或是 USB 带宽不足（整帧输出比中心 ROI 输出占用更多带宽）。
        """
        actual = self.get_float_node("ResultingFrameRate")
        if actual is None:
            print("[相机] 无法读取实际采集帧率（该型号未提供 ResultingFrameRate 节点）")
            return None
        print(f"[相机] 实际采集帧率：{actual:.2f} FPS")
        if target_fps and actual < target_fps * 0.95:
            print(f"[相机] 提示：实际帧率 {actual:.2f} FPS 低于目标 {target_fps} FPS，"
                  f"通常是曝光时间过长或带宽不足；可减小曝光时间或改用更小的中心 ROI")
        return actual

    def apply_white_balance(self, mode="keep", settle_s=0.4):
        """
        按需执行一次白平衡，并打印当前白平衡比例。

        参数:
            mode (str): 'keep' 保持相机现有设置；'once' 自动计算一次后固定；'continuous' 持续自动。
            settle_s (float): 等待相机收敛的时间（秒），仅 'once' 使用。

        返回:
            bool: 是否成功下发白平衡指令（'keep' 视为成功）。

        说明:
            蓝天为主的画面不建议使用持续自动白平衡：自动算法通常按“画面平均为灰”的假设工作，
            会把蓝色天空拉成灰白。只有确认画面整体偏色（而不是通道顺序错误）时才需要调用本方法。
        """
        cam = self._sdk_camera()
        if cam is None:
            return False
        if mode == "keep":
            print("[相机] 白平衡：保持相机当前设置")
            self.report_white_balance()
            return True
        value = {"once": 1, "continuous": 2}.get(mode)
        if value is None:
            print(f"[相机] 未知的白平衡模式：{mode}，可选 keep / once / continuous")
            return False
        if not self._check(f"设置白平衡模式 {mode}", cam.MV_CC_SetEnumValue("BalanceWhiteAuto", value)):
            return False
        if mode == "once":
            # 单次白平衡需要若干帧才能收敛
            time.sleep(settle_s)
        self.report_white_balance()
        return True

    def report_white_balance(self):
        """
        打印红、绿、蓝三个通道的白平衡比例。

        返回:
            dict[str, float]: 成功读取到的通道比例，键为 Red / Green / Blue。

        说明:
            三个比例是相机对颜色的增益。若红色比例明显高于蓝色，画面就会偏暖，
            说明相机里的白平衡参数与当前光照不匹配。
        """
        cam = self._sdk_camera()
        ratios = {}
        if cam is None:
            return ratios
        for selector, name in ((0, "Red"), (1, "Green"), (2, "Blue")):
            if cam.MV_CC_SetEnumValue("BalanceRatioSelector", selector) != 0:
                continue
            st_value = MVCC_FLOATVALUE()
            if cam.MV_CC_GetFloatValue("BalanceRatio", st_value) == 0:
                ratios[name] = float(st_value.fCurValue)
        if ratios:
            text = "，".join(f"{k}={v:.3f}" for k, v in ratios.items())
            print(f"[相机] 白平衡比例：{text}")
        else:
            print("[相机] 无法读取白平衡比例（该型号可能不支持 BalanceRatio 节点）")
        return ratios

    def stop_streaming(self):
        """
        直接停止底层采集流。

        返回:
            int: SDK 返回码，0 表示成功。

        说明:
            主程序是直接调用底层 MV_CC_StartGrabbing 启动采集的，
            此时 obj_cam_operation 内部的开采标志仍为 False，调用 stop_grabbing 会因调用顺序错误直接返回，
            导致相机一直保持出图状态、下次启动时可能处于异常状态。本方法不依赖该标志，始终尝试停止采集。
        """
        cam = self._sdk_camera()
        if cam is None:
            return -1
        try:
            ret = cam.MV_CC_StopGrabbing()
        except Exception as exc:
            print(f"[相机] 停止采集时发生异常：{exc}")
            ret = -1
        self.is_grabbing = False
        return ret

    def restart_streaming(self):
        """
        停止后重新启动采集流，用于相机传输中断后的自恢复。

        返回:
            int: 重新启动的 SDK 返回码，0 表示已恢复出图。

        说明:
            相机或 USB 链路偶发中断时，MV_CC_GetImageBuffer 会一直返回无数据。
            先停止再启动采集流可以清掉中断状态，避免程序停在最后一帧永远不再更新。
        """
        cam = self._sdk_camera()
        if cam is None:
            return -1
        self.is_grabbing = False
        try:
            cam.MV_CC_StopGrabbing()
        except Exception:
            pass
        time.sleep(0.05)
        ret = cam.MV_CC_StartGrabbing()
        if ret == 0:
            self.is_grabbing = True
            self.error_reported = False
            self.last_error = 0
        return ret

    def get_frame(self):
        """
        从相机取一帧并转换为 BGR 图像。

        返回:
            numpy.ndarray | None: 形状为 (height, width, 3) 的 BGR 图像；取帧或转换失败返回 None。

        副作用:
            从 SDK 缓冲区取走并释放一帧数据；像素格式转换失败时打印一次原因。
        """
        if not self.is_grabbing or not self.obj_cam_operation:
            return None
        stOutFrame = MV_FRAME_OUT()
        ret = self.obj_cam_operation.obj_cam.MV_CC_GetImageBuffer(stOutFrame, 1000)
        if ret != 0:
            # 连续无数据时只打印第一条，避免每秒输出大量重复日志拖慢终端
            self.last_error = int(ret)
            if not self.error_reported:
                self.error_reported = True
                print(f"[相机] 取帧失败：MV_CC_GetImageBuffer 返回 {hex(int(ret))}，"
                      f"后续同类失败不再重复打印（0x80000007 表示相机暂时没有出图）")
            return None
        self.error_reported = False
        self.last_error = 0

        try:
            frame_len = stOutFrame.stFrameInfo.nFrameLen
            height = stOutFrame.stFrameInfo.nHeight
            width = stOutFrame.stFrameInfo.nWidth
            pixel_type = stOutFrame.stFrameInfo.enPixelType

            pData = (c_ubyte * frame_len)()
            memmove(pData, stOutFrame.pBufAddr, frame_len)
        except Exception as e:
            try:
                self.obj_cam_operation.obj_cam.MV_CC_FreeImageBuffer(stOutFrame)
            except Exception:
                pass
            print(f"[CameraCapture.get_frame] 数据拷贝失败: {e}")
            return None

        # 释放 SDK 缓冲（数据已拷贝到 pData）
        try:
            self.obj_cam_operation.obj_cam.MV_CC_FreeImageBuffer(stOutFrame)
        except Exception:
            pass

        try:
            return self.convert_to_bgr(pData, frame_len, width, height, pixel_type)
        except Exception as e:
            print(f"[CameraCapture.get_frame] 转换 BGR 失败: {e}")
            return None

    def convert_to_bgr(self, pData, frame_len, width, height, pixel_type):
        """
        把 SDK 原始帧数据转换成 BGR 三通道图像。

        参数:
            pData (ctypes 数组): 已经拷贝出来的原始帧数据。
            frame_len (int): 原始帧的字节数。
            width (int): 图像宽度（像素）。
            height (int): 图像高度（像素）。
            pixel_type (int): SDK 报告的像素格式枚举值。

        返回:
            numpy.ndarray | None: 形状为 (height, width, 3) 的 BGR 图像；转换失败返回 None。

        说明:
            相机本来就输出 BGR8 时直接重排内存；其余格式（YUV422、RGB8、Bayer、Mono8）
            统一交给厂商 SDK 的像素格式转换接口处理。这样 YUV422 的字节序是 UYVY 还是 YUYV
            由 SDK 自己判定，程序不再自行猜测，从而避免红蓝互换导致蓝天变暖色的问题。
        """
        if pixel_type == PixelType_Gvsp_BGR8_Packed:
            return np.ctypeslib.as_array(pData).reshape((height, width, 3))

        dst_size = width * height * 3
        if self.convert_buffer is None or len(self.convert_buffer) != dst_size:
            self.convert_buffer = (c_ubyte * dst_size)()
            self.convert_buffer_view = np.ctypeslib.as_array(self.convert_buffer)

        st_convert = MV_CC_PIXEL_CONVERT_PARAM()
        st_convert.nWidth = width
        st_convert.nHeight = height
        st_convert.enSrcPixelType = pixel_type
        st_convert.pSrcData = cast(pData, POINTER(c_ubyte))
        st_convert.nSrcDataLen = frame_len
        st_convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed
        st_convert.pDstBuffer = cast(self.convert_buffer, POINTER(c_ubyte))
        st_convert.nDstBufferSize = dst_size

        ret = self.obj_cam_operation.obj_cam.MV_CC_ConvertPixelType(st_convert)
        if ret != 0:
            if not self.convert_failed_reported:
                self.convert_failed_reported = True
                print(f"[相机] 像素格式转换失败：{pixel_type_name(pixel_type)} -> BGR8，"
                      f"返回码 {hex(ret) if isinstance(ret, int) else ret}；"
                      f"请在 MVS 中把像素格式改为 BGR8 或 YUV422 后重试")
            return None
        # 复用缓冲会被下一帧覆盖，因此返回副本
        return self.convert_buffer_view.reshape((height, width, 3)).copy()


class CameraTrackingApp(QWidget):
    def __init__(self):
        super().__init__()
        self.camera = CameraCapture()
        self.detector = None
        self.coord_tracker = CoordinateTracker()

        # 视频录制相关
        self.video_writer = None
        self.is_recording = False
        self.output_video_path = "camera_tracked_output.mp4"

        # 性能统计
        self.frame_count = 0
        self.processing_times = deque(maxlen=100)
        self.start_time = time.time()

        self.init_ui()
        self.init_camera()
        self.init_detector()
        
        # 自动开始采集
        self.start_capture_auto()

    def init_ui(self):
        self.setWindowTitle("实时相机目标跟踪系统")
        self.setGeometry(100, 100, 1000, 700)

        # 主布局
        main_layout = QVBoxLayout()

        # 图像显示区域
        self.image_label = QLabel()
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setText("初始化中...")
        main_layout.addWidget(self.image_label)

        # 坐标显示区域
        self.coord_label = QLabel()
        self.coord_label.setText("坐标信息: 无目标检测到")
        self.coord_label.setAlignment(Qt.AlignLeft)
        main_layout.addWidget(self.coord_label)

        self.setLayout(main_layout)

        # 定时器用于定期更新显示
        self.display_timer = QTimer()
        self.display_timer.timeout.connect(self.update_display)

        # 定时器用于定期保存坐标数据
        self.coord_timer = QTimer()
        self.coord_timer.timeout.connect(self.save_coordinates_periodically)
        self.coord_timer.start(5000)  # 每5秒保存一次坐标数据

    def init_camera(self):
        # 初始化SDK
        MvCamera.MV_CC_Initialize()

        # 枚举设备
        ret = self.camera.enum_devices()
        if ret != 0:
            self.image_label.setText("枚举设备失败")
            return

        # 打开第一个设备
        ret = self.camera.open_first_device()
        if ret != 0:
            self.image_label.setText("打开设备失败")
            return

        # 设置连续采集模式
        self.camera.set_continuous_mode()

        print("相机初始化完成")

    def init_detector(self):
        # 初始化检测器
        model_path = "yolo_CCDUAV_training/CCDUAV_detection/weights/best.onnx"
        try:
            self.detector = YOLOv8_Detector(model_path, conf_threshold=0.1, debug=False)
            print("目标检测器初始化完成")
        except Exception as e:
            print(f"初始化检测器失败: {e}")
            self.image_label.setText("检测器初始化失败")

    def start_capture_auto(self):
        # 自动开始采集
        ret = self.camera.start_grabbing(0)
        if ret == 0:
            self.frame_count = 0
            self.start_time = time.time()
            self.display_timer.start(30)  # 约33fps
            print("开始连续采集...")
        else:
            print("开始采集失败")

    def update_display(self):
        # 获取相机帧
        frame = self.camera.get_frame()
        if frame is None:
            return

        self.frame_count += 1
        current_time = time.time() - self.start_time

        # 记录开始处理时间
        start_process_time = time.time()

        # 进行目标检测
        detections = self.detector.detect(frame)

        # 记录处理结束时间
        end_process_time = time.time()
        process_time = end_process_time - start_process_time
        self.processing_times.append(process_time)

        # 绘制检测结果
        frame_info = {'frame_count': self.frame_count}
        result_frame, detections_with_coords = self.detector.draw_detections(frame, detections, frame_info=frame_info)

        # 更新坐标显示
        if detections_with_coords:
            coord_text = "检测到目标:\n"
            for i, detection in enumerate(detections_with_coords):
                x1, y1, x2, y2, conf, cls_id, center_u, center_v = detection
                coord_text += f"  目标 {i+1}: 坐标({center_u}, {center_v}), 置信度 {conf:.2f}\n"
            self.coord_label.setText(coord_text)
        else:
            self.coord_label.setText("坐标信息: 无目标检测到")

        # 记录坐标数据
        if detections_with_coords:
            self.coord_tracker.add_coordinates(self.frame_count, current_time, detections_with_coords)

        # 转换颜色空间 (如果是BGR格式)
        if len(result_frame.shape) == 3 and result_frame.shape[2] == 3:
            rgb_frame = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
        else:
            rgb_frame = result_frame

        # 确保数组是连续的
        rgb_frame = np.ascontiguousarray(rgb_frame)

        # 转换为QImage
        h, w = rgb_frame.shape[:2]
        bytes_per_line = 3 * w

        if len(rgb_frame.shape) == 3:
            q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        else:
            q_img = QImage(rgb_frame.data, w, h, w, QImage.Format_Grayscale8)

        # 检查QImage是否有效
        if q_img.isNull():
            print(f"QImage创建失败！尺寸: {w}x{h}, 字节每行: {bytes_per_line}")
            return

        # 缩放图像以适应显示区域
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        # 显示图像
        self.image_label.setPixmap(scaled_pixmap)

        # 如果正在录制，则写入视频
        if self.is_recording and self.video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                self.output_video_path,
                fourcc,
                30.0,
                (w, h)
            )

        if self.is_recording and self.video_writer:
            self.video_writer.write(result_frame)

    def save_coordinates_periodically(self):
        # 定期保存坐标数据到文件
        if len(self.coord_tracker.u_coordinates) > 0:
            self.coord_tracker.save_coordinates_to_file("tracking_coordinates_temp.csv")

    def plot_coordinates(self):
        # 绘制并保存坐标曲线
        if len(self.coord_tracker.u_coordinates) > 0:
            self.coord_tracker.plot_coordinates("tracking_coordinates.png")
            self.coord_tracker.save_coordinates_to_file("tracking_coordinates.csv")
            print("坐标曲线已绘制并保存")
        else:
            print("没有足够的坐标数据绘制曲线")

    def show_performance_stats(self):
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 0:
            avg_fps = self.frame_count / elapsed_time
            print(f"性能统计:")
            print(f"  总帧数: {self.frame_count}")
            print(f"  总耗时: {elapsed_time:.2f} 秒")
            print(f"  平均帧率: {avg_fps:.2f} FPS")

            if len(self.processing_times) > 0:
                avg_proc_time = sum(self.processing_times) / len(self.processing_times)
                print(f"  平均处理时间: {avg_proc_time*1000:.2f} ms")

    def close_application(self):
        self.display_timer.stop()
        if self.is_recording and self.video_writer:
            self.video_writer.release()
        self.camera.stop_grabbing()
        self.camera.close_device()
        MvCamera.MV_CC_Finalize()
        self.show_performance_stats()
        self.plot_coordinates()
        self.close()

    def closeEvent(self, event):
        self.close_application()
        event.accept()


def main():
    app = QApplication(sys.argv)
    camera_app = CameraTrackingApp()
    camera_app.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()