##############################   将训练好的权重按指定输入尺寸导出为 ONNX    #############################
# 本文件用于把 Ultralytics 训练得到的 best.pt 导出为 ONNX，并显式指定推理输入尺寸。
#
# 为什么需要它：训练脚本 Train/train.py 训练时使用 imgsz=320，但导出时没有传尺寸，
# Ultralytics 会默认导出 640x640。640 输入的推理量约为 320 的 4 倍，是识别帧率偏低的主因。
# 本脚本只改变导出尺寸，不重新训练、不修改权重，并会把原有的同名 ONNX 备份保留下来。
#
# 用法示例（在工程根目录执行）：
#   python Train/export_onnx.py                       # 默认 best.pt -> best_320.onnx
#   python Train/export_onnx.py --imgsz 640           # 按 640 导出
#   python Train/export_onnx.py --force               # 覆盖已存在的输出文件
#############################   YYZ 2025-11-17   #############################

import argparse
import os
import shutil
from pathlib import Path

# 工程根目录：本脚本位于 Train 子目录，模型路径统一以工程根目录为基准
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

DEFAULT_MODEL = "yolo_CCDUAV_training/CCDUAV_detection/weights/best.pt"


def parse_args():
    """
    解析命令行参数。

    返回:
        argparse.Namespace: 包含 model（权重路径）、imgsz（导出输入尺寸）、
        output（输出 ONNX 路径，None 表示与权重同目录的 best_<尺寸>.onnx）、
        force（是否覆盖已存在的输出文件）。
    """
    parser = argparse.ArgumentParser(description="按指定输入尺寸把 YOLO 权重导出为 ONNX")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="训练好的 .pt 权重路径")
    parser.add_argument("--imgsz", type=int, default=320, help="导出模型的方形输入边长（像素）")
    parser.add_argument("--output", default=None, help="输出 ONNX 路径，默认为权重同目录的 best_<imgsz>.onnx")
    parser.add_argument("--force", action="store_true", help="输出文件已存在时是否覆盖")
    return parser.parse_args()


def export_with_size(model_path, imgsz, output_path, force=False):
    """
    把 Ultralytics 权重导出为指定输入尺寸的 ONNX，并保留被覆盖的原文件。

    参数:
        model_path (Path): 训练好的 .pt 权重路径。
        imgsz (int): 导出模型的方形输入边长，模型输入为 (1, 3, imgsz, imgsz)。
        output_path (Path): 期望的 ONNX 输出路径。
        force (bool): 输出已存在时是否覆盖；为 False 时直接跳过。

    返回:
        Path | None: 成功时返回实际输出路径，失败返回 None。

    副作用:
        Ultralytics 总是把 ONNX 写在权重同目录的同名文件上，因此本函数会先把该文件
        临时改名备份，导出后再移动到目标路径，最后把备份恢复，避免丢失原有的 640 模型。
    """
    from ultralytics import YOLO

    if not model_path.exists():
        print(f"错误：权重文件不存在 {model_path}")
        return None
    if output_path.exists() and not force:
        print(f"输出文件已存在，跳过导出：{output_path}（如需重新导出请加 --force）")
        return output_path

    # Ultralytics 的固定输出位置：与权重同名的 .onnx
    default_onnx = model_path.with_suffix(".onnx")
    backup_onnx = default_onnx.with_name(default_onnx.stem + ".onnx.bak")
    backed_up = False

    try:
        if default_onnx.exists() and default_onnx.resolve() != output_path.resolve():
            if backup_onnx.exists():
                backup_onnx.unlink()
            shutil.move(str(default_onnx), str(backup_onnx))
            backed_up = True

        print(f"开始导出：{model_path} -> imgsz={imgsz}")
        model = YOLO(str(model_path))
        exported = Path(model.export(format="onnx", imgsz=imgsz, opset=12))
        print(f"导出完成：{exported}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if exported.resolve() != output_path.resolve():
            if output_path.exists():
                output_path.unlink()
            shutil.move(str(exported), str(output_path))
        print(f"已生成：{output_path}")
        return output_path
    except Exception as exc:
        print(f"导出失败：{exc}")
        return None
    finally:
        # 恢复被备份的原 ONNX，保持工程里原文件不变
        if backed_up:
            if not default_onnx.exists():
                shutil.move(str(backup_onnx), str(default_onnx))
            else:
                backup_onnx.unlink()
            print(f"已恢复原文件：{default_onnx}")


def describe_input(onnx_path):
    """
    打印 ONNX 模型的输入输出形状，用于确认导出尺寸是否符合预期。

    参数:
        onnx_path (Path): ONNX 文件路径。

    返回:
        list[int] | None: 输入张量的形状，失败返回 None。
    """
    try:
        import onnx

        graph = onnx.load(str(onnx_path)).graph
        for item in graph.input:
            shape = [dim.dim_value or dim.dim_param for dim in item.type.tensor_type.shape.dim]
            print(f"输入 {item.name}: {shape}")
        for item in graph.output:
            shape = [dim.dim_value or dim.dim_param for dim in item.type.tensor_type.shape.dim]
            print(f"输出 {item.name}: {shape}")
    except Exception as exc:
        print(f"读取 ONNX 形状失败：{exc}")


def main():
    """
    脚本入口：解析参数、执行导出并打印结果模型的输入输出形状。
    """
    args = parse_args()
    model_path = Path(args.model)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = model_path.with_name(f"{model_path.stem}_{args.imgsz}.onnx")

    result = export_with_size(model_path, args.imgsz, output_path, force=args.force)
    if result is not None:
        describe_input(result)


if __name__ == "__main__":
    main()
