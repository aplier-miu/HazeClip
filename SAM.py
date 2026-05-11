import cv2
import numpy as np
import os
import sys
from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor
import hashlib  # 用于校验文件完整性


def init_sam(model_path, model_type="vit_b", device="cpu"):
    """初始化SAM模型（CPU/GPU都支持）"""
    sam = sam_model_registry[model_type](checkpoint=model_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    return predictor


def read_image_safe(img_path):
    """
    安全读取图片，兼容中文/特殊字符路径，处理格式/损坏问题
    :param img_path: 图片路径
    :return: (是否成功, 读取的BGR图片/错误信息)
    """
    # 1. 先校验文件是否存在
    if not os.path.exists(img_path):
        return False, f"文件不存在: {img_path}"

    # 2. 校验文件是否为空
    if os.path.getsize(img_path) == 0:
        return False, f"文件为空: {img_path}"

    try:
        # 3. 用numpy+cv2.imdecode读取，兼容中文路径
        with open(img_path, 'rb') as f:
            img_data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)

        if img is None:
            return False, f"文件损坏/格式不支持: {img_path}"
        return True, img
    except Exception as e:
        return False, f"读取异常: {img_path}, 错误: {str(e)}"


def sam_sky_segmentation(predictor, img_path, save_mask_path, device="cpu"):
    """
    SAM提示词引导分割天空（驾驶场景专属）
    :param predictor: SAM模型预测器
    :param img_path: 输入图片路径
    :param save_mask_path: 掩码保存路径
    :param device: 运行设备（cpu/cuda）
    """
    # 安全读取图片
    success, img = read_image_safe(img_path)
    if not success:
        print(f"❌ {img}")
        return False

    # 转换为RGB（SAM要求RGB格式）
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # SAM加载图片
    predictor.set_image(img_rgb)

    # 驾驶场景专属提示词：框提示（上半部分）+点提示（天空区域）
    box = np.array([0, 0, w, int(h * 0.5)])  # 上半部分框选
    input_points = np.array([[w * 0.2, h * 0.2], [w * 0.5, h * 0.2], [w * 0.8, h * 0.2]])  # 3个天空点
    input_labels = np.array([1, 1, 1])  # 1=前景（天空）

    # SAM推理分割
    masks, _, _ = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        box=box[None, :],
        multimask_output=False,
    )

    # 转换为二值掩码并保存
    mask = masks[0].astype(np.uint8) * 255
    # 用imencode保存，兼容中文路径
    _, mask_data = cv2.imencode('.png', mask)
    mask_data.tofile(save_mask_path)

    # 可选：保存可视化图
    vis = cv2.addWeighted(img, 0.7, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), 0.3, 0)
    vis_path = save_mask_path.replace(".png", "_vis.png")
    _, vis_data = cv2.imencode('.png', vis)
    vis_data.tofile(vis_path)

    print(f"✅ 处理完成: {os.path.basename(img_path)}")
    return True


def batch_sam_segment(input_dir, output_mask_dir, sam_model_path, device="cpu"):
    """SAM批量分割天空/非天空"""
    # 创建输出目录
    if not os.path.exists(output_mask_dir):
        os.makedirs(output_mask_dir)

    # 初始化SAM模型（仅初始化1次）
    print(f"📌 初始化SAM模型: {sam_model_path}")
    try:
        predictor = init_sam(sam_model_path, device=device)
    except Exception as e:
        print(f"❌ SAM模型初始化失败: {str(e)}")
        return

    # 遍历所有图片（兼容大小写后缀）
    img_suffix = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
    img_paths = []
    for f in os.listdir(input_dir):
        if os.path.splitext(f)[1] in img_suffix:
            img_paths.append(os.path.join(input_dir, f))

    print(f"📊 找到{len(img_paths)}张图片，开始批量分割...")

    # 批量处理（带进度条）
    success_count = 0
    fail_count = 0
    fail_log = []
    for img_path in tqdm(img_paths, desc="SAM天空分割中"):
        img_name = os.path.basename(img_path)
        mask_name = os.path.splitext(img_name)[0] + "_sam_sky_mask.png"
        save_mask_path = os.path.join(output_mask_dir, mask_name)

        # 分割单张图片
        result = sam_sky_segmentation(predictor, img_path, save_mask_path, device=device)
        if result:
            success_count += 1
        else:
            fail_count += 1
            fail_log.append(img_path)

    # 输出统计结果
    print("\n" + "=" * 50)
    print(f"📈 处理完成统计:")
    print(f"   成功: {success_count} 张")
    print(f"   失败: {fail_count} 张")
    if fail_log:
        print(f"❌ 失败列表（前10个）: {fail_log[:10]}")
        # 保存失败日志到文件
        log_path = os.path.join(output_mask_dir, "分割失败日志.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(fail_log))
        print(f"📝 完整失败日志已保存到: {log_path}")


# ------------------- 运行代码 -------------------
if __name__ == "__main__":
    # 替换为你的实际路径（支持中文/特殊字符）
    INPUT_IMG_DIR = r"E:\新建文件夹 (3)\RTTS\RTTS\JPEGImages"
    OUTPUT_MASK_DIR = r"E:\新建文件夹 (3)\RTTS\RTTS\target"
    SAM_MODEL_PATH = r"E:\sam_vit_b_01ec64.pth"
    DEVICE = "cpu"  # 有GPU则改为"cuda"

    # 执行批量分割
    batch_sam_segment(INPUT_IMG_DIR, OUTPUT_MASK_DIR, SAM_MODEL_PATH, DEVICE)
    print("\n🎉 批量分割任务结束！")