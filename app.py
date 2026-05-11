"""
HazeCLIP 前端界面
基于 Gradio 框架
支持：
- 图像去雾（原图和去雾结果并排显示）
- 视频去雾（支持网页在线播放）
- 图像/视频优化增强
- 文本提示自定义
- 实时处理和预览
- 所有文件保存到项目目录
- 批量处理图片和视频
"""

import gradio as gr
import torch
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import os
import shutil
from pathlib import Path
from tqdm import tqdm
import glob

# 导入后端模块
from CLIP import clip
from modules.MSBDN import MSBDN
from omegaconf import OmegaConf
from torchvision.transforms import Compose, ToTensor, Normalize, Resize, InterpolationMode
from video_processor import VideoDehazer

# ============================================================
# 全局配置
# ============================================================

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CONFIG_PATH = "configs/inference.yaml"
ENHANCE_OUTPUT_DIR = "final_ai_enhanced"
DEHAZED_OUTPUT_DIR = "outputs"
INPUT_VIDEOS_DIR = "videos"
INPUT_IMAGES_DIR = "images"
BATCH_INPUT_DIR = "batch_input"
BATCH_OUTPUT_DIR = "batch_output"

# 预定义的提示词
PROMPT_PRESETS = {
    "轻微去雾": "remove light haze",
    "标准去雾": "remove haze",
    "强力去雾": "remove heavy haze",
    "增强清晰度": "enhance clarity",
    "增强道路": "enhance road clarity",
    "增强细节": "enhance details",
    "亮度增强": "a bright and clean photo",
}

# 支持的文件格式
SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']
SUPPORTED_VIDEO_FORMATS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']

# ============================================================
# 文件管理函数
# ============================================================

def ensure_dirs():
    """确保所有必要的文件夹存在"""
    os.makedirs(DEHAZED_OUTPUT_DIR, exist_ok=True)
    os.makedirs(INPUT_VIDEOS_DIR, exist_ok=True)
    os.makedirs(INPUT_IMAGES_DIR, exist_ok=True)
    os.makedirs(ENHANCE_OUTPUT_DIR, exist_ok=True)
    os.makedirs(BATCH_INPUT_DIR, exist_ok=True)
    os.makedirs(BATCH_OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(BATCH_INPUT_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(BATCH_INPUT_DIR, "videos"), exist_ok=True)
    os.makedirs(os.path.join(BATCH_OUTPUT_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(BATCH_OUTPUT_DIR, "videos"), exist_ok=True)


def save_input_image(image_pil):
    """
    保存输入图像到项目目录

    参数：
    - image_pil: PIL 格式的图像

    返回：
    - 保存后的文件路径
    """
    ensure_dirs()
    image_filename = f"input_{len(os.listdir(INPUT_IMAGES_DIR))}.png"
    image_path = os.path.join(INPUT_IMAGES_DIR, image_filename)
    image_pil.save(image_path, quality=95)
    return image_path


def save_input_video(video_path):
    """
    保存输入视频到项目目录

    参数：
    - video_path: Gradio 临时视频路径

    返回：
    - 保存后的文件路径
    """
    if video_path is None:
        return None

    ensure_dirs()

    original_name = Path(video_path).name
    saved_video_path = os.path.join(INPUT_VIDEOS_DIR, original_name)

    # 如果文件已存在，添加编号
    if os.path.exists(saved_video_path):
        name_parts = original_name.rsplit('.', 1)
        saved_video_path = os.path.join(INPUT_VIDEOS_DIR, f"{name_parts[0]}_{len(os.listdir(INPUT_VIDEOS_DIR))}.{name_parts[1]}")

    shutil.copy(video_path, saved_video_path)
    return saved_video_path


def get_next_filename(directory, prefix, extension):
    """
    获取下一个可用的文件名

    参数：
    - directory: 文件夹路径
    - prefix: 文件名前缀
    - extension: 文件扩展名

    返回：
    - 新的文件名
    """
    ensure_dirs()
    counter = len(os.listdir(directory))
    return f"{prefix}_{counter}.{extension}"


def save_batch_file(file_path, file_type):
    if not file_path:
        return None
    ensure_dirs()
    dest_dir = os.path.join(BATCH_INPUT_DIR, file_type)
    filename = Path(file_path).name
    dest_path = os.path.join(dest_dir, filename)

    # 核心修复：只在真·重名时才加编号，不强制复制
    name, ext = os.path.splitext(filename)
    counter = 1
    # 仅当文件真实存在时，生成新名称
    while os.path.exists(dest_path):
        dest_path = os.path.join(dest_dir, f"{name}_{counter}{ext}")
        counter += 1

    shutil.copy(file_path, dest_path)
    return dest_path


def get_files_in_batch_dir(file_type):
    # 仅扫描 batch_input 输入目录，彻底隔绝output
    file_dir = os.path.join(BATCH_INPUT_DIR, file_type)
    # 其余原有逻辑不变
    if not os.path.exists(file_dir):
        return []

    files = set()  # 使用集合去重
    if file_type == "images":
        formats = SUPPORTED_IMAGE_FORMATS
    else:
        formats = SUPPORTED_VIDEO_FORMATS

    for ext in formats:
        # 搜索小写格式
        for f in glob.glob(os.path.join(file_dir, f"*{ext}")):
            files.add(f)
        # 搜索大写格式
        for f in glob.glob(os.path.join(file_dir, f"*{ext.upper()}")):
            files.add(f)

    return sorted(files)

# ============================================================
# 初始化模型（全局，避免重复加载）
# ============================================================

class ModelManager:
    """模型管理器（单例模式）"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        print("初始化模型...")

        # 加载配置
        self.cfg = OmegaConf.load(CONFIG_PATH)

        # 加载 CLIP
        print("  加载 CLIP...")
        self.clip_model, _ = clip.load("ViT-B/32", device=DEVICE)
        self.clip_model.eval()

        # 加载 MSBDN
        print("  加载 MSBDN...")
        self.model = MSBDN().to(DEVICE).eval()
        state_dict = torch.load(self.cfg.weight, map_location=DEVICE)
        self.model.load_state_dict(state_dict, strict=False)

        # 预处理
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073])
        self.std = np.array([0.26862954, 0.26130258, 0.27577711])

        self.transform = Compose([
            lambda img: img.convert("RGB") if isinstance(img, Image.Image) else Image.fromarray(img).convert("RGB"),
            ToTensor(),
            Normalize(tuple(self.mean), tuple(self.std))
        ])

        print("模型初始化完成\n")
        self._initialized = True

    def encode_text(self, prompt):
        """编码文本"""
        text_tokens = clip.tokenize([prompt]).to(DEVICE)
        with torch.no_grad():
            text_embedding = self.clip_model.encode_text(text_tokens)
        return text_embedding

    def dehaze_image(self, image_pil, text_embedding):
        """去雾处理单张图像"""
        # 预处理
        image_tensor = self.transform(image_pil).unsqueeze(0).to(DEVICE)
        _, _, h, w = image_tensor.shape

        # 调整到 16 倍数
        h_adj = h // 16 * 16
        w_adj = w // 16 * 16
        image_tensor = Resize(
            (h_adj, w_adj),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        )(image_tensor)

        # 推理
        with torch.no_grad():
            output = self.model(image_tensor, text_embedding).squeeze(0)

        # 恢复原始尺寸
        output = Resize(
            (h, w),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        )(output.unsqueeze(0)).squeeze(0)

        # 反归一化
        output = output.permute(1, 2, 0).cpu().numpy()
        output = output * self.std + self.mean
        output = np.clip(output, 0, 1)

        # 转换为 PIL Image
        result = Image.fromarray((output * 255).astype(np.uint8))
        return result


# 全局模型管理器
model_manager = ModelManager()

# 全局视频去雾器
video_dehazer = VideoDehazer(config_path=CONFIG_PATH, device=DEVICE)

# ============================================================
# 图像处理函数
# ============================================================

def create_comparison_image(original, dehazed):
    """
    创建原图和去雾图并排的对比图

    参数：
    - original: 原图 PIL Image
    - dehazed: 去雾图 PIL Image

    返回：
    - 并排对比图 PIL Image
    """
    # 确保尺寸一致
    original = original.resize(dehazed.size)

    w, h = original.size

    # 创建并排图（左原图，右去雾图）
    comparison = Image.new('RGB', (w * 2, h))
    comparison.paste(original, (0, 0))      # 左侧：原图
    comparison.paste(dehazed, (w, 0))       # 右侧：去雾图

    return comparison


def enhance_with_pil(img_cv2):
    """
    使用 PIL 对图像进行高质量增强

    参数：
    - img_cv2: OpenCV 格式的 BGR 图像

    返回：
    - 增强后的 BGR 图像
    """
    # 颜色转换 BGR -> RGB
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # 专业锐化
    pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

    # 对比度增强
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(1.1)

    # 色彩饱和度增强
    enhancer = ImageEnhance.Color(pil_img)
    pil_img = enhancer.enhance(1.05)

    # 转回 BGR
    enhanced_img = np.array(pil_img)
    enhanced_img = cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR)
    return enhanced_img


def enhance_image(image_pil, progress=gr.Progress()):
    """
    增强单张图像

    参数：
    - image_pil: PIL 格式的图像
    - progress: Gradio 进度条

    返回：
    - 增强后的 PIL 图像和状态信息
    """
    if image_pil is None:
        return None, "❌ 没有去雾图像可优化"

    try:
        # 步骤 1：转换格式
        progress(0.2, desc="转换图像格式...")
        img_cv2 = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

        # 步骤 2：优化图像
        progress(0.5, desc="优化图像中...")
        enhanced_cv2 = enhance_with_pil(img_cv2)

        # 步骤 3：转换回 PIL 格式
        progress(0.7, desc="转换回 PIL 格式...")
        enhanced_pil = Image.fromarray(cv2.cvtColor(enhanced_cv2, cv2.COLOR_BGR2RGB))

        # 步骤 4：保存文件
        progress(0.9, desc="保存图像...")
        ensure_dirs()
        output_filename = get_next_filename(ENHANCE_OUTPUT_DIR, "enhanced", "png")
        output_path = os.path.join(ENHANCE_OUTPUT_DIR, output_filename)
        enhanced_pil.save(output_path, quality=95)

        # 步骤 5：完成
        progress(1.0, desc="完成！")

        status = f"""图像优化完成！

优化内容：
  锐化处理（UnsharpMask）
  对比度增强（+10%）
  色彩饱和度增强（+5%）

已保存到: {output_path}

文件信息：
  文件大小: {os.path.getsize(output_path) / 1024:.2f} KB"""

        return enhanced_pil, status

    except Exception as e:
        return None, f"❌ 优化失败: {str(e)}"


def process_image_simple(image, prompt_preset, custom_prompt, progress=gr.Progress()):
    """
    处理图像（简化版，只返回并排对比图）

    参数：
    - image: 输入图像
    - prompt_preset: 预设提示词
    - custom_prompt: 自定义提示词
    - progress: Gradio 进度条

    返回：
    - 并排对比图和处理状态
    """
    if image is None:
        return None, "❌ 请先上传图像"

    # 确定使用的提示词
    prompt = custom_prompt.strip() if custom_prompt.strip() else PROMPT_PRESETS.get(prompt_preset, "remove haze")

    try:
        # 步骤 1：编码文本
        progress(0.15, desc="编码文本提示...")
        text_embedding = model_manager.encode_text(prompt)

        # 步骤 2：转换为 PIL Image
        progress(0.3, desc="处理图像...")
        if isinstance(image, np.ndarray):
            image_pil = Image.fromarray(image)
        else:
            image_pil = image

        # 步骤 3：保存输入图像
        progress(0.4, desc="保存输入图像...")
        input_image_path = save_input_image(image_pil)

        # 步骤 4：去雾处理
        progress(0.6, desc="去雾处理中...")
        dehazed = model_manager.dehaze_image(image_pil, text_embedding)

        # 步骤 5：创建对比图
        progress(0.8, desc="生成对比图...")
        comparison = create_comparison_image(image_pil, dehazed)

        # 步骤 6：保存去雾结果
        progress(0.9, desc="保存去雾结果...")
        ensure_dirs()
        output_filename = get_next_filename(DEHAZED_OUTPUT_DIR, "dehazed", "png")
        output_path = os.path.join(DEHAZED_OUTPUT_DIR, output_filename)
        dehazed.save(output_path, quality=95)

        # 步骤 7：完成
        progress(1.0, desc="完成！")

        status = f"""处理完成！

使用提示词: {prompt}

输入图像已保存到: {input_image_path}
去雾结果已保存到: {output_path}

图像信息：
  原始尺寸: {image_pil.size[0]}x{image_pil.size[1]} px
  处理设备: {str(DEVICE).upper()}
  输入文件大小: {os.path.getsize(input_image_path) / 1024:.2f} KB
  输出文件大小: {os.path.getsize(output_path) / 1024:.2f} KB"""

        # 将去雾图像保存为全局变量，供优化按钮使用
        process_image_simple.last_dehazed = dehazed

        return comparison, status

    except Exception as e:
        return None, f"❌ 处理失败: {str(e)}"


# ============================================================
# 视频处理函数
# ============================================================

def process_video(video_file, prompt_preset, custom_prompt, skip_frames, progress=gr.Progress()):
    """
    处理视频

    参数：
    - video_file: 输入视频
    - prompt_preset: 预设提示词
    - custom_prompt: 自定义提示词
    - skip_frames: 跳帧数
    - progress: Gradio 进度条

    返回：
    - 处理后的视频文件和处理状态
    """
    if video_file is None:
        return None, "❌ 请先上传视频"

    # 确定使用的提示词
    prompt = custom_prompt.strip() if custom_prompt.strip() else PROMPT_PRESETS.get(prompt_preset, "remove haze")

    try:
        # 步骤 1：保存输入视频
        progress(0.05, desc="保存输入视频...")
        saved_video_path = save_input_video(video_file)

        # 获取视频信息
        cap = cv2.VideoCapture(saved_video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        file_size = os.path.getsize(saved_video_path) / (1024 * 1024)
        cap.release()

        # 步骤 2：初始化处理器
        progress(0.1, desc="初始化处理器...")
        dehazer = VideoDehazer(
            config_path=CONFIG_PATH,
            device=DEVICE,
            skip_frames=skip_frames
        )

        # 步骤 3：生成输出路径
        progress(0.15, desc="生成输出路径...")
        ensure_dirs()

        output_filename = get_next_filename(DEHAZED_OUTPUT_DIR, "dehazed", "mp4")
        output_path = os.path.join(DEHAZED_OUTPUT_DIR, output_filename)

        # 步骤 4：处理视频
        progress(0.2, desc="处理视频中...")
        dehazer.process_video(saved_video_path, output_path, prompt)

        # 步骤 5：完成
        progress(1.0, desc="完成！")

        # 保存路径供优化按钮使用
        process_video.last_output_path = output_path

        # 获取输出文件大小
        output_size = os.path.getsize(output_path) / (1024 * 1024)

        # 返回处理后的视频文件路径
        status = f"""视频处理完成！

使用提示词: {prompt}

输入视频已保存到: {saved_video_path}
去雾结果已保存到: {output_path}

视频信息：
  分辨率: {w}x{h} px
  帧率: {fps} fps
  总帧数: {total_frames}
  时长: {total_frames / fps:.1f} 秒
  输入文件大小: {file_size:.2f} MB
  输出文件大小: {output_size:.2f} MB
  处理设备: {str(DEVICE).upper()}
  跳帧数: {skip_frames}"""

        return output_path, status

    except Exception as e:
        return None, f"❌ 处理失败: {str(e)}"


def enhance_video(video_path, progress=gr.Progress()):
    """
    优化视频

    参数：
    - video_path: 视频文件路径
    - progress: Gradio 进度条

    返回：
    - 增强后的视频路径和状态信息
    """
    if video_path is None or not os.path.exists(video_path):
        return None, "❌ 没有去雾视频可优化"

    try:
        # 步骤 1：打开视频
        progress(0.1, desc="打开视频文件...")

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 步骤 2：创建输出路径
        progress(0.2, desc="创建输出文件...")
        ensure_dirs()

        output_filename = get_next_filename(ENHANCE_OUTPUT_DIR, "enhanced", "mp4")
        output_path = os.path.join(ENHANCE_OUTPUT_DIR, output_filename)

        # 步骤 3：创建视频写入器
        progress(0.3, desc="初始化视频编码...")
        fourcc = cv2.VideoWriter_fourcc(*'H264')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        # 步骤 4：处理每一帧
        progress(0.4, desc="优化视频帧中...")
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 优化每一帧
            enhanced = enhance_with_pil(frame)
            out.write(enhanced)
            frame_count += 1

            # 更新进度
            current_progress = 0.4 + (frame_count / total_frames) * 0.5
            progress(current_progress, desc=f"优化视频帧中... ({frame_count}/{total_frames})")

        # 步骤 5：完成
        cap.release()
        out.release()
        progress(1.0, desc="完成！")

        input_size = os.path.getsize(video_path) / (1024 * 1024)
        output_size = os.path.getsize(output_path) / (1024 * 1024)

        status = f"""视频优化完成！

优化内容：
  锐化处理（UnsharpMask）
  对比度增强（+10%）
  色彩饱和度增强（+5%）

已保存到: {output_path}

视频信息：
  分辨率: {w}x{h} px
  帧率: {fps} fps
  处理帧数: {frame_count}
  输入文件大小: {input_size:.2f} MB
  输出文件大小: {output_size:.2f} MB"""

        return output_path, status

    except Exception as e:
        return None, f"❌ 优化失败: {str(e)}"

# ============================================================
# 批量处理函数
# ============================================================

def upload_batch_file(file, file_type, progress=gr.Progress()):
    """
    上传批量处理文件

    参数：
    - file: 上传的文件
    - file_type: 文件类型（image/video）
    - progress: 进度条

    返回：
    - 状态信息
    """
    if not file:
        return "❌ 请选择文件上传"

    try:
        progress(0.5, desc="保存文件中...")
        save_path = save_batch_file(file, file_type)

        # 获取当前文件列表
        files = get_files_in_batch_dir(file_type)

        status = f"""✅ 文件上传成功！
已保存到: {save_path}

当前{file_type}队列：
共 {len(files)} 个文件等待处理

支持的格式：
- 图片：{', '.join(SUPPORTED_IMAGE_FORMATS)}
- 视频：{', '.join(SUPPORTED_VIDEO_FORMATS)}"""

        return status

    except Exception as e:
        return f"❌ 上传失败: {str(e)}"


def clear_batch_files(clear_mode="input_only", progress=gr.Progress()):
    """
    clear_mode:
    - input_only: 只清空待上传输入队列
    - all: 清空输入 + 所有批量输出结果
    """
    try:
        progress(0.2, desc="清理文件中...")

        dirs_to_clear = []
        # 只清理输入文件夹
        dirs_to_clear.append(os.path.join(BATCH_INPUT_DIR, "images"))
        dirs_to_clear.append(os.path.join(BATCH_INPUT_DIR, "videos"))

        # 选择清空全部时，额外清理输出文件夹
        if clear_mode == "all":
            dirs_to_clear.append(os.path.join(BATCH_OUTPUT_DIR, "images"))
            dirs_to_clear.append(os.path.join(BATCH_OUTPUT_DIR, "videos"))

        deleted_count = 0
        for dir_path in dirs_to_clear:
            if os.path.exists(dir_path):
                files = glob.glob(os.path.join(dir_path, "*"))
                for file in files:
                    if os.path.isfile(file):
                        os.remove(file)
                        deleted_count += 1

        progress(1.0, desc="清理完成！")

        if clear_mode == "input_only":
            return f"✅ 输入队列已清空！\n已删除 {deleted_count} 个待处理文件\n输出成品结果已保留"
        else:
            return f"✅ 全部批量文件已清空！\n已删除 {deleted_count} 个文件（输入+全部输出结果）"

    except Exception as e:
        return f"❌ 清理失败: {str(e)}"


def process_batch_images(prompt_preset, custom_prompt, progress=gr.Progress()):
    prompt = custom_prompt.strip() if custom_prompt.strip() else PROMPT_PRESETS.get(prompt_preset, "remove haze")

    # 只读取【输入队列】，绝对不读取输出文件夹
    image_files = get_files_in_batch_dir("images")

    # 新增：过滤掉已处理、带后缀的旧结果
    image_files = [f for f in image_files if not f.endswith("_dehazed.png") and not f.endswith("_dehazed.jpg")]

    if not image_files:
        return "❌ 没有待处理的原始图片文件"

    # 处理前先清空输出目录，杜绝历史叠加
    out_img_dir = os.path.join(BATCH_OUTPUT_DIR, "images")
    for old_f in glob.glob(os.path.join(out_img_dir, "*")):
        os.remove(old_f)

    # 剩下原有去雾逻辑...

    try:
        progress(0.1, desc="编码文本提示...")
        text_embedding = model_manager.encode_text(prompt)

        output_dir = os.path.join(BATCH_OUTPUT_DIR, "images")
        os.makedirs(output_dir, exist_ok=True)

        success_count = 0
        failed_files = []

        progress(0.2, desc=f"开始处理 {len(image_files)} 张图片...")

        for i, image_path in enumerate(image_files):
            try:
                # 更新进度
                current_progress = 0.2 + (i / len(image_files)) * 0.7
                progress(current_progress, desc=f"处理 {os.path.basename(image_path)} ({i+1}/{len(image_files)})")

                # 读取图片
                image_pil = Image.open(image_path).convert("RGB")

                # 去雾处理
                dehazed = model_manager.dehaze_image(image_pil, text_embedding)

                # 保存结果
                output_filename = os.path.basename(image_path)
                output_path = os.path.join(output_dir, output_filename)

                # 处理重名
                if os.path.exists(output_path):
                    name_parts = output_filename.rsplit('.', 1)
                    output_path = os.path.join(output_dir, f"{name_parts[0]}_dehazed.{name_parts[1]}")

                dehazed.save(output_path, quality=95)
                success_count += 1

            except Exception as e:
                failed_files.append(f"{os.path.basename(image_path)}: {str(e)}")

        # 完成
        progress(1.0, desc="批量处理完成！")

        # 生成报告
        report = f"""✅ 图片批量处理完成！

📊 处理统计：
  总文件数: {len(image_files)}
  成功: {success_count}
  失败: {len(failed_files)}

📝 使用提示词: {prompt}
📁 输出目录: {output_dir}

"""

        if failed_files:
            report += f"\n❌ 处理失败的文件：\n"
            for failed in failed_files:
                report += f"  - {failed}\n"

        return report

    except Exception as e:
        return f"❌ 批量处理失败: {str(e)}"


def process_batch_videos(prompt_preset, custom_prompt, skip_frames, progress=gr.Progress()):
    """
    批量处理视频

    参数：
    - prompt_preset: 预设提示词
    - custom_prompt: 自定义提示词
    - skip_frames: 跳帧数
    - progress: 进度条

    返回：
    - 状态信息
    """
    # 确定使用的提示词
    prompt = custom_prompt.strip() if custom_prompt.strip() else PROMPT_PRESETS.get(prompt_preset, "remove haze")

    # 获取待处理视频
    video_files = get_files_in_batch_dir("videos")
    if not video_files:
        return "❌ 没有待处理的视频文件"

    try:
        progress(0.1, desc="初始化视频处理器...")

        # 初始化视频去雾器
        dehazer = VideoDehazer(
            config_path=CONFIG_PATH,
            device=DEVICE,
            skip_frames=skip_frames
        )

        output_dir = os.path.join(BATCH_OUTPUT_DIR, "videos")
        os.makedirs(output_dir, exist_ok=True)

        success_count = 0
        failed_files = []
        total_frames_processed = 0

        progress(0.2, desc=f"开始处理 {len(video_files)} 个视频...")

        for i, video_path in enumerate(video_files):
            try:
                # 更新进度
                current_progress = 0.2 + (i / len(video_files)) * 0.7
                progress(current_progress, desc=f"处理 {os.path.basename(video_path)} ({i+1}/{len(video_files)})")

                # 生成输出路径
                output_filename = os.path.basename(video_path)
                output_path = os.path.join(output_dir, output_filename)

                # 处理重名
                if os.path.exists(output_path):
                    name_parts = output_filename.rsplit('.', 1)
                    output_path = os.path.join(output_dir, f"{name_parts[0]}_dehazed.{name_parts[1]}")

                # 处理视频
                dehazer.process_video(video_path, output_path, prompt)

                # 获取视频信息
                cap = cv2.VideoCapture(video_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()

                total_frames_processed += total_frames
                success_count += 1

            except Exception as e:
                failed_files.append(f"{os.path.basename(video_path)}: {str(e)}")

        # 完成
        progress(1.0, desc="批量处理完成！")

        # 生成报告
        report = f"""✅ 视频批量处理完成！

📊 处理统计：
  总文件数: {len(video_files)}
  成功: {success_count}
  失败: {len(failed_files)}
  处理总帧数: {total_frames_processed}

📝 使用提示词: {prompt}
⚡ 跳帧数: {skip_frames}
📁 输出目录: {output_dir}

"""

        if failed_files:
            report += f"\n❌ 处理失败的文件：\n"
            for failed in failed_files:
                report += f"  - {failed}\n"

        return report

    except Exception as e:
        return f"❌ 批量处理失败: {str(e)}"


def list_batch_files(file_type):
    # 只读取待处理输入文件夹，永远不读output成品文件夹
    file_dir = os.path.join(BATCH_INPUT_DIR, file_type)
    if not os.path.exists(file_dir):
        return f"📂 当前没有待处理的{file_type}文件"

    # 只读取输入目录里的原始待处理文件
    if file_type == "images":
        formats = SUPPORTED_IMAGE_FORMATS
    else:
        formats = SUPPORTED_VIDEO_FORMATS

    files = []
    for ext in formats:
        files.extend(glob.glob(os.path.join(file_dir, f"*{ext}")))
        files.extend(glob.glob(os.path.join(file_dir, f"*{ext.upper()}")))

    files = sorted(list(set(files)))  # 去重兜底

    if not files:
        return f"📂 当前没有待处理的{file_type}文件"

    file_list = f"📂 待处理{file_type}文件列表（共 {len(files)} 个）：\n\n"
    for i, file in enumerate(files, 1):
        size_b = os.path.getsize(file)
        size = size_b / (1024 * 1024) if size_b > 1024 * 1024 else size_b / 1024
        size_unit = "MB" if size_b > 1024 * 1024 else "KB"
        file_list += f"{i}. {os.path.basename(file)} - {size:.2f} {size_unit}\n"

    return file_list

# ============================================================
# Gradio 界面构建
# ============================================================

def create_interface():
    """创建 Gradio 界面"""

    with gr.Blocks(title="HazeCLIP - 文本引导去雾系统", theme=gr.themes.Soft()) as demo:
        # 标题和描述
        gr.Markdown("""
        # HazeCLIP - 文本引导的智能去雾系统

        ### 功能特性：
        - **文本引导去雾**：用自然语言控制去雾效果
        - **图像处理**：实时去雾处理和对比预览
        - **图像优化**：高质量增强去雾后的图像
        - **视频处理**：支持 MP4、AVI 等视频格式
        - **视频优化**：高质量增强去雾后的视频
        - **批量处理**：支持批量处理图片和视频文件
        - **灵活定制**：支持预设和自定义提示词
        - **本地保存**：所有文件都保存到项目目录

        ---
        """)

        # ============================================================
        # Tab 1: 图像去雾
        # ============================================================
        with gr.Tab("图像去雾"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 上传图像")
                    image_input = gr.Image(
                        label="输入图像",
                        type="pil",
                        interactive=True
                    )

                with gr.Column(scale=2):
                    gr.Markdown("### 提示词配置")

                    # 提示词预设
                    prompt_preset = gr.Radio(
                        choices=list(PROMPT_PRESETS.keys()),
                        value="标准去雾",
                        label="预设提示词",
                        info="选择预设的文本提示"
                    )

                    # 自定义提示词
                    custom_prompt = gr.Textbox(
                        label="自定义提示词（可选）",
                        placeholder="例如：remove haze from bottom",
                        info="如果填写，将覆盖预设选择"
                    )

                    # 处理按钮
                    process_btn = gr.Button(
                        "处理图像",
                        variant="primary",
                        size="lg"
                    )

            # 输出：并排对比图
            with gr.Row():
                comparison_output = gr.Image(
                    label="对比结果（左：原图 | 右：去雾结果）",
                    interactive=False
                )

            # 处理状态和优化按钮
            with gr.Row():
                status_output = gr.Textbox(
                    label="处理状态",
                    interactive=False,
                    lines=4,
                    scale=3
                )
                enhance_btn = gr.Button(
                    "优化图像",
                    variant="secondary",
                    size="lg",
                    scale=1
                )

            # 优化后的图像
            with gr.Row():
                enhanced_image_output = gr.Image(
                    label="优化后的图像",
                    interactive=False
                )

            # 优化状态
            with gr.Row():
                enhance_status_output = gr.Textbox(
                    label="优化状态",
                    interactive=False,
                    lines=4
                )

            # 绑定处理函数
            process_btn.click(
                fn=process_image_simple,
                inputs=[image_input, prompt_preset, custom_prompt],
                outputs=[comparison_output, status_output]
            )

            # 绑定优化函数
            enhance_btn.click(
                fn=lambda: enhance_image(getattr(process_image_simple, 'last_dehazed', None)),
                inputs=[],
                outputs=[enhanced_image_output, enhance_status_output]
            )

        # ============================================================
        # Tab 2: 视频去雾
        # ============================================================
        with gr.Tab("视频去雾"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 上传视频")
                    video_input = gr.Video(
                        label="输入视频",
                        format="mp4"
                    )

                with gr.Column(scale=2):
                    gr.Markdown("### 配置参数")

                    # 提示词预设
                    video_prompt_preset = gr.Radio(
                        choices=list(PROMPT_PRESETS.keys()),
                        value="标准去雾",
                        label="预设提示词"
                    )

                    # 自定义提示词
                    video_custom_prompt = gr.Textbox(
                        label="自定义提示词（可选）",
                        placeholder="例如：enhance road clarity"
                    )

                    # 跳帧配置
                    skip_frames = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=1,
                        step=1,
                        label="跳帧数",
                        info="1=处理所有帧，2=处理每隔一帧（加快处理）"
                    )

                    # 处理按钮
                    video_process_btn = gr.Button(
                        "处理视频",
                        variant="primary",
                        size="lg"
                    )

            # 输出：处理后的视频
            with gr.Row():
                video_output = gr.Video(
                    label="处理后的视频（可在线播放）",
                    format="mp4"
                )

            # 输出：处理状态和优化按钮
            with gr.Row():
                video_status = gr.Textbox(
                    label="处理状态",
                    interactive=False,
                    lines=5,
                    scale=3
                )
                enhance_video_btn = gr.Button(
                    "优化视频",
                    variant="secondary",
                    size="lg",
                    scale=1
                )

            # 优化后的视频
            with gr.Row():
                enhanced_video_output = gr.Video(
                    label="优化后的视频（可在线播放）",
                    format="mp4"
                )

            # 优化状态
            with gr.Row():
                enhance_video_status = gr.Textbox(
                    label="优化状态",
                    interactive=False,
                    lines=5
                )

            # 绑定处理函数
            video_process_btn.click(
                fn=process_video,
                inputs=[video_input, video_prompt_preset, video_custom_prompt, skip_frames],
                outputs=[video_output, video_status]
            )

            # 绑定优化函数
            enhance_video_btn.click(
                fn=lambda: enhance_video(getattr(process_video, 'last_output_path', None)),
                inputs=[],
                outputs=[enhanced_video_output, enhance_video_status]
            )

        # ============================================================
        # Tab 3: 批量处理
        # ============================================================
        with gr.Tab("批量处理"):
            gr.Markdown("""
            ## 批量处理功能
            支持批量上传和处理多张图片/多个视频文件
            """)

            # 图片批量处理
            with gr.Tab("批量图片处理"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 上传图片文件")
                        batch_image_input = gr.File(
                            label="选择图片文件（可多选）",
                            file_count="multiple",
                            file_types=SUPPORTED_IMAGE_FORMATS
                        )
                        upload_image_btn = gr.Button("上传到批量队列", variant="secondary")
                        clear_image_btn = gr.Button("清空图片队列", variant="stop")
                        list_image_btn = gr.Button("查看图片队列")

                    with gr.Column(scale=2):
                        gr.Markdown("### 处理配置")
                        batch_image_preset = gr.Radio(
                            choices=list(PROMPT_PRESETS.keys()),
                            value="标准去雾",
                            label="预设提示词"
                        )
                        batch_image_custom = gr.Textbox(
                            label="自定义提示词（可选）",
                            placeholder="例如：enhance road clarity for all images"
                        )
                        process_batch_image_btn = gr.Button("开始批量处理", variant="primary", size="lg")

                with gr.Row():
                    batch_image_status = gr.Textbox(
                        label="处理状态/文件列表",
                        interactive=False,
                        lines=10
                    )

                # 绑定函数
                # 修正：循环上传全部选中文件
                def upload_multi_images(files):
                    if not files:
                        return "❌ 请先选择图片文件"

                    # 核心修复：上传前先清空输入队列，杜绝历史残留叠加
                    input_img_dir = os.path.join(BATCH_INPUT_DIR, "images")
                    # 清空输入文件夹，彻底清零
                    for f in glob.glob(os.path.join(input_img_dir, "*")):
                        if os.path.isfile(f):
                            os.remove(f)
                    # ----------------------------------------------------

                    success_count = 0
                    # 正常写入本次选中的所有文件
                    for file in files:
                        filename = Path(file.name).name
                        dest_path = os.path.join(input_img_dir, filename)

                        # 优化：防止同名文件覆盖报错，直接覆盖或改名
                        # 如果文件已存在（理论上上面清空了不会存在，但为了多线程安全）
                        if os.path.exists(dest_path):
                            # 如果存在同名文件，自动改名
                            base, ext = os.path.splitext(filename)
                            counter = 1
                            while os.path.exists(dest_path):
                                dest_path = os.path.join(input_img_dir, f"{base}_{counter}{ext}")
                                counter += 1

                        try:
                            shutil.copy(file.name, dest_path)
                            success_count += 1
                        except Exception as e:
                            print(f"⚠️ 复制文件失败: {filename}, 错误: {e}")

                    return f"✅ 成功上传 {success_count} 张图片到队列 (已自动清空旧文件)"

                # 绑定按钮
                upload_image_btn.click(
                    fn=upload_multi_images,
                    inputs=[batch_image_input],
                    outputs=[batch_image_status]
                )

                clear_image_btn.click(
                    fn=lambda: clear_batch_files("images"),
                    inputs=[],
                    outputs=[batch_image_status]
                )

                list_image_btn.click(
                    fn=lambda: list_batch_files("images"),
                    inputs=[],
                    outputs=[batch_image_status]
                )

                process_batch_image_btn.click(
                    fn=process_batch_images,
                    inputs=[batch_image_preset, batch_image_custom],
                    outputs=[batch_image_status]
                )

            # 视频批量处理
            with gr.Tab("批量视频处理"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 上传视频文件")
                        batch_video_input = gr.File(
                            label="选择视频文件（可多选）",
                            file_count="multiple",
                            file_types=SUPPORTED_VIDEO_FORMATS
                        )
                        upload_video_btn = gr.Button("上传到批量队列", variant="secondary")
                        clear_video_btn = gr.Button("清空视频队列", variant="stop")
                        list_video_btn = gr.Button("查看视频队列")

                    with gr.Column(scale=2):
                        gr.Markdown("### 处理配置")
                        batch_video_preset = gr.Radio(
                            choices=list(PROMPT_PRESETS.keys()),
                            value="标准去雾",
                            label="预设提示词"
                        )
                        batch_video_custom = gr.Textbox(
                            label="自定义提示词（可选）",
                            placeholder="例如：enhance road clarity for all videos"
                        )
                        batch_skip_frames = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=1,
                            step=1,
                            label="跳帧数",
                            info="1=处理所有帧，2=处理每隔一帧（加快处理）"
                        )
                        process_batch_video_btn = gr.Button("开始批量处理", variant="primary", size="lg")

                with gr.Row():
                    batch_video_status = gr.Textbox(
                        label="处理状态/文件列表",
                        interactive=False,
                        lines=10
                    )

                # 绑定函数
                def upload_multi_videos(files):
                    if not files:
                        return "❌ 请先选择视频文件"

                    # 上传前清空视频输入队列
                    input_vid_dir = os.path.join(BATCH_INPUT_DIR, "videos")
                    for f in glob.glob(os.path.join(input_vid_dir, "*")):
                        if os.path.isfile(f):
                            os.remove(f)

                    success_count = 0
                    for file in files:
                        filename = Path(file.name).name
                        dest_path = os.path.join(input_vid_dir, filename)
                        shutil.copy(file, dest_path)
                        success_count += 1

                    file_list = list_batch_files("videos")
                    return f"✅ 成功上传 {success_count} 个视频文件！\n\n{file_list}"

                upload_video_btn.click(
                    fn=upload_multi_videos,
                    inputs=[batch_video_input],
                    outputs=[batch_video_status]
                )

                clear_video_btn.click(
                    fn=lambda: clear_batch_files("videos"),
                    inputs=[],
                    outputs=[batch_video_status]
                )

                list_video_btn.click(
                    fn=lambda: list_batch_files("videos"),
                    inputs=[],
                    outputs=[batch_video_status]
                )

                process_batch_video_btn.click(
                    fn=process_batch_videos,
                    inputs=[batch_video_preset, batch_video_custom, batch_skip_frames],
                    outputs=[batch_video_status]
                )

            # 批量处理工具
            with gr.Tab("批量处理工具"):
                gr.Markdown("### 批量处理管理")

                with gr.Row():
                    clear_all_btn = gr.Button("清空所有批量文件", variant="stop", size="lg")
                    open_batch_folder_btn = gr.Button("打开批量输出文件夹", variant="secondary", size="lg")

                with gr.Row():
                    batch_tool_status = gr.Textbox(
                        label="操作状态",
                        interactive=False,
                        lines=5
                    )

                # 绑定函数
                clear_all_btn.click(
                    fn=lambda: clear_batch_files("all"),
                    inputs=[],
                    outputs=[batch_tool_status]
                )

                open_batch_folder_btn.click(
                    fn=lambda: f"""✅ 批量输出文件夹路径：
图片输出：{os.path.join(BATCH_OUTPUT_DIR, "images")}
视频输出：{os.path.join(BATCH_OUTPUT_DIR, "videos")}

请手动打开上述文件夹查看处理结果。""",
                    inputs=[],
                    outputs=[batch_tool_status]
                )

        # ============================================================
        # Tab 4: 帮助信息
        # ============================================================
        with gr.Tab("帮助"):
            gr.Markdown("""
            ## 使用指南

            ### 图像处理
            1. 上传有雾霾的图像
            2. 选择预设提示词或输入自定义提示词
            3. 点击"处理图像"开始去雾（可查看实时进度条）
            4. 查看并排对比结果（左原图，右去雾图）
            5. 点击"优化图像"对去雾结果进行高质量增强
            6. 可下载去雾和优化后的图像

            ### 视频处理
            1. 上传视频文件（MP4、AVI 等格式）
            2. 选择提示词和跳帧数
            3. 点击"处理视频"开始处理（可查看实时进度条）
            4. 处理完成后直接在网页上播放结果
            5. 点击"优化视频"对去雾结果进行高质量增强
            6. 可下载去雾和优化后的视频

            ### 批量处理
            1. 切换到"批量处理"标签页
            2. 选择"批量图片处理"或"批量视频处理"
            3. 上传一个或多个文件到批量队列
            4. 配置处理参数（提示词等）
            5. 点击"开始批量处理"
            6. 处理完成后在批量输出文件夹查看结果

            ---

            ## 优化功能说明

            **图像优化**包含以下增强：
            - 锐化处理（UnsharpMask）
            - 对比度增强（+10%）
            - 色彩饱和度增强（+5%）

            **视频优化**：
            - 逐帧应用图像优化算法
            - 保持原始视频分辨率和帧率
            - 输出到 `final_ai_enhanced` 文件夹

            ---

            ## 推荐提示词

            ### 驾驶场景
            - `enhance road clarity` - 增强道路清晰度
            - `enhance traffic sign visibility` - 增强交通标志

            ### 摄影场景
            - `remove light haze` - 轻微去雾（保留意境）
            - `preserve landscape atmosphere` - 保留风景大气感

            ### 监控场景
            - `remove heavy haze` - 强力去雾
            - `enhance visibility` - 增强可见度

            ---

            ## ⚡ 性能提示

            - **GPU 加速**：使用 GPU 处理速度快 10-30 倍
            - **视频跳帧**：处理大视频时，可用跳帧加快处理
            - **分辨率**：支持 4K 分辨率，但会占用更多显存
            - **批量处理**：建议分批处理大量文件，避免内存不足

            ---

            ## 📂 输出文件位置

            所有文件都保存在项目目录中：

            | 类型 | 位置 |
            |------|------|
            | 输入图像 | `images/` |
            | 去雾图像 | `outputs/` |
            | 输入视频 | `videos/` |
            | 去雾视频 | `outputs/` |
            | 优化图像 | `final_ai_enhanced/` |
            | 优化视频 | `final_ai_enhanced/` |
            | 批量输入 | `batch_input/` |
            | 批量输出 | `batch_output/` |

            ---

            ## 🔍 文件说明

            - **输入图像** (`images/`)：保存所有上传的图像
            - **去雾结果** (`outputs/`)：保存去雾后的图像和视频
            - **输入视频** (`videos/`)：保存所有上传的视频
            - **优化结果** (`final_ai_enhanced/`)：保存优化后的图像和视频
            - **批量输入** (`batch_input/`)：保存批量处理的输入文件
            - **批量输出** (`batch_output/`)：保存批量处理的输出结果

            """)

        # 页脚
        gr.Markdown("""
        ---
        **HazeCLIP** - 由 CLIP + MSBDN 驱动的智能去雾系统

        📧 反馈 | 📚 文档 | 🔗 GitHub
        """)

    return demo


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    print("启动 HazeCLIP 前端界面...\n")

    # 确保所有文件夹存在
    ensure_dirs()

    print(f"项目文件夹结构：")
    print(f"  输入图像: {INPUT_IMAGES_DIR}/")
    print(f"  去雾结果: {DEHAZED_OUTPUT_DIR}/")
    print(f"  输入视频: {INPUT_VIDEOS_DIR}/")
    print(f"  优化结果: {ENHANCE_OUTPUT_DIR}/")
    print(f"  批量输入: {BATCH_INPUT_DIR}/")
    print(f"  批量输出: {BATCH_OUTPUT_DIR}/")
    print()

    demo = create_interface()

    # 启动服务
    demo.launch(share=False, server_port=7861)