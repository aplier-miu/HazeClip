"""
HazeCLIP 视频去雾处理模块
支持 MP4/AVI 等常见视频格式
使用 OpenCV 进行帧提取和视频编码
"""

import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from pathlib import Path
import glob
from torchvision.transforms import Compose, ToTensor, Normalize, Resize, InterpolationMode
from CLIP import clip
from modules.MSBDN import MSBDN
from omegaconf import OmegaConf


class VideoDehazer:
    """视频去雾处理类"""

    def __init__(self, config_path, device=None, skip_frames=1):
        """
        初始化视频去雾处理器

        参数：
        - config_path: 配置文件路径 (e.g., "configs/inference.yaml")
        - device: 运行设备 ("cuda" 或 "cpu")
        - skip_frames: 跳帧数 (1=处理所有帧, 2=处理每隔一帧)
        """
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.skip_frames = skip_frames

        # 加载配置
        self.cfg = OmegaConf.load(config_path)

        # 初始化模型和编码器
        self._initialize_models()

        # 定义图像预处理
        self._setup_transforms()

    def _initialize_models(self):
        """初始化 CLIP 和 MSBDN 模型"""
        print("📦 初始化模型...")

        # 加载 CLIP
        print("  加载 CLIP 编码器...")
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        self.clip_model.eval()

        # 加载 MSBDN
        print("  加载 MSBDN 去雾模型...")
        self.model = MSBDN().to(self.device).eval()

        # 加载权重
        state_dict = torch.load(self.cfg.weight, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=False)

        print("✅ 模型初始化完成\n")

    def _setup_transforms(self):
        """设置图像预处理和后处理参数"""
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073])
        self.std = np.array([0.26862954, 0.26130258, 0.27577711])

        self.transform = Compose([
            lambda img: img.convert("RGB") if isinstance(img, Image.Image) else Image.fromarray(img).convert("RGB"),
            ToTensor(),
            Normalize(tuple(self.mean), tuple(self.std))
        ])

    def _encode_text(self, prompt):
        """编码文本提示"""
        text_tokens = clip.tokenize([prompt]).to(self.device)
        with torch.no_grad():
            text_embedding = self.clip_model.encode_text(text_tokens)
        return text_embedding

    def _dehaze_frame(self, frame, text_embedding):
        """
        对单帧进行去雾处理

        参数：
        - frame: BGR 格式的 numpy 数组 (H, W, 3)
        - text_embedding: CLIP 编码的文本向量

        返回：
        - 去雾后的 BGR 格式 numpy 数组
        """
        # 转换为 RGB PIL Image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        # 预处理
        haze_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        _, _, h, w = haze_tensor.shape

        # 调整到 16 的倍数
        h_adjusted = h // 16 * 16
        w_adjusted = w // 16 * 16
        haze_tensor = Resize(
            (h_adjusted, w_adjusted),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        )(haze_tensor)

        # 推理
        with torch.no_grad():
            output = self.model(haze_tensor, text_embedding).squeeze(0)

        # 恢复原始尺寸
        output = Resize(
            (h, w),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        )(output.unsqueeze(0)).squeeze(0)

        # 反归一化
        output = output.permute(1, 2, 0).cpu().numpy()
        output = output * self.std + self.mean
        output = np.clip(output, 0.0, 1.0)

        # 转换为 uint8 BGR
        output_bgr = cv2.cvtColor((output * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        return output_bgr

    def process_video(self, input_video, output_video, prompt=None):
        """
        处理视频文件

        参数：
        - input_video: 输入视频路径
        - output_video: 输出视频路径
        - prompt: 文本提示 (如果为 None，使用配置文件中的默认值)
        """
        # 获取提示词
        prompt = prompt or self.cfg.get("prompt", "remove haze")
        print(f"📝 文本提示: {prompt}")

        # 编码文本
        print("🔄 编码文本提示...")
        text_embedding = self._encode_text(prompt)

        # 打开输入视频
        print(f"\n📂 打开输入视频: {input_video}")
        cap = cv2.VideoCapture(input_video)

        if not cap.isOpened():
            raise RuntimeError(f"❌ 无法打开视频: {input_video}")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"  分辨率: {width}x{height}")
        print(f"  帧率: {fps} fps")
        print(f"  总帧数: {total_frames}")
        print(f"  时长: {total_frames/fps:.1f} 秒")

        # 创建输出文件夹
        os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)

        # ============================================================
        # 关键改进：改进视频编码（多格式兼容）
        # ============================================================

        out = None

        # 方法 1：使用 H.264 编码（最兼容）
        print("\n🔧 尝试 H.264 编码...")
        fourcc = cv2.VideoWriter_fourcc(*'H264')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # 如果 H264 不可用，尝试 MJPEG
        if not out.isOpened():
            print("⚠️  H.264 编码不可用，尝试 MJPEG...")
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # 如果都不可用，尝试 MP4V
        if not out.isOpened():
            print("⚠️  MJPEG 编码不可用，尝试 MP4V...")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # 最后的选择：使用 DIVX
        if not out.isOpened():
            print("⚠️  MP4V 编码不可用，尝试 DIVX...")
            fourcc = cv2.VideoWriter_fourcc(*'DIVX')
            out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        if not out.isOpened():
            cap.release()
            raise RuntimeError(f"❌ 无法创建输出视频: {output_video}\n请确保系统安装了视频编码库")

        print(f"✅ 使用编码: {chr(fourcc & 0xFF)}{chr((fourcc >> 8) & 0xFF)}{chr((fourcc >> 16) & 0xFF)}{chr((fourcc >> 24) & 0xFF)}")

        print(f"\n📹 开始处理视频...")
        print(f"  输出视频: {output_video}\n")

        # 处理视频帧
        frame_count = 0
        processed_frames = 0

        with tqdm(total=total_frames, desc="处理进度") as pbar:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                frame_count += 1

                # 根据 skip_frames 决定是否处理
                if frame_count % self.skip_frames == 0:
                    # 处理这一帧
                    dehazed_frame = self._dehaze_frame(frame, text_embedding)
                    out.write(dehazed_frame)
                    processed_frames += 1
                else:
                    # 跳过这一帧，直接写入原始帧（保持视频流畅）
                    out.write(frame)

                pbar.update(1)

        # 释放资源
        cap.release()
        out.release()

        print(f"\n✅ 处理完成！")
        print(f"  处理帧数: {processed_frames}/{total_frames}")
        print(f"  输出路径: {output_video}")

        # 检查文件大小
        if os.path.exists(output_video):
            file_size = os.path.getsize(output_video) / (1024 * 1024)
            print(f"  文件大小: {file_size:.2f} MB")

            # 验证输出文件
            test_cap = cv2.VideoCapture(output_video)
            if test_cap.isOpened():
                print(f"  ✅ 输出文件有效！")
                test_cap.release()
            else:
                print(f"  ⚠️  输出文件可能损坏！")
        else:
            print(f"  ❌ 输出文件未找到！")

    def process_batch_videos(self, input_folder, output_folder, prompt=None):
        """
        批量处理视频文件夹中的所有视频

        参数：
        - input_folder: 输入视频文件夹
        - output_folder: 输出视频文件夹
        - prompt: 文本提示
        """
        # 获取提示词
        prompt = prompt or self.cfg.get("prompt", "remove haze")

        # 创建输出文件夹
        os.makedirs(output_folder, exist_ok=True)

        # 查找所有视频文件
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv', '*.wmv']
        video_files = []

        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(input_folder, ext)))
            video_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))

        if not video_files:
            print(f"⚠️  未找到视频文件: {input_folder}")
            return

        print(f"📂 找到 {len(video_files)} 个视频文件\n")

        # 处理每个视频
        for i, video_file in enumerate(video_files, 1):
            print(f"\n{'=' * 60}")
            print(f"📹 处理视频 {i}/{len(video_files)}")
            print(f"{'=' * 60}")

            try:
                input_path = video_file
                output_filename = os.path.basename(video_file)
                output_path = os.path.join(output_folder, output_filename)

                self.process_video(input_path, output_path, prompt)

            except Exception as e:
                print(f"❌ 处理失败: {str(e)}")
                continue

        print(f"\n{'=' * 60}")
        print(f"✅ 所有视频处理完成！")
        print(f"{'=' * 60}")


# ============================================================
# 使用示例
# ============================================================

if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/inference.yaml",
                        help="配置文件路径")
    parser.add_argument("--input", type=str, default="videos/",
                        help="输入视频路径或文件夹")
    parser.add_argument("--output", type=str, default="outputs/",
                        help="输出视频路径或文件夹")
    parser.add_argument("--prompt", type=str, default=None,
                        help="文本提示")
    parser.add_argument("--skip-frames", type=int, default=1,
                        help="跳帧数 (1=处理所有帧, 2=处理每隔一帧)")
    parser.add_argument("--batch", action="store_true",
                        help="批量处理模式")

    args = parser.parse_args()

    # 初始化视频去雾处理器
    dehazer = VideoDehazer(
        config_path=args.config,
        skip_frames=args.skip_frames
    )

    # 处理视频
    if args.batch:
        # 批量处理
        dehazer.process_batch_videos(
            input_folder=args.input,
            output_folder=args.output,
            prompt=args.prompt
        )
    else:
        # 单个视频处理
        dehazer.process_video(
            input_video=args.input,
            output_video=args.output,
            prompt=args.prompt
        )