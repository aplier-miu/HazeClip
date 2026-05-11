import os
import glob
import torch
import torchvision
from CLIP import clip
from PIL import Image
from tqdm import tqdm
from modules.MSBDN import MSBDN
from omegaconf import OmegaConf
from argparse import ArgumentParser
from torchvision.transforms import Compose, ToTensor, Normalize, Resize, InterpolationMode

def _convert_image_to_rgb(img):
    return img.convert("RGB")

transform = Compose([
    _convert_image_to_rgb,
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ------------------------------
# 🔥 加载 CLIP，用于理解文本指令
# ------------------------------
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

def dehaze(model, image_path, folder, text_embedding):
    haze = Image.open(image_path)
    haze = transform(haze).unsqueeze(0).to(device)
    _, _, h, w = haze.shape

    haze = Resize((h // 16 * 16, w // 16 * 16), interpolation=InterpolationMode.BICUBIC, antialias=True)(haze)

    # ------------------------------
    # 🔥 关键：把文本特征传入模型
    # ------------------------------
    out = model(haze, text_embedding).squeeze(0)

    out = Resize((h, w), interpolation=InterpolationMode.BICUBIC, antialias=True)(out)

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).to(device)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).to(device)

    out = out.permute(1, 2, 0) * std + mean
    out = torch.clamp(out, 0.0, 1.0)

    store_path = os.path.join(folder, os.path.basename(image_path))
    torchvision.utils.save_image(out.permute(2, 0, 1), store_path)

def main(args):
    cfg = OmegaConf.load(args.config)

    # ------------------------------
    # 🔥 优先使用命令行传入的 prompt，如果没有则使用配置文件中的
    # ------------------------------
    prompt = args.prompt if args.prompt else cfg.get("prompt", "enhance road and lane lines")
    print("当前指令：", prompt)

    # 文本编码为向量
    text_tokens = clip.tokenize([prompt]).to(device)
    with torch.no_grad():
        text_embedding = clip_model.encode_text(text_tokens)

    model = MSBDN()
    state_dict = torch.load(cfg.weight, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    os.makedirs(cfg.output_folder, exist_ok=True)
    images = glob.glob(os.path.join(cfg.input_folder, '*.[jp][pn]g'))

    with torch.no_grad():
        for image in tqdm(images):
            dehaze(model, image, cfg.output_folder, text_embedding)

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--prompt", type=str, default=None, help="文本提示，用于引导去雾效果")
    args = parser.parse_args()
    main(args)