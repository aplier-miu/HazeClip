import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# ================= 配置区域 =================
INPUT_DIR = "outputs"
OUTPUT_DIR = "final_ai_enhanced"
SCALE = 1
# ============================================

def enhance_with_pil(img_cv2):
    # 颜色转换 BGR -> RGB
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # 放大
    w, h = pil_img.size
    pil_img = pil_img.resize((int(w*SCALE), int(h*SCALE)), Image.Resampling.LANCZOS)

    # 专业锐化
    pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

    # 对比度增强
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(1.1)

    # 转回 BGR
    enhanced_img = np.array(pil_img)
    enhanced_img = cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR)
    return enhanced_img

def process_video(input_path, output_path):
    # 关闭无用的警告
    cv2.setLogLevel(0)

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    new_w, new_h = int(w*SCALE), int(h*SCALE)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (new_w, new_h))

    print("🎬 视频处理中（每帧都用PIL高质量增强）...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        enhanced = enhance_with_pil(frame)
        out.write(enhanced)

    cap.release()
    out.release()

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for filename in os.listdir(INPUT_DIR):
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        # 图片
        if filename.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
            print(f"🖼️ 处理: {filename}")
            img = cv2.imread(input_path)
            res = enhance_with_pil(img)
            cv2.imwrite(output_path, res, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # 视频
        elif filename.lower().endswith(('.mp4','.avi','.mov','.mkv')):
            print(f"🎬 处理: {filename}")
            out_vid = os.path.join(OUTPUT_DIR, os.path.splitext(filename)[0] + "_enhanced.mp4")
            process_video(input_path, out_vid)

    print("\n🎉 全部完成！图片+视频都已高质量增强！")

if __name__ == "__main__":
    main()