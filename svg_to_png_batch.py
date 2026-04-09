import os
from pathlib import Path
from io import BytesIO

import cairosvg
from PIL import Image

# ======== 配置区 ========

INPUT_DIR = "templates_svg"     # 存放 svg 的目录
OUTPUT_DIR = "templates_png"    # 输出 png 的目录

# 输出固定尺寸
OUT_SIZE = (24, 24)             # 你可以改成 (32, 32) / (48, 48) / (64, 64)

# 背景是否保留透明
KEEP_ALPHA = True               # True: RGBA, False: 转白底 RGB


def svg_to_png_fixed_size(svg_path: Path, png_path: Path, out_size=(64, 64), keep_alpha=True):
    """
    将单个 SVG 渲染为固定大小 PNG
    """
    # 先渲染成 PNG 二进制
    png_bytes = cairosvg.svg2png(
        url=str(svg_path),
        output_width=out_size[0],
        output_height=out_size[1],
    )

    # 用 PIL 打开并确保尺寸一致
    img = Image.open(BytesIO(png_bytes)).convert("RGBA")
    img = img.resize(out_size, Image.LANCZOS)

    if not keep_alpha:
        bg = Image.new("RGBA", out_size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")

    img.save(png_path)


def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    svg_files = sorted(input_dir.glob("*.svg"))
    if not svg_files:
        raise FileNotFoundError(f"在目录 {input_dir} 中没有找到 svg 文件")

    print(f"找到 {len(svg_files)} 个 SVG 文件")
    print(f"输出目录: {output_dir.resolve()}")
    print(f"输出尺寸: {OUT_SIZE[0]} x {OUT_SIZE[1]}")
    print()

    for svg_file in svg_files:
        png_file = output_dir / (svg_file.stem + ".png")
        svg_to_png_fixed_size(svg_file, png_file, OUT_SIZE, KEEP_ALPHA)
        print(f"[OK] {svg_file.name} -> {png_file.name}")

    print("\n全部完成。")


if __name__ == "__main__":
    main()