from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2

from minesweeper_recognition_backend import (
    DEFAULT_COLS,
    DEFAULT_REGION,
    DEFAULT_ROWS,
    TEMPLATE_SIZE,
    BoardGeometry,
    crop_cell,
    preprocess_cell,
    capture_region,
)

OUTPUT_ROOT = Path("sampled_cells")
SAVE_RAW_CELLS = True
SAVE_PROCESSED_CELLS = True


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_default_geometry() -> BoardGeometry:
    x0, y0, x1, y1 = DEFAULT_REGION
    return BoardGeometry(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        rows=DEFAULT_ROWS,
        cols=DEFAULT_COLS,
    )


def save_cells(geom: BoardGeometry, output_root: Path) -> Path:
    cropped_img, resolved_geom = capture_region(geom)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"sample_{timestamp}"
    raw_dir = run_dir / "raw_cells"
    processed_dir = run_dir / "processed_cells"

    ensure_dir(run_dir)
    if SAVE_RAW_CELLS:
        ensure_dir(raw_dir)
    if SAVE_PROCESSED_CELLS:
        ensure_dir(processed_dir)

    cv2.imwrite(str(run_dir / "board_region.png"), cropped_img)

    metadata_lines = [
        f"window_title_keyword={resolved_geom.window_title_keyword}",
        f"relative_region=({resolved_geom.x0}, {resolved_geom.y0}) -> ({resolved_geom.x1}, {resolved_geom.y1})",
        f"screen_region=({resolved_geom.screen_x0}, {resolved_geom.screen_y0}) -> ({resolved_geom.screen_x1}, {resolved_geom.screen_y1})",
        f"client_size={resolved_geom.capture_width} x {resolved_geom.capture_height}",
        f"grid={resolved_geom.rows} x {resolved_geom.cols}",
        f"cell_size={resolved_geom.cell_w:.4f} x {resolved_geom.cell_h:.4f}",
        f"template_size={TEMPLATE_SIZE[0]} x {TEMPLATE_SIZE[1]}",
    ]

    for r in range(resolved_geom.rows):
        for c in range(resolved_geom.cols):
            cell = crop_cell(cropped_img, resolved_geom, r, c)
            raw_name = f"cell_r{r:02d}_c{c:02d}.png"
            proc_name = f"cell_r{r:02d}_c{c:02d}_{TEMPLATE_SIZE[0]}x{TEMPLATE_SIZE[1]}.png"

            if SAVE_RAW_CELLS:
                cv2.imwrite(str(raw_dir / raw_name), cell)

            if SAVE_PROCESSED_CELLS:
                processed = preprocess_cell(cell, use_color=True)
                if processed is not None:
                    cv2.imwrite(str(processed_dir / proc_name), processed)

    (run_dir / "metadata.txt").write_text("\n".join(metadata_lines), encoding="utf-8")
    return run_dir


def main() -> None:
    geom = build_default_geometry()
    run_dir = save_cells(geom, OUTPUT_ROOT)
    print(f"采样完成: {run_dir}")
    print(f"原始格子目录: {run_dir / 'raw_cells'}")
    print(f"标准化格子目录: {run_dir / 'processed_cells'}")
    print("建议优先从 processed_cells 里挑选更稳定的模板，再放进 templates_png。")


if __name__ == "__main__":
    main()
