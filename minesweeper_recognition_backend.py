from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pyautogui
import win32gui
from PIL import ImageGrab

from minesweeper_board import Board, InferenceResult, Pos

TEMPLATE_DIR = "templates_png"
DEFAULT_ROWS = 16
DEFAULT_COLS = 30
DEFAULT_REGION = (15, 69, 615, 389)
WINDOW_TITLE_KEYWORD = "Minesweeper Arbiter"

TEMPLATE_SIZE = (20, 20)
USE_COLOR = True
MATCH_METHOD = "mae"
SHOW_LABELS = True
SHOW_SCORE = True

STATE_MAP = {
    "closed": -2,
    "flag": -1,
    "type0": 0,
    "type1": 1,
    "type2": 2,
    "type3": 3,
    "type4": 4,
    "type5": 5,
    "type6": 6,
    "type7": 7,
    "type8": 8,
    "mine": 9,
    "mine_red": 10,
}

VALID_TEMPLATE_NAMES = [
    "closed",
    "flag",
    "type0",
    "type1",
    "type2",
    "type3",
    "type4",
    "type5",
    "type6",
    "type7",
    "type8",
]

NON_NUMBER_TEMPLATE_NAMES = ["closed", "flag", "type0"]
NUMBER_TEMPLATE_NAMES = ["type1", "type2", "type3", "type4", "type5", "type6", "type7", "type8"]
COLOR_NUMBER_TEMPLATE_NAMES = ["type1", "type2", "type3", "type4", "type5", "type6"]

user32 = ctypes.windll.user32


def enable_high_dpi_awareness() -> None:
    # Prefer Per-Monitor V2 so Win32 coordinates and screenshots use physical pixels.
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass

    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


enable_high_dpi_awareness()


@dataclass
class BoardGeometry:
    x0: int
    y0: int
    x1: int
    y1: int
    rows: int
    cols: int
    window_title_keyword: str = WINDOW_TITLE_KEYWORD
    capture_screen_x: int = 0
    capture_screen_y: int = 0
    capture_width: int = 0
    capture_height: int = 0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def cell_w(self) -> float:
        return self.width / self.cols

    @property
    def cell_h(self) -> float:
        return self.height / self.rows

    @property
    def screen_x0(self) -> int:
        return self.capture_screen_x + self.x0

    @property
    def screen_y0(self) -> int:
        return self.capture_screen_y + self.y0

    @property
    def screen_x1(self) -> int:
        return self.capture_screen_x + self.x1

    @property
    def screen_y1(self) -> int:
        return self.capture_screen_y + self.y1

    def cell_rect(self, r: int, c: int):
        x_start = int(round(c * self.cell_w))
        x_end = int(round((c + 1) * self.cell_w))
        y_start = int(round(r * self.cell_h))
        y_end = int(round((r + 1) * self.cell_h))
        return x_start, y_start, x_end, y_end


@dataclass
class RecognitionResult:
    geometry: BoardGeometry
    captured_image: np.ndarray
    preview_image: np.ndarray
    recognized_state: np.ndarray
    board_info: list[list[dict]]


@dataclass
class BoardAnalysis:
    board: Board
    consistency_errors: list[str]
    inference: InferenceResult
    probability_matrix: np.ndarray


@dataclass
class ClickAction:
    pos: Pos
    button: str
    screen_x: int
    screen_y: int


def find_window_by_title(keyword: str) -> Optional[int]:
    result: list[int] = []

    def enum_handler(hwnd, _):
        title = win32gui.GetWindowText(hwnd)
        if keyword.lower() in title.lower() and win32gui.IsWindowVisible(hwnd):
            result.append(hwnd)

    win32gui.EnumWindows(enum_handler, None)
    return result[0] if result else None


def get_client_rect_on_screen(hwnd: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    screen_left, screen_top = win32gui.ClientToScreen(hwnd, (0, 0))
    return screen_left, screen_top, screen_left + (right - left), screen_top + (bottom - top)


def capture_window_client(hwnd: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    client_rect = get_client_rect_on_screen(hwnd)
    pil_img = ImageGrab.grab(bbox=client_rect, all_screens=True)
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), client_rect


def load_templates(template_dir: str, use_color: bool = True):
    template_dir_path = Path(template_dir)
    if not template_dir_path.exists():
        raise FileNotFoundError(f"Template directory does not exist: {template_dir_path}")

    templates = {}
    for png_path in sorted(template_dir_path.glob("*.png")):
        name = png_path.stem
        if name not in VALID_TEMPLATE_NAMES:
            continue

        read_mode = cv2.IMREAD_COLOR if use_color else cv2.IMREAD_GRAYSCALE
        img = cv2.imread(str(png_path), read_mode)
        if img is None:
            continue

        templates[name] = cv2.resize(img, TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)

    if not templates:
        raise RuntimeError("No templates were loaded successfully.")
    return templates


def capture_region(geom: BoardGeometry) -> tuple[np.ndarray, BoardGeometry]:
    if geom.width <= 0 or geom.height <= 0:
        raise ValueError("The capture region must have positive width and height.")

    hwnd = find_window_by_title(geom.window_title_keyword)
    if hwnd is None:
        raise RuntimeError(f"Window not found: {geom.window_title_keyword}")

    full_img, client_rect = capture_window_client(hwnd)
    client_left, client_top, client_right, client_bottom = client_rect
    client_width = client_right - client_left
    client_height = client_bottom - client_top

    if geom.x0 < 0 or geom.y0 < 0 or geom.x1 > client_width or geom.y1 > client_height:
        raise ValueError(
            "Relative region is outside the captured window client area. "
            f"region=({geom.x0}, {geom.y0}) -> ({geom.x1}, {geom.y1}), "
            f"client_size={client_width} x {client_height}"
        )

    cropped = full_img[geom.y0:geom.y1, geom.x0:geom.x1].copy()
    resolved_geom = replace(
        geom,
        capture_screen_x=client_left,
        capture_screen_y=client_top,
        capture_width=client_width,
        capture_height=client_height,
    )
    return cropped, resolved_geom


def crop_cell(img: np.ndarray, geom: BoardGeometry, r: int, c: int):
    x0, y0, x1, y1 = geom.cell_rect(r, c)
    return img[y0:y1, x0:x1].copy()


def preprocess_cell(cell: np.ndarray, use_color: bool = True):
    h, w = cell.shape[:2]
    if h < 6 or w < 6:
        return None

    pad_x = max(1, int(round(w * 0.08)))
    pad_y = max(1, int(round(h * 0.08)))
    x0, y0 = pad_x, pad_y
    x1, y1 = w - pad_x, h - pad_y
    cropped = cell if x1 <= x0 or y1 <= y0 else cell[y0:y1, x0:x1]

    resized = cv2.resize(cropped, TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
    if not use_color:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return resized


def score_mae(a, b):
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def score_mse(a, b):
    diff = a.astype(np.float32) - b.astype(np.float32)
    return float(np.mean(diff * diff))


def score_ncc(a, b):
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.sum(a * b) / denom)


def compare_with_templates(cell_proc, templates, method="mae"):
    scores = []
    for name, tmpl in templates.items():
        if method == "mae":
            score = score_mae(cell_proc, tmpl)
        elif method == "mse":
            score = score_mse(cell_proc, tmpl)
        elif method == "ncc":
            score = score_ncc(cell_proc, tmpl)
        else:
            raise ValueError(f"Unknown match method: {method}")
        scores.append((name, score))

    if method in ("mae", "mse"):
        scores.sort(key=lambda item: item[1])
    else:
        scores.sort(key=lambda item: -item[1])

    best = scores[0]
    second = scores[1] if len(scores) > 1 else None
    return best, second, scores


def build_foreground_mask(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat_mask = hsv[:, :, 1] > 60
    dark_mask = hsv[:, :, 2] < 140
    return sat_mask | dark_mask


def extract_color_signature(img_bgr: np.ndarray) -> Optional[dict]:
    mask = build_foreground_mask(img_bgr)
    pixel_count = int(mask.sum())
    if pixel_count < 12:
        return None

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_bgr = img_bgr[mask].mean(axis=0)
    mean_hsv = hsv[mask].mean(axis=0)
    mask_ratio = pixel_count / float(mask.size)
    return {
        "mean_bgr": mean_bgr,
        "mean_hsv": mean_hsv,
        "mask_ratio": mask_ratio,
        "pixel_count": pixel_count,
    }


def build_number_color_profiles(templates: dict[str, np.ndarray]) -> dict[str, dict]:
    profiles = {}
    for name in COLOR_NUMBER_TEMPLATE_NAMES:
        template = templates.get(name)
        if template is None:
            continue
        signature = extract_color_signature(template)
        if signature is not None:
            profiles[name] = signature
    return profiles


def score_color_signature(signature: dict, profile: dict) -> float:
    bgr_dist = float(np.linalg.norm(signature["mean_bgr"] - profile["mean_bgr"]))
    hsv_dist = float(np.linalg.norm(signature["mean_hsv"] - profile["mean_hsv"]))
    ratio_dist = abs(signature["mask_ratio"] - profile["mask_ratio"])
    return bgr_dist + 0.35 * hsv_dist + 180.0 * ratio_dist


def classify_number_by_color(cell_proc: np.ndarray, color_profiles: dict[str, dict]) -> Optional[dict]:
    signature = extract_color_signature(cell_proc)
    if signature is None:
        return None

    scores = []
    for name, profile in color_profiles.items():
        scores.append((name, score_color_signature(signature, profile)))

    if not scores:
        return None

    scores.sort(key=lambda item: item[1])
    best_name, best_score = scores[0]
    second_name, second_score = scores[1] if len(scores) > 1 else (None, None)
    margin = None if second_score is None else second_score - best_score

    if best_score > 140:
        return None
    if margin is not None and margin < 8:
        return None

    return {
        "name": best_name,
        "state": STATE_MAP.get(best_name, 99),
        "score": best_score,
        "second_name": second_name,
        "second_score": second_score,
        "margin": margin,
    }


def classify_cell(cell_bgr, templates, color_profiles=None, use_color=True, method="mae"):
    cell_proc = preprocess_cell(cell_bgr, use_color=use_color)
    if cell_proc is None:
        return {
            "name": "unknown",
            "state": 99,
            "score": None,
            "second_name": None,
            "second_score": None,
            "margin": None,
        }

    color_signature = extract_color_signature(cell_proc) if color_profiles is not None else None

    non_number_templates = {name: templates[name] for name in NON_NUMBER_TEMPLATE_NAMES if name in templates}
    best, second, _ = compare_with_templates(cell_proc, non_number_templates, method=method)
    best_name, best_score = best
    second_name, second_score = second if second is not None else (None, None)

    if best_name == "closed" and best_score < 32:
        margin = None if second is None else second_score - best_score
        return {
            "name": best_name,
            "state": STATE_MAP.get(best_name, 99),
            "score": best_score,
            "second_name": second_name,
            "second_score": second_score,
            "margin": margin,
        }

    if best_name == "flag" and best_score < 42:
        margin = None if second is None else second_score - best_score
        return {
            "name": best_name,
            "state": STATE_MAP.get(best_name, 99),
            "score": best_score,
            "second_name": second_name,
            "second_score": second_score,
            "margin": margin,
        }

    if color_profiles is not None and color_signature is not None:
        color_result = classify_number_by_color(cell_proc, color_profiles)
        if color_result is not None:
            return color_result

    # Only accept type0 early when the cell lacks a strong digit-colored foreground.
    if best_name == "type0" and best_score < 42:
        mask_ratio = color_signature["mask_ratio"] if color_signature is not None else 0.0
        pixel_count = color_signature["pixel_count"] if color_signature is not None else 0
        if pixel_count <= 12 or mask_ratio < 0.08:
            margin = None if second is None else second_score - best_score
            return {
                "name": best_name,
                "state": STATE_MAP.get(best_name, 99),
                "score": best_score,
                "second_name": second_name,
                "second_score": second_score,
                "margin": margin,
            }

    best, second, _ = compare_with_templates(cell_proc, templates, method=method)
    best_name, best_score = best
    second_name, second_score = second if second is not None else (None, None)

    if second is None:
        margin = None
    elif method in ("mae", "mse"):
        margin = second_score - best_score
    else:
        margin = best_score - second_score

    return {
        "name": best_name,
        "state": STATE_MAP.get(best_name, 99),
        "score": best_score,
        "second_name": second_name,
        "second_score": second_score,
        "margin": margin,
    }


def state_to_template_name(state: int) -> str:
    if state == -2:
        return "closed"
    if state == -1:
        return "flag"
    if 0 <= state <= 8:
        return f"type{state}"
    if state == 9:
        return "mine"
    if state == 10:
        return "mine_red"
    return "unknown"


def info_from_state(state: int) -> dict:
    return {
        "name": state_to_template_name(state),
        "state": state,
        "score": None,
        "second_name": None,
        "second_score": None,
        "margin": None,
    }


def should_classify_cell(
    board: Optional[Board],
    geom: BoardGeometry,
    r: int,
    c: int,
    incremental: bool,
) -> bool:
    if board is None or not incremental:
        return True
    if board.rows != geom.rows or board.cols != geom.cols:
        return True

    current_state = int(board.state[r, c])
    return current_state in (-2, 99)


def draw_grid_overlay(img, geom: BoardGeometry):
    vis = img.copy()

    for r in range(geom.rows + 1):
        y = int(round(r * geom.cell_h))
        cv2.line(vis, (0, y), (geom.width, y), (0, 255, 0), 1)

    for c in range(geom.cols + 1):
        x = int(round(c * geom.cell_w))
        cv2.line(vis, (x, 0), (x, geom.height), (0, 255, 0), 1)

    return vis


class TemplateMatchingRecognizer:
    def __init__(
        self,
        template_dir: str = TEMPLATE_DIR,
        use_color: bool = USE_COLOR,
        match_method: str = MATCH_METHOD,
    ):
        self.use_color = use_color
        self.match_method = match_method
        self.templates = load_templates(template_dir, use_color=use_color)
        self.number_color_profiles = build_number_color_profiles(self.templates)

    def recognize_board(
        self,
        geom: BoardGeometry,
        board: Optional[Board] = None,
        incremental: bool = False,
    ) -> RecognitionResult:
        img, resolved_geom = capture_region(geom)
        if board is not None and board.rows == resolved_geom.rows and board.cols == resolved_geom.cols:
            recognized_state = board.copy_state()
            board_info = [
                [info_from_state(int(recognized_state[r, c])) for c in range(resolved_geom.cols)]
                for r in range(resolved_geom.rows)
            ]
        else:
            recognized_state = np.full((resolved_geom.rows, resolved_geom.cols), 99, dtype=np.int16)
            board_info = [
                [info_from_state(99) for _ in range(resolved_geom.cols)]
                for _ in range(resolved_geom.rows)
            ]

        for r in range(resolved_geom.rows):
            for c in range(resolved_geom.cols):
                if not should_classify_cell(board, resolved_geom, r, c, incremental):
                    continue
                cell = crop_cell(img, resolved_geom, r, c)
                info = classify_cell(
                    cell,
                    self.templates,
                    color_profiles=self.number_color_profiles,
                    use_color=self.use_color,
                    method=self.match_method,
                )
                recognized_state[r, c] = info["state"]
                board_info[r][c] = info

        preview_image = draw_grid_overlay(img, resolved_geom)
        return RecognitionResult(
            geometry=resolved_geom,
            captured_image=img,
            preview_image=preview_image,
            recognized_state=recognized_state,
            board_info=board_info,
        )


def analyze_recognized_state(
    recognized_state: np.ndarray,
    board: Optional[Board] = None,
    total_mines: Optional[int] = None,
) -> BoardAnalysis:
    rows, cols = recognized_state.shape
    if board is None or board.rows != rows or board.cols != cols:
        board = Board(rows=rows, cols=cols, total_mines=total_mines)

    board.update_from_recognition(recognized_state)
    consistency_errors = board.check_local_consistency()
    inference = board.infer_next_moves()
    probability_matrix = board.prob.copy()

    return BoardAnalysis(
        board=board,
        consistency_errors=consistency_errors,
        inference=inference,
        probability_matrix=probability_matrix,
    )


def cell_center_on_screen(geom: BoardGeometry, pos: Pos) -> tuple[int, int]:
    x = int(round(geom.screen_x0 + (pos.c + 0.5) * geom.cell_w))
    y = int(round(geom.screen_y0 + (pos.r + 0.5) * geom.cell_h))
    return x, y


def build_click_actions(geom: BoardGeometry, analysis: BoardAnalysis) -> list[ClickAction]:
    actions: list[ClickAction] = []

    for pos in sorted(analysis.inference.must_flag, key=lambda item: (item.r, item.c)):
        x, y = cell_center_on_screen(geom, pos)
        actions.append(ClickAction(pos=pos, button="right", screen_x=x, screen_y=y))

    for pos in sorted(analysis.inference.safe_to_open, key=lambda item: (item.r, item.c)):
        x, y = cell_center_on_screen(geom, pos)
        actions.append(ClickAction(pos=pos, button="left", screen_x=x, screen_y=y))

    return actions


def execute_click_actions(actions: list[ClickAction], click_interval: float = 0.05) -> int:
    for action in actions:
        pyautogui.click(x=action.screen_x, y=action.screen_y, button=action.button, interval=click_interval)
    return len(actions)
