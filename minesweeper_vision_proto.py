import cv2
import numpy as np
from dataclasses import dataclass

# =========================
# 配置区
# =========================

IMAGE_PATH = "img/screenshot.png"   # 改成你的截图路径
ROWS = 16                       # 高级模式通常 16x30
COLS = 30

# 是否在分类图上显示结果
SHOW_LABELS = True

# =========================
# 数据结构
# =========================

@dataclass
class BoardGeometry:
    x0: int
    y0: int
    x1: int
    y1: int
    rows: int
    cols: int

    @property
    def cell_w(self) -> float:
        return (self.x1 - self.x0) / self.cols

    @property
    def cell_h(self) -> float:
        return (self.y1 - self.y0) / self.rows

    def cell_rect(self, r: int, c: int):
        x_start = int(round(self.x0 + c * self.cell_w))
        x_end   = int(round(self.x0 + (c + 1) * self.cell_w))
        y_start = int(round(self.y0 + r * self.cell_h))
        y_end   = int(round(self.y0 + (r + 1) * self.cell_h))
        return x_start, y_start, x_end, y_end


# =========================
# 手动标定棋盘
# =========================

clicked_points = []

def mouse_callback(event, x, y, flags, param):
    global clicked_points
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        print(f"Clicked: ({x}, {y})")

def calibrate_board(img, rows, cols):
    """
    手动点击棋盘区域：
    第一次点击：棋盘左上角（整个方格区域，不是外框）
    第二次点击：棋盘右下角（整个方格区域，不是外框）
    """
    global clicked_points
    clicked_points = []

    vis = img.copy()
    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calibrate", mouse_callback)

    print("请在图像窗口中依次点击：")
    print("1) 棋盘方格区域左上角")
    print("2) 棋盘方格区域右下角")
    print("按 ESC 退出")

    while True:
        show = vis.copy()
        for p in clicked_points:
            cv2.circle(show, p, 5, (0, 0, 255), -1)

        if len(clicked_points) == 2:
            cv2.rectangle(show, clicked_points[0], clicked_points[1], (0, 255, 0), 2)

        cv2.imshow("calibrate", show)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            break
        if len(clicked_points) >= 2:
            break

    cv2.destroyWindow("calibrate")

    if len(clicked_points) < 2:
        raise RuntimeError("未完成标定")

    (x0, y0), (x1, y1) = clicked_points[:2]
    x0, x1 = sorted([x0, x1])
    y0, y1 = sorted([y0, y1])

    return BoardGeometry(x0=x0, y0=y0, x1=x1, y1=y1, rows=rows, cols=cols)


# =========================
# 工具函数
# =========================

def crop_cell(img, geom: BoardGeometry, r: int, c: int):
    x0, y0, x1, y1 = geom.cell_rect(r, c)
    return img[y0:y1, x0:x1].copy()

def dominant_non_gray_color(cell_bgr):
    """
    用于判断数字颜色：
    返回中心区域内“偏离灰色最多”的平均颜色。
    """
    h, w = cell_bgr.shape[:2]
    cx0, cy0 = int(w * 0.25), int(h * 0.25)
    cx1, cy1 = int(w * 0.75), int(h * 0.75)
    roi = cell_bgr[cy0:cy1, cx0:cx1]

    b = roi[:, :, 0].astype(np.float32)
    g = roi[:, :, 1].astype(np.float32)
    r = roi[:, :, 2].astype(np.float32)

    gray_dev = np.abs(r - g) + np.abs(g - b) + np.abs(r - b)

    mask = gray_dev > 35
    if np.count_nonzero(mask) < 3:
        return None

    color = roi[mask].mean(axis=0)  # BGR
    return color

def classify_number_by_color(cell_bgr):
    """
    根据数字主颜色粗分 1~8
    这是启发式规则，后续你可以继续细调。
    """
    color = dominant_non_gray_color(cell_bgr)
    if color is None:
        return None

    b, g, r = color

    # 常见扫雷配色近似判断
    # 1 蓝, 2 绿, 3 红, 4 深蓝, 5 棕红, 6 青, 7 黑, 8 灰
    if b > 150 and b > g + 40 and b > r + 40:
        return 1
    if g > 120 and g > r + 20 and g > b + 20:
        return 2
    if r > 140 and r > g + 30 and r > b + 30:
        return 3
    if b > 90 and r < 100 and g < 100:
        return 4
    if r > 90 and g < 90 and b < 90:
        return 5
    if b > 100 and g > 100 and r < 100:
        return 6

    # 7/8 很容易和阴影混
    # 先简单区分一下非常暗/偏灰
    gray = (b + g + r) / 3
    spread = max(abs(b - g), abs(g - r), abs(r - b))

    if gray < 80 and spread < 25:
        return 7
    if 80 <= gray <= 170 and spread < 20:
        return 8

    return None

def classify_cell(cell_bgr):
    """
    返回：
    -2 : closed
    -1 : flag
     0 : empty
    1~8: number
    99 : unknown
    """
    h, w = cell_bgr.shape[:2]
    if h < 5 or w < 5:
        return 99

    # 转 HSV / 灰度
    hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)

    # -------- 1) 检测旗子 --------
    # 红旗通常是高饱和红色
    lower_red1 = np.array([0, 80, 80], dtype=np.uint8)
    upper_red1 = np.array([12, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([165, 80, 80], dtype=np.uint8)
    upper_red2 = np.array([179, 255, 255], dtype=np.uint8)

    red_mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    red_count = int(np.count_nonzero(red_mask))

    if red_count > (h * w * 0.06):
        return -1

    # -------- 2) 判断 closed / opened --------
    # 未打开方格通常具有凸起边框：
    # 左上亮、右下暗
    top = gray[0:max(1, h // 5), :]
    left = gray[:, 0:max(1, w // 5)]
    bottom = gray[h - max(1, h // 5):h, :]
    right = gray[:, w - max(1, w // 5):w]

    tl_mean = (float(top.mean()) + float(left.mean())) / 2
    br_mean = (float(bottom.mean()) + float(right.mean())) / 2

    center = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    center_mean = float(center.mean())

    # 未打开格子：左上明显更亮，右下更暗，且中心偏亮灰
    if (tl_mean - br_mean) > 18 and center_mean > 150:
        return -2

    # -------- 3) opened 空格 / 数字 --------
    # 已打开空格背景比较平，中心区域近灰色
    num = classify_number_by_color(cell_bgr)
    if num is not None:
        return num

    # 判断 empty
    # 中心如果没有明显颜色，且已不是 closed，则视作 empty
    color = dominant_non_gray_color(cell_bgr)
    if color is None:
        return 0

    return 99


# =========================
# 可视化与输出
# =========================

def state_to_text(v):
    if v == -2:
        return "#"
    if v == -1:
        return "F"
    if v == 0:
        return "."
    if 1 <= v <= 8:
        return str(v)
    return "?"

def draw_grid_and_labels(img, geom: BoardGeometry, board):
    vis = img.copy()

    # 画网格
    for r in range(geom.rows + 1):
        y = int(round(geom.y0 + r * geom.cell_h))
        cv2.line(vis, (geom.x0, y), (geom.x1, y), (0, 255, 0), 1)

    for c in range(geom.cols + 1):
        x = int(round(geom.x0 + c * geom.cell_w))
        cv2.line(vis, (x, geom.y0), (x, geom.y1), (0, 255, 0), 1)

    # 画标签
    if SHOW_LABELS:
        for r in range(geom.rows):
            for c in range(geom.cols):
                x0, y0, x1, y1 = geom.cell_rect(r, c)
                txt = state_to_text(board[r][c])
                cv2.putText(
                    vis,
                    txt,
                    (x0 + 2, y0 + max(12, (y1 - y0) // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA
                )

    return vis

def print_board(board):
    print("\n识别结果：")
    for row in board:
        print(" ".join(state_to_text(v) for v in row))


# =========================
# 主流程
# =========================

def main():
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {IMAGE_PATH}")

    geom = calibrate_board(img, ROWS, COLS)

    print("\n标定结果：")
    print(geom)
    print(f"cell_w = {geom.cell_w:.2f}, cell_h = {geom.cell_h:.2f}")

    board = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            cell = crop_cell(img, geom, r, c)
            state = classify_cell(cell)
            row.append(state)
        board.append(row)

    print_board(board)

    vis = draw_grid_and_labels(img, geom, board)
    cv2.namedWindow("result", cv2.WINDOW_NORMAL)
    cv2.imshow("result", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()