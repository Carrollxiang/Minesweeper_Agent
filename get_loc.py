import ctypes

user32 = ctypes.windll.user32
dwmapi = ctypes.windll.dwmapi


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

import win32gui
from PIL import ImageGrab


title_keyword = "Minesweeper Arbiter"


def find_window_by_title(keyword: str):
    result = []

    def enum_handler(hwnd, _):
        title = win32gui.GetWindowText(hwnd)
        if keyword.lower() in title.lower() and win32gui.IsWindowVisible(hwnd):
            result.append(hwnd)

    win32gui.EnumWindows(enum_handler, None)
    return result[0] if result else None


def get_window_rect(hwnd: int) -> tuple[int, int, int, int]:
    return win32gui.GetWindowRect(hwnd)


def get_extended_frame_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    # DWM returns the real on-screen window bounds and is often more accurate
    # than GetWindowRect when invisible borders or scaling are involved.
    DWMWA_EXTENDED_FRAME_BOUNDS = 9

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    rect = RECT()
    hr = dwmapi.DwmGetWindowAttribute(
        hwnd,
        DWMWA_EXTENDED_FRAME_BOUNDS,
        ctypes.byref(rect),
        ctypes.sizeof(rect),
    )
    if hr != 0:
        return None
    return rect.left, rect.top, rect.right, rect.bottom


def get_client_rect_on_screen(hwnd: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    screen_left, screen_top = win32gui.ClientToScreen(hwnd, (0, 0))
    return screen_left, screen_top, screen_left + (right - left), screen_top + (bottom - top)


def rect_size(rect: tuple[int, int, int, int]) -> tuple[int, int]:
    left, top, right, bottom = rect
    return right - left, bottom - top


def save_client_screenshot(hwnd: int, output_path: str = "img/window_client_native.png") -> None:
    client_rect = get_client_rect_on_screen(hwnd)
    img = ImageGrab.grab(bbox=client_rect, all_screens=True)
    img.save(output_path)
    print(f"已保存客户区截图: {output_path}")
    print(f"截图尺寸: {img.size[0]} x {img.size[1]}")


def main() -> None:
    hwnd = find_window_by_title(title_keyword)
    if hwnd is None:
        print("没有找到目标窗口")
        return

    window_rect = get_window_rect(hwnd)
    frame_rect = get_extended_frame_bounds(hwnd)
    client_rect = get_client_rect_on_screen(hwnd)

    dpi = user32.GetDpiForWindow(hwnd)
    scale = dpi / 96.0

    print(f"窗口标题: {win32gui.GetWindowText(hwnd)}")
    print(f"窗口 DPI: {dpi}")
    print(f"缩放倍率: {scale:.2f}x")

    print("GetWindowRect:", window_rect)
    print("GetWindowRect 宽高:", *rect_size(window_rect))

    if frame_rect is not None:
        print("DWM 扩展边框:", frame_rect)
        print("DWM 扩展边框宽高:", *rect_size(frame_rect))

    print("客户区屏幕坐标:", client_rect)
    print("客户区宽高:", *rect_size(client_rect))

    save_client_screenshot(hwnd)


if __name__ == "__main__":
    main()
