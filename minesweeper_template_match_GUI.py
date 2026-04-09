import sys
import ctypes
import ctypes.wintypes

import cv2
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from minesweeper_recognition_backend import (
    DEFAULT_COLS,
    DEFAULT_REGION,
    DEFAULT_ROWS,
    BoardAnalysis,
    BoardGeometry,
    TemplateMatchingRecognizer,
    analyze_recognized_state,
    build_click_actions,
    execute_click_actions,
)

WM_HOTKEY = 0x0312
HOTKEY_ID_STOP = 1
VK_NUMPAD1 = 0x61


def cv_to_qpixmap(img_bgr, max_width: int = 900, max_height: int = 620) -> QPixmap:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimage = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pixmap = QPixmap.fromImage(qimage)
    return pixmap.scaled(max_width, max_height, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def format_inference_text(analysis: BoardAnalysis) -> str:
    result = analysis.inference
    lines = []
    lines.append("Board State:")
    lines.append(analysis.board.board_text())
    lines.append("")

    lines.append("Local Consistency:")
    if analysis.consistency_errors:
        lines.extend(analysis.consistency_errors)
    else:
        lines.append("No obvious contradictions.")
    lines.append("")

    lines.append("Inference:")
    if result.safe_to_open:
        safe_cells = sorted(result.safe_to_open, key=lambda pos: (pos.r, pos.c))
        lines.append("safe_to_open = " + ", ".join(f"({pos.r},{pos.c})" for pos in safe_cells))
    else:
        lines.append("safe_to_open = none")

    if result.must_flag:
        flag_cells = sorted(result.must_flag, key=lambda pos: (pos.r, pos.c))
        lines.append("must_flag = " + ", ".join(f"({pos.r},{pos.c})" for pos in flag_cells))
    else:
        lines.append("must_flag = none")

    if result.best_guess is not None:
        lines.append(
            f"best_guess = ({result.best_guess.r},{result.best_guess.c}), "
            f"prob = {result.best_guess_prob:.3f}"
        )
    else:
        lines.append("best_guess = none")
    lines.append("")

    lines.append("Probability Matrix:")
    lines.append(analysis.board.prob_text())
    return "\n".join(lines)


class MinesweeperRecognizerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.recognizer = TemplateMatchingRecognizer()
        self.board = None
        self.hotkey_registered = False
        self.auto_running = False
        self.auto_timer = QTimer(self)
        self.auto_timer.setSingleShot(True)
        self.auto_timer.timeout.connect(self.run_auto_cycle)
        self.setWindowTitle("Minesweeper Dynamic Recognizer")
        self.resize(1400, 900)
        self._build_ui()
        self._set_default_values()
        self.set_auto_button_state(False, "Paused")
        self.register_global_hotkeys()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        controls_panel = QVBoxLayout()
        preview_panel = QVBoxLayout()
        root.addLayout(controls_panel, 0)
        root.addLayout(preview_panel, 1)

        controls_group = QGroupBox("Recognition Settings")
        controls_layout = QGridLayout(controls_group)

        self.x0_spin = self._make_spinbox(0, 10000)
        self.y0_spin = self._make_spinbox(0, 10000)
        self.x1_spin = self._make_spinbox(0, 10000)
        self.y1_spin = self._make_spinbox(0, 10000)
        self.rows_spin = self._make_spinbox(1, 200)
        self.cols_spin = self._make_spinbox(1, 200)

        controls_layout.addWidget(QLabel("Top-left X"), 0, 0)
        controls_layout.addWidget(self.x0_spin, 0, 1)
        controls_layout.addWidget(QLabel("Top-left Y"), 1, 0)
        controls_layout.addWidget(self.y0_spin, 1, 1)
        controls_layout.addWidget(QLabel("Bottom-right X"), 2, 0)
        controls_layout.addWidget(self.x1_spin, 2, 1)
        controls_layout.addWidget(QLabel("Bottom-right Y"), 3, 0)
        controls_layout.addWidget(self.y1_spin, 3, 1)
        controls_layout.addWidget(QLabel("Rows"), 4, 0)
        controls_layout.addWidget(self.rows_spin, 4, 1)
        controls_layout.addWidget(QLabel("Cols"), 5, 0)
        controls_layout.addWidget(self.cols_spin, 5, 1)

        self.capture_button = QPushButton("Capture and Update")
        self.capture_button.clicked.connect(self.capture_and_update)
        controls_layout.addWidget(self.capture_button, 6, 0, 1, 2)

        self.takeover_button = QPushButton("Take Over")
        self.takeover_button.clicked.connect(self.toggle_auto_mode)
        controls_layout.addWidget(self.takeover_button, 7, 0, 1, 2)

        self.status_label = QLabel("Set the board region and click the button to recognize. Global stop hotkey: Numpad 1")
        self.status_label.setWordWrap(True)

        controls_panel.addWidget(controls_group)
        controls_panel.addWidget(self.status_label)

        result_group = QGroupBox("Recognized Board")
        result_layout = QVBoxLayout(result_group)
        self.result_text = QPlainTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setFont(QFont("Consolas", 11))
        result_layout.addWidget(self.result_text)
        controls_panel.addWidget(result_group, 1)

        inference_group = QGroupBox("Board Inference")
        inference_layout = QVBoxLayout(inference_group)
        self.inference_text = QPlainTextEdit()
        self.inference_text.setReadOnly(True)
        self.inference_text.setFont(QFont("Consolas", 10))
        inference_layout.addWidget(self.inference_text)
        controls_panel.addWidget(inference_group, 1)

        legend_group = QGroupBox("Legend")
        legend_layout = QVBoxLayout(legend_group)
        legend_layout.addWidget(QLabel("# = closed, F = flag, . = empty, 1-8 = number, ? = unknown"))
        controls_panel.addWidget(legend_group)

        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_label = QLabel("Preview will appear here after the first capture.")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(900, 620)
        self.preview_label.setStyleSheet("background-color: #1f1f1f; color: #dddddd; border: 1px solid #555;")
        preview_layout.addWidget(self.preview_label)
        preview_panel.addWidget(preview_group)

    def _make_spinbox(self, min_value: int, max_value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(min_value, max_value)
        spin.setSingleStep(1)
        return spin

    def _set_default_values(self):
        x0, y0, x1, y1 = DEFAULT_REGION
        self.x0_spin.setValue(x0)
        self.y0_spin.setValue(y0)
        self.x1_spin.setValue(x1)
        self.y1_spin.setValue(y1)
        self.rows_spin.setValue(DEFAULT_ROWS)
        self.cols_spin.setValue(DEFAULT_COLS)

    def current_geometry(self) -> BoardGeometry:
        return BoardGeometry(
            x0=self.x0_spin.value(),
            y0=self.y0_spin.value(),
            x1=self.x1_spin.value(),
            y1=self.y1_spin.value(),
            rows=self.rows_spin.value(),
            cols=self.cols_spin.value(),
        )

    def set_auto_button_state(self, running: bool, status_text: str):
        self.auto_running = running
        if running:
            self.takeover_button.setText(f"Running ({status_text})")
            self.takeover_button.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold;")
        else:
            self.takeover_button.setText(f"Paused ({status_text})")
            self.takeover_button.setStyleSheet("background-color: #c62828; color: white; font-weight: bold;")

    def refresh_recognition(self) -> tuple[BoardGeometry, BoardAnalysis]:
        geom = self.current_geometry()
        if geom.x1 <= geom.x0 or geom.y1 <= geom.y0:
            raise ValueError("Bottom-right coordinates must be greater than top-left coordinates.")

        recognition = self.recognizer.recognize_board(geom)
        analysis = analyze_recognized_state(recognition.recognized_state, board=self.board)
        self.board = analysis.board

        self.result_text.setPlainText(analysis.board.board_text())
        self.inference_text.setPlainText(format_inference_text(analysis))
        self.preview_label.setPixmap(cv_to_qpixmap(recognition.preview_image))
        self.status_label.setText(
            f"Updated successfully. Region=({geom.x0}, {geom.y0}) -> ({geom.x1}, {geom.y1}), "
            f"grid={geom.rows} x {geom.cols}, cell={geom.cell_w:.2f} x {geom.cell_h:.2f}px"
        )
        return geom, analysis

    def toggle_auto_mode(self):
        if self.auto_running:
            self.pause_auto_mode("Paused by user")
            self.status_label.setText("Automatic takeover paused by user.")
            return

        try:
            self.capture_button.setEnabled(False)
            self.set_auto_button_state(True, "Running")
            self.run_auto_cycle()
        except Exception as exc:
            self.capture_button.setEnabled(True)
            self.set_auto_button_state(False, "Error")
            self.status_label.setText(f"Recognition failed: {exc}")
            QMessageBox.critical(self, "Takeover Failed", str(exc))

    def pause_auto_mode(self, reason: str):
        self.auto_timer.stop()
        self.capture_button.setEnabled(True)
        self.set_auto_button_state(False, reason)

    def run_auto_cycle(self):
        if not self.auto_running:
            return

        try:
            geom, analysis = self.refresh_recognition()
            actions = build_click_actions(geom, analysis)

            if not actions:
                self.pause_auto_mode("No deterministic moves")
                self.status_label.setText("Automatic takeover paused: no safe_to_open or must_flag moves were found.")
                return

            click_count = execute_click_actions(actions)
            self.status_label.setText(
                f"Automatic takeover running. Executed {click_count} clicks, then waiting for the next recognition cycle."
            )
            self.auto_timer.start(250)
        except Exception as exc:
            self.pause_auto_mode("Error")
            self.status_label.setText(f"Automatic takeover stopped: {exc}")
            QMessageBox.critical(self, "Takeover Failed", str(exc))

    def capture_and_update(self):
        try:
            self.refresh_recognition()
        except Exception as exc:
            self.status_label.setText(f"Recognition failed: {exc}")
            QMessageBox.critical(self, "Recognition Failed", str(exc))

    def register_global_hotkeys(self):
        if sys.platform != "win32":
            self.status_label.setText("Global hotkey is only enabled on Windows.")
            return

        registered = ctypes.windll.user32.RegisterHotKey(int(self.winId()), HOTKEY_ID_STOP, 0, VK_NUMPAD1)
        self.hotkey_registered = bool(registered)
        if not self.hotkey_registered:
            self.status_label.setText("Failed to register global stop hotkey Numpad 1.")

    def unregister_global_hotkeys(self):
        if self.hotkey_registered and sys.platform == "win32":
            ctypes.windll.user32.UnregisterHotKey(int(self.winId()), HOTKEY_ID_STOP)
            self.hotkey_registered = False

    def nativeEvent(self, eventType, message):
        msg = ctypes.wintypes.MSG.from_address(int(message))
        if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID_STOP:
            if self.auto_running:
                self.pause_auto_mode("Stopped by hotkey")
                self.status_label.setText("Automatic takeover stopped by global hotkey Numpad 1.")
            else:
                self.status_label.setText("Global hotkey Numpad 1 received. Automatic takeover is not running.")
            return True, 0
        return super().nativeEvent(eventType, message)

    def closeEvent(self, event):
        self.unregister_global_hotkeys()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MinesweeperRecognizerWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
