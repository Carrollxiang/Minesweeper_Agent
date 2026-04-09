import numpy as np
from minesweeper_board import Board, Pos, UNKNOWN, FLAG

# 假设是 5x5 小盘面
board = Board(rows=5, cols=5, total_mines=5)

recognized = np.array([
    [1, 1, 1, UNKNOWN, UNKNOWN],
    [1, FLAG, 2, UNKNOWN, UNKNOWN],
    [1, 2, 3, UNKNOWN, UNKNOWN],
    [0, 1, FLAG, UNKNOWN, UNKNOWN],
    [0, 1, 1, UNKNOWN, UNKNOWN],
], dtype=np.int16)

board.update_from_recognition(recognized)

print("当前棋盘:")
print(board.board_text())

errors = board.check_local_consistency()
if errors:
    print("\n发现局部矛盾:")
    for e in errors:
        print(e)

result = board.infer_next_moves()

print("\n确定安全格:")
print(result.safe_to_open)

print("\n确定雷格:")
print(result.must_flag)

if result.best_guess is not None:
    print("\n若必须猜，建议点击:")
    print(result.best_guess, "prob =", result.best_guess_prob)

print("\n概率矩阵:")
print(board.prob_text())