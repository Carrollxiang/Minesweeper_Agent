from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Set, Optional
import numpy as np


# =========================
# 状态编码
# =========================

UNKNOWN = -2      # 未打开
FLAG = -1         # 已插旗
EMPTY = 0         # 已打开空格
MINE = 9          # 调试/失败态，可选
ERROR = 99        # 识别异常态，可选


@dataclass(frozen=True, slots=True)
class Pos:
    r: int
    c: int


@dataclass
class InferenceResult:
    safe_to_open: Set[Pos]
    must_flag: Set[Pos]
    best_guess: Optional[Pos]
    best_guess_prob: Optional[float]


@dataclass
class ConstraintBlock:
    number_cells: Set[Pos]
    unknown_cells: List[Pos]
    constraints: List[Tuple[Set[Pos], int]]

class Board:
    """
    扫雷逻辑层棋盘类

    核心数据：
    - state[r, c] : int8
        -2 = UNKNOWN
        -1 = FLAG
         0 = EMPTY
         1~8 = 数字
         9 = MINE (调试)
        99 = ERROR (识别异常)

    - prob[r, c] : float32
        对于每个格子的“是雷概率”
        - opened => 0.0
        - flag   => 1.0
        - unknown => [0,1] 或 np.nan（尚未计算）
    """

    def __init__(self, rows: int, cols: int, total_mines: Optional[int] = None):
        if rows <= 0 or cols <= 0:
            raise ValueError("rows 和 cols 必须为正整数")

        self.rows = rows
        self.cols = cols
        self.total_mines = total_mines

        self.state = np.full((rows, cols), UNKNOWN, dtype=np.int16)
        self.prob = np.full((rows, cols), np.nan, dtype=np.float32)

        self.neighbors: Dict[Pos, List[Pos]] = self._build_neighbors()

        self._sync_prob_with_state()

    # =========================
    # 基础结构
    # =========================

    def _build_neighbors(self) -> Dict[Pos, List[Pos]]:
        neighbors: Dict[Pos, List[Pos]] = {}
        for r in range(self.rows):
            for c in range(self.cols):
                pos = Pos(r, c)
                nbs: List[Pos] = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols:
                            nbs.append(Pos(nr, nc))
                neighbors[pos] = nbs
        return neighbors

    def in_bounds(self, pos: Pos) -> bool:
        return 0 <= pos.r < self.rows and 0 <= pos.c < self.cols

    def get(self, pos: Pos) -> int:
        return int(self.state[pos.r, pos.c])

    def set(self, pos: Pos, value: int) -> None:
        self.state[pos.r, pos.c] = value

    def copy_state(self) -> np.ndarray:
        return self.state.copy()

    def build_constraint_blocks(self) -> List[ConstraintBlock]:
        """
        将 frontier 约束拆成若干独立连通块。
        不同块之间没有共享未知格，可以独立求解。
        """
        frontier_nums = set(self.frontier_numbers())
        visited_numbers: Set[Pos] = set()
        blocks: List[ConstraintBlock] = []

        for start in frontier_nums:
            if start in visited_numbers:
                continue

            # BFS/DFS 扩张一个块
            block_numbers: Set[Pos] = set()
            block_unknowns: Set[Pos] = set()

            stack = [start]
            visited_numbers.add(start)

            while stack:
                num_pos = stack.pop()
                block_numbers.add(num_pos)

                unknowns = set(self.unknown_neighbors(num_pos))
                block_unknowns.update(unknowns)

                # 找所有与这些 unknown 相邻的 frontier 数字格
                for u in unknowns:
                    for nb in self.get_neighbors(u):
                        if nb in frontier_nums and nb not in visited_numbers:
                            visited_numbers.add(nb)
                            stack.append(nb)

            constraints: List[Tuple[Set[Pos], int]] = []
            for num_pos in block_numbers:
                unknown_set, remaining_mines = self.get_constraint(num_pos)
                if unknown_set:
                    constraints.append((set(unknown_set), remaining_mines))

            blocks.append(
                ConstraintBlock(
                    number_cells=block_numbers,
                    unknown_cells=list(block_unknowns),
                    constraints=constraints,
                )
            )

        return blocks

    def enumerate_block_solutions(
        self, block: ConstraintBlock
    ) -> Tuple[int, Dict[Pos, int]]:
        """
        枚举一个 block 的所有合法解。

        返回：
        - total_solutions: 合法解总数
        - mine_counts[pos]: 在多少个合法解中，pos 是雷
        """
        unknowns = block.unknown_cells
        constraints = block.constraints

        total_solutions = 0
        mine_counts: Dict[Pos, int] = {pos: 0 for pos in unknowns}

        n = len(unknowns)
        if n == 0:
            return 0, mine_counts

        # 给每个未知格编号
        idx_of = {pos: i for i, pos in enumerate(unknowns)}

        # 把约束里的 Pos 集合转成索引集合，后面会更快
        indexed_constraints: List[Tuple[List[int], int]] = []
        for cell_set, mines in constraints:
            idxs = [idx_of[pos] for pos in cell_set if pos in idx_of]
            indexed_constraints.append((idxs, mines))

        # 暴力枚举所有布置
        for mask in range(1 << n):
            valid = True

            for idxs, need_mines in indexed_constraints:
                cnt = 0
                for i in idxs:
                    if (mask >> i) & 1:
                        cnt += 1
                if cnt != need_mines:
                    valid = False
                    break

            if not valid:
                continue

            total_solutions += 1

            for pos, i in idx_of.items():
                if (mask >> i) & 1:
                    mine_counts[pos] += 1

        return total_solutions, mine_counts
    
    def infer_by_enumeration(self) -> Tuple[Set[Pos], Set[Pos]]:
        """
        使用 frontier 分块 + 块内合法解枚举进行推理。
        同时刷新 prob 中 frontier 未知格的概率。
        """
        self._sync_prob_with_state()

        safe_to_open: Set[Pos] = set()
        must_flag: Set[Pos] = set()

        blocks = self.build_constraint_blocks()

        for block in blocks:
            n = len(block.unknown_cells)

            # 块太大时先跳过，避免爆炸
            if n > 15:
                continue

            total_solutions, mine_counts = self.enumerate_block_solutions(block)

            if total_solutions == 0:
                # 说明识别或已有状态可能矛盾
                continue

            for pos in block.unknown_cells:
                p = mine_counts[pos] / total_solutions
                self.prob[pos.r, pos.c] = float(p)

                if p == 0.0:
                    safe_to_open.add(pos)
                elif p == 1.0:
                    must_flag.add(pos)

        overlap = safe_to_open & must_flag
        if overlap:
            raise RuntimeError(f"枚举推理出现冲突: {overlap}")

        return safe_to_open, must_flag
    # =========================
    # 状态判断
    # =========================

    def is_unknown(self, pos: Pos) -> bool:
        return self.get(pos) == UNKNOWN

    def is_flag(self, pos: Pos) -> bool:
        return self.get(pos) == FLAG

    def is_open(self, pos: Pos) -> bool:
        v = self.get(pos)
        return 0 <= v <= 8

    def is_number(self, pos: Pos) -> bool:
        v = self.get(pos)
        return 1 <= v <= 8

    def is_empty(self, pos: Pos) -> bool:
        return self.get(pos) == EMPTY

    # =========================
    # 邻居查询
    # =========================

    def get_neighbors(self, pos: Pos) -> List[Pos]:
        return self.neighbors[pos]

    def unknown_neighbors(self, pos: Pos) -> List[Pos]:
        return [p for p in self.neighbors[pos] if self.is_unknown(p)]

    def flag_neighbors(self, pos: Pos) -> List[Pos]:
        return [p for p in self.neighbors[pos] if self.is_flag(p)]

    def open_neighbors(self, pos: Pos) -> List[Pos]:
        return [p for p in self.neighbors[pos] if self.is_open(p)]

    # =========================
    # 从视觉识别结果更新
    # =========================

    def update_from_recognition(self, recognized_state: np.ndarray) -> None:
        """
        用识别模块输出的二维数组更新当前棋盘状态。
        recognized_state 的 shape 必须与棋盘一致。
        """
        if recognized_state.shape != (self.rows, self.cols):
            raise ValueError(
                f"recognized_state shape={recognized_state.shape} "
                f"与棋盘 shape={(self.rows, self.cols)} 不一致"
            )

        self.state[:, :] = recognized_state.astype(np.int16)
        self._sync_prob_with_state()

    def _sync_prob_with_state(self) -> None:
        """
        根据当前确定状态，刷新概率数组中的确定值：
        - open => 0
        - flag => 1
        - unknown => nan（待后续计算）
        - 其它异常态 => nan
        """
        self.prob[:, :] = np.nan

        open_mask = (self.state >= 0) & (self.state <= 8)
        flag_mask = self.state == FLAG

        self.prob[open_mask] = 0.0
        self.prob[flag_mask] = 1.0

    # =========================
    # Frontier / 活跃数字格
    # =========================

    def frontier_numbers(self) -> List[Pos]:
        """
        返回所有“已打开且周围还有未知格”的数字格
        """
        result: List[Pos] = []
        for r in range(self.rows):
            for c in range(self.cols):
                pos = Pos(r, c)
                if self.is_number(pos) and len(self.unknown_neighbors(pos)) > 0:
                    result.append(pos)
        return result

    def unknown_cells(self) -> List[Pos]:
        result: List[Pos] = []
        for r in range(self.rows):
            for c in range(self.cols):
                pos = Pos(r, c)
                if self.is_unknown(pos):
                    result.append(pos)
        return result

    # =========================
    # 一致性检查
    # =========================

    def check_local_consistency(self) -> List[str]:
        """
        检查局部是否出现明显矛盾：
        - 某数字格周围旗子数 > 数字
        - 某数字格周围 旗子数 + 未知格数 < 数字
        """
        errors: List[str] = []

        for r in range(self.rows):
            for c in range(self.cols):
                pos = Pos(r, c)
                if not self.is_number(pos):
                    continue

                number = self.get(pos)
                flagged = len(self.flag_neighbors(pos))
                unknown = len(self.unknown_neighbors(pos))

                if flagged > number:
                    errors.append(
                        f"矛盾: 数字格 ({r},{c})={number}, 周围旗子数={flagged} > 数字"
                    )

                if flagged + unknown < number:
                    errors.append(
                        f"矛盾: 数字格 ({r},{c})={number}, 周围旗子数+未知格数={flagged + unknown} < 数字"
                    )

        return errors
    
    # =========================
    # 联合约束
    # =========================

    def get_constraint(self, pos: Pos) -> Tuple[Set[Pos], int]:
        """
        对一个数字格提取约束：
        - unknown_set: 周围未知格集合
        - remaining_mines: 在这些未知格中还剩多少雷
        """
        if not self.is_number(pos):
            return set(), 0

        number = self.get(pos)
        flagged_count = len(self.flag_neighbors(pos))
        unknown_set = set(self.unknown_neighbors(pos))
        remaining_mines = number - flagged_count
        return unknown_set, remaining_mines


    def frontier_constraints(self) -> List[Tuple[Pos, Set[Pos], int]]:
        """
        返回所有 frontier 数字格对应的约束：
        (数字格位置, 未知邻居集合, 剩余雷数)
        """
        constraints: List[Tuple[Pos, Set[Pos], int]] = []

        for pos in self.frontier_numbers():
            unknown_set, remaining_mines = self.get_constraint(pos)
            if len(unknown_set) > 0:
                constraints.append((pos, unknown_set, remaining_mines))

        return constraints


    def infer_subset_moves(self) -> Tuple[Set[Pos], Set[Pos]]:
        """
        子集联合推理：

        若 S1 ⊂ S2，则比较两者剩余雷数：
        - 若 m1 == m2，则 S2 - S1 全安全
        - 若 m2 - m1 == |S2 - S1|，则 S2 - S1 全是雷

        反过来 S2 ⊂ S1 同理。
        """
        safe_to_open: Set[Pos] = set()
        must_flag: Set[Pos] = set()

        constraints = self.frontier_constraints()
        n = len(constraints)

        for i in range(n):
            _, s1, m1 = constraints[i]
            for j in range(i + 1, n):
                _, s2, m2 = constraints[j]

                # s1 是 s2 的真子集
                if s1 < s2:
                    diff = s2 - s1
                    diff_mines = m2 - m1

                    if diff_mines == 0:
                        safe_to_open.update(diff)
                    elif diff_mines == len(diff):
                        must_flag.update(diff)

                # s2 是 s1 的真子集
                elif s2 < s1:
                    diff = s1 - s2
                    diff_mines = m1 - m2

                    if diff_mines == 0:
                        safe_to_open.update(diff)
                    elif diff_mines == len(diff):
                        must_flag.update(diff)

        overlap = safe_to_open & must_flag
        if overlap:
            raise RuntimeError(f"subset 推理出现冲突: {overlap}")

        return safe_to_open, must_flag


    # =========================
    # 基础确定性推理
    # =========================

    def infer_deterministic_moves(self) -> Tuple[Set[Pos], Set[Pos]]:
        """
        返回：
        - safe_to_open: 可以确定安全、应点击打开的格子
        - must_flag:    可以确定是雷、应插旗的格子
        """
        safe_to_open: Set[Pos] = set()
        must_flag: Set[Pos] = set()

        for pos in self.frontier_numbers():
            number = self.get(pos)
            flagged = self.flag_neighbors(pos)
            unknown = self.unknown_neighbors(pos)

            flagged_count = len(flagged)
            unknown_count = len(unknown)
            remaining_mines = number - flagged_count

            if unknown_count == 0:
                continue

            # 规则 1：若剩余雷数 == 未知格数，则这些未知格全是雷
            if remaining_mines == unknown_count and remaining_mines > 0:
                must_flag.update(unknown)

            # 规则 2：若剩余雷数 == 0，则这些未知格全安全
            if remaining_mines == 0:
                safe_to_open.update(unknown)

        # ===== 子集联合推理 =====
        safe2, flag2 = self.infer_subset_moves()
        safe_to_open.update(safe2)
        must_flag.update(flag2)

        # 防御性处理：若同一个格子同时被推成 safe 和 flag，说明识别或逻辑有问题
        overlap = safe_to_open & must_flag
        if overlap:
            raise RuntimeError(f"出现冲突推理，同一批格子同时属于 safe 和 flag: {overlap}")

        return safe_to_open, must_flag

    # =========================
    # 简单局部概率估计
    # =========================

    def estimate_probabilities_local(self) -> np.ndarray:
        """
        用最简单的局部均分法估计概率：

        对每个 frontier 数字格 n：
        - 剩余雷数 = n - 周围旗子数
        - 未知邻居数 = u
        - 则每个未知邻居的局部雷概率先记为 (剩余雷数 / u)

        若一个未知格同时受多个数字格约束：
        - 这里取这些局部概率的最大值（偏保守）
        """
        self._sync_prob_with_state()

        local_probs: Dict[Pos, List[float]] = {}

        for pos in self.frontier_numbers():
            number = self.get(pos)
            flagged = len(self.flag_neighbors(pos))
            unknown = self.unknown_neighbors(pos)

            remaining_mines = number - flagged
            unknown_count = len(unknown)

            if unknown_count <= 0:
                continue

            # 理论上 remaining_mines 应在 [0, unknown_count] 之间
            # 若视觉识别偶有误差，这里做一点夹逼保护
            raw_p = remaining_mines / unknown_count
            p = min(1.0, max(0.0, raw_p))

            for u in unknown:
                local_probs.setdefault(u, []).append(p)

        # 先处理 frontier 里的未知格
        frontier_unknowns = set(local_probs.keys())
        for pos, plist in local_probs.items():
            self.prob[pos.r, pos.c] = max(plist)

        # 对非 frontier 的未知格给一个基准概率
        # 若知道总雷数，可以估计全局剩余雷密度；否则只保留 nan
        all_unknown = set(self.unknown_cells())
        non_frontier_unknowns = all_unknown - frontier_unknowns

        if self.total_mines is not None:
            flagged_count = int(np.sum(self.state == FLAG))
            mines_left = max(0, self.total_mines - flagged_count)
            unknown_count = len(all_unknown)

            base_p = (mines_left / unknown_count) if unknown_count > 0 else np.nan
            base_p = float(min(1.0, max(0.0, base_p)))

            for pos in non_frontier_unknowns:
                self.prob[pos.r, pos.c] = base_p

        return self.prob.copy()

    
    # =========================
    # 综合一步决策
    # =========================

    def infer_next_moves(self) -> InferenceResult:
        """
        优先做确定性推理；
        若没有确定动作，则计算局部概率并返回最优猜测格。
        """
        safe_to_open, must_flag = self.infer_deterministic_moves()

        if safe_to_open or must_flag:
            return InferenceResult(
                safe_to_open=safe_to_open,
                must_flag=must_flag,
                best_guess=None,
                best_guess_prob=None,
            )

        # ===== 新增：分块枚举 =====
        safe2, flag2 = self.infer_by_enumeration()
        if safe2 or flag2:
            return InferenceResult(
                safe_to_open=safe2,
                must_flag=flag2,
                best_guess=None,
                best_guess_prob=None,
            )
            
        prob = self.estimate_probabilities_local()

        best_guess: Optional[Pos] = None
        best_guess_prob: Optional[float] = None

        for pos in self.unknown_cells():
            p = float(prob[pos.r, pos.c]) if not np.isnan(prob[pos.r, pos.c]) else np.nan
            if np.isnan(p):
                continue

            if best_guess is None or p < best_guess_prob:
                best_guess = pos
                best_guess_prob = p

        return InferenceResult(
            safe_to_open=set(),
            must_flag=set(),
            best_guess=best_guess,
            best_guess_prob=best_guess_prob,
        )

    # =========================
    # 执行动作（可选）
    # =========================

    def apply_flags(self, positions: Set[Pos]) -> None:
        for pos in positions:
            if self.is_unknown(pos):
                self.set(pos, FLAG)
        self._sync_prob_with_state()

    def apply_opened_numbers(self, updates: Dict[Pos, int]) -> None:
        """
        当点击打开后，从视觉识别拿到新数字，再写回棋盘。
        updates[pos] = 0~8
        """
        for pos, value in updates.items():
            if not (0 <= value <= 8):
                raise ValueError(f"opened value 必须在 0~8 之间，收到: {value}")
            self.set(pos, value)
        self._sync_prob_with_state()

    # =========================
    # 打印与调试
    # =========================

    def state_to_text(self, value: int) -> str:
        if value == UNKNOWN:
            return "#"
        if value == FLAG:
            return "F"
        if value == EMPTY:
            return "."
        if 1 <= value <= 8:
            return str(value)
        if value == MINE:
            return "M"
        return "?"

    def board_text(self) -> str:
        lines: List[str] = []
        for r in range(self.rows):
            line = " ".join(self.state_to_text(int(v)) for v in self.state[r])
            lines.append(line)
        return "\n".join(lines)

    def prob_text(self, digits: int = 2) -> str:
        lines: List[str] = []
        for r in range(self.rows):
            row_str = []
            for c in range(self.cols):
                p = self.prob[r, c]
                if np.isnan(p):
                    row_str.append(" nan")
                else:
                    row_str.append(f"{p:.{digits}f}")
            lines.append(" ".join(row_str))
        return "\n".join(lines)