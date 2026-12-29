"""Conway's Game of Life running purely inside H.264 Main Profile B-frames.

Every generation executes in 11 zero-residual H.264 frames across a 48x48
cellular universe rendered as 8x8-pixel phosphor blocks on the left alongside
live neighbor-sum and rule-threshold bit-plane telemetry on the right.
"""

import argparse
import os
import subprocess
import sys
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h264_llm.h264_bitstream import RefSlot
from h264_llm.h264_vm import H264VM
from h264_llm.mp4_muxer import write_mp4
from h264_llm.weights_loader import build_ascii_16x32_font

W_PX = 2048
H_PX = 512
W_MBS = 128
H_MBS = 32
TOTAL_MBS = W_MBS * H_MBS

GRID_N = 48
CELL_PX = 8
PANEL_MBS = (GRID_N * CELL_PX) // 16  # 24x24 MBs (384x384 px)
PANEL_Y0 = 5  # Leave mby=0..3 for crisp banner text, mby=4 as 0 guard row

# Horizontal panel anchors (separated by 1 zero-guard MB column)
P_DISP_X = 2     # 2..25: bright phosphor display (0 or 254)
P_STATE_X = 27   # 27..50: live cellular state G (0 or 1)
P_SUM_X = 52     # 52..75: neighbor sum S / S3 / S34
P_V_X = 77       # 77..100: 2*S+G rule logic / S2 / S4
P_MASK_X = 102   # 102..125: S12 / threshold Y1 / neighbor heatmap

# Chroma palette: orange-red compute telemetry (fixed point at U=50, V=230)
ORANGE_U = 50
ORANGE_V = 230

# Gosper Glider Gun (36x9) + R-pentomino seed
GOSPER_GUN = [
    (24, 0),
    (22, 1), (24, 1),
    (12, 2), (13, 2), (20, 2), (21, 2), (34, 2), (35, 2),
    (11, 3), (15, 3), (20, 3), (21, 3), (34, 3), (35, 3),
    (0, 4), (1, 4), (10, 4), (16, 4), (20, 4), (21, 4),
    (0, 5), (1, 5), (10, 5), (14, 5), (16, 5), (17, 5), (22, 5), (24, 5),
    (10, 6), (16, 6),
    (11, 7), (15, 7),
    (12, 8), (13, 8),
]


def _qpel(dx_mb: int, dy_mb: int, extra_px_x: int = 0, extra_px_y: int = 0) -> Tuple[int, int]:
    return ((dx_mb * 16 + extra_px_x) * 4, (dy_mb * 16 + extra_px_y) * 4)


def _slot_st(w: Optional[int] = None, o: int = 0, chroma: str = "id") -> RefSlot:
    if chroma == "orange" and w is not None:
        return RefSlot(False, 0, w, o, 0, ORANGE_U, 1, ORANGE_V // 2)
    if chroma == "teal" and w is not None:
        return RefSlot(False, 0, w, o, 1, 80, 0, 100)
    return RefSlot(False, 0, w, o, None, 0, None, 0)


def _slot_lt(lt_idx: int, w: Optional[int] = 1, o: int = 0, chroma: str = "id") -> RefSlot:
    if chroma == "orange":
        return RefSlot(True, lt_idx, w, o, 0, ORANGE_U, 2, ORANGE_V - 128)
    return RefSlot(True, lt_idx, w, o, None, 0, None, 0)


def build_initial_grid() -> List[List[int]]:
    grid = [[0] * GRID_N for _ in range(GRID_N)]
    for gx, gy in GOSPER_GUN:
        grid[4 + gy][4 + gx] = 1
    # Place an eater-like blinker + toad oscillator pair on the far right
    for dx in range(3):
        grid[38][10 + dx] = 1
    for dx in range(3):
        grid[41][20 + dx] = 1
        grid[42][19 + dx] = 1
    return grid


def step_life_python(grid: List[List[int]]) -> List[List[int]]:
    out = [[0] * GRID_N for _ in range(GRID_N)]
    for y in range(GRID_N):
        for x in range(GRID_N):
            s = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < GRID_N and 0 <= nx < GRID_N:
                        s += grid[ny][nx]
            if s == 3 or (s == 2 and grid[y][x] == 1):
                out[y][x] = 1
    return out


class H264GameOfLife:
    """Compiles Conway's Game of Life onto an H264VM bitstream."""

    def __init__(self, initial_grid: Optional[List[List[int]]] = None, sim_enabled: bool = True):
        self.vm = H264VM(W_PX, H_PX, sim_enabled=sim_enabled)
        self.st_id = _slot_st(None, 0, chroma="id")
        self.initial_grid = initial_grid or build_initial_grid()
        self._init_roms()

    def _draw_banner(self, lt_idx: int, text: str, mbx0: int, mby0: int) -> None:
        glyphs = build_ascii_16x32_font()
        for i, ch in enumerate(text):
            code = ord(ch) - 32
            if 0 <= code < len(glyphs):
                g = glyphs[code]
                self.vm.set_lt_rect(lt_idx, (mbx0 + i) * 16, mby0 * 16, 16, 32, g)

    def _init_roms(self) -> None:
        vm = self.vm
        # LT7: static labels & initial ST canvas with initial grid + display
        self._draw_banner(7, "H.264 GAME OF LIFE (B-FRAME ALU)", 2, 1)
        self._draw_banner(7, "NEIGHBOR SUM", 52, 1)
        self._draw_banner(7, "THRESHOLD X", 77, 1)
        self._draw_banner(7, "THRESHOLD Y", 102, 1)

        # Populate initial grid in P_STATE_X (0/1) and P_DISP_X (0/254)
        state_buf = [0] * (GRID_N * CELL_PX * GRID_N * CELL_PX)
        disp_buf = [0] * (GRID_N * CELL_PX * GRID_N * CELL_PX)
        stride = GRID_N * CELL_PX
        for gy in range(GRID_N):
            for gx in range(GRID_N):
                val = self.initial_grid[gy][gx]
                if val:
                    for py in range(CELL_PX):
                        row_off = (gy * CELL_PX + py) * stride + gx * CELL_PX
                        for px in range(CELL_PX):
                            state_buf[row_off + px] = 1
                            disp_buf[row_off + px] = 254

        vm.set_lt_rect(7, P_STATE_X * 16, PANEL_Y0 * 16, stride, stride, state_buf)
        vm.set_lt_rect(7, P_DISP_X * 16, PANEL_Y0 * 16, stride, stride, disp_buf)

        # Set chroma regions: cool cyan phosphor for display, orange-red for compute panels
        vm.set_lt_chroma_rect(7, P_DISP_X, PANEL_Y0, PANEL_MBS, PANEL_MBS, 160, 100)
        vm.set_lt_chroma_rect(7, P_STATE_X, PANEL_Y0, 100, PANEL_MBS, ORANGE_U, ORANGE_V)
        vm.finalize_roms(rom_duration=2000, last_rom_duration=20000)

    def _emit(
        self,
        ops: List[Optional[tuple]],
        l0: Optional[List[RefSlot]] = None,
        l1: Optional[List[RefSlot]] = None,
        d: int = 5,
        duration: int = 1000,
    ) -> None:
        self.vm.emit_b_frame(
            ops,
            l0 or [self.st_id],
            l1 or [self.st_id],
            luma_denom=d,
            chroma_denom=1,
            duration=duration,
        )

    def _set_panel_bi(
        self,
        ops: List[Optional[tuple]],
        dst_x: int,
        src0_x: int,
        src1_x: int,
        slot0: int,
        slot1: int,
        mv0_px: Tuple[int, int] = (0, 0),
        mv1_px: Tuple[int, int] = (0, 0),
    ) -> None:
        for ry in range(PANEL_MBS):
            dy = PANEL_Y0 + ry
            row_off = dy * W_MBS
            for rx in range(PANEL_MBS):
                dx = dst_x + rx
                ops[row_off + dx] = (
                    "Bi",
                    slot0,
                    _qpel((src0_x + rx) - dx, 0, mv0_px[0], mv0_px[1]),
                    slot1,
                    _qpel((src1_x + rx) - dx, 0, mv1_px[0], mv1_px[1]),
                )

    def _set_panel_l0(
        self,
        ops: List[Optional[tuple]],
        dst_x: int,
        src_x: int,
        slot: int,
        mv_px: Tuple[int, int] = (0, 0),
    ) -> None:
        for ry in range(PANEL_MBS):
            dy = PANEL_Y0 + ry
            row_off = dy * W_MBS
            for rx in range(PANEL_MBS):
                dx = dst_x + rx
                ops[row_off + dx] = (
                    "L0",
                    slot,
                    _qpel((src_x + rx) - dx, 0, mv_px[0], mv_px[1]),
                )

    def step_generation(self, hold_duration: int = 8000) -> None:
        """Emit 11 B-frames advancing the 48x48 Game of Life by 1 generation."""
        step = CELL_PX  # 8 px per cell

        # 1. S1 = N + S -> P_SUM_X, S2 = E + W -> P_V_X
        ops = [None] * TOTAL_MBS
        self._set_panel_bi(ops, P_SUM_X, P_STATE_X, P_STATE_X, 1, 1, (0, -step), (0, step))
        self._set_panel_bi(ops, P_V_X, P_STATE_X, P_STATE_X, 1, 1, (-step, 0), (step, 0))
        self._emit(ops, [self.st_id, _slot_st(64, 0, "orange")], [self.st_id, _slot_st(64, 0, "orange")], d=5)

        # 2. S12 = S1 + S2 -> P_MASK_X; S3 = NW + NE -> P_SUM_X; S4 = SW + SE -> P_V_X
        ops = [None] * TOTAL_MBS
        self._set_panel_bi(ops, P_MASK_X, P_SUM_X, P_V_X, 1, 1)
        self._set_panel_bi(ops, P_SUM_X, P_STATE_X, P_STATE_X, 1, 1, (-step, -step), (step, -step))
        self._set_panel_bi(ops, P_V_X, P_STATE_X, P_STATE_X, 1, 1, (-step, step), (step, step))
        self._emit(ops, [self.st_id, _slot_st(64, 0, "orange")], [self.st_id, _slot_st(64, 0, "orange")], d=5)

        # 3. S34 = S3 + S4 -> P_SUM_X
        ops = [None] * TOTAL_MBS
        self._set_panel_bi(ops, P_SUM_X, P_SUM_X, P_V_X, 1, 1)
        self._emit(ops, [self.st_id, _slot_st(64, 0, "orange")], [self.st_id, _slot_st(64, 0, "orange")], d=5)

        # 4. S = S12 + S34 -> P_SUM_X (exact neighbor count in [0..8])
        ops = [None] * TOTAL_MBS
        self._set_panel_bi(ops, P_SUM_X, P_MASK_X, P_SUM_X, 1, 1)
        self._emit(ops, [self.st_id, _slot_st(64, 0, "orange")], [self.st_id, _slot_st(64, 0, "orange")], d=5)

        # 5. 2*S -> P_V_X
        ops = [None] * TOTAL_MBS
        self._set_panel_l0(ops, P_V_X, P_SUM_X, 1)
        self._emit(ops, [self.st_id, _slot_st(2, 0, "orange")], d=0)

        # 6. V = 2*S + G -> P_V_X
        ops = [None] * TOTAL_MBS
        self._set_panel_bi(ops, P_V_X, P_V_X, P_STATE_X, 1, 1)
        self._emit(ops, [self.st_id, _slot_st(64, 0, "orange")], [self.st_id, _slot_st(64, 0, "orange")], d=5)

        # 7. X = clip(V - 4) -> P_V_X, Y = clip(V - 7) -> P_MASK_X
        ops = [None] * TOTAL_MBS
        self._set_panel_l0(ops, P_V_X, P_V_X, 1)
        self._set_panel_l0(ops, P_MASK_X, P_V_X, 2)
        self._emit(ops, [self.st_id, _slot_st(1, -4, "orange"), _slot_st(1, -7, "orange")], d=0)

        # 8. X1 = clip(1 - X) -> P_V_X, Y1 = clip(1 - Y) -> P_MASK_X
        ops = [None] * TOTAL_MBS
        self._set_panel_l0(ops, P_V_X, P_V_X, 1)
        self._set_panel_l0(ops, P_MASK_X, P_MASK_X, 1)
        self._emit(ops, [self.st_id, _slot_st(-1, 1, "orange")], d=0)

        # 9. G_next = clip(Y1 - X1) -> P_STATE_X (exact 0 or 1!)
        ops = [None] * TOTAL_MBS
        self._set_panel_bi(ops, P_STATE_X, P_MASK_X, P_V_X, 1, 1)
        self._emit(ops, [self.st_id, _slot_st(64, 0, "orange")], [self.st_id, _slot_st(-64, 0, "orange")], d=5)

        # 10. Visualize: P_DISP_X = 127*G, P_SUM_X = 31*S, P_V_X = 120*X1, P_MASK_X = 120*Y1
        ops = [None] * TOTAL_MBS
        self._set_panel_l0(ops, P_DISP_X, P_STATE_X, 1)
        self._set_panel_l0(ops, P_SUM_X, P_SUM_X, 2)
        self._set_panel_l0(ops, P_V_X, P_V_X, 3)
        self._set_panel_l0(ops, P_MASK_X, P_MASK_X, 3)
        self._emit(
            ops,
            [self.st_id, _slot_st(127, 0, "teal"), _slot_st(31, 0, "orange"), _slot_st(120, 0, "orange")],
            d=0,
        )

        # 11. Final hold: scale P_DISP_X * 2 -> 254 bright phosphor cells
        ops = [None] * TOTAL_MBS
        self._set_panel_l0(ops, P_DISP_X, P_DISP_X, 1)
        self._emit(ops, [self.st_id, _slot_st(2, 0, "teal")], d=0, duration=hold_duration)


def read_vm_grid(st_y: bytearray) -> List[List[int]]:
    grid = [[0] * GRID_N for _ in range(GRID_N)]
    y0 = PANEL_Y0 * 16
    x0 = P_STATE_X * 16
    for gy in range(GRID_N):
        py = y0 + gy * CELL_PX + CELL_PX // 2
        for gx in range(GRID_N):
            px = x0 + gx * CELL_PX + CELL_PX // 2
            grid[gy][gx] = st_y[py * W_PX + px]
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Conway's Game of Life inside H.264 MP4.")
    parser.add_argument("--generations", type=int, default=80, help="Number of Game of Life steps.")
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_mp4 = os.path.join(args.out_dir, "game_of_life_h264.mp4")
    preview_mp4 = os.path.join(args.out_dir, "game_of_life_preview.mp4")

    gol = H264GameOfLife(sim_enabled=True)
    ref_grid = build_initial_grid()
    assert read_vm_grid(gol.vm.st_y) == ref_grid

    for gen in range(args.generations):
        gol.step_generation(hold_duration=12000)
        ref_grid = step_life_python(ref_grid)
        got_grid = read_vm_grid(gol.vm.st_y)
        assert got_grid == ref_grid, f"Mismatch at generation {gen}"

    write_mp4(raw_mp4, gol.vm.sps, gol.vm.pps, gol.vm.frames, gol.vm.durations)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "warning",
            "-i", raw_mp4,
            "-vf", "fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-movflags", "+faststart",
            preview_mp4,
        ],
        check=True,
    )
    print(f"Wrote {raw_mp4} ({len(gol.vm.frames)} frames, {args.generations} generations)")
    print(f"Wrote {preview_mp4}")


if __name__ == "__main__":
    main()
