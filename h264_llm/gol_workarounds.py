"""Three workarounds for extending or randomizing Conway's Game of Life in H.264 MP4.

1. Long non-repeating chaos soup (550+ unique generations in a single MP4).
2. Deterministic byte-patchable LT7 seed template (patches any 2D seed directly
   in mdat without re-encoding or triggering 0x03 emulation-prevention byte shifts).
3. Uninitialized DPB probe (demonstrates how modern hardened decoders conceal
   missing references instead of leaking stale VRAM).
"""

import json
import os
import random
import struct
from typing import Dict, List, Optional, Tuple

from h264_llm.game_of_life import (
    CELL_PX,
    GRID_N,
    H264GameOfLife,
    H_MBS,
    H_PX,
    ORANGE_U,
    ORANGE_V,
    P_DISP_X,
    P_MASK_X,
    P_STATE_X,
    P_SUM_X,
    P_V_X,
    PANEL_MBS,
    PANEL_Y0,
    W_MBS,
    W_PX,
    build_initial_grid,
    read_vm_grid,
    step_life_python,
)
from h264_llm.h264_bitstream import BitWriter, RefSlot, rbsp_to_nal
from h264_llm.h264_vm import H264VM
from h264_llm.mp4_muxer import write_mp4
from h264_llm.weights_loader import build_ascii_16x32_font


# Sentinel byte values used in patchable LT7 seeds (>= 0x04 so rbsp_to_nal
# never inserts 0x03 emulation-prevention bytes inside seed macroblocks).
PATCH_STATE_DEAD = 0x10
PATCH_STATE_ALIVE = 0x11
PATCH_DISP_DEAD = 0x04
PATCH_DISP_ALIVE = 0xFE


def build_chaos_soup_grid(grid_n: int = GRID_N, seed: int = 13) -> List[List[int]]:
    """Return a central 16x16 random soup known to run 617 unique gens at 48x48."""
    rng = random.Random(seed)
    grid = [[0] * grid_n for _ in range(grid_n)]
    c0 = grid_n // 2 - 8
    c1 = grid_n // 2 + 8
    for y in range(c0, c1):
        for x in range(c0, c1):
            grid[y][x] = 1 if rng.random() < 0.35 else 0
    return grid


def build_random_grid(grid_n: int, seed: int, density: float = 0.35) -> List[List[int]]:
    """Generate a full-board random seed grid for testing patchable MP4s."""
    rng = random.Random(seed)
    return [[1 if rng.random() < density else 0 for _ in range(grid_n)] for _ in range(grid_n)]


def build_long_gol_mp4(
    out_path: str,
    generations: int = 550,
    seed: int = 13,
    sim_enabled: bool = True,
) -> H264GameOfLife:
    """Workaround 1: Compile a long non-repeating 550-generation chaos soup MP4."""
    grid = build_chaos_soup_grid(GRID_N, seed=seed)
    gol = H264GameOfLife(initial_grid=grid, sim_enabled=sim_enabled)
    for _ in range(generations):
        gol.step_generation(hold_duration=4000)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_mp4(
        out_path,
        gol.vm.sps,
        gol.vm.pps,
        gol.vm.frames,
        gol.vm.durations,
        width=W_PX,
        height=H_PX,
        timescale=100000,
    )
    return gol


class CompactPatchableGoL:
    """Compact 24x24 (1056x224) or full 48x48 (2048x512) patchable H.264 Game of Life.

    Uses offset-encoded seed bytes in LT7 (0x10/0x11 for state, 0x04/0xFE for display)
    plus a 1-frame weighted-prediction normalization step (-16 / -4) before generation 0.
    This guarantees zero 0x03 emulation-prevention bytes inside seed macroblocks, so
    patching mdat bytes directly in Python or browser JS preserves exact file offsets.
    """

    def __init__(
        self,
        initial_grid: Optional[List[List[int]]] = None,
        compact: bool = True,
        sim_enabled: bool = True,
    ):
        if compact:
            self.grid_n = 24
            self.cell_px = 8
            self.panel_mbs = 12
            self.panel_y0 = 1
            self.p_disp_x = 1
            self.p_state_x = 14
            self.p_sum_x = 27
            self.p_v_x = 40
            self.p_mask_x = 53
            self.w_mbs = 66
            self.h_mbs = 14
        else:
            self.grid_n = GRID_N
            self.cell_px = CELL_PX
            self.panel_mbs = PANEL_MBS
            self.panel_y0 = PANEL_Y0
            self.p_disp_x = P_DISP_X
            self.p_state_x = P_STATE_X
            self.p_sum_x = P_SUM_X
            self.p_v_x = P_V_X
            self.p_mask_x = P_MASK_X
            self.w_mbs = W_MBS
            self.h_mbs = H_MBS

        self.w_px = self.w_mbs * 16
        self.h_px = self.h_mbs * 16
        self.total_mbs = self.w_mbs * self.h_mbs
        self.vm = H264VM(width=self.w_px, height=self.h_px, sim_enabled=sim_enabled)

        if initial_grid is None:
            initial_grid = build_chaos_soup_grid(self.grid_n, seed=13)
        self.initial_grid = [row[:] for row in initial_grid]
        self._init_roms()

    def _fill_mb_const(self, lt_idx: int, mbx: int, mby: int, val: int) -> None:
        self.vm.set_lt_rect(lt_idx, mbx * 16, mby * 16, 16, 16, [val] * 256)

    def _init_roms(self) -> None:
        vm = self.vm

        # LT0: unused by arithmetic latch (keep clean in-bounds marker only)
        self._fill_mb_const(0, 1, 0, 250)  # LT0(1, 0) = bright display intensity

        # LT1: Constant 1 for neighbor summation
        for mby in range(self.h_mbs):
            for mbx in range(self.w_mbs):
                self._fill_mb_const(1, mbx, mby, 1)

        # LT7: Background, panel frames, and offset-encoded initial seed
        for idx in range(len(vm.lt_y[7])):
            vm.lt_y[7][idx] = 16

        if not (self.grid_n == 24):
            glyphs = build_ascii_16x32_font()
            text = "H.264 PATCHABLE SEED VM"
            for i, ch in enumerate(text):
                gid = ord(ch) - 32
                if 0 <= gid < 96:
                    vm.set_lt_rect(7, (2 + i) * 16, 1 * 16, 16, 32, glyphs[gid])

        panels = [self.p_disp_x, self.p_state_x, self.p_sum_x, self.p_v_x, self.p_mask_x]
        for px0 in panels:
            for mby in range(self.panel_y0 - 1, self.panel_y0 + self.panel_mbs + 1):
                for mbx in range(px0 - 1, px0 + self.panel_mbs + 1):
                    if (
                        mby == self.panel_y0 - 1
                        or mby == self.panel_y0 + self.panel_mbs
                        or mbx == px0 - 1
                        or mbx == px0 + self.panel_mbs
                    ):
                        if 0 <= mbx < self.w_mbs and 0 <= mby < self.h_mbs:
                            # Keep P_STATE's 1-MB ring dark so its toroidal halo stays clean
                            border_val = 0 if px0 == self.p_state_x else 200
                            self._fill_mb_const(7, mbx, mby, border_val)
                    else:
                        self._fill_mb_const(7, mbx, mby, 0)

        vm.set_lt_chroma_rect(7, self.p_disp_x, self.panel_y0, self.panel_mbs, self.panel_mbs, ORANGE_U, ORANGE_V)

        # Encode seed with >= 0x04 byte guarantees inside P_DISP and P_STATE
        s = self.cell_px
        block_state_0 = [PATCH_STATE_DEAD] * (s * s)
        block_state_1 = [PATCH_STATE_ALIVE] * (s * s)
        block_disp_0 = [PATCH_DISP_DEAD] * (s * s)
        block_disp_1 = [PATCH_DISP_ALIVE] * (s * s)
        for gy in range(self.grid_n):
            for gx in range(self.grid_n):
                alive = self.initial_grid[gy][gx] & 1
                dx = self.p_disp_x * 16 + gx * s
                sx = self.p_state_x * 16 + gx * s
                py = self.panel_y0 * 16 + gy * s
                vm.set_lt_rect(7, dx, py, s, s, block_disp_1 if alive else block_disp_0)
                vm.set_lt_rect(7, sx, py, s, s, block_state_1 if alive else block_state_0)

        vm.finalize_roms(rom_duration=2000, last_rom_duration=15000)
        self._emit_normalization_frame()

    def _emit_normalization_frame(self) -> None:
        """Subtract 16 from P_STATE and 4 from P_DISP once to restore 0/1 and 0/250."""
        l0_norm = [
            RefSlot(False),
            RefSlot(False, luma_weight=32, luma_offset=-16),
            RefSlot(False, luma_weight=32, luma_offset=-4),
        ]
        l1_norm = [RefSlot(False)]
        ops: List[Optional[tuple]] = [None] * self.total_mbs
        for mby in range(self.panel_y0, self.panel_y0 + self.panel_mbs):
            for dm in range(self.panel_mbs):
                ops[mby * self.w_mbs + (self.p_state_x + dm)] = ("L0", 1, (0, 0))
                ops[mby * self.w_mbs + (self.p_disp_x + dm)] = ("L0", 2, (0, 0))
        self.vm.emit_b_frame(ops, l0_norm, l1_norm, luma_denom=5, chroma_denom=1, duration=5000)

    def _blank_ops(self) -> List[Optional[tuple]]:
        return [None] * self.total_mbs

    def _set_panel_op(self, ops: List[Optional[tuple]], px0: int, op: tuple) -> None:
        for mby in range(self.panel_y0, self.panel_y0 + self.panel_mbs):
            row_off = mby * self.w_mbs + px0
            for dx in range(self.panel_mbs):
                ops[row_off + dx] = op

    def _copy_panel(self, dst_x: int, src_x: int, shift_px: Tuple[int, int] = (0, 0), duration: int = 80) -> None:
        ops = self._blank_ops()
        mv = ((src_x - dst_x) * 64 + shift_px[0] * 4, shift_px[1] * 4)
        self._set_panel_op(ops, dst_x, ("L0", 0, mv))
        self.vm.emit_b_frame(ops, [RefSlot(False)], [RefSlot(False)], duration=duration)

    def _add_scaled_neighbor(
        self,
        dst_x: int,
        src_x: int,
        w_src: int,
        shift_px: Tuple[int, int],
        duration: int = 80,
    ) -> None:
        ops = self._blank_ops()
        l0 = [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)]
        l1 = [RefSlot(False), RefSlot(False, luma_weight=64 * w_src, luma_offset=0)]
        mv1 = ((src_x - dst_x) * 64 + shift_px[0] * 4, shift_px[1] * 4)
        self._set_panel_op(ops, dst_x, ("Bi", 1, (0, 0), 1, mv1))
        self.vm.emit_b_frame(ops, l0, l1, luma_denom=5, chroma_denom=1, duration=duration)

    def _copy_toroidal_halo(self, duration: int = 80) -> None:
        """Mirror P_STATE outer edges and corners into its 1-MB border ring in 1 frame."""
        ops = self._blank_ops()
        pm = self.panel_mbs
        y0 = self.panel_y0
        x0 = self.p_state_x
        w = self.w_mbs
        # Top & bottom strips
        for dx in range(pm):
            mbx = x0 + dx
            ops[(y0 - 1) * w + mbx] = ("L0", 0, (0, pm * 64))
            ops[(y0 + pm) * w + mbx] = ("L0", 0, (0, -pm * 64))
        # Left & right strips
        for dy in range(pm):
            mby = y0 + dy
            ops[mby * w + (x0 - 1)] = ("L0", 0, (pm * 64, 0))
            ops[mby * w + (x0 + pm)] = ("L0", 0, (-pm * 64, 0))
        # Four corners
        ops[(y0 - 1) * w + (x0 - 1)] = ("L0", 0, (pm * 64, pm * 64))
        ops[(y0 - 1) * w + (x0 + pm)] = ("L0", 0, (-pm * 64, pm * 64))
        ops[(y0 + pm) * w + (x0 - 1)] = ("L0", 0, (pm * 64, -pm * 64))
        ops[(y0 + pm) * w + (x0 + pm)] = ("L0", 0, (-pm * 64, -pm * 64))
        self.vm.emit_b_frame(ops, [RefSlot(False)], [RefSlot(False)], duration=duration)

    def _clear_and_init_sum(self) -> None:
        ops = self._blank_ops()
        l0 = [RefSlot(False), RefSlot(False, luma_weight=10, luma_offset=0)]
        l1 = [RefSlot(False)]
        mv0 = ((self.p_state_x - self.p_sum_x) * 64, 0)
        self._set_panel_op(ops, self.p_sum_x, ("L0", 1, mv0))
        self.vm.emit_b_frame(ops, l0, l1, luma_denom=0, chroma_denom=1, duration=80)

    def step_generation(self, hold_duration: int = 6000) -> None:
        self._copy_toroidal_halo()
        self._clear_and_init_sum()
        for dx, dy in ((-8, -8), (0, -8), (8, -8), (-8, 0), (8, 0), (-8, 8), (0, 8), (8, 8)):
            self._add_scaled_neighbor(self.p_sum_x, self.p_state_x, 1, (dx, dy))
        self._clear_state()
        self._latch_if_equal(3)
        self._latch_if_equal(12)
        self._latch_if_equal(13)
        self._update_display(duration=hold_duration)

    def _clear_state(self) -> None:
        ops = self._blank_ops()
        self._set_panel_op(ops, self.p_state_x, ("L0", 1, (0, 0)))
        self.vm.emit_b_frame(
            ops,
            [RefSlot(False), RefSlot(False, luma_weight=0, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=5,
            chroma_denom=1,
            duration=60,
        )

    def _latch_if_equal(self, target_sum: int, duration: int = 80) -> None:
        ops1 = self._blank_ops()
        self._set_panel_op(ops1, self.p_v_x, ("L0", 1, ((self.p_sum_x - self.p_v_x) * 64, 0)))
        self.vm.emit_b_frame(
            ops1,
            [RefSlot(False), RefSlot(False, luma_weight=32, luma_offset=-target_sum)],
            [RefSlot(False)],
            luma_denom=5,
            chroma_denom=1,
            duration=60,
        )
        ops2 = self._blank_ops()
        self._set_panel_op(ops2, self.p_mask_x, ("L0", 1, ((self.p_sum_x - self.p_mask_x) * 64, 0)))
        self.vm.emit_b_frame(
            ops2,
            [RefSlot(False), RefSlot(False, luma_weight=-32, luma_offset=target_sum)],
            [RefSlot(False)],
            luma_denom=5,
            chroma_denom=1,
            duration=60,
        )
        ops3 = self._blank_ops()
        l0_3 = [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)]
        l1_3 = [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)]
        self._set_panel_op(ops3, self.p_v_x, ("Bi", 1, (0, 0), 1, ((self.p_mask_x - self.p_v_x) * 64, 0)))
        self.vm.emit_b_frame(ops3, l0_3, l1_3, luma_denom=5, chroma_denom=1, duration=60)

        ops4 = self._blank_ops()
        self._set_panel_op(ops4, self.p_v_x, ("L0", 1, (0, 0)))
        self.vm.emit_b_frame(
            ops4,
            [RefSlot(False), RefSlot(False, luma_weight=-32, luma_offset=1)],
            [RefSlot(False)],
            luma_denom=5,
            chroma_denom=1,
            duration=60,
        )
        ops5 = self._blank_ops()
        self._set_panel_op(ops5, self.p_state_x, ("Bi", 1, (0, 0), 1, ((self.p_v_x - self.p_state_x) * 64, 0)))
        self.vm.emit_b_frame(
            ops5,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

    def _update_display(self, duration: int = 8000) -> None:
        ops = self._blank_ops()
        self._set_panel_op(ops, self.p_disp_x, ("L0", 1, ((self.p_state_x - self.p_disp_x) * 64, 0)))
        self.vm.emit_b_frame(
            ops,
            [RefSlot(False), RefSlot(False, luma_weight=125, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration // 2,
        )
        ops2 = self._blank_ops()
        self._set_panel_op(ops2, self.p_disp_x, ("L0", 1, (0, 0)))
        self.vm.emit_b_frame(
            ops2,
            [RefSlot(False), RefSlot(False, luma_weight=2, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration - duration // 2,
        )


def compute_lt7_patch_map(
    comp: CompactPatchableGoL,
    timescale: int = 100000,
) -> Dict[str, object]:
    """Compute exact file byte offsets in mdat for patching LT7 P_STATE and P_DISP cells."""
    vm = comp.vm
    w, h = vm.width, vm.height
    cw = w // 2
    w_mbs, h_mbs = vm.w_mbs, vm.h_mbs

    # Reconstruct LT7 RBSP exactly matching encode_i_pcm_frame()
    bw = BitWriter()
    bw.write_ue(0)
    bw.write_ue(7)
    bw.write_ue(0)
    bw.write_bits(7 & 0xFF, 8)
    bw.write_bits((7 * 2) & 0xFF, 8)
    bw.write_bit(1)
    bw.write_ue(6)
    bw.write_ue(7)
    bw.write_ue(0)
    bw.write_se(0)
    bw.write_ue(1)

    mb_rbsp_y_start: Dict[Tuple[int, int], int] = {}
    y_plane = bytes(vm.lt_y[7])
    u_plane = bytes(vm.lt_u[7])
    v_plane = bytes(vm.lt_v[7])

    for mby in range(h_mbs):
        for mbx in range(w_mbs):
            bw.write_ue(25)
            bw.align_zero()
            mb_rbsp_y_start[(mbx, mby)] = len(bw.buf)
            y_off = mby * 16 * w + mbx * 16
            for dy in range(16):
                row_s = y_off + dy * w
                bw.buf.extend(y_plane[row_s : row_s + 16])
            u_off = mby * 8 * cw + mbx * 8
            for dy in range(8):
                row_s = u_off + dy * cw
                bw.buf.extend(u_plane[row_s : row_s + 8])
            for dy in range(8):
                row_s = u_off + dy * cw
                bw.buf.extend(v_plane[row_s : row_s + 8])

    bw.write_rbsp_trailing()
    rbsp = bw.to_bytes()
    nal_built = rbsp_to_nal(0x61, rbsp)
    assert nal_built == vm.frames[7], "LT7 NAL mismatch during offset tracing"

    # Trace RBSP index -> NAL index
    rbsp_to_nal_pos = [0] * len(rbsp)
    z = 0
    npos = 1  # skip 0x61 header byte
    for idx, b in enumerate(rbsp):
        if z == 2 and b <= 3:
            npos += 1
            z = 0
        rbsp_to_nal_pos[idx] = npos
        npos += 1
        z = z + 1 if b == 0 else 0

    ftyp_len = 8 + len(b"isom" + struct.pack(">I", 512) + b"isomiso2avc1mp41")
    sample7_offset = ftyp_len + 8 + sum(4 + len(vm.frames[i]) for i in range(7)) + 4

    disp_mb_offsets: List[int] = []
    state_mb_offsets: List[int] = []
    for dm_y in range(comp.panel_mbs):
        mby = comp.panel_y0 + dm_y
        for dm_x in range(comp.panel_mbs):
            d_rbsp = mb_rbsp_y_start[(comp.p_disp_x + dm_x, mby)]
            s_rbsp = mb_rbsp_y_start[(comp.p_state_x + dm_x, mby)]
            disp_mb_offsets.append(sample7_offset + rbsp_to_nal_pos[d_rbsp])
            state_mb_offsets.append(sample7_offset + rbsp_to_nal_pos[s_rbsp])

    return {
        "grid_n": comp.grid_n,
        "cell_px": comp.cell_px,
        "panel_mbs": comp.panel_mbs,
        "disp_mb_offsets": disp_mb_offsets,
        "state_mb_offsets": state_mb_offsets,
        "dead_state": PATCH_STATE_DEAD,
        "alive_state": PATCH_STATE_ALIVE,
        "dead_disp": PATCH_DISP_DEAD,
        "alive_disp": PATCH_DISP_ALIVE,
        "width": comp.w_px,
        "height": comp.h_px,
        "timescale": timescale,
    }


def patch_mp4_seed_bytes(mp4_bytes: bytes, patch_map: Dict[str, object], new_grid: List[List[int]]) -> bytes:
    """Patch an MP4 seed in-place (returning new bytes) with zero bitstream shifts."""
    grid_n = int(patch_map["grid_n"])
    cell_px = int(patch_map["cell_px"])
    panel_mbs = int(patch_map["panel_mbs"])
    disp_offsets: List[int] = patch_map["disp_mb_offsets"]  # type: ignore[assignment]
    state_offsets: List[int] = patch_map["state_mb_offsets"]  # type: ignore[assignment]
    dead_s = int(patch_map["dead_state"])
    alive_s = int(patch_map["alive_state"])
    dead_d = int(patch_map["dead_disp"])
    alive_d = int(patch_map["alive_disp"])

    assert len(new_grid) == grid_n and all(len(r) == grid_n for r in new_grid)
    out = bytearray(mp4_bytes)

    cells_per_mb = 16 // cell_px
    for gy in range(grid_n):
        mby_local = gy // cells_per_mb
        py_local = (gy % cells_per_mb) * cell_px
        for gx in range(grid_n):
            mbx_local = gx // cells_per_mb
            px_local = (gx % cells_per_mb) * cell_px
            mb_flat = mby_local * panel_mbs + mbx_local
            alive = new_grid[gy][gx] & 1
            s_val = alive_s if alive else dead_s
            d_val = alive_d if alive else dead_d
            s_base = state_offsets[mb_flat]
            d_base = disp_offsets[mb_flat]
            s_fill = bytes([s_val]) * cell_px
            d_fill = bytes([d_val]) * cell_px
            for dy in range(cell_px):
                row_off = (py_local + dy) * 16 + px_local
                out[s_base + row_off : s_base + row_off + cell_px] = s_fill
                out[d_base + row_off : d_base + row_off + cell_px] = d_fill
    return bytes(out)


def build_patchable_gol_mp4(
    out_mp4_path: str,
    out_map_path: Optional[str] = None,
    generations: int = 24,
    compact: bool = True,
    initial_grid: Optional[List[List[int]]] = None,
    sim_enabled: bool = True,
) -> Tuple[CompactPatchableGoL, Dict[str, object]]:
    """Workaround 2: Build patchable Game of Life MP4 + JSON offset map."""
    comp = CompactPatchableGoL(initial_grid=initial_grid, compact=compact, sim_enabled=sim_enabled)
    for _ in range(generations):
        comp.step_generation(hold_duration=8000)

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    write_mp4(
        out_mp4_path,
        comp.vm.sps,
        comp.vm.pps,
        comp.vm.frames,
        comp.vm.durations,
        width=comp.w_px,
        height=comp.h_px,
        timescale=100000,
    )
    patch_map = compute_lt7_patch_map(comp, timescale=100000)
    if out_map_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_map_path)), exist_ok=True)
        with open(out_map_path, "w") as f:
            json.dump(patch_map, f)
    return comp, patch_map


def build_uninit_dpb_probe_mp4(out_path: str, w_px: int = 256, h_px: int = 128) -> str:
    """Workaround 3: Emit a non-IDR H.264 stream whose first B-frame reads an unwritten DPB slot.

    Modern decoders detect missing references and conceal with uniform gray (128) or
    emit 'Missing reference picture' diagnostics rather than leaking stale VRAM.
    """
    from h264_llm.h264_bitstream import encode_b_frame, encode_pps, encode_sps

    sps = encode_sps(w_px, h_px, max_ref_frames=9)
    pps = encode_pps()
    total_mbs = (w_px // 16) * (h_px // 16)

    frames: List[bytes] = []
    durations: List[int] = []
    # Deliberately omit IDR / I_PCM initialization and issue 6 B-frames reading ST / LT7!
    l0 = [RefSlot(False), RefSlot(True, lt_idx=7, luma_weight=32, luma_offset=1)]
    l1 = [RefSlot(False)]
    for t in range(6):
        ops: List[Optional[tuple]] = [("L0", 1, (0, 0)) if t == 0 else None for _ in range(total_mbs)]
        frames.append(
            encode_b_frame(
                ops,
                width=w_px,
                height=h_px,
                frame_num=t,
                poc_lsb=t * 2,
                l0_slots=l0,
                l1_slots=l1,
                luma_denom=5,
                chroma_denom=1,
            )
        )
        durations.append(5000)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_mp4(out_path, sps, pps, frames, durations, width=w_px, height=h_px, timescale=100000)
    return out_path


def step_grid_python(grid: List[List[int]]) -> List[List[int]]:
    """Reference Python Game of Life step for arbitrary N x N toroidal grid."""
    n = len(grid)
    out = [[0] * n for _ in range(n)]
    for y in range(n):
        for x in range(n):
            nbr = 0
            for dy in (-1, 0, 1):
                ny = (y + dy) % n
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nbr += grid[ny][(x + dx) % n]
            alive = grid[y][x]
            out[y][x] = 1 if (nbr == 3 or (alive == 1 and nbr == 2)) else 0
    return out


def read_compact_grid(comp: CompactPatchableGoL, st_y: bytes) -> List[List[int]]:
    """Read live grid bits directly from ST RAM of a CompactPatchableGoL."""
    grid = []
    w = comp.w_px
    s = comp.cell_px
    x0 = comp.p_state_x * 16 + s // 2
    y0 = comp.panel_y0 * 16 + s // 2
    for gy in range(comp.grid_n):
        row = []
        py = y0 + gy * s
        for gx in range(comp.grid_n):
            val = st_y[py * w + (x0 + gx * s)]
            row.append(1 if val > 0 else 0)
        grid.append(row)
    return grid
