"""In-codec computation of all 15 Supersingular Primes inside H.264 B-frames.

For each candidate integer n in 2..73 stored in ST DPB memory, the same
loop-invariant sequence of H.264 weighted-prediction B-frames computes:
  1. Modular reductions n mod m (m in 2..16) and quotient floor(n / 12)
     via parallel 6-step binary restoring division.
  2. Trial-division primality is_prime(n) over d in {2, 3, 5, 7}.
  3. Ogg's Riemann-Hurwitz modular-curve genus g(X_0^+(n)) across all 90
     reduced primitive quadratic-form lanes (a in 1..9, -a < b <= a) for
     discriminants D = -4n and D = -n, summed by a 7-step binary adder tree.
  4. Data-oblivious append of discovered supersingular primes
     (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 41, 47, 59, 71)
     into the 15 on-screen monospace output slots via pixel equality C == k.
"""

import math
import os
from typing import Dict, List, Optional, Tuple

from h264_llm.h264_bitstream import RefSlot
from h264_llm.h264_vm import H264VM
from h264_llm.mp4_muxer import write_mp4
from h264_llm.weights_loader import build_ascii_16x32_font


W_PX = 2048
H_PX = 512
W_MBS = 128
H_MBS = 32
TOTAL_MBS = W_MBS * H_MBS

MAX_CANDIDATE = 73
EXPECTED_SUPERSINGULAR = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 41, 47, 59, 71]

# Output ribbon S_0..S_14 (3 MBs wide x 2 MBs tall each: tens, ones, comma)
RIBBON_X0 = 4
RIBBON_STRIDE = 5
RIBBON_ROWS_Y = (5, 8)  # 0..7 on row 5..6, 8..14 on row 8..9

# 12 x 6 candidate matrix (n = 2..73)
SIEVE_X0 = 4
SIEVE_Y0 = 12
SIEVE_COLS = 12

# 90 quadratic form heatmap panel on right (15 cols x 6 rows, 4x2 MB per form)
QF_VIS_X0 = 48
QF_VIS_Y0 = 10
QF_VIS_COLS = 15

# Live telemetry row (mby=6..7)
TELEM_Y0 = 6
TELEM_N_X = 56       # tens, ones
TELEM_PRIME_X = 67   # 0 or 1
TELEM_SS_X = 73      # 0 or 1

# Scratch register rows (mby=26..31)
ROW_REG = 26
ROW_S1 = 27
ROW_S2 = 28
ROW_S3 = 29
ROW_QBIT = 30
ROW_SUB = 31

MB_N = 0
MB_REM1 = 1
# MB_REM[m] sits at mbx = m (m = 2..16)
MB_Q12 = 17
MB_C = 18
MB_IS_PRIME = 19
QF_BASE_X = 20       # 90 columns: 20..109
MB_NU_W = 110
MB_RHS = 111         # 2*g0 + 2
MB_SS_BIT = 112
MB_SS_MASK = 113
MB_TMP0 = 114
MB_TMP1 = 115
MB_TMP2 = 116
MB_CAND_TENS = 118   # current candidate glyph staging (1 MB x 2 rows at 24..25)
MB_CAND_ONES = 119
STAGE_Y0 = 24


def _build_qf_pairs() -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for a in range(1, 10):
        for b in range(-a + 1, a + 1):
            pairs.append((a, b))
    assert len(pairs) == 90
    return pairs


QF_PAIRS = _build_qf_pairs()


class SupersingularPrimesH264:
    """Compiles and simulates the Ogg genus-0 supersingular prime sieve in H.264."""

    def __init__(self, max_n: int = MAX_CANDIDATE, sim_enabled: bool = True):
        self.max_n = max_n
        self.vm = H264VM(width=W_PX, height=H_PX, sim_enabled=sim_enabled)
        self.discovered_generations: List[Tuple[int, int]] = []
        self._init_roms()

    def _fill_mb(self, lt_idx: int, mbx: int, mby: int, val: int) -> None:
        self.vm.set_lt_rect(lt_idx, mbx * 16, mby * 16, 16, 16, [val & 0xFF] * 256)

    def _draw_text(
        self,
        lt_idx: int,
        text: str,
        mbx0: int,
        mby0: int,
        scale_num: int = 1,
        scale_den: int = 1,
    ) -> None:
        glyphs = build_ascii_16x32_font()
        for i, ch in enumerate(text):
            if mbx0 + i >= W_MBS:
                break
            gid = ord(ch) - 32
            if 0 <= gid < 96:
                px = [(p * scale_num) // scale_den for p in glyphs[gid]]
                self.vm.set_lt_rect(lt_idx, (mbx0 + i) * 16, mby0 * 16, 16, 32, px)

    def _init_roms(self) -> None:
        vm = self.vm
        glyphs = build_ascii_16x32_font()

        # LT0: Monospace 16x32 font bank for digits '0'..'9', ',', and ' '
        # Placed at mby = 0..1, mbx = 0..11
        for d in range(10):
            vm.set_lt_rect(0, d * 16, 0, 16, 32, glyphs[16 + d])       # '0'..'9'
        vm.set_lt_rect(0, 10 * 16, 0, 16, 32, glyphs[ord(",") - 32])   # ','
        vm.set_lt_rect(0, 11 * 16, 0, 16, 32, glyphs[0])               # ' '

        # LT7: Background, static labels, color regions, initial registers
        for i in range(len(vm.lt_y[7])):
            vm.lt_y[7][i] = 10

        self._draw_text(7, "H.264 SUPERSINGULAR PRIME SIEVE: OGG X0+ GENUS 0", 2, 0)
        self._draw_text(7, "MONSTER PRIMES:", 2, 3, 200, 255)
        self._draw_text(7, "CAND N=   PRIME=  SS=", 48, 6, 190, 255)
        self._draw_text(7, "90 QUADRATIC FORMS A=1..9", 48, 8, 175, 255)

        # Clear S_0..S_14 ribbon slots to 0 so pixel-masked adds stay clean
        for k in range(15):
            r_row = RIBBON_ROWS_Y[0] if k < 8 else RIBBON_ROWS_Y[1]
            c_idx = k if k < 8 else k - 8
            sx = RIBBON_X0 + c_idx * RIBBON_STRIDE
            for dx in range(4):
                self._fill_mb(7, sx + dx, r_row, 0)
                self._fill_mb(7, sx + dx, r_row + 1, 0)
            vm.set_lt_chroma_rect(7, sx, r_row, 3, 2, 50, 230)  # warm gold

        # Clear live telemetry glyph slots and color cyan
        for gx in (TELEM_N_X, TELEM_N_X + 1, TELEM_PRIME_X, TELEM_SS_X):
            self._fill_mb(7, gx, TELEM_Y0, 0)
            self._fill_mb(7, gx, TELEM_Y0 + 1, 0)
            vm.set_lt_chroma_rect(7, gx, TELEM_Y0, 1, 2, 165, 95)

        # Sieve 2..73 grid dim baseline (intensity ~45)
        for idx in range(self.max_n - 1):
            n_val = idx + 2
            col = idx % SIEVE_COLS
            row = idx // SIEVE_COLS
            gx = SIEVE_X0 + col * 3
            gy = SIEVE_Y0 + row * 2
            if gy + 1 < ROW_REG:
                lbl = f"{n_val:2d}"
                self._draw_text(7, lbl, gx, gy, 55, 255)

        # Clear 90 quadratic-form visualizer boxes (48..107, mby=10..21)
        for q_idx in range(90):
            col = q_idx % QF_VIS_COLS
            row = q_idx // QF_VIS_COLS
            vx = QF_VIS_X0 + col * 4
            vy = QF_VIS_Y0 + row * 2
            for dy in range(2):
                for dx in range(3):
                    self._fill_mb(7, vx + dx, vy + dy, 22)
                self._fill_mb(7, vx + 3, vy + dy, 10)
            vm.set_lt_chroma_rect(7, vx, vy, 3, 2, 65, 215)

        # Zero scratch workspace rows mby=24..31
        for mby in range(STAGE_Y0, 32):
            for mbx in range(W_MBS):
                self._fill_mb(7, mbx, mby, 0)

        # Initialize REG_N = 2, REG_C = 0, REM_1 = 0
        self._fill_mb(7, MB_N, ROW_REG, 2)
        self._fill_mb(7, MB_C, ROW_REG, 0)
        self._fill_mb(7, MB_REM1, ROW_REG, 0)

        vm.finalize_roms(rom_duration=2000, last_rom_duration=15000)

    def _blank_ops(self) -> List[Optional[tuple]]:
        return [None] * TOTAL_MBS

    def _to_bit_from_pos(
        self,
        cols: List[int],
        src_row: int,
        dst_bit_row: int,
        duration: int = 200,
    ) -> None:
        """Convert each cell in cols from {0, >=1} into {0, 1} via 3 saturating frames."""
        # s1 = clip8(src * 127)
        ops1 = self._blank_ops()
        for mbx in cols:
            ops1[ROW_S2 * W_MBS + mbx] = ("L0", 1, (0, (src_row - ROW_S2) * 64))
        self.vm.emit_b_frame(
            ops1,
            [RefSlot(False), RefSlot(False, luma_weight=127, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        # s2 = clip8(s1 * 3) -> {0, 255}
        ops2 = self._blank_ops()
        for mbx in cols:
            ops2[ROW_S3 * W_MBS + mbx] = ("L0", 1, (0, (ROW_S2 - ROW_S3) * 64))
        self.vm.emit_b_frame(
            ops2,
            [RefSlot(False), RefSlot(False, luma_weight=3, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        # dst_bit = clip8(((s2 + 16) >> 5) - 7) -> {0, 1}
        ops3 = self._blank_ops()
        for mbx in cols:
            ops3[dst_bit_row * W_MBS + mbx] = ("L0", 1, (0, (ROW_S3 - dst_bit_row) * 64))
        self.vm.emit_b_frame(
            ops3,
            [RefSlot(False), RefSlot(False, luma_weight=1, luma_offset=-7)],
            [RefSlot(False)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

    def _compute_moduli_and_q12(self, duration: int = 200) -> None:
        """Compute rem[2..16] = REG_N % m and quot_12 = REG_N // 12 in parallel."""
        mod_cols = list(range(2, 17))
        # Init rem[2..16] = REG_N, quot_12 = 0
        ops_init = self._blank_ops()
        for m in mod_cols:
            ops_init[ROW_REG * W_MBS + m] = ("L0", 0, ((MB_N - m) * 64, 0))
        ops_init[ROW_REG * W_MBS + MB_Q12] = ("L0", 1, (0, 0))
        self.vm.emit_b_frame(
            ops_init,
            [RefSlot(False), RefSlot(False, luma_weight=0, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # 6 binary restoring-division steps k = 5..0 (split mod_cols in <=8-col batches to keep nl0 <= 12)
        for k in range(5, -1, -1):
            for batch in (mod_cols[:8], mod_cols[8:]):
                uniq_t = sorted(set(m * (1 << k) for m in batch if m * (1 << k) <= self.max_n))
                l0_cmp = [RefSlot(False)] + [
                    RefSlot(False, luma_weight=1, luma_offset=1 - t) for t in uniq_t
                ] + [RefSlot(False, luma_weight=0, luma_offset=0)]
                t_to_slot = {t: idx + 1 for idx, t in enumerate(uniq_t)}
                zero_slot = len(uniq_t) + 1

                ops_a = self._blank_ops()
                for m in batch:
                    t = m * (1 << k)
                    if t <= self.max_n:
                        ops_a[ROW_S1 * W_MBS + m] = ("L0", t_to_slot[t], (0, (ROW_REG - ROW_S1) * 64))
                    else:
                        ops_a[ROW_S1 * W_MBS + m] = ("L0", zero_slot, (0, 0))
                self.vm.emit_b_frame(ops_a, l0_cmp, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)

            self._to_bit_from_pos(mod_cols, ROW_S1, ROW_QBIT, duration=duration)

            # sub = qbit * T; add qbit[12] * (1<<k) into MB_Q12 (in second batch where m=12 lives)
            for b_idx, batch in enumerate((mod_cols[:8], mod_cols[8:])):
                uniq_t = sorted(set(m * (1 << k) for m in batch if m * (1 << k) <= self.max_n))
                l0_sub = [RefSlot(False)] + [
                    RefSlot(False, luma_weight=t, luma_offset=0) for t in uniq_t
                ] + [RefSlot(False, luma_weight=0, luma_offset=0)]
                t_to_slot = {t: idx + 1 for idx, t in enumerate(uniq_t)}
                zero_slot = len(uniq_t) + 1

                ops_sub = self._blank_ops()
                for m in batch:
                    t = m * (1 << k)
                    if t <= self.max_n:
                        ops_sub[ROW_SUB * W_MBS + m] = ("L0", t_to_slot[t], (0, (ROW_QBIT - ROW_SUB) * 64))
                    else:
                        ops_sub[ROW_SUB * W_MBS + m] = ("L0", zero_slot, (0, 0))
                if b_idx == 1 and 12 * (1 << k) <= self.max_n:
                    l0_sub.append(RefSlot(False, luma_weight=(1 << k), luma_offset=0))
                    ops_sub[ROW_SUB * W_MBS + MB_Q12] = (
                        "L0",
                        len(l0_sub) - 1,
                        ((12 - MB_Q12) * 64, (ROW_QBIT - ROW_SUB) * 64),
                    )
                self.vm.emit_b_frame(ops_sub, l0_sub, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)

            # rem[m] -= sub[m]; quot_12 += sub_q12
            ops_upd = self._blank_ops()
            for m in mod_cols:
                ops_upd[ROW_REG * W_MBS + m] = ("Bi", 1, (0, 0), 1, (0, (ROW_SUB - ROW_REG) * 64))
            if 12 * (1 << k) <= self.max_n:
                ops_upd[ROW_REG * W_MBS + MB_Q12] = ("Bi", 1, (0, 0), 2, (0, (ROW_SUB - ROW_REG) * 64))
            self.vm.emit_b_frame(
                ops_upd,
                [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
                [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0), RefSlot(False, luma_weight=64, luma_offset=0)],
                luma_denom=5,
                chroma_denom=1,
                duration=duration,
            )

    def _compute_primality_and_rhs(self, duration: int = 200) -> None:
        """Compute MB_IS_PRIME (0/1), MB_TMP2 = (n <= 3), and MB_RHS = 2*g0 + 2."""
        primes_div = [2, 3, 5, 7]
        # Store (rem[d] == 0) in ROW_S1, (REG_N > d) in ROW_S2, (rem12 == 1) / (rem12 == 11) / (rem4 == 3)
        # Step 1: is_zero(rem[d]) = clip8(1 - rem[d]) in ROW_S1[2,3,5,7]
        # Plus abs_diff helper for rem12==1 (at col 114), rem12==11 (col 115), rem4==3 (col 116)
        ops1 = self._blank_ops()
        for d in primes_div:
            ops1[ROW_S1 * W_MBS + d] = ("L0", 1, (0, (ROW_REG - ROW_S1) * 64))
        # n > d <=> clip8(REG_N - d) >= 1 (store in ROW_S2[2,3,5,7]) and n <= 3 at ROW_S2[117]
        l0_slots = [
            RefSlot(False),
            RefSlot(False, luma_weight=-1, luma_offset=1),   # slot 1: clip8(1 - x)
        ] + [RefSlot(False, luma_weight=1, luma_offset=-d) for d in primes_div]  # slots 2..5
        for idx, d in enumerate(primes_div):
            ops1[ROW_S2 * W_MBS + d] = ("L0", 2 + idx, ((MB_N - d) * 64, (ROW_REG - ROW_S2) * 64))
        # n > 3 at ROW_S2[117] using d=3 slot (idx=1 -> slot 3)
        ops1[ROW_S2 * W_MBS + 117] = ("L0", 3, ((MB_N - 117) * 64, (ROW_REG - ROW_S2) * 64))
        # rem12 - 1 (>=0) at ROW_S1[114], 1 - rem12 at ROW_S2[114]
        l0_slots.extend([
            RefSlot(False, luma_weight=1, luma_offset=-1),   # slot 6: x - 1
            RefSlot(False, luma_weight=-1, luma_offset=11),  # slot 7: 11 - x
            RefSlot(False, luma_weight=1, luma_offset=-11),  # slot 8: x - 11
            RefSlot(False, luma_weight=-1, luma_offset=3),   # slot 9: 3 - x
            RefSlot(False, luma_weight=1, luma_offset=-3),   # slot 10: x - 3
        ])
        ops1[ROW_S1 * W_MBS + 114] = ("L0", 6, ((12 - 114) * 64, (ROW_REG - ROW_S1) * 64))
        ops1[ROW_S2 * W_MBS + 114] = ("L0", 1, ((12 - 114) * 64, (ROW_REG - ROW_S2) * 64))
        ops1[ROW_S1 * W_MBS + 115] = ("L0", 8, ((12 - 115) * 64, (ROW_REG - ROW_S1) * 64))
        ops1[ROW_S2 * W_MBS + 115] = ("L0", 7, ((12 - 115) * 64, (ROW_REG - ROW_S2) * 64))
        ops1[ROW_S1 * W_MBS + 116] = ("L0", 10, ((4 - 116) * 64, (ROW_REG - ROW_S1) * 64))
        ops1[ROW_S2 * W_MBS + 116] = ("L0", 9, ((4 - 116) * 64, (ROW_REG - ROW_S2) * 64))
        self.vm.emit_b_frame(ops1, l0_slots, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)

        # Binarize ROW_S2[2,3,5,7,117] into ROW_QBIT[2,3,5,7,117]
        self._to_bit_from_pos(primes_div + [117], ROW_S2, ROW_QBIT, duration=duration)

        # Combine eq pieces at cols 114, 115, 116 into ROW_SUB via Bi sum, then invert in place
        ops_eq = self._blank_ops()
        for col in (114, 115, 116):
            ops_eq[ROW_SUB * W_MBS + col] = ("Bi", 1, (0, (ROW_S1 - ROW_SUB) * 64), 1, (0, (ROW_S2 - ROW_SUB) * 64))
        # Also compute div_hit[d] = clip8(rem_is_0 + (n>d) - 1) in ROW_SUB[2,3,5,7] (use Bi(w=64,o=-1)+(w=64,o=0) -> +o=-1 shifts -1!)
        # wait ((a*64 + b*64 + 32)>>6) + ((-1+0+1)>>1) adds 0! To subtract 1 use o0=-1, o1=-1 -> (-2+1)>>1 = -1!
        for d in primes_div:
            ops_eq[ROW_SUB * W_MBS + d] = ("Bi", 2, (0, (ROW_S1 - ROW_SUB) * 64), 2, (0, (ROW_QBIT - ROW_SUB) * 64))
        self.vm.emit_b_frame(
            ops_eq,
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
                RefSlot(False, luma_weight=64, luma_offset=-1),
            ],
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
                RefSlot(False, luma_weight=64, luma_offset=-1),
            ],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # Reduce div_hit[2,3,5,7] -> ROW_S1[2] in 2 frames, and compute is_eq = clip8(1 - abs_diff) for 114,115,116 + is_le3 = clip8(1 - gt3)
        ops_p2 = self._blank_ops()
        ops_p2[ROW_S1 * W_MBS + 2] = ("Bi", 1, (0, (ROW_SUB - ROW_S1) * 64), 1, ((3 - 2) * 64, (ROW_SUB - ROW_S1) * 64))
        ops_p2[ROW_S1 * W_MBS + 5] = ("Bi", 1, (0, (ROW_SUB - ROW_S1) * 64), 1, ((7 - 5) * 64, (ROW_SUB - ROW_S1) * 64))
        for col in (114, 115, 116):
            ops_p2[ROW_REG * W_MBS + col] = ("L0", 2, (0, (ROW_SUB - ROW_REG) * 64))
        ops_p2[ROW_REG * W_MBS + 117] = ("L0", 2, (0, (ROW_QBIT - ROW_REG) * 64))
        self.vm.emit_b_frame(
            ops_p2,
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
                RefSlot(False, luma_weight=-64, luma_offset=1),
            ],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # Merge [2]+[5] -> ROW_S1[2], and compute 2*g0 + 2 at MB_RHS (col 111):
        # 2*g0 + 2 = 2*Q12 + 2*(r11 - r1) + 2 = (2*Q12 + 2*r11 + 2) - 2*r1
        ops_p3 = self._blank_ops()
        ops_p3[ROW_S1 * W_MBS + 2] = ("Bi", 1, (0, 0), 1, ((5 - 2) * 64, 0))
        # First store 2*Q12 + 2*r11 + 2 into MB_RHS (ROW_REG, 111)
        ops_p3[ROW_REG * W_MBS + MB_RHS] = (
            "Bi",
            2,
            ((MB_Q12 - MB_RHS) * 64, 0),
            2,
            ((115 - MB_RHS) * 64, 0),
        )
        self.vm.emit_b_frame(
            ops_p3,
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
                RefSlot(False, luma_weight=127, luma_offset=0),  # wait use 2*64 = 128? max 127 -> use L0 w=2, o=2 instead!
            ],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0), RefSlot(False, luma_weight=64, luma_offset=2)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # Note 127*Q12 + 64*r11 -> oops! Fix 2*Q12 + 2*r11 + 2 cleanly with denom=0 w=2 in 2 steps!
        # Let's recompute MB_RHS cleanly with exact integer weights <= 64!
        ops_rhs1 = self._blank_ops()
        ops_rhs1[ROW_REG * W_MBS + MB_RHS] = (
            "Bi",
            1,
            ((MB_Q12 - MB_RHS) * 64, 0),
            1,
            ((115 - MB_RHS) * 64, 0),
        )
        # Also comp_bit -> inv -> MB_IS_PRIME
        ops_rhs1[ROW_REG * W_MBS + MB_IS_PRIME] = ("L0", 2, ((2 - MB_IS_PRIME) * 64, (ROW_S1 - ROW_REG) * 64))
        self.vm.emit_b_frame(
            ops_rhs1,
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
                RefSlot(False, luma_weight=-64, luma_offset=1),
            ],
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
            ],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # MB_RHS = (Q12 + r11) - r1; then * 2 + 2
        ops_rhs2 = self._blank_ops()
        ops_rhs2[ROW_REG * W_MBS + MB_RHS] = ("Bi", 1, (0, 0), 1, ((114 - MB_RHS) * 64, 0))
        self.vm.emit_b_frame(
            ops_rhs2,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        ops_rhs3 = self._blank_ops()
        ops_rhs3[ROW_REG * W_MBS + MB_RHS] = ("L0", 1, (0, 0))
        self.vm.emit_b_frame(
            ops_rhs3,
            [RefSlot(False), RefSlot(False, luma_weight=2, luma_offset=2)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )

    def _batch_l0_threshold_bits(
        self,
        col_thresh: List[Tuple[int, int]],
        dst_row: int,
        duration: int = 180,
    ) -> None:
        """Compute exact bit (REG_N >= thresh) into dst_row[col] for many columns in batches."""
        # Batched at most 14 distinct thresholds per frame
        distinct = sorted(set(t for _, t in col_thresh if 1 <= t <= self.max_n))
        zero_cols = [c for c, t in col_thresh if t > self.max_n]
        one_cols = [c for c, t in col_thresh if t <= 0]

        if zero_cols or one_cols:
            ops_z = self._blank_ops()
            for c in zero_cols:
                ops_z[dst_row * W_MBS + c] = ("L0", 1, (0, 0))
            for c in one_cols:
                ops_z[dst_row * W_MBS + c] = ("L0", 2, (0, 0))
            self.vm.emit_b_frame(
                ops_z,
                [RefSlot(False), RefSlot(False, luma_weight=0, luma_offset=0), RefSlot(False, luma_weight=0, luma_offset=1)],
                [RefSlot(False)],
                luma_denom=5,
                chroma_denom=1,
                duration=duration,
            )

        for start in range(0, len(distinct), 14):
            chunk = distinct[start : start + 14]
            t_set = set(chunk)
            t_to_slot = {t: i + 1 for i, t in enumerate(chunk)}
            batch_cols = [c for c, t in col_thresh if t in t_set]
            l0 = [RefSlot(False)] + [RefSlot(False, luma_weight=1, luma_offset=1 - t) for t in chunk]
            ops_a = self._blank_ops()
            for c, t in col_thresh:
                if t in t_set:
                    ops_a[ROW_S1 * W_MBS + c] = ("L0", t_to_slot[t], ((MB_N - c) * 64, (ROW_REG - ROW_S1) * 64))
            self.vm.emit_b_frame(ops_a, l0, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)
            self._to_bit_from_pos(batch_cols, ROW_S1, dst_row, duration=duration)

    def _compute_quadratic_forms_and_nuw(self, duration: int = 180) -> None:
        """Compute all 90 h4_hit + active h1_hit quadratic form matches and sum into MB_NU_W."""
        all_q_cols = [QF_BASE_X + idx for idx in range(90)]

        # --- Part A: D = 4*n (h4_hit) -> stored in ROW_REG[QF_BASE_X + idx] ---
        # Step A1: ROW_S1 = 4 * rem[a] + b*b (copy from rem[a], where a=1..9 at mbx=1..9)
        b2_vals = sorted(set(b * b for _, b in QF_PAIRS))
        b2_slot = {b2: i + 1 for i, b2 in enumerate(b2_vals)}
        ops_num4 = self._blank_ops()
        for idx, (a, b) in enumerate(QF_PAIRS):
            col = QF_BASE_X + idx
            ops_num4[ROW_S1 * W_MBS + col] = (
                "L0",
                b2_slot[b * b],
                ((a - col) * 64, (ROW_REG - ROW_S1) * 64),
            )
        self.vm.emit_b_frame(
            ops_num4,
            [RefSlot(False)] + [RefSlot(False, luma_weight=4, luma_offset=b2) for b2 in b2_vals],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )

        # Step A2: Reduce ROW_S1 mod (4*a) in 2 binary steps (8*a, then 4*a; 10*4=40, max num4=113 < 4*4a)
        a_vals = list(range(1, 10))
        for shift_mult in (8, 4):
            l0_cmp = [RefSlot(False)] + [RefSlot(False, luma_weight=1, luma_offset=1 - shift_mult * a) for a in a_vals]
            ops_c = self._blank_ops()
            for idx, (a, _) in enumerate(QF_PAIRS):
                col = QF_BASE_X + idx
                ops_c[ROW_S2 * W_MBS + col] = ("L0", a, (0, (ROW_S1 - ROW_S2) * 64))
            self.vm.emit_b_frame(ops_c, l0_cmp, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)
            # Binarize ROW_S2 into ROW_QBIT directly (s2*3 -> ROW_S3 -> ROW_QBIT)
            ops_m1 = self._blank_ops()
            ops_m2 = self._blank_ops()
            for col in all_q_cols:
                ops_m1[ROW_S3 * W_MBS + col] = ("L0", 1, (0, (ROW_S2 - ROW_S3) * 64))
            self.vm.emit_b_frame(
                ops_m1,
                [RefSlot(False), RefSlot(False, luma_weight=127, luma_offset=0)],
                [RefSlot(False)],
                luma_denom=0,
                chroma_denom=1,
                duration=duration,
            )
            for col in all_q_cols:
                ops_m2[ROW_S2 * W_MBS + col] = ("L0", 1, (0, (ROW_S3 - ROW_S2) * 64))
            self.vm.emit_b_frame(
                ops_m2,
                [RefSlot(False), RefSlot(False, luma_weight=3, luma_offset=0)],
                [RefSlot(False)],
                luma_denom=0,
                chroma_denom=1,
                duration=duration,
            )
            ops_qb = self._blank_ops()
            for col in all_q_cols:
                ops_qb[ROW_QBIT * W_MBS + col] = ("L0", 1, (0, (ROW_S2 - ROW_QBIT) * 64))
            self.vm.emit_b_frame(
                ops_qb,
                [RefSlot(False), RefSlot(False, luma_weight=1, luma_offset=-7)],
                [RefSlot(False)],
                luma_denom=5,
                chroma_denom=1,
                duration=duration,
            )
            l0_sub = [RefSlot(False)] + [RefSlot(False, luma_weight=shift_mult * a, luma_offset=0) for a in a_vals]
            ops_sub = self._blank_ops()
            for idx, (a, _) in enumerate(QF_PAIRS):
                col = QF_BASE_X + idx
                ops_sub[ROW_SUB * W_MBS + col] = ("L0", a, (0, (ROW_QBIT - ROW_SUB) * 64))
            self.vm.emit_b_frame(ops_sub, l0_sub, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)
            ops_upd = self._blank_ops()
            for col in all_q_cols:
                ops_upd[ROW_S1 * W_MBS + col] = ("Bi", 1, (0, 0), 1, (0, (ROW_SUB - ROW_S1) * 64))
            self.vm.emit_b_frame(
                ops_upd,
                [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
                [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0)],
                luma_denom=5,
                chroma_denom=1,
                duration=duration,
            )

        # div4_ok = clip8(1 - rem4) stored in ROW_SUB[all_q_cols]
        ops_d4 = self._blank_ops()
        for col in all_q_cols:
            ops_d4[ROW_SUB * W_MBS + col] = ("L0", 1, (0, (ROW_S1 - ROW_SUB) * 64))
        self.vm.emit_b_frame(
            ops_d4,
            [RefSlot(False), RefSlot(False, luma_weight=-1, luma_offset=1)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )

        # Step A3: Primitivity check for 2|a and 2|b (stored in ROW_QBIT? Wait store ge_t4 in ROW_QBIT first? Let's save div4_ok at ROW_REG)
        ops_save_d4 = self._blank_ops()
        for col in all_q_cols:
            ops_save_d4[ROW_REG * W_MBS + col] = ("L0", 0, (0, (ROW_SUB - ROW_REG) * 64))
        self.vm.emit_b_frame(ops_save_d4, [RefSlot(False)], [RefSlot(False)], duration=duration)

        # ge_t4 -> ROW_SUB[all_q_cols] (will save over S1/S2/S3/QBIT safely? _batch overwrites ROW_S1/S2/S3/QBIT!)
        t4_list = [
            (QF_BASE_X + idx, (a * a if b >= 0 else a * (a + 1)) - ((b * b) // 4))
            for idx, (a, b) in enumerate(QF_PAIRS)
        ]
        self._batch_l0_threshold_bits(t4_list, ROW_SUB, duration=duration)

        # Combine div4_ok (ROW_REG) & ge_t4 (ROW_SUB) -> ROW_REG = clip8(div4_ok + ge_t4 - 1)
        ops_comb = self._blank_ops()
        for col in all_q_cols:
            ops_comb[ROW_REG * W_MBS + col] = ("Bi", 1, (0, 0), 1, (0, (ROW_SUB - ROW_REG) * 64))
        self.vm.emit_b_frame(
            ops_comb,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # Primitivity test for (2|a and 2|b): (rem[2a] + (b//2)^2) mod 2a != 0
        even_cols = [QF_BASE_X + idx for idx, (a, b) in enumerate(QF_PAIRS) if a % 2 == 0 and b % 2 == 0]
        # Compute val = rem[2a] + (b//2)^2 in ROW_S1[even_cols]
        bh2_vals = sorted(set((b // 2) ** 2 for a, b in QF_PAIRS if a % 2 == 0 and b % 2 == 0))
        bh2_slot = {v: i + 1 for i, v in enumerate(bh2_vals)}
        ops_np1 = self._blank_ops()
        for idx, (a, b) in enumerate(QF_PAIRS):
            if a % 2 == 0 and b % 2 == 0:
                col = QF_BASE_X + idx
                ops_np1[ROW_S1 * W_MBS + col] = ("L0", bh2_slot[(b // 2) ** 2], ((2 * a - col) * 64, (ROW_REG - ROW_S1) * 64))
        self.vm.emit_b_frame(
            ops_np1,
            [RefSlot(False)] + [RefSlot(False, luma_weight=1, luma_offset=v) for v in bh2_vals],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        # Subtract 2*a once if >= 2*a (max quotient is <= 1!)
        even_2a = [4, 8, 12, 16]
        e2a_slot = {v: i + 1 for i, v in enumerate(even_2a)}
        ops_np2 = self._blank_ops()
        for idx, (a, b) in enumerate(QF_PAIRS):
            if a % 2 == 0 and b % 2 == 0:
                col = QF_BASE_X + idx
                ops_np2[ROW_S2 * W_MBS + col] = ("L0", e2a_slot[2 * a], (0, (ROW_S1 - ROW_S2) * 64))
        self.vm.emit_b_frame(
            ops_np2,
            [RefSlot(False)] + [RefSlot(False, luma_weight=1, luma_offset=1 - v) for v in even_2a],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        self._to_bit_from_pos(even_cols, ROW_S2, ROW_QBIT, duration=duration)
        ops_np3 = self._blank_ops()
        for idx, (a, b) in enumerate(QF_PAIRS):
            if a % 2 == 0 and b % 2 == 0:
                col = QF_BASE_X + idx
                ops_np3[ROW_SUB * W_MBS + col] = ("L0", e2a_slot[2 * a], (0, (ROW_QBIT - ROW_SUB) * 64))
        self.vm.emit_b_frame(
            ops_np3,
            [RefSlot(False)] + [RefSlot(False, luma_weight=v, luma_offset=0) for v in even_2a],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        ops_np4 = self._blank_ops()
        for col in even_cols:
            ops_np4[ROW_S1 * W_MBS + col] = ("Bi", 1, (0, 0), 1, (0, (ROW_SUB - ROW_S1) * 64))
        self.vm.emit_b_frame(
            ops_np4,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # Convert non-zero rem in ROW_S1 -> 1 (prim_ok) in ROW_QBIT[even_cols], then mask ROW_REG = ROW_REG & prim_ok
        self._to_bit_from_pos(even_cols, ROW_S1, ROW_QBIT, duration=duration)
        ops_np5 = self._blank_ops()
        for col in even_cols:
            ops_np5[ROW_REG * W_MBS + col] = ("Bi", 1, (0, 0), 1, (0, (ROW_QBIT - ROW_REG) * 64))
        self.vm.emit_b_frame(
            ops_np5,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # --- Part B: D = n (h1_hit, active for a <= 4 and t1 <= max_n and n % 4 == 3) ---
        h1_pairs = [
            (QF_BASE_X + idx, a, b, (4 * a * a if b >= 0 else 4 * a * (a + 1)) - b * b)
            for idx, (a, b) in enumerate(QF_PAIRS)
            if a <= 4 and ((4 * a * a if b >= 0 else 4 * a * (a + 1)) - b * b) <= self.max_n
        ]
        h1_cols = [c for c, _, _, _ in h1_pairs]
        # Store num1 = rem[4*a] + b*b in ROW_S1[h1_cols]
        b2_h1 = sorted(set(b * b for _, _, b, _ in h1_pairs))
        b2_h1_slot = {v: i + 1 for i, v in enumerate(b2_h1)}
        ops_h1a = self._blank_ops()
        for col, a, b, _ in h1_pairs:
            ops_h1a[ROW_S1 * W_MBS + col] = ("L0", b2_h1_slot[b * b], ((4 * a - col) * 64, (ROW_REG - ROW_S1) * 64))
        self.vm.emit_b_frame(
            ops_h1a,
            [RefSlot(False)] + [RefSlot(False, luma_weight=1, luma_offset=v) for v in b2_h1],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        # Subtract 8*a then 4*a
        a4_vals = [1, 2, 3, 4]
        for mult in (8, 4):
            l0_cmp = [RefSlot(False)] + [RefSlot(False, luma_weight=1, luma_offset=1 - mult * a) for a in a4_vals]
            ops_c = self._blank_ops()
            for col, a, _, _ in h1_pairs:
                ops_c[ROW_S2 * W_MBS + col] = ("L0", a, (0, (ROW_S1 - ROW_S2) * 64))
            self.vm.emit_b_frame(ops_c, l0_cmp, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)
            self._to_bit_from_pos(h1_cols, ROW_S2, ROW_QBIT, duration=duration)
            l0_s = [RefSlot(False)] + [RefSlot(False, luma_weight=mult * a, luma_offset=0) for a in a4_vals]
            ops_s = self._blank_ops()
            for col, a, _, _ in h1_pairs:
                ops_s[ROW_SUB * W_MBS + col] = ("L0", a, (0, (ROW_QBIT - ROW_SUB) * 64))
            self.vm.emit_b_frame(ops_s, l0_s, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)
            ops_u = self._blank_ops()
            for col in h1_cols:
                ops_u[ROW_S1 * W_MBS + col] = ("Bi", 1, (0, 0), 1, (0, (ROW_SUB - ROW_S1) * 64))
            self.vm.emit_b_frame(
                ops_u,
                [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
                [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0)],
                luma_denom=5,
                chroma_denom=1,
                duration=duration,
            )

        # Save div1_ok = clip8(1 - rem1) into ROW_S3[h1_cols] before _batch_l0 overwrites S1/S2/S3?
        # Keep div1_ok in ROW_SUB temporarily? No, _batch overwrites S1, S2, S3, QBIT -> put div1_ok in ROW_SUB, NO store div1_ok & mod4==3 in ROW_SUB?
        # Put div1_ok & mod4==3 in ROW_SUB[h1_cols] BEFORE thresholding? Put in MB_TMP0.. ? No, 20 cols -> keep ge_t1 first, THEN recompute or save in ROW_SUB!
        # Wait: _batch only touches S1, S2, S3, QBIT, leaving ROW_SUB untouched! So store div1_ok + is_3mod4 in ROW_SUB!
        ops_h1b = self._blank_ops()
        for col in h1_cols:
            # clip8(1 - rem1) at ROW_S2[col] -> wait merge with ROW_REG[116] (is_3mod4) directly!
            ops_h1b[ROW_S2 * W_MBS + col] = ("L0", 1, (0, (ROW_S1 - ROW_S2) * 64))
        self.vm.emit_b_frame(
            ops_h1b,
            [RefSlot(False), RefSlot(False, luma_weight=-1, luma_offset=1)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        ops_h1c = self._blank_ops()
        for col in h1_cols:
            ops_h1c[ROW_SUB * W_MBS + col] = ("Bi", 1, (0, (ROW_S2 - ROW_SUB) * 64), 1, ((116 - col) * 64, (ROW_REG - ROW_SUB) * 64))
        self.vm.emit_b_frame(
            ops_h1c,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # Note ROW_SUB[h1_cols] = (div1_ok & is_3mod4). Now compute ge_t1 into ROW_QBIT? Wait _batch clears dst_row with S1..QBIT -> dst_row = ROW_S2 is safe AFTER bit!
        self._batch_l0_threshold_bits([(c, t1) for c, _, _, t1 in h1_pairs], ROW_S2, duration=duration)
        ops_h1d = self._blank_ops()
        for col in h1_cols:
            ops_h1d[ROW_SUB * W_MBS + col] = ("Bi", 1, (0, 0), 1, (0, (ROW_S2 - ROW_SUB) * 64))
        self.vm.emit_b_frame(
            ops_h1d,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # Add h1_hit (ROW_SUB) onto h4_hit (ROW_REG) into ROW_S1[all_q_cols] AND update QF visualizer boxes!
        ops_add_h = self._blank_ops()
        h1_set = set(h1_cols)
        for idx in range(90):
            col = QF_BASE_X + idx
            if col in h1_set:
                ops_add_h[ROW_S1 * W_MBS + col] = ("Bi", 1, (0, (ROW_REG - ROW_S1) * 64), 1, (0, (ROW_SUB - ROW_S1) * 64))
            else:
                ops_add_h[ROW_S1 * W_MBS + col] = ("L0", 0, (0, (ROW_REG - ROW_S1) * 64))
        self.vm.emit_b_frame(
            ops_add_h,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # Light up the 90 visual boxes on screen (QF_VIS_X0..): 22 + hit*100
        ops_vis_q = self._blank_ops()
        for q_idx in range(90):
            qcol = QF_BASE_X + q_idx
            vc = q_idx % QF_VIS_COLS
            vr = q_idx // QF_VIS_COLS
            vx = QF_VIS_X0 + vc * 4
            vy = QF_VIS_Y0 + vr * 2
            for dy in range(2):
                for dx in range(3):
                    mv = ((qcol - (vx + dx)) * 64, (ROW_S1 - (vy + dy)) * 64)
                    ops_vis_q[(vy + dy) * W_MBS + (vx + dx)] = ("L0", 1, mv)
        self.vm.emit_b_frame(
            ops_vis_q,
            [RefSlot(False), RefSlot(False, luma_weight=100, luma_offset=22)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )

        # 7-frame binary adder tree on ROW_S1[20..109] -> ROW_S1[20] -> MB_NU_W
        for step in (64, 32, 16, 8, 4, 2, 1):
            ops_t = self._blank_ops()
            for j in range(step):
                if j + step < 90:
                    c0 = QF_BASE_X + j
                    c1 = QF_BASE_X + j + step
                    ops_t[ROW_S1 * W_MBS + c0] = ("Bi", 1, (0, 0), 1, ((c1 - c0) * 64, 0))
            self.vm.emit_b_frame(
                ops_t,
                [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
                [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
                luma_denom=5,
                chroma_denom=1,
                duration=duration,
            )

        ops_nu = self._blank_ops()
        ops_nu[ROW_REG * W_MBS + MB_NU_W] = ("L0", 0, ((QF_BASE_X - MB_NU_W) * 64, (ROW_S1 - ROW_REG) * 64))
        self.vm.emit_b_frame(ops_nu, [RefSlot(False)], [RefSlot(False)], duration=duration)

    def _finalize_ss_and_append_tape(self, cand_n: int, duration: int = 200, hold_duration: int = 4000) -> None:
        """Compute SS_BIT = is_prime & ((n<=3) | (nu_w + 3 >= RHS)), render live tape, advance C and REG_N."""
        # Step 1: diff = clip8((nu_w + 4) - RHS) in ROW_S1[MB_SS_BIT]
        # Note nu_w + 4 in ROW_S1[MB_NU_W], then sub MB_RHS
        ops_d1 = self._blank_ops()
        ops_d1[ROW_S1 * W_MBS + MB_NU_W] = ("L0", 1, (0, (ROW_REG - ROW_S1) * 64))
        self.vm.emit_b_frame(
            ops_d1,
            [RefSlot(False), RefSlot(False, luma_weight=32, luma_offset=4)],
            [RefSlot(False)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        ops_d2 = self._blank_ops()
        ops_d2[ROW_S1 * W_MBS + MB_SS_BIT] = (
            "Bi",
            1,
            ((MB_NU_W - MB_SS_BIT) * 64, 0),
            1,
            ((MB_RHS - MB_SS_BIT) * 64, (ROW_REG - ROW_S1) * 64),
        )
        self.vm.emit_b_frame(
            ops_d2,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        self._to_bit_from_pos([MB_SS_BIT], ROW_S1, ROW_QBIT, duration=duration)

        # g_or_le3 = clip8(genus0_bit + is_le3) -> binarize -> AND with MB_IS_PRIME
        ops_g1 = self._blank_ops()
        ops_g1[ROW_S1 * W_MBS + MB_SS_BIT] = (
            "Bi",
            1,
            (0, (ROW_QBIT - ROW_S1) * 64),
            1,
            ((117 - MB_SS_BIT) * 64, (ROW_REG - ROW_S1) * 64),
        )
        self.vm.emit_b_frame(
            ops_g1,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        self._to_bit_from_pos([MB_SS_BIT], ROW_S1, ROW_QBIT, duration=duration)

        # SS_BIT = clip8(g_or_le3 + MB_IS_PRIME - 1) -> ROW_REG[MB_SS_BIT]
        ops_ss = self._blank_ops()
        ops_ss[ROW_REG * W_MBS + MB_SS_BIT] = (
            "Bi",
            1,
            (0, (ROW_QBIT - ROW_REG) * 64),
            1,
            ((MB_IS_PRIME - MB_SS_BIT) * 64, 0),
        )
        self.vm.emit_b_frame(
            ops_ss,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # SS_MASK (0 or 255) -> ROW_REG[MB_SS_MASK] (s1*127 -> s2*3)
        ops_m1 = self._blank_ops()
        ops_m1[ROW_S2 * W_MBS + MB_SS_MASK] = ("L0", 1, ((MB_SS_BIT - MB_SS_MASK) * 64, (ROW_REG - ROW_S2) * 64))
        self.vm.emit_b_frame(
            ops_m1,
            [RefSlot(False), RefSlot(False, luma_weight=127, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        ops_m2 = self._blank_ops()
        ops_m2[ROW_REG * W_MBS + MB_SS_MASK] = ("L0", 1, (0, (ROW_S2 - ROW_REG) * 64))
        self.vm.emit_b_frame(
            ops_m2,
            [RefSlot(False), RefSlot(False, luma_weight=3, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )

        # Load candidate N's decimal 16x32 glyphs (' ', '2' or '7', '1' + ',') into staging MBs 118..120 at rows STAGE_Y0..STAGE_Y0+1
        tens = cand_n // 10
        ones = cand_n % 10
        tens_glyph_mbx = 11 if tens == 0 else tens
        ops_g = self._blank_ops()
        for dy in range(2):
            ops_g[(STAGE_Y0 + dy) * W_MBS + MB_CAND_TENS] = ("L0", 1, ((tens_glyph_mbx - MB_CAND_TENS) * 64, -STAGE_Y0 * 64))
            ops_g[(STAGE_Y0 + dy) * W_MBS + MB_CAND_ONES] = ("L0", 1, ((ones - MB_CAND_ONES) * 64, -STAGE_Y0 * 64))
            ops_g[(STAGE_Y0 + dy) * W_MBS + 120] = ("L0", 1, ((10 - 120) * 64, -STAGE_Y0 * 64))  # ','
        # Also update telemetry N display directly (preserve TELEM cyan chroma via Bi(LT0*64, ST_chroma))
        for dy in range(2):
            ops_g[(TELEM_Y0 + dy) * W_MBS + TELEM_N_X] = (
                "Bi",
                2,
                ((tens_glyph_mbx - TELEM_N_X) * 64, -TELEM_Y0 * 64),
                1,
                (0, 0),
            )
            ops_g[(TELEM_Y0 + dy) * W_MBS + TELEM_N_X + 1] = (
                "Bi",
                2,
                ((ones - (TELEM_N_X + 1)) * 64, -TELEM_Y0 * 64),
                1,
                (0, 0),
            )
        self.vm.emit_b_frame(
            ops_g,
            [
                RefSlot(False),
                RefSlot(True, lt_idx=0, luma_weight=None),
                RefSlot(True, lt_idx=0, luma_weight=64, chroma_weight_u=0, chroma_weight_v=0),
            ],
            [
                RefSlot(False),
                RefSlot(False, luma_weight=0, chroma_weight_u=4, chroma_weight_v=4),
            ],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # Conditional telemetry bits PRIME=0/1 & SS=0/1 (via glyph('1') masked by bit*255 + glyph('0') masked by inv)
        # First store inv_prime_mask and inv_ss_mask at ROW_S1[MB_IS_PRIME] and ROW_S1[MB_SS_BIT]
        # Wait: simplify using slot index C == k (0..14) simultaneously in cols 20..34 of ROW_S1/S2/SUB!
        slots_k = list(range(15))
        slot_cols = [20 + k for k in slots_k]
        # ROW_S1[20+k] = clip8(C - k), ROW_S2[20+k] = clip8(k - C) in batches of <=8 to keep nl0 <= 10
        for batch_k in (slots_k[:8], slots_k[8:]):
            l0_k = [RefSlot(False)] + [RefSlot(False, luma_weight=1, luma_offset=-k) for k in batch_k]
            l0_k2 = [RefSlot(False)] + [RefSlot(False, luma_weight=-1, luma_offset=k) for k in batch_k]
            ops_k1 = self._blank_ops()
            ops_k2 = self._blank_ops()
            for idx_k, k in enumerate(batch_k):
                c = 20 + k
                ops_k1[ROW_S1 * W_MBS + c] = ("L0", 1 + idx_k, ((MB_C - c) * 64, (ROW_REG - ROW_S1) * 64))
                ops_k2[ROW_S2 * W_MBS + c] = ("L0", 1 + idx_k, ((MB_C - c) * 64, (ROW_REG - ROW_S2) * 64))
            self.vm.emit_b_frame(ops_k1, l0_k, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)
            self.vm.emit_b_frame(ops_k2, l0_k2, [RefSlot(False)], luma_denom=0, chroma_denom=1, duration=duration)

        ops_k3 = self._blank_ops()
        for c in slot_cols:
            ops_k3[ROW_SUB * W_MBS + c] = ("Bi", 1, (0, (ROW_S1 - ROW_SUB) * 64), 1, (0, (ROW_S2 - ROW_SUB) * 64))
        self.vm.emit_b_frame(
            ops_k3,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # is_k = clip8(1 - abs(C - k)) in ROW_S1[20+k]; write_k = clip8(is_k + SS_BIT - 1) in ROW_S2[20+k]
        ops_k4 = self._blank_ops()
        for c in slot_cols:
            ops_k4[ROW_S1 * W_MBS + c] = ("L0", 1, (0, (ROW_SUB - ROW_S1) * 64))
        self.vm.emit_b_frame(
            ops_k4,
            [RefSlot(False), RefSlot(False, luma_weight=-1, luma_offset=1)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        ops_k5 = self._blank_ops()
        for c in slot_cols:
            ops_k5[ROW_S2 * W_MBS + c] = ("Bi", 1, (0, (ROW_S1 - ROW_S2) * 64), 1, ((MB_SS_BIT - c) * 64, (ROW_REG - ROW_S2) * 64))
        self.vm.emit_b_frame(
            ops_k5,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=-1)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        # inv_mask_k = clip8(255 - write_k * 255) = 255 if write_k == 0 else 0: in 2 frames (-127 twice or * -127 + 127 + 128)
        # Specifically: first t = clip8(255 - write_k * 127)? Wait w=-127, o=127 -> 127 if 0, 0 if 1; then * 2 + 1 -> 255 if 0, 1 if 1 -> wait we want EXACT 0 when write_k==1!
        # Check: L0(denom=0, w=-127, o=127): 0->127, 1->0. Wait then L0(denom=0, w=2, o=0): 127->254 (nearly 255! Notice glyph white is 250 or 255 -> 254 zeros 250!). Wait glyph white from build_ascii_16x32_font: max intensity is <= 255 (250? let's make sure zeroed cleanly: -127 on 255 twice or just step1 w=-127, o=128 -> {128, 1} then L0(w=2, o=-2) -> {254, 0} -> actually 255? Do w=-128, o=127 -> {127, 0}, wait *2+0={254, 0}, then L0(w=1, o=1)? Gives 255 and 1! Better: s2 in {0, 255} then inv = clip8((255 - s2)): Bi(w0=0, o0=255? no o max is 127 -> Bi(w0=0, o0=127, w1=-32, o1=128)? Wait denom=5: ((0 + s2*-32 + 32)>>6) + ((127+128+1)>>1) -> (-(s2//2)) + 128 = 128 - s2/2?! Wait with w1=-64: (( -s2*64 + 32)>>6) + ((127+128+1)>>1) = -s2 + 128?! Still max 128+127=255!
        # CHECK THAT!! L0(0) dummy=0, L1(s2): w1=-64, o1=127, o0=128 (`denom=5`)! Wait (128+127+1)>>1 = 128 -> max offset 255 requires o0=127, o1=128 -> NOT valid (`128` > 127)! Max `(127+127+1)>>1 = 127`! Wait for `write_k in {0, 1}`: step 1: `mask_127 = write_k * 127` (0 or 127), `mask_255 = clip8(mask_127 * 3)` (0 or 255). Step 2: `inv1 = clip8(-1*mask_255 + 127)`? Only `127`. Wait: `Bi` adding `127 + 128`? Or simply **subtract `inv1` TWICE**? Even easier: `inv = 255 - mask` is simply TWO steps of `-mask`? Wait: `0` -> `255` with `o <= 127`: step 1 `mask * (-1) + 127`? No, step 1 `x1 = clip8(127 - mask_127)` (`127` when 0, `0` when 1). Step 2 `inv_mask = clip8(x1 * 2 + 1 - ?)` Wait: `127 * 2 = 254`! Wait `clip8(255)`? `x1 = clip8(128 - write_k * 128)` -> Wait `-128` IS VALID (`[-128, 127]`)!! CHECK `pred_l0(0, w=-128, o=127, denom=0) = 127`, `pred_l0(1, w=-128, o=127, denom=0) = 0`! Still `0`, `127` -> `* 2` = `{0, 254}`, OR `w=-128, o=127` followed by `Bi(w0=64, o0=127)` + `(w1=64, o1=1)` (`(127 + 1 + 1)>>1 = 64` + `64*0 + 64*0`? Wait `(p0 * 64 + p1 * 64 + 32) >> 6 + 64` -> NO!). Even easier: we already have **`write_k in {0, 1}`**: what if Step A makes **`tmp = write_k * 127 + 0`**? No: `step A`: `t = clip8(write_k * (-128) + 127)` (`127` if false, `0` if true). `step B`: `inv_mask = clip8(t * 2 + 1)`? Wait `0 * 2 + 1 = 1` (`255 - 254` -> glyph background is 0, foreground ~250, `-1` leaves `249` indistinguishable, zero stays `0`!!). Even cleaner for EXACT `{0, 255}`: step A `t = clip8(127 - 127 * write_k)` (`127` or `0`), step B `inv_254 = clip8(t * 2)` (`254` or `0`), step C `inv = clip8(inv_254 + t)` (`255` if `t=127`, `0` if `t=0`)!!
        # BOOM!! CHECK THAT: `t in {0, 127}` -> `clip8(t * 3, o=0)` gives **`0` if `t == 0`, `255` if `t == 127`** in ONE frame!!
        ops_k6 = self._blank_ops()
        for c in slot_cols:
            ops_k6[ROW_S1 * W_MBS + c] = ("L0", 1, (0, (ROW_S2 - ROW_S1) * 64))
        self.vm.emit_b_frame(
            ops_k6,
            [RefSlot(False), RefSlot(False, luma_weight=-128, luma_offset=127)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        ops_k7 = self._blank_ops()
        for c in slot_cols:
            ops_k7[ROW_S2 * W_MBS + c] = ("L0", 1, (0, (ROW_S1 - ROW_S2) * 64))
        self.vm.emit_b_frame(
            ops_k7,
            [RefSlot(False), RefSlot(False, luma_weight=3, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        # Now ROW_S2[20+k] holds EXACT inv_mask_k in {0, 255}!
        # Mask candidate glyphs into each S_k in parallel via Bi(cand_glyph, -inv_mask_k) stored into ROW_SUB?
        #Wait slots S_0..S_14 are 15 slots x 3 chars x 2 rows = 90 MBs. Each slot copies cand_tens, cand_ones, ',' into a 90-MB temp band?
        # Wait: S_k starts black (0), and AFTER write_k==1 happens ONCE for slot k, all other n have write_k==0!
        # Wait: we can subtract inv_mask_k directly on a temp 2-row staging strip? Wait rows 24..25 have cols 0..44 FREE (45 cols = 15 * 3 chars!).
        # Put masked glyph (cand - inv_mask_k) in mby=24..25, mbx=0..44, THEN add mby=24..25 into S_0..S_14 (`Bi(ST, stage)` preserving S_k's gold chroma)!
        ops_stage = self._blank_ops()
        for k in slots_k:
            inv_col = 20 + k
            for ch_idx, src_col in enumerate((MB_CAND_TENS, MB_CAND_ONES, 120)):
                dst_col = k * 3 + ch_idx
                for dy in range(2):
                    ops_stage[(STAGE_Y0 + dy) * W_MBS + dst_col] = (
                        "Bi",
                        1,
                        ((src_col - dst_col) * 64, 0),
                        1,
                        ((inv_col - dst_col) * 64, (ROW_S2 - (STAGE_Y0 + dy)) * 64),
                    )
        self.vm.emit_b_frame(
            ops_stage,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # Accumulate masked stage glyphs into visible ribbon slots S_0..S_14 AND light up sieve matrix cell cand_n!
        idx = cand_n - 2
        s_col = idx % SIEVE_COLS
        s_row = idx // SIEVE_COLS
        gx = SIEVE_X0 + s_col * 3
        gy = SIEVE_Y0 + s_row * 2
        ops_disp = self._blank_ops()
        for k in slots_k:
            r_row = RIBBON_ROWS_Y[0] if k < 8 else RIBBON_ROWS_Y[1]
            c_idx = k if k < 8 else k - 8
            sx = RIBBON_X0 + c_idx * RIBBON_STRIDE
            for ch_idx in range(3):
                src_col = k * 3 + ch_idx
                for dy in range(2):
                    ops_disp[(r_row + dy) * W_MBS + (sx + ch_idx)] = (
                        "Bi",
                        1,
                        (0, 0),
                        2,
                        ((src_col - (sx + ch_idx)) * 64, ((STAGE_Y0 + dy) - (r_row + dy)) * 64),
                    )
        # Light up sieve cell (gx..gx+1, gy..gy+1) with +180 * SS_BIT if in bounds
        if gy + 1 < ROW_REG:
            # Put 0 or 180 scalar? SS_MASK is 0 or 255 -> add 0 or +195? Put SS_BIT*127? Or copy stage/glyph * SS_BIT!
            # Simply put masked cand_tens / cand_ones directly shifted onto (gx..gx+1, gy..gy+1)!
            # Wait: create a quick 0/180 or just compute cand - (255 - SS_MASK) into MB_TMP0..1? Or even simpler: add SS_MASK*(180/255)? Adding clip8(base + (SS_MASK>>1)) brightens active primes cleanly from 55 to ~182!
            for dx in range(2):
                for dy in range(2):
                    ops_disp[(gy + dy) * W_MBS + (gx + dx)] = (
                        "Bi",
                        1,
                        (0, 0),
                        3,
                        ((MB_SS_MASK - (gx + dx)) * 64, (ROW_REG - (gy + dy)) * 64),
                    )
        # Update telemetry 'PRIME=' bit (MB_IS_PRIME) and 'SS=' bit (MB_SS_BIT)
        # Put '0' (lt0 col 0) + bit*'1'-bit*'0' via quick offset in next frame, right here update C and REG_N? Update in final frame with hold_duration!
        self.vm.emit_b_frame(
            ops_disp,
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
                RefSlot(False, luma_weight=64, luma_offset=0, chroma_weight_u=0, chroma_weight_v=0),
                RefSlot(False, luma_weight=48, luma_offset=0, chroma_weight_u=0, chroma_weight_v=0),
            ],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # Update telemetry PRIME=0/1 and SS=0/1 dynamically in pure ST pixels
        # Copy IS_PRIME and SS_BIT to cols 36, 37 of ROW_S1, binarize to {0,255} and inv {255,0}
        ops_t1 = self._blank_ops()
        ops_t1[ROW_S1 * W_MBS + 36] = ("L0", 1, ((MB_IS_PRIME - 36) * 64, (ROW_REG - ROW_S1) * 64))
        ops_t1[ROW_S1 * W_MBS + 37] = ("L0", 1, ((MB_SS_BIT - 37) * 64, (ROW_REG - ROW_S1) * 64))
        ops_t1[ROW_S2 * W_MBS + 36] = ("L0", 2, ((MB_IS_PRIME - 36) * 64, (ROW_REG - ROW_S2) * 64))
        ops_t1[ROW_S2 * W_MBS + 37] = ("L0", 2, ((MB_SS_BIT - 37) * 64, (ROW_REG - ROW_S2) * 64))
        self.vm.emit_b_frame(
            ops_t1,
            [
                RefSlot(False),
                RefSlot(False, luma_weight=127, luma_offset=0),
                RefSlot(False, luma_weight=-128, luma_offset=127),
            ],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        ops_t2 = self._blank_ops()
        for col in (36, 37):
            ops_t2[ROW_S1 * W_MBS + col] = ("L0", 1, (0, 0))
            ops_t2[ROW_S2 * W_MBS + col] = ("L0", 1, (0, 0))
        self.vm.emit_b_frame(
            ops_t2,
            [RefSlot(False), RefSlot(False, luma_weight=3, luma_offset=0)],
            [RefSlot(False)],
            luma_denom=0,
            chroma_denom=1,
            duration=duration,
        )
        # Render glyph('0') - mask + glyph('1') - inv_mask via 2 stage MBs (cols 46..49, STAGE_Y0..STAGE_Y0+1)
        ops_t3 = self._blank_ops()
        for idx_c, mask_col in enumerate((36, 37)):
            c_zero = 46 + idx_c * 2
            c_one = 47 + idx_c * 2
            for dy in range(2):
                ops_t3[(STAGE_Y0 + dy) * W_MBS + c_zero] = (
                    "Bi",
                    1,
                    ((0 - c_zero) * 64, -STAGE_Y0 * 64),
                    1,
                    ((mask_col - c_zero) * 64, (ROW_S1 - (STAGE_Y0 + dy)) * 64),
                )
                ops_t3[(STAGE_Y0 + dy) * W_MBS + c_one] = (
                    "Bi",
                    1,
                    ((1 - c_one) * 64, -STAGE_Y0 * 64),
                    1,
                    ((mask_col - c_one) * 64, (ROW_S2 - (STAGE_Y0 + dy)) * 64),
                )
        self.vm.emit_b_frame(
            ops_t3,
            [RefSlot(False), RefSlot(True, lt_idx=0, luma_weight=64, luma_offset=0)],
            [RefSlot(False), RefSlot(False, luma_weight=-64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )
        ops_t4 = self._blank_ops()
        for dst_x, idx_c in ((TELEM_PRIME_X, 0), (TELEM_SS_X, 1)):
            c_zero = 46 + idx_c * 2
            c_one = 47 + idx_c * 2
            for dy in range(2):
                ops_t4[(TELEM_Y0 + dy) * W_MBS + dst_x] = (
                    "Bi",
                    1,
                    ((c_zero - dst_x) * 64, ((STAGE_Y0 + dy) - (TELEM_Y0 + dy)) * 64),
                    1,
                    ((c_one - dst_x) * 64, ((STAGE_Y0 + dy) - (TELEM_Y0 + dy)) * 64),
                )
        self.vm.emit_b_frame(
            ops_t4,
            [RefSlot(False), RefSlot(False, luma_weight=64, chroma_weight_u=4, chroma_weight_v=4)],
            [RefSlot(False), RefSlot(False, luma_weight=64, chroma_weight_u=0, chroma_weight_v=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=duration,
        )

        # Update MB_C += MB_SS_BIT and REG_N += 1 and hold frame
        ops_inc = self._blank_ops()
        ops_inc[ROW_REG * W_MBS + MB_C] = ("Bi", 1, (0, 0), 1, ((MB_SS_BIT - MB_C) * 64, 0))
        ops_inc[ROW_REG * W_MBS + MB_N] = ("L0", 2, (0, 0))
        self.vm.emit_b_frame(
            ops_inc,
            [
                RefSlot(False),
                RefSlot(False, luma_weight=64, luma_offset=0),
                RefSlot(False, luma_weight=32, luma_offset=1),
            ],
            [RefSlot(False), RefSlot(False, luma_weight=64, luma_offset=0)],
            luma_denom=5,
            chroma_denom=1,
            duration=hold_duration,
        )

    def run(self, step_duration: int = 300, hold_duration: int = 4000) -> List[int]:
        """Run candidates n = 2..max_n inside H.264 B-frames and return discovered list."""
        found: List[int] = []
        for cand_n in range(2, self.max_n + 1):
            self._compute_moduli_and_q12(duration=step_duration)
            self._compute_primality_and_rhs(duration=step_duration)
            self._compute_quadratic_forms_and_nuw(duration=step_duration)
            self._finalize_ss_and_append_tape(cand_n, duration=step_duration, hold_duration=hold_duration)

            if self.vm.sim_enabled:
                ss_bit = self.vm.st_y[ROW_REG * 16 * W_PX + MB_SS_BIT * 16 + 8]
                if ss_bit == 1:
                    c_val = self.vm.st_y[ROW_REG * 16 * W_PX + MB_C * 16 + 8]
                    self.discovered_generations.append((cand_n, c_val))
                    found.append(cand_n)
        return found


def ocr_supersingular_ribbon(y_plane: bytes, width: int = W_PX) -> str:
    """Decode the 15 ribbon slots S_0..S_14 back into text via exact 16x32 font matching."""
    glyphs = build_ascii_16x32_font()
    digit_glyphs = {str(d): glyphs[16 + d] for d in range(10)}
    digit_glyphs[" "] = glyphs[0]
    comma_glyph = glyphs[ord(",") - 32]

    tokens: List[str] = []
    for k in range(15):
        r_row = RIBBON_ROWS_Y[0] if k < 8 else RIBBON_ROWS_Y[1]
        c_idx = k if k < 8 else k - 8
        sx = RIBBON_X0 + c_idx * RIBBON_STRIDE
        chars: List[str] = []
        for ch_idx, cmap in ((0, digit_glyphs), (1, digit_glyphs), (2, {",": comma_glyph, " ": glyphs[0]})):
            mx = (sx + ch_idx) * 16
            my = r_row * 16
            block = []
            for dy in range(32):
                off = (my + dy) * width + mx
                block.extend(y_plane[off : off + 16])
            best_ch = "?"
            best_err = 1 << 60
            for ch, pat in cmap.items():
                err = sum(abs(a - b) for a, b in zip(block, pat))
                if err < best_err:
                    best_err = err
                    best_ch = ch
            chars.append(best_ch)
        s = "".join(chars[:2]).strip()
        if s:
            tokens.append(s)
    return ", ".join(tokens)


def build_supersingular_primes_mp4(
    out_path: str,
    max_n: int = MAX_CANDIDATE,
    sim_enabled: bool = True,
) -> Tuple[SupersingularPrimesH264, List[int]]:
    """Build and write output/supersingular_primes_h264.mp4."""
    engine = SupersingularPrimesH264(max_n=max_n, sim_enabled=sim_enabled)
    found = engine.run()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_mp4(
        out_path,
        engine.vm.sps,
        engine.vm.pps,
        engine.vm.frames,
        engine.vm.durations,
        width=W_PX,
        height=H_PX,
        timescale=100000,
    )
    return engine, found
