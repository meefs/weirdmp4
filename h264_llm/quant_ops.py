"""H.264 SIMD neural network primitives and stories260K forward pass compiler.

Compiles quantized 6-bit matrix multiplications, bit-serial 14-bit runtime
multiplications, base-64 multi-limb reductions, exact LUT nonlinearities,
RMSNorm, RoPE, GQA attention, SwiGLU, argmax, embedding lookup, and
16x32 dynamic monospace text rendering into H.264 Main Profile B-frames.
"""

import math
from typing import Dict, List, Optional, Tuple

from .h264_bitstream import RefSlot
from .h264_vm import H264VM
from .weights_loader import (
    S_ATT,
    S_HB,
    S_LOGIT,
    S_QKV,
    S_X,
    S_XB,
    Stories260KModel,
    build_ascii_16x32_font,
    encode_token_strings,
)

W_PX = 2048
H_PX = 512
W_MBS = 128
H_MBS = 32
TOTAL_MBS = W_MBS * H_MBS

# Chroma styling constants (chroma_denom=1 -> w=0 replaces chroma, w=1/w=2 hits fixed point V=230)
ORANGE_U = 50
ORANGE_V = 230

# Persistent ST layout (mby = 0..7)
# Canvas: 42 cols x 3 char rows (each 16x32 px = 1x2 MBs -> 126 char slots)
CANVAS_MBX0 = 2
CANVAS_COLS = 42
CANVAS_ROW_MBYS = (2, 4, 6)  # 2 MBs tall each -> mby 2..3, 4..5, 6..7

# State vectors (mby = 0..7, mbx = 46..82; mbx=46 is permanent 0 guard)
X_POS = (47, 0)       # 4x1 MBs (64 dims)
X_NEG = (47, 1)       # 4x1 MBs (64 dims)
XB_POS = (47, 2)      # 4x1 MBs
XB_NEG = (47, 3)      # 4x1 MBs
Q_POS = (52, 2)       # 4x1 MBs
Q_NEG = (52, 3)       # 4x1 MBs
K_POS = (57, 2)       # 2x1 MBs (32 dims)
K_NEG = (57, 3)       # 2x1 MBs
V_POS = (60, 2)       # 2x1 MBs
V_NEG = (60, 3)       # 2x1 MBs
XATT_POS = (63, 2)    # 4x1 MBs
XATT_NEG = (63, 3)    # 4x1 MBs
OUT64_POS = (68, 2)   # 4x1 MBs
OUT64_NEG = (68, 3)   # 4x1 MBs

SCALAR_CURSOR = (52, 0)   # uint8 in 0..125 (replicated in MB)
SCALAR_TOK_LEN = (54, 0)  # current token len 0..7 (replicated in MB)
CHAR_SLOTS_X0 = 55        # 55..61 at mby=0 (7 char codes in 0..95)
MAX_SEQ = 16

TOK_ONEHOT = (47, 5)      # 32x1 MBs (512 tokens)
H1_POS = (47, 6)          # 11x1 MBs (176 padded hidden_dim)
H1_NEG = (59, 6)          # 11x1 MBs
H3_POS = (47, 7)          # 11x1 MBs
H3_NEG = (59, 7)          # 11x1 MBs
HB_POS = (71, 6)          # 11x1 MBs
HB_NEG = (71, 7)          # 11x1 MBs

# 5-layer KV cache (top-right columns mbx = 84..123, MAX_SEQ = 16 -> 1 MB tall at mby = 0)
KV_BASE_X = 84
KV_LAYER_STRIDE_X = 8     # [Kp(2), Kn(2), Vp(2), Vn(2)] at mby=0

# LT0 fixed coordinates (128x32 MBs)
LT0_DIAG = (0, 0)
LT0_CORNER = (1, 0)
LT0_ROW0 = (2, 0)
LT0_COL0 = (3, 0)
LT0_ZERO = (4, 0)
LT0_IDX_256 = (5, 0)
LT0_IDX_128 = (6, 0)
LT0_COORD_X = (7, 0)
LT0_COORD_Y = (8, 0)
LT0_CONST_64 = (9, 0)
LT0_CONST_1 = (10, 0)
LT0_CONST_127 = (11, 0)
LT0_MASK_EVEN = (12, 0)
LT0_MASK_ODD = (13, 0)
LT0_COL_EQ_X0 = 14        # 14..29 at mby=0
LT0_LUT_INV_SQRT = (30, 0)
LT0_LUT_EXP = (31, 0)
LT0_LUT_INV_SUM = (32, 0)
LT0_LUT_SILU_POS = (33, 0)
LT0_LUT_SILU_NEG = (34, 0)
LT0_MASK_LO8 = (35, 0)
LT0_MASK_HI8 = (36, 0)

# Weight layout inside LT{l+1} (128x32 MBs)
W_POS_OFF = {
    "W1": (0, 0, 11),
    "Wo": (0, 22, 4),
    "W3": (24, 0, 11),
    "W2": (48, 0, 4),    # 3 chunks of 4 MB rows stacked vertically (h_mb=4 per chunk)
    "Wqkv": (72, 0, 8),
}
LM_HEAD_CHUNKS = [
    (0, 0, 11),   # rows 0..175
    (24, 0, 11),  # rows 176..351
    (48, 0, 11),  # rows 352..511
]


def _slot_st(w: Optional[int] = None, o: int = 0, orange: bool = True) -> RefSlot:
    if orange and w is not None:
        return RefSlot(False, 0, w, o, 0, ORANGE_U, 1, ORANGE_V // 2)
    return RefSlot(False, 0, w, o, None, 0, None, 0)


def _slot_lt(
    lt_idx: int, w: Optional[int] = 32, o: int = 0, orange: bool = True
) -> RefSlot:
    if orange:
        return RefSlot(True, lt_idx, w, o, 0, ORANGE_U, 2, ORANGE_V - 128)
    return RefSlot(True, lt_idx, w, o, None, 0, None, 0)


def _qpel(dx_mb: int, dy_mb: int, extra_px_x: int = 0, extra_px_y: int = 0) -> Tuple[int, int]:
    return ((dx_mb * 16 + extra_px_x) * 4, (dy_mb * 16 + extra_px_y) * 4)


def _bit_plane_mask(weights_q: List[int], rows: int, cols: int, out_rows_aligned: int, sign: int) -> List[int]:
    """Build 6x(out_rows_aligned x cols) inverted bit masks (0=active, 255=zeroed) laid side by side."""
    tot_w = 6 * cols
    buf = [255] * (out_rows_aligned * tot_w)
    for r in range(rows):
        row_off_in = r * cols
        row_off_out = r * tot_w
        for c in range(cols):
            val = weights_q[row_off_in + c]
            mag = val if sign > 0 else -val
            if mag > 0:
                for b in range(6):
                    if (mag >> b) & 1:
                        buf[row_off_out + b * cols + c] = 0
    return buf


class H264Compiler:
    """Compiles stories260K autoregressive inference onto an H264VM."""

    def __init__(self, model: Stories260KModel, sim_enabled: bool = True):
        self.model = model
        self.vm = H264VM(W_PX, H_PX, sim_enabled=sim_enabled)
        self.st_id = _slot_st(None, 0, orange=False)
        self.rms_w_lt_coords: Dict[str, Tuple[int, int]] = {}
        self.token_strings = encode_token_strings(model.vocab)
        self._populate_roms()

    def _fill_mb_const(self, lt_idx: int, mbx: int, mby: int, val: int) -> None:
        self.vm.set_lt_rect(lt_idx, mbx * 16, mby * 16, 16, 16, [val] * 256)

    def _populate_roms(self) -> None:
        m = self.model
        vm = self.vm

        # --- LT0: Masks, LUTs, RoPE, RMS weights, Strings, Embeddings, Font ---
        vm.set_lt_rect(0, LT0_DIAG[0] * 16, 0, 16, 16, [0 if x == y else 255 for y in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_CORNER[0] * 16, 0, 16, 16, [0 if (x == 0 and y == 0) else 255 for y in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_ROW0[0] * 16, 0, 16, 16, [0 if y == 0 else 255 for y in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_COL0[0] * 16, 0, 16, 16, [0 if x == 0 else 255 for y in range(16) for x in range(16)])
        self._fill_mb_const(0, *LT0_ZERO, 0)
        vm.set_lt_rect(0, LT0_IDX_256[0] * 16, 0, 16, 16, [y * 16 + x for y in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_IDX_128[0] * 16, 0, 16, 16, [y * 16 + x if y < 8 else 255 for y in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_COORD_X[0] * 16, 0, 16, 16, [x for _ in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_COORD_Y[0] * 16, 0, 16, 16, [y for y in range(16) for x in range(16)])
        self._fill_mb_const(0, *LT0_CONST_64, 64)
        self._fill_mb_const(0, *LT0_CONST_1, 1)
        self._fill_mb_const(0, *LT0_CONST_127, 127)
        vm.set_lt_rect(0, LT0_MASK_EVEN[0] * 16, 0, 16, 16, [0 if (x % 2 == 0) else 255 for _ in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_MASK_ODD[0] * 16, 0, 16, 16, [0 if (x % 2 == 1) else 255 for _ in range(16) for x in range(16)])
        for k in range(16):
            vm.set_lt_rect(0, (LT0_COL_EQ_X0 + k) * 16, 0, 16, 16, [0 if x == k else 255 for _ in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_MASK_LO8[0] * 16, 0, 16, 16, [0 if x < 8 else 255 for _ in range(16) for x in range(16)])
        vm.set_lt_rect(0, LT0_MASK_HI8[0] * 16, 0, 16, 16, [0 if x >= 8 else 255 for _ in range(16) for x in range(16)])

        # Exact LUTs
        lut_sqrt = [min(254, round(1024.0 / math.sqrt(max(16.0, 8.0 * u)))) for u in range(256)]
        lut_exp = [min(127, round(127.0 * math.exp(-u / 16.0))) if u < 128 else 0 for u in range(256)]
        lut_inv_sum = [min(127, round(16129.0 / max(127.0, 8.0 * u))) for u in range(256)]
        lut_silu_p = [min(127, max(0, round(u / (1.0 + math.exp(-u / 16.0))))) if u < 128 else 0 for u in range(256)]
        lut_silu_n = [min(127, max(0, round(u / (1.0 + math.exp(+u / 16.0))))) if u < 128 else 0 for u in range(256)]
        vm.set_lt_rect(0, LT0_LUT_INV_SQRT[0] * 16, 0, 16, 16, lut_sqrt)
        vm.set_lt_rect(0, LT0_LUT_EXP[0] * 16, 0, 16, 16, lut_exp)
        vm.set_lt_rect(0, LT0_LUT_INV_SUM[0] * 16, 0, 16, 16, lut_inv_sum)
        vm.set_lt_rect(0, LT0_LUT_SILU_POS[0] * 16, 0, 16, 16, lut_silu_p)
        vm.set_lt_rect(0, LT0_LUT_SILU_NEG[0] * 16, 0, 16, 16, lut_silu_n)

        # RMSNorm static multipliers Wi = round(wf[i] * S_XB) in [0..127] at mby = 1
        rms_list: List[Tuple[str, List[float]]] = []
        for l in range(m.n_layers):
            rms_list.append((f"att_{l}", m.layers[l].rms_att))
            rms_list.append((f"ffn_{l}", m.layers[l].rms_ffn))
        rms_list.append(("final", m.rms_final))
        for idx, (name, wf) in enumerate(rms_list):
            mbx = idx * 4
            mby = 1
            self.rms_w_lt_coords[name] = (mbx, mby)
            row = [min(127, max(0, round(w * S_XB))) for w in wf]
            vm.set_lt_rect(0, mbx * 16, mby * 16, 64, 1, row)

        # RoPE table (16 positions x 64 dims -> mby = 2)
        cr_p = [0] * (16 * 64)
        cr_n = [0] * (16 * 64)
        ci_p = [0] * (16 * 64)
        ci_n = [0] * (16 * 64)
        for t in range(MAX_SEQ):
            for i in range(0, m.dim, 2):
                hi = i % m.head_size
                ang = t / (10000.0 ** (hi / m.head_size))
                c = round(math.cos(ang) * 64.0)
                s = round(math.sin(ang) * 64.0)
                for j in (i, i + 1):
                    idx = t * 64 + j
                    cr_p[idx] = max(0, c)
                    cr_n[idx] = max(0, -c)
                    ci_p[idx] = max(0, s)
                    ci_n[idx] = max(0, -s)
        vm.set_lt_rect(0, 0 * 16, 2 * 16, 64, 16, cr_p)
        vm.set_lt_rect(0, 4 * 16, 2 * 16, 64, 16, cr_n)
        vm.set_lt_rect(0, 8 * 16, 2 * 16, 64, 16, ci_p)
        vm.set_lt_rect(0, 12 * 16, 2 * 16, 64, 16, ci_n)

        # Token string lengths + 7 char codes at mby = 4, mbx = 0..31 (8 rows x 512 cols)
        str_rows = [0] * (8 * 512)
        for tid, (tlen, chs) in enumerate(self.token_strings):
            str_rows[0 * 512 + tid] = tlen
            for k in range(7):
                str_rows[(k + 1) * 512 + tid] = chs[k]
        vm.set_lt_rect(0, 0, 4 * 16, 512, 8, str_rows)

        # Canvas slot IDs (0..125) at mby = 5..7, mbx = 0..41
        for r_idx in range(3):
            for col in range(CANVAS_COLS):
                slot_id = r_idx * CANVAS_COLS + col
                self._fill_mb_const(0, col, 5 + r_idx, slot_id)

        # W_embed_pos & W_embed_neg: 64 rows x 512 cols at mby = 8..11 and 12..15
        ep_t = [0] * (64 * 512)
        en_t = [0] * (64 * 512)
        for tid in range(m.vocab_size):
            base_in = tid * 64
            for d in range(64):
                ep_t[d * 512 + tid] = m.emb_in_p[base_in + d]
                en_t[d * 512 + tid] = m.emb_in_n[base_in + d]
        vm.set_lt_rect(0, 0, 8 * 16, 512, 64, ep_t)
        vm.set_lt_rect(0, 0, 12 * 16, 512, 64, en_t)

        # 16x32 ASCII font (96 glyphs: 16 cols x 6 rows at mbx=0..15, mby=16..27)
        # Plus glyph ID blocks (0..95) at mbx=16..31, mby=16..21
        glyphs = build_ascii_16x32_font()
        for gid, g_px in enumerate(glyphs):
            gx = gid % 16
            gy = gid // 16
            vm.set_lt_rect(0, gx * 16, (16 + gy * 2) * 16, 16, 32, g_px)
            self._fill_mb_const(0, 16 + gx, 16 + gy, gid)

        # --- LT1..LT5: Layer 0..4 quantized 6-bit weight planes ---
        for l in range(m.n_layers):
            lw = m.layers[l]
            lt_idx = l + 1
            wqkv_q = lw.wq_q + lw.wk_q + lw.wv_q
            specs = [
                ("Wqkv", wqkv_q, 128, 64, 128),
                ("Wo", lw.wo_q, 64, 64, 64),
                ("W1", lw.w1_q, m.hidden_dim, 64, 176),
                ("W3", lw.w3_q, m.hidden_dim, 64, 176),
            ]
            for name, wq, r, c, r_al in specs:
                bx, by, h_mb = W_POS_OFF[name]
                p_buf = _bit_plane_mask(wq, r, c, r_al, +1)
                n_buf = _bit_plane_mask(wq, r, c, r_al, -1)
                vm.set_lt_rect(lt_idx, bx * 16, by * 16, 6 * 64, r_al, p_buf)
                vm.set_lt_rect(lt_idx, bx * 16, (by + h_mb) * 16, 6 * 64, r_al, n_buf)

            bx, by, _ = W_POS_OFF["W2"]
            for ch in range(3):
                c0 = ch * 64
                c1 = min(m.hidden_dim, c0 + 64)
                chunk_w = [0] * (64 * 64)
                for rr in range(64):
                    src_r = rr * m.hidden_dim
                    dst_r = rr * 64
                    for cc in range(c0, c1):
                        chunk_w[dst_r + (cc - c0)] = lw.w2_q[src_r + cc]
                p_buf = _bit_plane_mask(chunk_w, 64, 64, 64, +1)
                n_buf = _bit_plane_mask(chunk_w, 64, 64, 64, -1)
                vm.set_lt_rect(lt_idx, bx * 16, (by + ch * 4) * 16, 6 * 64, 64, p_buf)
                vm.set_lt_rect(lt_idx, bx * 16, (by + 12 + ch * 4) * 16, 6 * 64, 64, n_buf)

        # --- LT6: lm_head (512 x 64 in 3 chunks of 176 x 64) ---
        for ch, (bx, by, _) in enumerate(LM_HEAD_CHUNKS):
            r0 = ch * 176
            r1 = min(m.vocab_size, r0 + 176)
            rows_cnt = r1 - r0
            sub_w = m.emb_q[r0 * 64 : r1 * 64]
            p_buf = _bit_plane_mask(sub_w, rows_cnt, 64, 176, +1)
            n_buf = _bit_plane_mask(sub_w, rows_cnt, 64, 176, -1)
            vm.set_lt_rect(6, bx * 16, by * 16, 6 * 64, 176, p_buf)
            vm.set_lt_rect(6, bx * 16, (by + 11) * 16, 6 * 64, 176, n_buf)

        # --- LT7: Initial ST canvas, BOS embedding (token 1) in X_POS/X_NEG, orange tint ---
        vm.set_lt_chroma_rect(7, 46, 0, 82, 9, ORANGE_U, ORANGE_V)
        vm.set_lt_chroma_rect(7, 0, 9, 128, 23, ORANGE_U, ORANGE_V)
        bos_p = m.emb_in_p[1 * 64 : 2 * 64]
        bos_n = m.emb_in_n[1 * 64 : 2 * 64]
        vm.set_lt_rect(7, X_POS[0] * 16, X_POS[1] * 16, 64, 1, bos_p)
        vm.set_lt_rect(7, X_NEG[0] * 16, X_NEG[1] * 16, 64, 1, bos_n)

        vm.finalize_roms(rom_duration=2000, last_rom_duration=30000)

    # ------------------------------------------------------------------
    # Low-level grid builders
    # ------------------------------------------------------------------

    def _emit(
        self,
        ops: List[Optional[tuple]],
        l0: Optional[List[RefSlot]] = None,
        l1: Optional[List[RefSlot]] = None,
        d: int = 5,
        duration: int = 97,
    ) -> None:
        self.vm.emit_b_frame(
            ops,
            l0 or [self.st_id],
            l1 or [self.st_id],
            luma_denom=d,
            chroma_denom=1,
            duration=duration,
        )

    def _set_rect_op(
        self,
        ops: List[Optional[tuple]],
        dx: int,
        dy: int,
        w: int,
        h: int,
        r0: int,
        src_x: int,
        src_y: int,
        is_l1: bool = False,
        extra_px: Tuple[int, int] = (0, 0),
    ) -> None:
        kind = "L1" if is_l1 else "L0"
        mv = _qpel(src_x - dx, src_y - dy, extra_px[0], extra_px[1])
        for ry in range(h):
            row_off = (dy + ry) * W_MBS
            for rx in range(w):
                ops[row_off + dx + rx] = (kind, r0, mv)

    def _set_bi_op(
        self,
        ops: List[Optional[tuple]],
        dx: int,
        dy: int,
        w: int,
        h: int,
        r0: int,
        s0x: int,
        s0y: int,
        r1: int,
        s1x: int,
        s1y: int,
        ex0: Tuple[int, int] = (0, 0),
        ex1: Tuple[int, int] = (0, 0),
    ) -> None:
        mv0 = _qpel(s0x - dx, s0y - dy, ex0[0], ex0[1])
        mv1 = _qpel(s1x - dx, s1y - dy, ex1[0], ex1[1])
        for ry in range(h):
            row_off = (dy + ry) * W_MBS
            for rx in range(w):
                ops[row_off + dx + rx] = ("Bi", r0, mv0, r1, mv1)

    def _clear_st_rect(self, x: int, y: int, w: int, h: int, orange: bool = True) -> None:
        ops = [None] * TOTAL_MBS
        for ry in range(h):
            row_off = (y + ry) * W_MBS
            for rx in range(w):
                ops[row_off + x + rx] = ("L0", 1, _qpel(LT0_ZERO[0] - (x + rx), LT0_ZERO[1] - (y + ry)))
        self._emit(ops, [self.st_id, _slot_lt(0, 32, 0, orange)], d=5)

    def _clear_mask_col(self, rect_x: int, rect_y: int, w: int, h: int, mask_lt_coord: Tuple[int, int]) -> None:
        ops = [None] * TOTAL_MBS
        mx, my = mask_lt_coord
        for ry in range(h):
            row_off = (rect_y + ry) * W_MBS
            for rx in range(w):
                ops[row_off + rect_x + rx] = ("Bi", 1, (0, 0), 1, _qpel(mx - (rect_x + rx), my - (rect_y + ry)))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(0, -128, 0)], d=5)

    def _clamp_127(self, rects: List[Tuple[int, int, int, int]]) -> None:
        for _ in range(2):
            ops = [None] * TOTAL_MBS
            for x, y, w, h in rects:
                self._set_rect_op(ops, x, y, w, h, 1, x, y)
            self._emit(ops, [self.st_id, _slot_st(-1, 127)], d=0)

    def _add_dual_rail_clamp(
        self,
        ap: Tuple[int, int], an: Tuple[int, int],
        bp: Tuple[int, int], bn: Tuple[int, int],
        out_p: Tuple[int, int], out_n: Tuple[int, int],
        w: int, h: int,
        scr_x: int = 1, scr_y: int = 9,
    ) -> None:
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, scr_x, scr_y, w, h, 1, ap[0], ap[1], 1, bp[0], bp[1])
        self._set_bi_op(ops, scr_x + w, scr_y, w, h, 1, an[0], an[1], 1, bn[0], bn[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, out_p[0], out_p[1], w, h, 1, scr_x, scr_y, 1, scr_x + w, scr_y)
        self._set_bi_op(ops, out_n[0], out_n[1], w, h, 1, scr_x + w, scr_y, 1, scr_x, scr_y)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-64, 0)], d=5)
        self._clamp_127([(out_p[0], out_p[1], w, h), (out_n[0], out_n[1], w, h)])

    # ------------------------------------------------------------------
    # Multi-limb base-64 & bit-serial arithmetic on rectangular regions
    # ------------------------------------------------------------------

    def _b64_split_127(
        self, val_x: int, val_y: int, lo_x: int, lo_y: int, hi_x: int, hi_y: int, scr_x: int, scr_y: int, w: int, h: int
    ) -> None:
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr_x, scr_y, w, h, 1, val_x, val_y)
        self._emit(ops, [self.st_id, _slot_st(-1, 64)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, hi_x, hi_y, w, h, 1, scr_x, scr_y)
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, lo_x, lo_y, w, h, 1, val_x, val_y, 1, hi_x, hi_y)
        self._emit(ops, [self.st_id, _slot_st(2, 0)], [self.st_id, _slot_st(-128, 0)], d=0)

    def _b64_add2_rect(
        self,
        a_lo: Tuple[int, int], a_hi: Tuple[int, int],
        b_lo: Tuple[int, int], b_hi: Tuple[int, int],
        out_lo: Tuple[int, int], out_hi: Tuple[int, int],
        scr: Tuple[int, int],
        w: int, h: int,
        mv_b_px: Tuple[int, int] = (0, 0),
    ) -> None:
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, out_lo[0], out_lo[1], w, h, 1, a_lo[0], a_lo[1], 1, b_lo[0], b_lo[1], (0, 0), mv_b_px)
        self._set_bi_op(ops, out_hi[0], out_hi[1], w, h, 1, a_hi[0], a_hi[1], 1, b_hi[0], b_hi[1], (0, 0), mv_b_px)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr[0], scr[1], w, h, 1, out_lo[0], out_lo[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 64)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr[0], scr[1], w, h, 1, scr[0], scr[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, out_lo[0], out_lo[1], w, h, 1, out_lo[0], out_lo[1], 1, scr[0], scr[1])
        self._set_bi_op(ops, out_hi[0], out_hi[1], w, h, 2, out_hi[0], out_hi[1], 2, scr[0], scr[1])
        self._emit(
            ops,
            [self.st_id, _slot_st(2, 0), _slot_st(2, 0)],
            [self.st_id, _slot_st(-128, 0), _slot_st(2, 0)],
            d=0,
        )

    def _b64_add3_rect(
        self,
        a0: Tuple[int, int], a1: Tuple[int, int], a2: Tuple[int, int],
        b0: Tuple[int, int], b1: Tuple[int, int], b2: Tuple[int, int],
        o0: Tuple[int, int], o1: Tuple[int, int], o2: Tuple[int, int],
        scr0: Tuple[int, int], scr1: Tuple[int, int],
        w: int, h: int,
        mv_b_px: Tuple[int, int] = (0, 0),
    ) -> None:
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, o0[0], o0[1], w, h, 1, a0[0], a0[1], 1, b0[0], b0[1], (0, 0), mv_b_px)
        self._set_bi_op(ops, o1[0], o1[1], w, h, 1, a1[0], a1[1], 1, b1[0], b1[1], (0, 0), mv_b_px)
        self._set_bi_op(ops, o2[0], o2[1], w, h, 1, a2[0], a2[1], 1, b2[0], b2[1], (0, 0), mv_b_px)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr0[0], scr0[1], w, h, 1, o0[0], o0[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 64)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr0[0], scr0[1], w, h, 1, scr0[0], scr0[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, o0[0], o0[1], w, h, 1, o0[0], o0[1], 1, scr0[0], scr0[1])
        self._set_bi_op(ops, o1[0], o1[1], w, h, 2, o1[0], o1[1], 2, scr0[0], scr0[1])
        self._emit(
            ops,
            [self.st_id, _slot_st(2, 0), _slot_st(2, 0)],
            [self.st_id, _slot_st(-128, 0), _slot_st(2, 0)],
            d=0,
        )

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr1[0], scr1[1], w, h, 1, o1[0], o1[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 64)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr1[0], scr1[1], w, h, 1, scr1[0], scr1[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, o1[0], o1[1], w, h, 1, o1[0], o1[1], 1, scr1[0], scr1[1])
        self._set_bi_op(ops, o2[0], o2[1], w, h, 2, o2[0], o2[1], 2, scr1[0], scr1[1])
        self._emit(
            ops,
            [self.st_id, _slot_st(2, 0), _slot_st(2, 0)],
            [self.st_id, _slot_st(-128, 0), _slot_st(2, 0)],
            d=0,
        )

    def _b64_sub3_mag(
        self,
        p_cols: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
        n_cols: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
        w: int, h: int,
        work_x: int, work_y: int,
    ) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
        p0, p1, p2 = p_cols
        n0, n1, n2 = n_cols
        nc0, nc1, nc2 = (work_x, work_y), (work_x + w, work_y), (work_x + 2 * w, work_y)
        pc0, pc1, pc2 = (work_x + 3 * w, work_y), (work_x + 4 * w, work_y), (work_x + 5 * w, work_y)
        one = (work_x + 6 * w, work_y)
        zer = (work_x + 7 * w, work_y)
        sc0, sc1 = (work_x + 8 * w, work_y), (work_x + 9 * w, work_y)
        cp, cn = (work_x + 10 * w, work_y), (work_x + 11 * w, work_y)
        inv_p, inv_n = (work_x + 12 * w, work_y), (work_x + 13 * w, work_y)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, nc0[0], nc0[1], w, h, 1, n0[0], n0[1])
        self._set_rect_op(ops, nc1[0], nc1[1], w, h, 1, n1[0], n1[1])
        self._set_rect_op(ops, nc2[0], nc2[1], w, h, 2, n2[0], n2[1])
        self._set_rect_op(ops, pc0[0], pc0[1], w, h, 1, p0[0], p0[1])
        self._set_rect_op(ops, pc1[0], pc1[1], w, h, 1, p1[0], p1[1])
        self._set_rect_op(ops, pc2[0], pc2[1], w, h, 2, p2[0], p2[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 63), _slot_st(-1, 127)], d=0)

        ops = [None] * TOTAL_MBS
        for ry in range(h):
            row_off = (one[1] + ry) * W_MBS
            row_off_z = (zer[1] + ry) * W_MBS
            for rx in range(w):
                ops[row_off + one[0] + rx] = ("L0", 1, _qpel(LT0_CONST_1[0] - (one[0] + rx), LT0_CONST_1[1] - (one[1] + ry)))
                ops[row_off_z + zer[0] + rx] = ("L0", 2, _qpel(LT0_ZERO[0] - (zer[0] + rx), LT0_ZERO[1] - (zer[1] + ry)))
        self._emit(ops, [self.st_id, _slot_lt(0, 32, 0), _slot_lt(0, 32, 0)], d=5)

        self._b64_add3_rect(nc0, nc1, nc2, one, zer, zer, nc0, nc1, nc2, sc0, sc1, w, h)
        self._b64_add3_rect(pc0, pc1, pc2, one, zer, zer, pc0, pc1, pc2, sc0, sc1, w, h)
        self._b64_add3_rect(p0, p1, p2, nc0, nc1, nc2, p0, p1, p2, sc0, sc1, w, h)
        self._b64_add3_rect(n0, n1, n2, pc0, pc1, pc2, n0, n1, n2, sc0, sc1, w, h)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, cp[0], cp[1], w, h, 1, p2[0], p2[1])
        self._set_rect_op(ops, cn[0], cn[1], w, h, 1, n2[0], n2[1])
        self._emit(ops, [self.st_id, _slot_st(1, -127)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, cp[0], cp[1], w, h, 1, cp[0], cp[1])
        self._set_rect_op(ops, cn[0], cn[1], w, h, 1, cn[0], cn[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, cp[0], cp[1], w, h, 1, cp[0], cp[1])
        self._set_rect_op(ops, cn[0], cn[1], w, h, 1, cn[0], cn[1])
        self._emit(ops, [self.st_id, _slot_st(-64, 64)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, p2[0], p2[1], w, h, 1, p2[0], p2[1], 1, cp[0], cp[1])
        self._set_bi_op(ops, n2[0], n2[1], w, h, 1, n2[0], n2[1], 1, cn[0], cn[1])
        self._set_bi_op(ops, inv_p[0], inv_p[1], w, h, 2, cp[0], cp[1], 2, cp[0], cp[1])
        self._set_bi_op(ops, inv_n[0], inv_n[1], w, h, 2, cn[0], cn[1], 2, cn[0], cn[1])
        self._emit(
            ops,
            [self.st_id, _slot_st(64, 0), _slot_st(0, 127)],
            [self.st_id, _slot_st(-128, 0), _slot_st(-128, 127)],
            d=5,
        )
        return inv_p, inv_n, cp

    def _umul_exact_rect(
        self,
        ax: int, ay: int,
        bx: int, by: int,
        out0_x: int, out0_y: int,
        out1_x: int, out1_y: int,
        out2_x: int, out2_y: int,
        w: int, h: int,
        work_x: int, work_y: int,
    ) -> None:
        rem_x, rem_y = work_x, work_y
        bits_x, bits_y = work_x + w, work_y
        inv_x, _ = work_x + 2 * w, work_y
        z_mb = (work_x + 3 * w, work_y)
        s0_mb = (work_x + 4 * w, work_y)
        s1_mb = (work_x + 5 * w, work_y)

        self._clear_st_rect(z_mb[0], z_mb[1], w, 7 * h)
        self._clear_st_rect(out2_x, out2_y, w, h)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, rem_x, rem_y, w, h, 1, ax, ay)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        for k in range(6, -1, -1):
            th = 1 << k
            by_k = bits_y + k * h
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, inv_x, by_k, w, h, 1, rem_x, rem_y)
            self._emit(ops, [self.st_id, _slot_st(-1, th)], d=0)
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, bits_x, by_k, w, h, 1, inv_x, by_k)
            self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
            if k > 0:
                ops = [None] * TOTAL_MBS
                self._set_bi_op(ops, rem_x, rem_y, w, h, 1, rem_x, rem_y, 1, bits_x, by_k)
                self._emit(ops, [self.st_id, _slot_st(2, 0)], [self.st_id, _slot_st(-(2 * th), 0)], d=0)

        ops = [None] * TOTAL_MBS
        for k in range(7):
            by_k = bits_y + k * h
            self._set_rect_op(ops, inv_x, by_k, w, h, 1, bits_x, by_k)
        self._emit(ops, [self.st_id, _slot_st(-127, 127)], d=0)

        ops = [None] * TOTAL_MBS
        for k in range(7):
            by_k = bits_y + k * h
            self._set_bi_op(ops, bits_x, by_k, w, h, 1, bx, by, 1, inv_x, by_k)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        self._b64_split_127(bits_x, bits_y, bits_x, bits_y, inv_x, bits_y, rem_x, work_y, w, 7 * h)

        a0, a1, a2 = (out0_x, out0_y), (out1_x, out1_y), (out2_x, out2_y)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, a0[0], a0[1], w, h, 1, bits_x, bits_y + 6 * h)
        self._set_rect_op(ops, a1[0], a1[1], w, h, 1, inv_x, bits_y + 6 * h)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        for k in range(5, 1, -1):
            self._b64_add2_rect(a0, a1, a0, a1, a0, a1, s0_mb, w, h)
            self._b64_add2_rect(a0, a1, (bits_x, bits_y + k * h), (inv_x, bits_y + k * h), a0, a1, s0_mb, w, h)

        for k in (1, 0):
            self._b64_add3_rect(a0, a1, a2, a0, a1, a2, a0, a1, a2, s0_mb, s1_mb, w, h)
            self._b64_add3_rect(
                a0, a1, a2,
                (bits_x, bits_y + k * h), (inv_x, bits_y + k * h), (z_mb[0], z_mb[1] + k * h),
                a0, a1, a2, s0_mb, s1_mb, w, h,
            )

    def _signed_umul_exact(
        self,
        ap: Tuple[int, int], an: Tuple[int, int],
        bp: Tuple[int, int], bn: Tuple[int, int],
        out_p0: Tuple[int, int], out_p1: Tuple[int, int], out_p2: Tuple[int, int],
        out_n0: Tuple[int, int], out_n1: Tuple[int, int], out_n2: Tuple[int, int],
        w: int, h: int,
        scr_xy: Tuple[int, int],
        umul_out: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
        work_xy: Tuple[int, int],
    ) -> None:
        sx, sy = scr_xy
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, sx, sy, w, h, 1, ap[0], ap[1], 1, an[0], an[1])
        self._set_bi_op(ops, sx + w, sy, w, h, 1, bp[0], bp[1], 1, bn[0], bn[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, sx + 2 * w, sy, w, h, 1, ap[0], ap[1])
        self._set_rect_op(ops, sx + 3 * w, sy, w, h, 1, bp[0], bp[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, sx + 4 * w, sy, w, h, 1, sx + 2 * w, sy, 1, sx + 3 * w, sy)
        self._set_bi_op(ops, sx + 5 * w, sy, w, h, 1, sx + 3 * w, sy, 1, sx + 2 * w, sy)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, sx + 4 * w, sy, w, h, 1, sx + 4 * w, sy, 1, sx + 5 * w, sy)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, sx + 5 * w, sy, w, h, 1, sx + 4 * w, sy)
        self._set_rect_op(ops, sx + 2 * w, sy, w, h, 2, sx + 4 * w, sy)
        self._emit(ops, [self.st_id, _slot_st(127, 0), _slot_st(-127, 127)], d=0)

        u0, u1, u2 = umul_out
        self._umul_exact_rect(sx, sy, sx + w, sy, u0[0], u0[1], u1[0], u1[1], u2[0], u2[1], w, h, work_xy[0], work_xy[1])

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, out_p0[0], out_p0[1], w, h, 1, u0[0], u0[1], 1, sx + 5 * w, sy)
        self._set_bi_op(ops, out_p1[0], out_p1[1], w, h, 1, u1[0], u1[1], 1, sx + 5 * w, sy)
        self._set_bi_op(ops, out_p2[0], out_p2[1], w, h, 1, u2[0], u2[1], 1, sx + 5 * w, sy)
        self._set_bi_op(ops, out_n0[0], out_n0[1], w, h, 1, u0[0], u0[1], 1, sx + 2 * w, sy)
        self._set_bi_op(ops, out_n1[0], out_n1[1], w, h, 1, u1[0], u1[1], 1, sx + 2 * w, sy)
        self._set_bi_op(ops, out_n2[0], out_n2[1], w, h, 1, u2[0], u2[1], 1, sx + 2 * w, sy)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

    # ------------------------------------------------------------------
    # Vector broadcast, smear, transpose, and exact LUT lookups
    # ------------------------------------------------------------------

    def _smear_row0_down(self, vx: int, vy: int, w: int) -> None:
        self._clear_mask_col(vx, vy, w, 1, LT0_ROW0)
        for dy in (-1, -2, -4, -8):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, vx, vy, w, 1, 1, vx, vy, 1, vx, vy, (0, 0), (0, dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

    def _smear_col0_right(self, vx: int, vy: int, w: int, h: int) -> None:
        self._clear_mask_col(vx, vy, w, h, LT0_COL0)
        self._clear_st_rect(vx - 1, vy, 1, h)
        for dx in (-1, -2, -4, -8):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, vx, vy, w, h, 1, vx, vy, 1, vx, vy, (0, 0), (dx, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

    def _smear_corner_full(self, vx: int, vy: int, w: int, h: int) -> None:
        self._clear_mask_col(vx, vy, w, h, LT0_CORNER)
        self._clear_st_rect(vx - 1, vy, 1, h)
        self._clear_st_rect(vx, vy - 1, w, 1)
        for dx in (-1, -2, -4, -8):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, vx, vy, w, h, 1, vx, vy, 1, vx, vy, (0, 0), (dx, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        for dy in (-1, -2, -4, -8):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, vx, vy, w, h, 1, vx, vy, 1, vx, vy, (0, 0), (0, dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

    def _transpose_col_to_row(
        self, col_x: int, col_y: int, h_mbs: int, dst_x: int, dst_y: int, tmp_x: int, tmp_y: int
    ) -> None:
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, tmp_x, tmp_y, 1, h_mbs, 1, col_x, col_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_col0_right(tmp_x, tmp_y, 1, h_mbs)
        self._clear_mask_col(tmp_x, tmp_y, 1, h_mbs, LT0_DIAG)
        for dy in (8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, tmp_x, tmp_y, 1, h_mbs, 1, tmp_x, tmp_y, 1, tmp_x, tmp_y, (0, 0), (0, dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        ops = [None] * TOTAL_MBS
        for chunk in range(h_mbs):
            ops[dst_y * W_MBS + dst_x + chunk] = ("L0", 1, _qpel(tmp_x - (dst_x + chunk), tmp_y + chunk - dst_y))
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._clear_mask_col(dst_x, dst_y, h_mbs, 1, LT0_ROW0)

    def _transpose_cols_to_rows_mb(
        self, col_x: int, col_y: int, n_mbs: int, dst_x: int, dst_y: int, tmp_x: int, tmp_y: int
    ) -> None:
        """In parallel across n_mbs MBs horizontally, transpose lx=0 (y=0..15) -> ly=0 (x=0..15)."""
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, tmp_x, tmp_y, n_mbs, 1, 1, col_x, col_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_col0_right(tmp_x, tmp_y, n_mbs, 1)
        self._clear_mask_col(tmp_x, tmp_y, n_mbs, 1, LT0_DIAG)
        for dy in (8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, tmp_x, tmp_y, n_mbs, 1, 1, tmp_x, tmp_y, 1, tmp_x, tmp_y, (0, 0), (0, dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, dst_x, dst_y, n_mbs, 1, 1, tmp_x, tmp_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._clear_mask_col(dst_x, dst_y, n_mbs, 1, LT0_ROW0)

    def _transpose_row_to_col_mb(
        self, row_x: int, row_y: int, n_mbs: int, dst_x: int, dst_y: int, tmp_x: int, tmp_y: int
    ) -> None:
        self._clear_st_rect(tmp_x, tmp_y - 1, n_mbs, 1)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, tmp_x, tmp_y, n_mbs, 1, 1, row_x, row_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_row0_down(tmp_x, tmp_y, n_mbs)
        self._clear_mask_col(tmp_x, tmp_y, n_mbs, 1, LT0_DIAG)
        for dx in (8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, tmp_x, tmp_y, n_mbs, 1, 1, tmp_x, tmp_y, 1, tmp_x, tmp_y, (0, 0), (dx, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, dst_x, dst_y, n_mbs, 1, 1, tmp_x, tmp_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._clear_mask_col(dst_x, dst_y, n_mbs, 1, LT0_COL0)

    def _lut_lookup_grid(
        self,
        in_grid_x: int, in_grid_y: int,
        bw: int, bh: int,
        lut_lt_coord: Tuple[int, int],
        idx_lt_coord: Tuple[int, int],
        is_128: bool,
        out_grid_x: int, out_grid_y: int,
        scr_x: int, scr_y: int,
    ) -> None:
        ops = [None] * TOTAL_MBS
        for ry in range(bh):
            for rx in range(bw):
                gx, gy = in_grid_x + rx, in_grid_y + ry
                ox, oy = out_grid_x + rx, out_grid_y + ry
                sx, sy = scr_x + rx, scr_y + ry
                ops[oy * W_MBS + ox] = ("Bi", 1, _qpel(gx - ox, gy - oy), 1, _qpel(idx_lt_coord[0] - ox, idx_lt_coord[1] - oy))
                ops[sy * W_MBS + sx] = ("Bi", 2, _qpel(idx_lt_coord[0] - sx, idx_lt_coord[1] - sy), 2, _qpel(gx - sx, gy - sy))
        self._emit(
            ops,
            [self.st_id, _slot_st(64, 0), _slot_lt(0, 64, 0)],
            [self.st_id, _slot_lt(0, -64, 0), _slot_st(-64, 0)],
            d=5,
        )
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, scr_x, scr_y, bw, bh, 1, out_grid_x, out_grid_y, 1, scr_x, scr_y)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr_x, scr_y, bw, bh, 1, scr_x, scr_y)
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, scr_x, scr_y, bw, bh, 1, scr_x, scr_y)
        self._emit(ops, [self.st_id, _slot_st(-127, 127)], d=0)

        ops = [None] * TOTAL_MBS
        for ry in range(bh):
            for rx in range(bw):
                ox, oy = out_grid_x + rx, out_grid_y + ry
                sx, sy = scr_x + rx, scr_y + ry
                ops[oy * W_MBS + ox] = ("Bi", 1, _qpel(lut_lt_coord[0] - ox, lut_lt_coord[1] - oy), 1, _qpel(sx - ox, sy - oy))
        self._emit(ops, [self.st_id, _slot_lt(0, 64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        for dx in (8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, out_grid_x, out_grid_y, bw, bh, 1, out_grid_x, out_grid_y, 1, out_grid_x, out_grid_y, (0, 0), (dx, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        for dy in ((4, 2, 1) if is_128 else (8, 4, 2, 1)):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, out_grid_x, out_grid_y, bw, bh, 1, out_grid_x, out_grid_y, 1, out_grid_x, out_grid_y, (0, 0), (0, dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._clear_mask_col(out_grid_x, out_grid_y, bw, bh, LT0_CORNER)

    def _lut_lookup_vec(
        self,
        vec_x: int, vec_y: int,
        n_mbs: int,
        lut_lt_coord: Tuple[int, int],
        is_128: bool,
        out_x: int, out_y: int,
    ) -> None:
        bw = n_mbs
        bh = 16
        self._clear_st_rect(0, 9, 1, bh)
        self._clear_st_rect(vec_x + n_mbs, vec_y, 1, 1)
        ops = [None] * TOTAL_MBS
        for by in range(bh):
            self._set_rect_op(ops, 1, 9 + by, bw, 1, 1, vec_x, vec_y, extra_px=(by, 0))
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        self._clear_mask_col(1, 9, bw, bh, LT0_CORNER)
        for dx in (-1, -2, -4, -8):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 9, bw, bh, 1, 1, 9, 1, 1, 9, (0, 0), (dx, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._clear_st_rect(1, 8, bw, 1)
        for dy in ((-1, -2, -4) if is_128 else (-1, -2, -4, -8)):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 9, bw, bh, 1, 1, 9, 1, 1, 9, (0, 0), (0, dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        grid_out_x = 1 + bw + 1
        scr_x = grid_out_x + bw + 1
        idx_coord = LT0_IDX_128 if is_128 else LT0_IDX_256
        self._lut_lookup_grid(1, 9, bw, bh, lut_lt_coord, idx_coord, is_128, grid_out_x, 9, scr_x, 9)

        ops = [None] * TOTAL_MBS
        for by in range(bh):
            self._set_rect_op(ops, grid_out_x, 9 + by, bw, 1, 1, grid_out_x, 9 + by, extra_px=(-by, 0))
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        ops = [None] * TOTAL_MBS
        for by in range(bh):
            for bx in range(bw):
                gx = grid_out_x + bx
                gy = 9 + by
                ops[gy * W_MBS + gx] = ("Bi", 1, (0, 0), 1, _qpel((LT0_COL_EQ_X0 + by) - gx, 0 - gy))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(0, -128, 0)], d=5)

        for dy in (8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, grid_out_x, 9, bw, dy, 1, grid_out_x, 9, 1, grid_out_x, 9 + dy)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, out_x, out_y, bw, 1, 1, grid_out_x, 9)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

    # ------------------------------------------------------------------
    # Neural network layer blocks
    # ------------------------------------------------------------------

    def matmul_tile(
        self,
        lt_idx: int,
        w_bx: int, w_by: int,
        h_mb: int,
        xp_xy: Tuple[int, int], xn_xy: Tuple[int, int],
        in_scale: float, mat_sc: float, out_scale: float,
        out_p_xy: Tuple[int, int], out_n_xy: Tuple[int, int],
        n_chunks_64: int = 1,
    ) -> None:
        tot_h = h_mb * n_chunks_64
        self._clear_st_rect(0, 8, 8 * n_chunks_64 + 2, 1)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 9, 4 * n_chunks_64, 1, 1, xp_xy[0], xp_xy[1])
        self._set_rect_op(ops, 1 + 4 * n_chunks_64, 9, 4 * n_chunks_64, 1, 1, xn_xy[0], xn_xy[1])
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_row0_down(1, 9, 8 * n_chunks_64)

        p_y = 8
        n_y = 8 + tot_h
        ops = [None] * TOTAL_MBS
        w_neg_by = w_by + tot_h
        for ch in range(n_chunks_64):
            y0_off = ch * h_mb
            for b in range(6):
                for lx_mb in range(4):
                    src_xp_x = 1 + ch * 4 + lx_mb
                    src_xn_x = 1 + 4 * n_chunks_64 + ch * 4 + lx_mb
                    w_x = w_bx + b * 4 + lx_mb
                    for ry in range(h_mb):
                        dy_p = p_y + y0_off + ry
                        dy_n = n_y + y0_off + ry
                        w_ry = w_by + y0_off + ry
                        wn_ry = w_neg_by + y0_off + ry
                        dx_lo = 1 + b * 4 + lx_mb
                        dx_hi = 26 + b * 4 + lx_mb
                        ops[dy_p * W_MBS + dx_lo] = ("Bi", 1, _qpel(src_xp_x - dx_lo, 9 - dy_p), 1, _qpel(w_x - dx_lo, w_ry - dy_p))
                        ops[dy_p * W_MBS + dx_hi] = ("Bi", 1, _qpel(src_xn_x - dx_hi, 9 - dy_p), 1, _qpel(w_x - dx_hi, wn_ry - dy_p))
                        ops[dy_n * W_MBS + dx_lo] = ("Bi", 1, _qpel(src_xn_x - dx_lo, 9 - dy_n), 1, _qpel(w_x - dx_lo, w_ry - dy_n))
                        ops[dy_n * W_MBS + dx_hi] = ("Bi", 1, _qpel(src_xp_x - dx_hi, 9 - dy_n), 1, _qpel(w_x - dx_hi, wn_ry - dy_n))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(lt_idx, -128, 0)], d=5)

        tot2 = 2 * tot_h
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, p_y, 24, tot2, 1, 1, p_y, 1, 26, p_y)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        self._b64_split_127(1, p_y, 1, p_y, 26, p_y, 51, p_y, 24, tot2)

        for stride_px in (32, 16, 8, 4, 2, 1):
            self._b64_add2_rect((1, p_y), (26, p_y), (1, p_y), (26, p_y), (1, p_y), (26, p_y), (51, p_y), 24, tot2, mv_b_px=(stride_px, 0))

        self._clear_st_rect(78, p_y, 2, tot2)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 76, p_y, 1, tot2, 1, 21, p_y)
        self._set_rect_op(ops, 77, p_y, 1, tot2, 1, 46, p_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        for b in range(4, -1, -1):
            self._b64_add3_rect(
                (76, p_y), (77, p_y), (78, p_y),
                (76, p_y), (77, p_y), (78, p_y),
                (76, p_y), (77, p_y), (78, p_y),
                (80, p_y), (81, p_y), 1, tot2,
            )
            self._b64_add3_rect(
                (76, p_y), (77, p_y), (78, p_y),
                (1 + 4 * b, p_y), (26 + 4 * b, p_y), (79, p_y),
                (76, p_y), (77, p_y), (78, p_y),
                (80, p_y), (81, p_y), 1, tot2,
            )

        if n_chunks_64 > 1:
            for ch in range(1, n_chunks_64):
                self._b64_add3_rect(
                    (76, p_y), (77, p_y), (78, p_y),
                    (76, p_y + ch * h_mb), (77, p_y + ch * h_mb), (78, p_y + ch * h_mb),
                    (76, p_y), (77, p_y), (78, p_y),
                    (80, p_y), (81, p_y), 1, h_mb,
                )
                self._b64_add3_rect(
                    (76, n_y), (77, n_y), (78, n_y),
                    (76, n_y + ch * h_mb), (77, n_y + ch * h_mb), (78, n_y + ch * h_mb),
                    (76, n_y), (77, n_y), (78, n_y),
                    (80, n_y), (81, n_y), 1, h_mb,
                )

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 82, p_y, 1, h_mb, 1, 76, n_y)
        self._set_rect_op(ops, 83, p_y, 1, h_mb, 1, 77, n_y)
        self._set_rect_op(ops, 84, p_y, 1, h_mb, 1, 78, n_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        inv_p, inv_n, _ = self._b64_sub3_mag(
            ((76, p_y), (77, p_y), (78, p_y)),
            ((82, p_y), (83, p_y), (84, p_y)),
            1, h_mb, 85, p_y,
        )

        M = (mat_sc / in_scale) * out_scale
        K = round(M * 8192)
        w0 = K // 2
        w1_k = K - w0
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 89, p_y, 1, h_mb, 1, 78, p_y, 1, 78, p_y)
        self._set_bi_op(ops, 90, p_y, 1, h_mb, 1, 84, p_y, 1, 84, p_y)
        self._emit(ops, [self.st_id, _slot_st(w0, 0)], [self.st_id, _slot_st(w1_k, 0)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 91, p_y, 1, h_mb, 1, 77, p_y, 1, 77, p_y)
        self._set_bi_op(ops, 92, p_y, 1, h_mb, 1, 83, p_y, 1, 83, p_y)
        self._emit(ops, [self.st_id, _slot_st(w0, 0)], [self.st_id, _slot_st(w1_k, 0)], d=6)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 76, p_y, 1, h_mb, 1, 89, p_y, 1, 91, p_y)
        self._set_bi_op(ops, 82, p_y, 1, h_mb, 1, 90, p_y, 1, 92, p_y)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        self._clamp_127([(76, p_y, 1, h_mb), (82, p_y, 1, h_mb)])

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 76, p_y, 1, h_mb, 1, 76, p_y, 1, inv_p[0], inv_p[1])
        self._set_bi_op(ops, 82, p_y, 1, h_mb, 1, 82, p_y, 1, inv_n[0], inv_n[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        self._transpose_col_to_row(76, p_y, h_mb, out_p_xy[0], out_p_xy[1], 102, p_y)
        self._transpose_col_to_row(82, p_y, h_mb, out_n_xy[0], out_n_xy[1], 106, p_y)

    def rmsnorm(
        self,
        xp_xy: Tuple[int, int], xn_xy: Tuple[int, int],
        rms_name: str,
        out_p_xy: Tuple[int, int], out_n_xy: Tuple[int, int],
    ) -> None:
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 9, 4, 1, 1, xp_xy[0], xp_xy[1], 1, xn_xy[0], xn_xy[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        self._umul_exact_rect(1, 9, 1, 9, 5, 9, 9, 9, 13, 9, 4, 1, 20, 9)

        for stride in (32, 16, 8, 4, 2, 1):
            self._b64_add3_rect(
                (5, 9), (9, 9), (13, 9),
                (5, 9), (9, 9), (13, 9),
                (5, 9), (9, 9), (13, 9),
                (17, 9), (21, 9),
                4, 1, mv_b_px=(stride, 0),
            )

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 2, 18, 1, 1, 1, 9, 9, 1, 13, 9)
        self._emit(ops, [self.st_id, _slot_st(1, 0)], [self.st_id, _slot_st(64, 0)], d=2)
        self._smear_corner_full(2, 18, 1, 1)

        self._lut_lookup_grid(2, 18, 1, 1, LT0_LUT_INV_SQRT, LT0_IDX_256, False, 4, 18, 6, 18)
        self._smear_corner_full(4, 18, 1, 1)

        ops = [None] * TOTAL_MBS
        for rx in range(4):
            ops[10 * W_MBS + 1 + rx] = ("L0", 1, _qpel(4 - (1 + rx), 18 - 10))
            ops[10 * W_MBS + 5 + rx] = ("L0", 2, _qpel(4 - (5 + rx), 18 - 10))
        self._emit(ops, [self.st_id, _slot_st(32, 0), _slot_st(32, -127)], d=5)
        self._clamp_127([(1, 10, 4, 1)])

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 5, 9, 4, 1, 1, 1, 9)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._umul_exact_rect(1, 9, 1, 10, 1, 19, 9, 19, 17, 19, 8, 1, 26, 9)

        self._b64_add3_rect(
            (1, 19), (9, 19), (17, 19),
            (5, 19), (13, 19), (21, 19),
            (1, 19), (9, 19), (17, 19),
            (25, 19), (29, 19), 4, 1,
        )

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 18, 4, 1, 1, 9, 19, 1, 17, 19)
        self._emit(ops, [self.st_id, _slot_st(1, 0)], [self.st_id, _slot_st(64, 0)], d=0)

        wx_lt, wy_lt = self.rms_w_lt_coords[rms_name]
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 10, 4, 1, 1, 1, 18)
        self._set_rect_op(ops, 5, 10, 4, 1, 2, 1, 18)
        self._set_rect_op(ops, 1, 9, 4, 1, 3, wx_lt, wy_lt)
        self._set_rect_op(ops, 5, 9, 4, 1, 3, wx_lt, wy_lt)
        self._emit(ops, [self.st_id, _slot_st(32, 0), _slot_st(32, -127), _slot_lt(0, 32, 0)], d=5)
        self._clamp_127([(1, 10, 4, 1)])

        self._umul_exact_rect(1, 9, 1, 10, 1, 19, 9, 19, 17, 19, 8, 1, 26, 9)
        self._b64_add3_rect(
            (1, 19), (9, 19), (17, 19),
            (5, 19), (13, 19), (21, 19),
            (1, 19), (9, 19), (17, 19),
            (25, 19), (29, 19), 4, 1,
        )

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 18, 4, 1, 1, 1, 19, 1, 9, 19)
        self._emit(ops, [self.st_id, _slot_st(1, 0)], [self.st_id, _slot_st(64, 0)], d=2)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 17, 19, 4, 1, 1, 17, 19)
        self._emit(ops, [self.st_id, _slot_st(127, 0)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 18, 4, 1, 1, 1, 18, 1, 17, 19)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._clamp_127([(1, 18, 4, 1)])

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 5, 18, 4, 1, 1, xn_xy[0], xn_xy[1])
        self._set_rect_op(ops, 9, 18, 4, 1, 1, xp_xy[0], xp_xy[1])
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 5, 18, 4, 1, 1, 9, 18)
        self._set_rect_op(ops, 9, 18, 4, 1, 1, 5, 18)
        self._emit(ops, [self.st_id, _slot_st(127, 0)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, out_p_xy[0], out_p_xy[1], 4, 1, 1, 1, 18, 1, 5, 18)
        self._set_bi_op(ops, out_n_xy[0], out_n_xy[1], 4, 1, 1, 1, 18, 1, 9, 18)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

    def rope(
        self,
        pos: int,
        qp_xy: Tuple[int, int], qn_xy: Tuple[int, int],
        kp_xy: Tuple[int, int], kn_xy: Tuple[int, int],
    ) -> None:
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 9, 4, 1, 1, qp_xy[0], qp_xy[1])
        self._set_rect_op(ops, 5, 9, 2, 1, 1, kp_xy[0], kp_xy[1])
        self._set_rect_op(ops, 1, 10, 4, 1, 1, qn_xy[0], qn_xy[1])
        self._set_rect_op(ops, 5, 10, 2, 1, 1, kn_xy[0], kn_xy[1])
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        ops = [None] * TOTAL_MBS
        for rx in range(6):
            ops[9 * W_MBS + 7 + rx] = ("Bi", 1, _qpel(1 + rx - (7 + rx), 0, 1, 0), 1, _qpel(LT0_MASK_EVEN[0] - (7 + rx), 0 - 9))
            ops[9 * W_MBS + 13 + rx] = ("Bi", 1, _qpel(1 + rx - (13 + rx), 0, -1, 0), 1, _qpel(LT0_MASK_ODD[0] - (13 + rx), 0 - 9))
            ops[10 * W_MBS + 7 + rx] = ("Bi", 1, _qpel(1 + rx - (7 + rx), 0, 1, 0), 1, _qpel(LT0_MASK_EVEN[0] - (7 + rx), 0 - 10))
            ops[10 * W_MBS + 13 + rx] = ("Bi", 1, _qpel(1 + rx - (13 + rx), 0, -1, 0), 1, _qpel(LT0_MASK_ODD[0] - (13 + rx), 0 - 10))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(0, -128, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 7, 9, 6, 2, 1, 7, 9, 1, 13, 9)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        for rx in range(6):
            ops[9 * W_MBS + 13 + rx] = ("Bi", 1, _qpel(7 + rx - (13 + rx), 1), 1, _qpel(LT0_MASK_EVEN[0] - (13 + rx), 0 - 9))
            ops[9 * W_MBS + 19 + rx] = ("Bi", 1, _qpel(7 + rx - (19 + rx), 0), 1, _qpel(LT0_MASK_ODD[0] - (19 + rx), 0 - 9))
            ops[10 * W_MBS + 13 + rx] = ("Bi", 1, _qpel(7 + rx - (13 + rx), -1), 1, _qpel(LT0_MASK_EVEN[0] - (13 + rx), 0 - 10))
            ops[10 * W_MBS + 19 + rx] = ("Bi", 1, _qpel(7 + rx - (19 + rx), 0), 1, _qpel(LT0_MASK_ODD[0] - (19 + rx), 0 - 10))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(0, -128, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 7, 9, 6, 2, 1, 13, 9, 1, 19, 9)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        for rx in range(6):
            cx = rx % 4
            self._set_rect_op(ops, 13 + rx, 9, 1, 1, 1, 0 + cx, 2, extra_px=(0, pos))
            self._set_rect_op(ops, 13 + rx, 10, 1, 1, 1, 4 + cx, 2, extra_px=(0, pos))
            self._set_rect_op(ops, 19 + rx, 9, 1, 1, 1, 8 + cx, 2, extra_px=(0, pos))
            self._set_rect_op(ops, 19 + rx, 10, 1, 1, 1, 12 + cx, 2, extra_px=(0, pos))
        self._emit(ops, [self.st_id, _slot_lt(0, 32, 0)], d=5)

        self._signed_umul_exact(
            (1, 9), (1, 10), (13, 9), (13, 10),
            (1, 19), (7, 19), (13, 19),
            (19, 19), (25, 19), (31, 19),
            6, 1, (26, 9), ((37, 19), (43, 19), (49, 19)), (64, 9),
        )
        self._signed_umul_exact(
            (7, 9), (7, 10), (19, 9), (19, 10),
            (1, 20), (7, 20), (13, 20),
            (19, 20), (25, 20), (31, 20),
            6, 1, (26, 9), ((37, 20), (43, 20), (49, 20)), (64, 9),
        )
        self._b64_add3_rect((1, 19), (7, 19), (13, 19), (1, 20), (7, 20), (13, 20), (1, 19), (7, 19), (13, 19), (37, 19), (43, 19), 6, 1)
        self._b64_add3_rect((19, 19), (25, 19), (31, 19), (19, 20), (25, 20), (31, 20), (19, 19), (25, 19), (31, 19), (37, 19), (43, 19), 6, 1)

        inv_p, inv_n, _ = self._b64_sub3_mag(
            ((1, 19), (7, 19), (13, 19)),
            ((19, 19), (25, 19), (31, 19)),
            6, 1, 1, 21,
        )

        ops = [None] * TOTAL_MBS
        for rx in range(6):
            ops[22 * W_MBS + 1 + rx] = ("L0", 1, _qpel(LT0_CONST_64[0] - (1 + rx), LT0_CONST_64[1] - 22))
            ops[22 * W_MBS + 7 + rx] = ("L0", 2, _qpel(LT0_ZERO[0] - (7 + rx), LT0_ZERO[1] - 22))
        self._emit(ops, [self.st_id, _slot_lt(0, 16, 0), _slot_lt(0, 32, 0)], d=5)
        self._b64_add3_rect((1, 19), (7, 19), (13, 19), (1, 22), (7, 22), (7, 22), (1, 19), (7, 19), (13, 19), (37, 22), (43, 22), 6, 1)
        self._b64_add3_rect((19, 19), (25, 19), (31, 19), (1, 22), (7, 22), (7, 22), (19, 19), (25, 19), (31, 19), (37, 22), (43, 22), 6, 1)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 13, 19, 6, 1, 1, 13, 19)
        self._set_rect_op(ops, 31, 19, 6, 1, 1, 31, 19)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 23, 6, 1, 1, 7, 19, 1, 13, 19)
        self._set_bi_op(ops, 7, 23, 6, 1, 1, 25, 19, 1, 31, 19)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._clamp_127([(1, 23, 6, 1), (7, 23, 6, 1)])

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, qp_xy[0], qp_xy[1], 4, 1, 1, 1, 23, 1, inv_p[0], inv_p[1])
        self._set_bi_op(ops, kp_xy[0], kp_xy[1], 2, 1, 1, 5, 23, 1, inv_p[0] + 4, inv_p[1])
        self._set_bi_op(ops, qn_xy[0], qn_xy[1], 4, 1, 1, 7, 23, 1, inv_n[0], inv_n[1])
        self._set_bi_op(ops, kn_xy[0], kn_xy[1], 2, 1, 1, 11, 23, 1, inv_n[0] + 4, inv_n[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

    def kv_append(self, layer_idx: int, pos: int) -> None:
        kv_x = KV_BASE_X + layer_idx * KV_LAYER_STRIDE_X
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 9, 1, 1, 1, LT0_COORD_Y[0], LT0_COORD_Y[1])
        self._set_rect_op(ops, 2, 9, 1, 1, 2, LT0_COORD_Y[0], LT0_COORD_Y[1])
        self._emit(ops, [self.st_id, _slot_lt(0, 1, -pos), _slot_lt(0, -1, pos)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 9, 1, 1, 1, 1, 9, 1, 2, 9)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 9, 1, 1, 1, 1, 9)
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 2, 9, 1, 1, 1, 1, 9)
        self._set_rect_op(ops, 3, 9, 1, 1, 2, 1, 9)
        self._emit(ops, [self.st_id, _slot_st(127, 0), _slot_st(-127, 127)], d=0)

        self._clear_st_rect(4, 8, 8, 1)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 4, 9, 2, 1, 1, K_POS[0], K_POS[1])
        self._set_rect_op(ops, 6, 9, 2, 1, 1, K_NEG[0], K_NEG[1])
        self._set_rect_op(ops, 8, 9, 2, 1, 1, V_POS[0], V_POS[1])
        self._set_rect_op(ops, 10, 9, 2, 1, 1, V_NEG[0], V_NEG[1])
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_row0_down(4, 9, 8)

        ops = [None] * TOTAL_MBS
        for rx in range(8):
            ops[9 * W_MBS + 12 + rx] = ("Bi", 1, _qpel(kv_x + rx - (12 + rx), 0 - 9), 1, _qpel(2 - (12 + rx), 0))
            ops[9 * W_MBS + 20 + rx] = ("Bi", 1, _qpel(4 + rx - (20 + rx), 0), 1, _qpel(3 - (20 + rx), 0))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, kv_x, 0, 8, 1, 1, 12, 9, 1, 20, 9)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

    def _gqa_expand_kv(self, kv_src_x: int, kv_src_y: int, dst_x: int, dst_y: int) -> None:
        self._clear_st_rect(9, 10, 1, 1)
        self._clear_st_rect(14, 10, 1, 1)
        ops = [None] * TOTAL_MBS
        for rx in range(2):
            ops[10 * W_MBS + 10 + rx] = ("Bi", 1, _qpel(kv_src_x + rx - (10 + rx), kv_src_y - 10), 1, _qpel(LT0_MASK_LO8[0] - (10 + rx), 0 - 10))
            ops[10 * W_MBS + 12 + rx] = ("Bi", 1, _qpel(kv_src_x + rx - (12 + rx), kv_src_y - 10), 1, _qpel(LT0_MASK_HI8[0] - (12 + rx), 0 - 10))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(0, -128, 0)], d=5)

        ops = [None] * TOTAL_MBS
        ops[dst_y * W_MBS + dst_x + 0] = ("Bi", 1, _qpel(10 - dst_x, 10 - dst_y), 1, _qpel(10 - dst_x, 10 - dst_y, -8, 0))
        ops[dst_y * W_MBS + dst_x + 1] = ("Bi", 1, _qpel(12 - (dst_x + 1), 10 - dst_y, 8, 0), 1, _qpel(12 - (dst_x + 1), 10 - dst_y))
        ops[dst_y * W_MBS + dst_x + 2] = ("Bi", 1, _qpel(11 - (dst_x + 2), 10 - dst_y), 1, _qpel(11 - (dst_x + 2), 10 - dst_y, -8, 0))
        ops[dst_y * W_MBS + dst_x + 3] = ("Bi", 1, _qpel(13 - (dst_x + 3), 10 - dst_y, 8, 0), 1, _qpel(13 - (dst_x + 3), 10 - dst_y))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

    def gqa_attention(self, layer_idx: int, pos: int) -> None:
        kv_x = KV_BASE_X + layer_idx * KV_LAYER_STRIDE_X

        self._clear_st_rect(1, 8, 8, 1)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 9, 4, 1, 1, Q_POS[0], Q_POS[1])
        self._set_rect_op(ops, 5, 9, 4, 1, 1, Q_NEG[0], Q_NEG[1])
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_row0_down(1, 9, 8)

        self._gqa_expand_kv(kv_x, 0, 1, 10)
        self._gqa_expand_kv(kv_x + 2, 0, 5, 10)

        self._signed_umul_exact(
            (1, 9), (5, 9), (1, 10), (5, 10),
            (1, 19), (5, 19), (9, 19),
            (13, 19), (17, 19), (21, 19),
            4, 1, (10, 9), ((25, 19), (29, 19), (33, 19)), (37, 9),
        )

        for stride in (4, 2, 1):
            self._b64_add3_rect(
                (1, 19), (5, 19), (9, 19), (1, 19), (5, 19), (9, 19),
                (1, 19), (5, 19), (9, 19), (37, 19), (41, 19), 4, 1, mv_b_px=(stride, 0),
            )
            self._b64_add3_rect(
                (13, 19), (17, 19), (21, 19), (13, 19), (17, 19), (21, 19),
                (13, 19), (17, 19), (21, 19), (37, 19), (41, 19), 4, 1, mv_b_px=(stride, 0),
            )

        inv_p, inv_n, _ = self._b64_sub3_mag(
            ((1, 19), (5, 19), (9, 19)),
            ((13, 19), (17, 19), (21, 19)),
            4, 1, 1, 20,
        )
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 21, 4, 1, 1, 5, 19)
        self._set_rect_op(ops, 5, 21, 4, 1, 1, 17, 19)
        self._emit(ops, [self.st_id, _slot_st(11, 0)], d=3)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 9, 21, 4, 1, 1, 9, 19)
        self._set_rect_op(ops, 13, 21, 4, 1, 1, 21, 19)
        self._emit(ops, [self.st_id, _slot_st(88, 0)], d=0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 21, 4, 1, 1, 1, 21, 1, 9, 21)
        self._set_bi_op(ops, 5, 21, 4, 1, 1, 5, 21, 1, 13, 21)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        self._clamp_127([(1, 21, 4, 1), (5, 21, 4, 1)])
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 21, 4, 1, 1, 1, 21, 1, inv_p[0], inv_p[1])
        self._set_bi_op(ops, 5, 21, 4, 1, 1, 5, 21, 1, inv_n[0], inv_n[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 21, 4, 1, 1, 1, 21, 1, 5, 21)
        self._emit(ops, [self.st_id, _slot_st(64, 127)], [self.st_id, _slot_st(-64, 127)], d=5)

        # Causal mask: y <= pos -> valid (mask 0 at (13,21)), y > pos -> invalid (mask 127 at (13,21))
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 12, 21, 1, 1, 1, LT0_COORD_Y[0], LT0_COORD_Y[1])
        self._emit(ops, [self.st_id, _slot_lt(0, 1, -pos)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 12, 21, 1, 1, 1, 12, 21)
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 13, 21, 1, 1, 1, 12, 21)
        self._emit(ops, [self.st_id, _slot_st(-127, 127)], d=0)
        ops = [None] * TOTAL_MBS
        for rx in range(4):
            ops[21 * W_MBS + 1 + rx] = ("Bi", 1, (0, 0), 1, _qpel(13 - (1 + rx), 0))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        # Vertical max over t=0..15 -> (5..8, 21)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 5, 21, 4, 1, 1, 1, 21)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        for dy in (8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 9, 21, 4, 1, 1, 5, 21, 1, 5, 21, (0, 0), (0, dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-64, 0)], d=5)
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 5, 21, 4, 1, 1, 5, 21, 1, 9, 21, (0, dy), (0, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._clear_st_rect(5, 20, 4, 1)
        self._smear_row0_down(5, 21, 4)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 21, 4, 1, 1, 5, 21, 1, 1, 21)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-64, 0)], d=5)
        self._clamp_127([(1, 21, 4, 1)])
        ops = [None] * TOTAL_MBS
        for rx in range(4):
            ops[21 * W_MBS + 1 + rx] = ("Bi", 1, (0, 0), 1, _qpel(13 - (1 + rx), 0))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        for h in range(8):
            src_mb = 1 + (h // 2)
            extra_x = (h % 2) * 8
            ops[22 * W_MBS + 1 + h] = ("L0", 1, _qpel(src_mb - (1 + h), 21 - 22, extra_x, 0))
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._clear_mask_col(1, 22, 8, 1, LT0_COL0)
        self._transpose_cols_to_rows_mb(1, 22, 8, 1, 23, 12, 22)

        self._lut_lookup_vec(1, 23, 8, LT0_LUT_EXP, True, 1, 26)
        self._transpose_col_to_row(13, 21, 1, 9, 26, 12, 22)
        ops = [None] * TOTAL_MBS
        for h in range(8):
            ops[26 * W_MBS + 1 + h] = ("Bi", 1, (0, 0), 1, _qpel(9 - (1 + h), 0))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        self._b64_split_127(1, 26, 1, 27, 9, 27, 17, 27, 8, 1)
        for stride in (8, 4, 2, 1):
            self._b64_add2_rect((1, 27), (9, 27), (1, 27), (9, 27), (1, 27), (9, 27), (17, 27), 8, 1, mv_b_px=(stride, 0))
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 28, 8, 1, 1, 1, 27, 1, 9, 27)
        self._emit(ops, [self.st_id, _slot_st(1, 0)], [self.st_id, _slot_st(64, 0)], d=2)
        self._smear_corner_full(1, 28, 8, 1)
        self._lut_lookup_grid(1, 28, 8, 1, LT0_LUT_INV_SUM, LT0_IDX_256, False, 9, 28, 17, 28)
        self._smear_corner_full(9, 28, 8, 1)

        self._umul_exact_rect(1, 26, 9, 28, 1, 25, 9, 25, 17, 25, 8, 1, 1, 9)
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 26, 8, 1, 1, 9, 25, 1, 17, 25)
        self._emit(ops, [self.st_id, _slot_st(1, 0)], [self.st_id, _slot_st(64, 0)], d=0)
        self._clamp_127([(1, 26, 8, 1)])

        self._transpose_row_to_col_mb(1, 26, 8, 1, 27, 1, 29)
        self._smear_col0_right(1, 27, 8, 1)
        ops = [None] * TOTAL_MBS
        for out_mb in range(4):
            ops[28 * W_MBS + 1 + out_mb] = ("Bi", 1, _qpel(1 + 2 * out_mb - (1 + out_mb), 27 - 28), 1, _qpel(LT0_MASK_LO8[0] - (1 + out_mb), 0 - 28))
            ops[28 * W_MBS + 5 + out_mb] = ("Bi", 1, _qpel(1 + 2 * out_mb + 1 - (5 + out_mb), 27 - 28, -8, 0), 1, _qpel(LT0_MASK_HI8[0] - (5 + out_mb), 0 - 28))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(0, -128, 0)], d=5)
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 9, 4, 1, 1, 1, 28, 1, 5, 28)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        self._gqa_expand_kv(kv_x + 4, 0, 1, 10)
        self._gqa_expand_kv(kv_x + 6, 0, 5, 10)
        self._clear_st_rect(5, 9, 4, 1)
        self._signed_umul_exact(
            (1, 9), (5, 9), (1, 10), (5, 10),
            (1, 19), (5, 19), (9, 19),
            (13, 19), (17, 19), (21, 19),
            4, 1, (10, 9), ((25, 19), (29, 19), (33, 19)), (37, 9),
        )
        for dy in (8, 4, 2, 1):
            self._b64_add3_rect(
                (1, 19), (5, 19), (9, 19), (1, 19), (5, 19), (9, 19),
                (1, 19), (5, 19), (9, 19), (37, 19), (41, 19), 4, 1, mv_b_px=(0, dy),
            )
            self._b64_add3_rect(
                (13, 19), (17, 19), (21, 19), (13, 19), (17, 19), (21, 19),
                (13, 19), (17, 19), (21, 19), (37, 19), (41, 19), 4, 1, mv_b_px=(0, dy),
            )
        inv_p, inv_n, _ = self._b64_sub3_mag(
            ((1, 19), (5, 19), (9, 19)),
            ((13, 19), (17, 19), (21, 19)),
            4, 1, 1, 20,
        )
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 21, 4, 1, 1, 5, 19)
        self._set_rect_op(ops, 5, 21, 4, 1, 1, 17, 19)
        self._emit(ops, [self.st_id, _slot_st(1, 0)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 9, 21, 4, 1, 1, 9, 19)
        self._set_rect_op(ops, 13, 21, 4, 1, 1, 21, 19)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 21, 4, 1, 1, 1, 21, 1, 9, 21)
        self._set_bi_op(ops, 5, 21, 4, 1, 1, 5, 21, 1, 13, 21)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._clamp_127([(1, 21, 4, 1), (5, 21, 4, 1)])
        self._clear_mask_col(1, 21, 4, 1, LT0_ROW0)
        self._clear_mask_col(5, 21, 4, 1, LT0_ROW0)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, XATT_POS[0], XATT_POS[1], 4, 1, 1, 1, 21, 1, inv_p[0], inv_p[1])
        self._set_bi_op(ops, XATT_NEG[0], XATT_NEG[1], 4, 1, 1, 5, 21, 1, inv_n[0], inv_n[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

    def swiglu(self) -> None:
        self._lut_lookup_vec(H1_POS[0], H1_POS[1], 11, LT0_LUT_SILU_POS, True, 1, 26)
        self._lut_lookup_vec(H1_NEG[0], H1_NEG[1], 11, LT0_LUT_SILU_NEG, True, 12, 26)

        for off_mb, cw in ((0, 6), (6, 5)):
            self._signed_umul_exact(
                (1 + off_mb, 26), (12 + off_mb, 26),
                (H3_POS[0] + off_mb, H3_POS[1]), (H3_NEG[0] + off_mb, H3_NEG[1]),
                (1, 27), (7, 27), (13, 27),
                (19, 27), (25, 27), (31, 27),
                cw, 1, (37, 27), ((74, 27), (80, 27), (86, 27)), (1, 9),
            )
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 28, cw, 1, 1, 1, 27, 1, 7, 27)
            self._set_bi_op(ops, 7, 28, cw, 1, 1, 19, 27, 1, 25, 27)
            self._emit(ops, [self.st_id, _slot_st(1, 0)], [self.st_id, _slot_st(64, 0)], d=3)
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 13, 27, cw, 1, 1, 13, 27)
            self._set_rect_op(ops, 31, 27, cw, 1, 1, 31, 27)
            self._emit(ops, [self.st_id, _slot_st(127, 0)], d=0)
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 28, cw, 1, 1, 1, 28, 1, 13, 27)
            self._set_bi_op(ops, 7, 28, cw, 1, 1, 7, 28, 1, 31, 27)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
            self._clamp_127([(1, 28, cw, 1), (7, 28, cw, 1)])
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, HB_POS[0] + off_mb, HB_POS[1], cw, 1, 1, 1, 28)
            self._set_rect_op(ops, HB_NEG[0] + off_mb, HB_NEG[1], cw, 1, 1, 7, 28)
            self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

    def argmax_and_update(self) -> None:
        # LOGIT_P is (1..32, 26), LOGIT_N is (33..64, 26)
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, 9, 32, 1, 1, 1, 26, 1, 33, 26)
        self._emit(ops, [self.st_id, _slot_st(64, 127)], [self.st_id, _slot_st(-64, 127)], d=5)
        self._clear_mask_col(1, 9, 32, 1, LT0_ROW0)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 34, 9, 32, 1, 1, 1, 9)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        for stride in (256, 128, 64, 32, 16, 8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 67, 9, 32, 1, 1, 34, 9, 1, 34, 9, (0, 0), (stride, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-64, 0)], d=5)
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 34, 9, 32, 1, 1, 34, 9, 1, 67, 9, (stride, 0), (0, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        self._smear_corner_full(34, 9, 1, 1)
        ops = [None] * TOTAL_MBS
        for rx in range(32):
            ops[9 * W_MBS + 34 + rx] = ("L0", 1, _qpel(34 - (34 + rx), 0))
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 34, 9, 32, 1, 1, 34, 9, 1, 1, 9)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-64, 0)], d=5)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 34, 9, 32, 1, 1, 34, 9)
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
        self._clear_mask_col(34, 9, 32, 1, LT0_ROW0)

        self._clear_st_rect(33, 9, 1, 1)
        self._clear_st_rect(1, 10, 16, 1)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 17, 10, 32, 1, 1, 34, 9, extra_px=(-1, 0))
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        for stride in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 17, 10, 32, 1, 1, 17, 10, 1, 17, 10, (0, 0), (-stride, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 17, 10, 32, 1, 1, 17, 10)
        self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 17, 10, 32, 1, 1, 17, 10)
        self._emit(ops, [self.st_id, _slot_st(-127, 127)], d=0)
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, TOK_ONEHOT[0], TOK_ONEHOT[1], 32, 1, 1, 34, 9, 1, 17, 10)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        # Smear TOK_ONEHOT across all 16 rows (ly=0..15) before inverting to inv_onehot
        self._clear_st_rect(1, 9, 32, 1)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 10, 32, 1, 1, TOK_ONEHOT[0], TOK_ONEHOT[1])
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_row0_down(1, 10, 32)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 10, 32, 1, 1, 1, 10)
        self._emit(ops, [self.st_id, _slot_st(-127, 127)], d=0)

        # Next token embedding lookup
        ops = [None] * TOTAL_MBS
        for ry in range(4):
            for rx in range(32):
                ops[(11 + ry) * W_MBS + 1 + rx] = ("Bi", 1, _qpel(rx - (1 + rx), 8 + ry - (11 + ry)), 1, _qpel(0, 10 - (11 + ry)))
                ops[(15 + ry) * W_MBS + 1 + rx] = ("Bi", 1, _qpel(rx - (1 + rx), 12 + ry - (15 + ry)), 1, _qpel(0, 10 - (15 + ry)))
        self._emit(ops, [self.st_id, _slot_lt(0, 64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)
        for stride in (256, 128, 64, 32, 16, 8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 11, 32, 8, 1, 1, 11, 1, 1, 11, (0, 0), (stride, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._transpose_col_to_row(1, 11, 4, X_POS[0], X_POS[1], 34, 11)
        self._transpose_col_to_row(1, 15, 4, X_NEG[0], X_NEG[1], 39, 11)

        # Lookup token string (len, ch0..6) -> (1..32, 11)
        ops = [None] * TOTAL_MBS
        for rx in range(32):
            ops[11 * W_MBS + 1 + rx] = ("Bi", 1, _qpel(rx - (1 + rx), 4 - 11), 1, _qpel(0, 10 - 11))
        self._emit(ops, [self.st_id, _slot_lt(0, 64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)
        for stride in (256, 128, 64, 32, 16, 8, 4, 2, 1):
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 11, 32, 1, 1, 1, 11, 1, 1, 11, (0, 0), (stride, 0))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

        ops = [None] * TOTAL_MBS
        for k in range(8):
            ops[12 * W_MBS + 1 + k] = ("L0", 1, _qpel(1 - (1 + k), 11 - 12, 0, k))
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_corner_full(1, 12, 8, 1)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, SCALAR_TOK_LEN[0], SCALAR_TOK_LEN[1], 1, 1, 1, 1, 12)
        self._set_rect_op(ops, CHAR_SLOTS_X0, 0, 7, 1, 1, 2, 12)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        for k in range(7):
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 1, 13, 1, 1, 1, SCALAR_TOK_LEN[0], SCALAR_TOK_LEN[1])
            self._emit(ops, [self.st_id, _slot_st(1, -k)], d=0)
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 1, 13, 1, 1, 1, 1, 13)
            self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 1, 13, 1, 1, 1, 1, 13)
            self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

            ops = [None] * TOTAL_MBS
            for gy in range(6):
                for gx in range(16):
                    dx, dy = 1 + gx, 14 + gy
                    sx_g, sy_g = 16 + gx, 16 + gy
                    ops[dy * W_MBS + dx] = ("Bi", 1, _qpel(CHAR_SLOTS_X0 + k - dx, 0 - dy), 1, _qpel(sx_g - dx, sy_g - dy))
                    ops[(dy + 6) * W_MBS + dx] = ("Bi", 2, _qpel(sx_g - dx, sy_g - (dy + 6)), 2, _qpel(CHAR_SLOTS_X0 + k - dx, 0 - (dy + 6)))
            self._emit(ops, [self.st_id, _slot_st(64, 0), _slot_lt(0, 64, 0)], [self.st_id, _slot_lt(0, -64, 0), _slot_st(-64, 0)], d=5)

            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 14, 16, 6, 1, 1, 14, 1, 1, 20)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 1, 14, 16, 6, 1, 1, 14)
            self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 1, 14, 16, 6, 1, 1, 14)
            self._emit(ops, [self.st_id, _slot_st(-127, 127)], d=0)

            ops = [None] * TOTAL_MBS
            for gy in range(6):
                for gx in range(16):
                    for half in (0, 1):
                        dx = 17 + gx
                        dy = 14 + gy * 2 + half
                        lt_gx, lt_gy = gx, 16 + gy * 2 + half
                        mx, my = 1 + gx, 14 + gy
                        ops[dy * W_MBS + dx] = ("Bi", 1, _qpel(lt_gx - dx, lt_gy - dy), 1, _qpel(mx - dx, my - dy))
            self._emit(ops, [self.st_id, _slot_lt(0, 64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)
            for s in (8, 4, 2, 1):
                ops = [None] * TOTAL_MBS
                self._set_bi_op(ops, 17, 14, 16, 12, 1, 17, 14, 1, 17 + s, 14)
                self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 17, 14, 1, 4, 1, 17, 14, 1, 17, 22)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 17, 14, 1, 4, 1, 17, 14, 1, 17, 18)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 17, 14, 1, 2, 1, 17, 14, 1, 17, 16)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

            ops = [None] * TOTAL_MBS
            for r_idx in range(3):
                for col in range(CANVAS_COLS):
                    dx, dy = 1 + col, 26 + r_idx
                    ops[dy * W_MBS + dx] = ("Bi", 1, _qpel(SCALAR_CURSOR[0] - dx, SCALAR_CURSOR[1] - dy), 1, _qpel(col - dx, (5 + r_idx) - dy))
                    ops[(dy + 3) * W_MBS + dx] = ("Bi", 2, _qpel(col - dx, (5 + r_idx) - (dy + 3)), 2, _qpel(SCALAR_CURSOR[0] - dx, SCALAR_CURSOR[1] - (dy + 3)))
            self._emit(ops, [self.st_id, _slot_st(64, 0), _slot_lt(0, 64, 0)], [self.st_id, _slot_lt(0, -64, 0), _slot_st(-64, 0)], d=5)

            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, 1, 26, CANVAS_COLS, 3, 1, 1, 26, 1, 1, 29)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)

            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 2, 13, 1, 1, 1, 1, 13)
            self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)
            ops = [None] * TOTAL_MBS
            for r_idx in range(3):
                for col in range(CANVAS_COLS):
                    dx, dy = 1 + col, 26 + r_idx
                    ops[dy * W_MBS + dx] = ("Bi", 1, (0, 0), 1, _qpel(2 - dx, 13 - dy))
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 1, 26, CANVAS_COLS, 3, 1, 1, 26)
            self._emit(ops, [self.st_id, _slot_st(-1, 1)], d=0)

            ops = [None] * TOTAL_MBS
            self._set_rect_op(ops, 1, 29, CANVAS_COLS, 3, 2, 1, 26)
            self._set_rect_op(ops, 1, 26, CANVAS_COLS, 3, 1, 1, 26)
            self._emit(ops, [self.st_id, _slot_st(127, 0), _slot_st(-127, 127)], d=0)

            st_prep_64 = RefSlot(False, 0, 64, 0, 0, 127, 0, 127)
            st_prep_m128 = RefSlot(False, 0, -128, 0, 0, 127, 0, 127)
            st_neutral_64 = RefSlot(False, 0, 64, 0, 1, 64, 1, 64)
            ops = [None] * TOTAL_MBS
            for r_idx, cmby in enumerate(CANVAS_ROW_MBYS):
                for col in range(CANVAS_COLS):
                    for half in (0, 1):
                        cx, cy = CANVAS_MBX0 + col, cmby + half
                        ox, oy = 45 + col, 20 + r_idx * 2 + half
                        nx, ny = 45 + col, 26 + r_idx * 2 + half
                        ops[oy * W_MBS + ox] = ("Bi", 1, _qpel(cx - ox, cy - oy), 1, _qpel((1 + col) - ox, (26 + r_idx) - oy))
                        ops[ny * W_MBS + nx] = ("Bi", 1, _qpel(17 - nx, (14 + half) - ny), 1, _qpel((1 + col) - nx, (29 + r_idx) - ny))
            self._emit(ops, [self.st_id, st_prep_64], [self.st_id, st_prep_m128], d=5)

            ops = [None] * TOTAL_MBS
            for r_idx, cmby in enumerate(CANVAS_ROW_MBYS):
                for col in range(CANVAS_COLS):
                    for half in (0, 1):
                        cx, cy = CANVAS_MBX0 + col, cmby + half
                        ox, oy = 45 + col, 20 + r_idx * 2 + half
                        nx, ny = 45 + col, 26 + r_idx * 2 + half
                        ops[cy * W_MBS + cx] = ("Bi", 1, _qpel(ox - cx, oy - cy), 1, _qpel(nx - cx, ny - cy))
            self._emit(ops, [self.st_id, st_neutral_64], [self.st_id, st_neutral_64], d=5)

            ops = [None] * TOTAL_MBS
            self._set_bi_op(ops, SCALAR_CURSOR[0], SCALAR_CURSOR[1], 1, 1, 1, SCALAR_CURSOR[0], SCALAR_CURSOR[1], 1, 1, 13)
            self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
            for _ in range(2):
                ops = [None] * TOTAL_MBS
                self._set_rect_op(ops, SCALAR_CURSOR[0], SCALAR_CURSOR[1], 1, 1, 1, SCALAR_CURSOR[0], SCALAR_CURSOR[1])
                self._emit(ops, [self.st_id, _slot_st(-1, 125)], d=0)

    def _matmul_qkv_fused(self, lt_idx: int, lw) -> None:
        w_bx, w_by, h_mb = W_POS_OFF["Wqkv"]
        self._clear_st_rect(0, 8, 10, 1)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 9, 4, 1, 1, XB_POS[0], XB_POS[1])
        self._set_rect_op(ops, 5, 9, 4, 1, 1, XB_NEG[0], XB_NEG[1])
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self._smear_row0_down(1, 9, 8)

        p_y = 8
        n_y = 8 + h_mb
        w_neg_by = w_by + h_mb
        ops = [None] * TOTAL_MBS
        for b in range(6):
            for lx_mb in range(4):
                src_xp_x = 1 + lx_mb
                src_xn_x = 5 + lx_mb
                w_x = w_bx + b * 4 + lx_mb
                for ry in range(h_mb):
                    dy_p = p_y + ry
                    dy_n = n_y + ry
                    dx_lo = 1 + b * 4 + lx_mb
                    dx_hi = 26 + b * 4 + lx_mb
                    ops[dy_p * W_MBS + dx_lo] = ("Bi", 1, _qpel(src_xp_x - dx_lo, 9 - dy_p), 1, _qpel(w_x - dx_lo, w_by + ry - dy_p))
                    ops[dy_p * W_MBS + dx_hi] = ("Bi", 1, _qpel(src_xn_x - dx_hi, 9 - dy_p), 1, _qpel(w_x - dx_hi, w_neg_by + ry - dy_p))
                    ops[dy_n * W_MBS + dx_lo] = ("Bi", 1, _qpel(src_xn_x - dx_lo, 9 - dy_n), 1, _qpel(w_x - dx_lo, w_by + ry - dy_n))
                    ops[dy_n * W_MBS + dx_hi] = ("Bi", 1, _qpel(src_xp_x - dx_hi, 9 - dy_n), 1, _qpel(w_x - dx_hi, w_neg_by + ry - dy_n))
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_lt(lt_idx, -128, 0)], d=5)

        tot2 = 2 * h_mb
        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 1, p_y, 24, tot2, 1, 1, p_y, 1, 26, p_y)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._b64_split_127(1, p_y, 1, p_y, 26, p_y, 51, p_y, 24, tot2)
        for stride_px in (32, 16, 8, 4, 2, 1):
            self._b64_add2_rect((1, p_y), (26, p_y), (1, p_y), (26, p_y), (1, p_y), (26, p_y), (51, p_y), 24, tot2, mv_b_px=(stride_px, 0))

        self._clear_st_rect(78, p_y, 2, tot2)
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 76, p_y, 1, tot2, 1, 21, p_y)
        self._set_rect_op(ops, 77, p_y, 1, tot2, 1, 46, p_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)

        for b in range(4, -1, -1):
            self._b64_add3_rect((76, p_y), (77, p_y), (78, p_y), (76, p_y), (77, p_y), (78, p_y), (76, p_y), (77, p_y), (78, p_y), (80, p_y), (81, p_y), 1, tot2)
            self._b64_add3_rect((76, p_y), (77, p_y), (78, p_y), (1 + 4 * b, p_y), (26 + 4 * b, p_y), (79, p_y), (76, p_y), (77, p_y), (78, p_y), (80, p_y), (81, p_y), 1, tot2)

        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 82, p_y, 1, h_mb, 1, 76, n_y)
        self._set_rect_op(ops, 83, p_y, 1, h_mb, 1, 77, n_y)
        self._set_rect_op(ops, 84, p_y, 1, h_mb, 1, 78, n_y)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        inv_p, inv_n, _ = self._b64_sub3_mag(((76, p_y), (77, p_y), (78, p_y)), ((82, p_y), (83, p_y), (84, p_y)), 1, h_mb, 85, p_y)

        ks = [
            round((lw.wq_sc / S_XB) * S_QKV * 8192),
            round((lw.wk_sc / S_XB) * S_QKV * 8192),
            round((lw.wv_sc / S_XB) * S_QKV * 8192),
        ]
        l0_s = [self.st_id] + [_slot_st(K // 2, 0) for K in ks]
        l1_s = [self.st_id] + [_slot_st(K - (K // 2), 0) for K in ks]
        row_ranges = [(0, 4, 1), (4, 2, 2), (6, 2, 3)]

        ops = [None] * TOTAL_MBS
        for r0_y, rh, sl_i in row_ranges:
            self._set_bi_op(ops, 89, p_y + r0_y, 1, rh, sl_i, 78, p_y + r0_y, sl_i, 78, p_y + r0_y)
            self._set_bi_op(ops, 90, p_y + r0_y, 1, rh, sl_i, 84, p_y + r0_y, sl_i, 84, p_y + r0_y)
        self._emit(ops, l0_s, l1_s, d=0)

        ops = [None] * TOTAL_MBS
        for r0_y, rh, sl_i in row_ranges:
            self._set_bi_op(ops, 91, p_y + r0_y, 1, rh, sl_i, 77, p_y + r0_y, sl_i, 77, p_y + r0_y)
            self._set_bi_op(ops, 92, p_y + r0_y, 1, rh, sl_i, 83, p_y + r0_y, sl_i, 83, p_y + r0_y)
        self._emit(ops, l0_s, l1_s, d=6)

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 76, p_y, 1, h_mb, 1, 89, p_y, 1, 91, p_y)
        self._set_bi_op(ops, 82, p_y, 1, h_mb, 1, 90, p_y, 1, 92, p_y)
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(64, 0)], d=5)
        self._clamp_127([(76, p_y, 1, h_mb), (82, p_y, 1, h_mb)])

        ops = [None] * TOTAL_MBS
        self._set_bi_op(ops, 76, p_y, 1, h_mb, 1, 76, p_y, 1, inv_p[0], inv_p[1])
        self._set_bi_op(ops, 82, p_y, 1, h_mb, 1, 82, p_y, 1, inv_n[0], inv_n[1])
        self._emit(ops, [self.st_id, _slot_st(64, 0)], [self.st_id, _slot_st(-128, 0)], d=5)

        self._transpose_col_to_row(76, p_y, 4, Q_POS[0], Q_POS[1], 102, p_y)
        self._transpose_col_to_row(82, p_y, 4, Q_NEG[0], Q_NEG[1], 106, p_y)
        self._transpose_col_to_row(76, p_y + 4, 2, K_POS[0], K_POS[1], 102, p_y)
        self._transpose_col_to_row(82, p_y + 4, 2, K_NEG[0], K_NEG[1], 106, p_y)
        self._transpose_col_to_row(76, p_y + 6, 2, V_POS[0], V_POS[1], 102, p_y)
        self._transpose_col_to_row(82, p_y + 6, 2, V_NEG[0], V_NEG[1], 106, p_y)

    def step_token(self, pos: int, hold_duration: int = 30000) -> None:
        m = self.model
        for l in range(m.n_layers):
            lw = m.layers[l]
            lt_idx = l + 1
            self.rmsnorm(X_POS, X_NEG, f"att_{l}", XB_POS, XB_NEG)
            self._matmul_qkv_fused(lt_idx, lw)
            self.rope(pos, Q_POS, Q_NEG, K_POS, K_NEG)
            self.kv_append(l, pos)
            self.gqa_attention(l, pos)
            self.matmul_tile(lt_idx, *W_POS_OFF["Wo"], XATT_POS, XATT_NEG, S_ATT, lw.wo_sc, S_X, OUT64_POS, OUT64_NEG)
            self._add_dual_rail_clamp(X_POS, X_NEG, OUT64_POS, OUT64_NEG, X_POS, X_NEG, 4, 1)

            self.rmsnorm(X_POS, X_NEG, f"ffn_{l}", XB_POS, XB_NEG)
            self.matmul_tile(lt_idx, *W_POS_OFF["W1"], XB_POS, XB_NEG, S_XB, lw.w1_sc, S_HB, H1_POS, H1_NEG)
            self.matmul_tile(lt_idx, *W_POS_OFF["W3"], XB_POS, XB_NEG, S_XB, lw.w3_sc, S_HB, H3_POS, H3_NEG)
            self.swiglu()
            self.matmul_tile(lt_idx, *W_POS_OFF["W2"], HB_POS, HB_NEG, S_HB, lw.w2_sc, S_X, OUT64_POS, OUT64_NEG, n_chunks_64=3)
            self._add_dual_rail_clamp(X_POS, X_NEG, OUT64_POS, OUT64_NEG, X_POS, X_NEG, 4, 1)

        self.rmsnorm(X_POS, X_NEG, "final", XB_POS, XB_NEG)
        for ch, (bx, by, h_mb) in enumerate(LM_HEAD_CHUNKS):
            off_mb = ch * 11
            self.matmul_tile(6, bx, by, h_mb, XB_POS, XB_NEG, S_XB, m.emb_sc, S_LOGIT, (47 + off_mb, 4), (47 + off_mb, 5))
        ops = [None] * TOTAL_MBS
        self._set_rect_op(ops, 1, 26, 32, 1, 1, 47, 4)
        self._set_rect_op(ops, 33, 26, 32, 1, 1, 47, 5)
        self._emit(ops, [self.st_id, _slot_st(32, 0)], d=5)
        self.argmax_and_update()
        self._emit([None] * TOTAL_MBS, duration=hold_duration)
