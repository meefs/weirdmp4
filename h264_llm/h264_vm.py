"""Exact H.264 Decoded Picture Buffer (DPB) simulator and frame compiler.

Simulates the exact integer arithmetic of H.264 Main Profile weighted
prediction and integer-pel motion compensation on 2048x512 yuv420p frames,
while simultaneously emitting the corresponding H.264 NAL units.
"""

from typing import Dict, List, Optional, Tuple
from .h264_bitstream import (
    RefSlot,
    encode_b_frame,
    encode_i_pcm_frame,
    encode_pps,
    encode_sps,
)


def clip8(x: int) -> int:
    return 0 if x < 0 else (255 if x > 255 else x)


def pred_l0(p: int, w: Optional[int], o: int, denom: int) -> int:
    if w is None:
        return p
    if denom == 0:
        return clip8(p * w + o)
    return clip8(((p * w + (1 << (denom - 1))) >> denom) + o)


_L0_LUT_CACHE: Dict[Tuple[int, int, int], bytes] = {}
_BI_LUT_CACHE: Dict[Tuple[int, int, int, int, int], bytes] = {}


def _get_l0_lut(w: int, o: int, denom: int) -> bytes:
    key = (w, o, denom)
    lut = _L0_LUT_CACHE.get(key)
    if lut is None:
        lut = bytes(pred_l0(p, w, o, denom) for p in range(256))
        _L0_LUT_CACHE[key] = lut
    return lut


def _get_bi_lut(ww0: int, ww1: int, off_term: int, rnd: int, shift: int) -> bytes:
    key = (ww0, ww1, off_term, rnd, shift)
    lut = _BI_LUT_CACHE.get(key)
    if lut is None:
        # Fast vectorized construction over 256 x 256 pairs
        row_arr = bytearray(65536)
        for p0 in range(256):
            base = p0 * ww0 + rnd
            off0 = p0 << 8
            for p1 in range(256):
                v = ((base + p1 * ww1) >> shift) + off_term
                row_arr[off0 | p1] = 0 if v < 0 else (255 if v > 255 else v)
        lut = bytes(row_arr)
        _BI_LUT_CACHE[key] = lut
    return lut


def pred_bi(
    p0: int,
    w0: Optional[int],
    o0: int,
    p1: int,
    w1: Optional[int],
    o1: int,
    denom: int,
) -> int:
    if w0 is None and w1 is None:
        return (p0 + p1 + 1) >> 1
    ww0 = (1 << denom) if w0 is None else w0
    ww1 = (1 << denom) if w1 is None else w1
    oo0 = 0 if w0 is None else o0
    oo1 = 0 if w1 is None else o1
    return clip8(((p0 * ww0 + p1 * ww1 + (1 << denom)) >> (denom + 1)) + ((oo0 + oo1 + 1) >> 1))


class H264VM:
    """Virtual machine whose memory is the H.264 DPB (8 LT ROMs + 1 ST RAM)."""

    def __init__(self, width: int = 2048, height: int = 512, sim_enabled: bool = True):
        self.width = width
        self.height = height
        self.w_mbs = width // 16
        self.h_mbs = height // 16
        self.total_mbs = self.w_mbs * self.h_mbs
        self.cw = width // 2
        self.ch = height // 2
        self.sim_enabled = sim_enabled

        self.sps = encode_sps(width, height, max_ref_frames=9)
        self.pps = encode_pps()

        self.lt_y: List[bytearray] = [bytearray(width * height) for _ in range(8)]
        self.lt_u: List[bytearray] = [bytearray([128] * (self.cw * self.ch)) for _ in range(8)]
        self.lt_v: List[bytearray] = [bytearray([128] * (self.cw * self.ch)) for _ in range(8)]

        self.st_y = bytearray(width * height)
        self.st_u = bytearray([128] * (self.cw * self.ch))
        self.st_v = bytearray([128] * (self.cw * self.ch))

        self.frames: List[bytes] = []
        self.durations: List[int] = []
        self.frame_num = 0
        self.poc = 0
        self.has_st = False

    def set_lt_pixel(self, lt_idx: int, x: int, y: int, val: int) -> None:
        self.lt_y[lt_idx][y * self.width + x] = val & 0xFF

    def set_lt_rect(self, lt_idx: int, x0: int, y0: int, w: int, h: int, data: List[int]) -> None:
        lt = self.lt_y[lt_idx]
        W = self.width
        for dy in range(h):
            off = (y0 + dy) * W + x0
            src_off = dy * w
            lt[off : off + w] = bytes(data[src_off : src_off + w])

    def set_lt_chroma_rect(
        self, lt_idx: int, mbx0: int, mby0: int, mb_w: int, mb_h: int, u_val: int, v_val: int
    ) -> None:
        lt_u = self.lt_u[lt_idx]
        lt_v = self.lt_v[lt_idx]
        cw = self.cw
        x0 = mbx0 * 8
        y0 = mby0 * 8
        w = mb_w * 8
        h = mb_h * 8
        u_row = bytes([u_val & 0xFF]) * w
        v_row = bytes([v_val & 0xFF]) * w
        for dy in range(h):
            off = (y0 + dy) * cw + x0
            lt_u[off : off + w] = u_row
            lt_v[off : off + w] = v_row

    def finalize_roms(self, rom_duration: int = 2000, last_rom_duration: int = 30000) -> None:
        """Emit the 8 lossless I_PCM long-term reference frames (LT0..LT7)."""
        for idx in range(8):
            nal = encode_i_pcm_frame(
                bytes(self.lt_y[idx]),
                bytes(self.lt_u[idx]),
                bytes(self.lt_v[idx]),
                self.width,
                self.height,
                frame_num=idx,
                poc_lsb=idx * 2,
                lt_idx=idx,
                max_lt_plus1=8 if idx == 1 else None,
                is_idr=(idx == 0),
            )
            self.frames.append(nal)
            self.durations.append(last_rom_duration if idx == 7 else rom_duration)
        self.frame_num = 8
        self.poc = 16
        # After LT7, ST holds LT7
        self.st_y = bytearray(self.lt_y[7])
        self.st_u = bytearray(self.lt_u[7])
        self.st_v = bytearray(self.lt_v[7])

    def _sample_block_y(self, buf: bytearray, sx: int, sy: int) -> bytes:
        W, H = self.width, self.height
        # Fast path when completely in bounds
        if 0 <= sx and sx + 16 <= W and 0 <= sy and sy + 16 <= H:
            out = bytearray(256)
            for dy in range(16):
                off = (sy + dy) * W + sx
                out[dy * 16 : (dy + 1) * 16] = buf[off : off + 16]
            return bytes(out)
        # Clamped edge extension (H.264 spec)
        out = bytearray(256)
        for dy in range(16):
            cy = 0 if sy + dy < 0 else (H - 1 if sy + dy >= H else sy + dy)
            row_off = cy * W
            for dx in range(16):
                cx = 0 if sx + dx < 0 else (W - 1 if sx + dx >= W else sx + dx)
                out[dy * 16 + dx] = buf[row_off + cx]
        return bytes(out)

    def emit_b_frame(
        self,
        mb_ops: List[Optional[tuple]],
        l0_slots: List[RefSlot],
        l1_slots: List[RefSlot],
        luma_denom: int = 5,
        chroma_denom: int = 1,
        duration: int = 97,
    ) -> None:
        """Emit one B-frame and update ST RAM identically to an H.264 decoder."""
        if not self.has_st:
            # First B-frame has no prior short-term frame in DPB yet; alias ST -> LT7
            l0_slots = [
                RefSlot(True, 7, s.luma_weight, s.luma_offset, s.chroma_weight_u, s.chroma_offset_u, s.chroma_weight_v, s.chroma_offset_v)
                if not s.is_long_term else s
                for s in l0_slots
            ]
            l1_slots = [
                RefSlot(True, 7, s.luma_weight, s.luma_offset, s.chroma_weight_u, s.chroma_offset_u, s.chroma_weight_v, s.chroma_offset_v)
                if not s.is_long_term else s
                for s in l1_slots
            ]
        nal = encode_b_frame(
            mb_ops,
            self.width,
            self.height,
            self.frame_num,
            self.poc,
            l0_slots,
            l1_slots,
            luma_denom=luma_denom,
            chroma_denom=chroma_denom,
        )
        self.frames.append(nal)
        self.durations.append(duration)
        self.frame_num = (self.frame_num + 1) & 0xFF
        self.poc = (self.poc + 2) & 0xFF
        self.has_st = True

        if not self.sim_enabled:
            return

        new_y = bytearray(self.st_y)
        W = self.width
        w_mbs = self.w_mbs

        def ref_buf(slot: RefSlot) -> bytearray:
            return self.lt_y[slot.lt_idx] if slot.is_long_term else self.st_y

        l0_luts: List[Optional[bytes]] = [
            None if s.luma_weight is None else _get_l0_lut(s.luma_weight, s.luma_offset, luma_denom)
            for s in l0_slots
        ]
        l1_luts: List[Optional[bytes]] = [
            None if s.luma_weight is None else _get_l0_lut(s.luma_weight, s.luma_offset, luma_denom)
            for s in l1_slots
        ]
        bi_luts: Dict[Tuple[int, int], bytes] = {}
        lt_y = self.lt_y
        st_y = self.st_y
        sample = self._sample_block_y

        for idx, op in enumerate(mb_ops):
            if op is None:
                continue
            mbx = idx % w_mbs
            mby = idx // w_mbs
            dst_x = mbx * 16
            dst_y = mby * 16
            kind = op[0]

            if kind == "L0":
                _, r0, (mvx0, mvy0) = op
                slot0 = l0_slots[r0]
                src_buf = lt_y[slot0.lt_idx] if slot0.is_long_term else st_y
                src = sample(src_buf, dst_x + (mvx0 >> 2), dst_y + (mvy0 >> 2))
                lut = l0_luts[r0]
                if lut is not None:
                    src = src.translate(lut)
            elif kind == "L1":
                _, r1, (mvx1, mvy1) = op
                slot1 = l1_slots[r1]
                src_buf = lt_y[slot1.lt_idx] if slot1.is_long_term else st_y
                src = sample(src_buf, dst_x + (mvx1 >> 2), dst_y + (mvy1 >> 2))
                lut = l1_luts[r1]
                if lut is not None:
                    src = src.translate(lut)
            elif kind == "Bi":
                _, r0, (mvx0, mvy0), r1, (mvx1, mvy1) = op
                s0 = l0_slots[r0]
                s1 = l1_slots[r1]
                b0 = sample(lt_y[s0.lt_idx] if s0.is_long_term else st_y, dst_x + (mvx0 >> 2), dst_y + (mvy0 >> 2))
                b1 = sample(lt_y[s1.lt_idx] if s1.is_long_term else st_y, dst_x + (mvx1 >> 2), dst_y + (mvy1 >> 2))
                key = (r0, r1)
                bi_lut = bi_luts.get(key)
                if bi_lut is None:
                    ww0 = (1 << luma_denom) if s0.luma_weight is None else s0.luma_weight
                    ww1 = (1 << luma_denom) if s1.luma_weight is None else s1.luma_weight
                    oo0 = 0 if s0.luma_weight is None else s0.luma_offset
                    oo1 = 0 if s1.luma_weight is None else s1.luma_offset
                    bi_lut = _get_bi_lut(ww0, ww1, (oo0 + oo1 + 1) >> 1, 1 << luma_denom, luma_denom + 1)
                    bi_luts[key] = bi_lut
                src = bytes(bi_lut[(p0 << 8) | p1] for p0, p1 in zip(b0, b1))
            else:
                raise ValueError(f"Unknown op: {op}")

            for dy in range(16):
                d_off = (dst_y + dy) * W + dst_x
                new_y[d_off : d_off + 16] = src[dy * 16 : (dy + 1) * 16]

        self.st_y = new_y
