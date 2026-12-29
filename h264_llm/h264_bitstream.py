"""Pure-Python H.264 Main Profile (CAVLC) bitstream encoder for SIMD compute frames.

Produces standard-compliant H.264 Annex B / AVCC NAL units:
- SPS (Main profile, Level 5.1, 2048x512, max_num_ref_frames=9)
- PPS (CAVLC, explicit weighted_bipred_idc=1, deblocking control)
- Lossless I_PCM frames pinned as Long-Term References (LT0..LT7) via MMCO=4/6
- Reference B-frames (nal_ref_idc=2, slice_type=6, cbp=0, deblocking disabled)
  with exact H.264 spatial MV prediction and safe B_Skip emission.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


def _ue_code(val: int) -> Tuple[int, int]:
    if val == 0:
        return (1, 1)
    code = val + 1
    nb = code.bit_length()
    return (code, 2 * nb - 1)


_UE_LUT: List[Tuple[int, int]] = [_ue_code(i) for i in range(4100)]
_SE_LUT: Dict[int, Tuple[int, int]] = {
    v: _ue_code(0 if v == 0 else (2 * v - 1 if v > 0 else -2 * v))
    for v in range(-1024, 1025)
}


class BitWriter:
    """MSB-first bitstream writer with Exp-Golomb and RBSP helpers."""

    __slots__ = ("buf", "cur", "nbits")

    def __init__(self):
        self.buf = bytearray()
        self.cur = 0
        self.nbits = 0

    def write_bit(self, b: int) -> None:
        self.cur = (self.cur << 1) | (b & 1)
        self.nbits += 1
        if self.nbits == 8:
            self.buf.append(self.cur)
            self.cur = 0
            self.nbits = 0

    def write_bits(self, val: int, n: int) -> None:
        if n == 0:
            return
        cur = (self.cur << n) | (val & ((1 << n) - 1))
        nb = self.nbits + n
        while nb >= 8:
            nb -= 8
            self.buf.append((cur >> nb) & 0xFF)
        self.cur = cur & ((1 << nb) - 1) if nb else 0
        self.nbits = nb

    def write_ue(self, val: int) -> None:
        if val < 4100:
            code, nb = _UE_LUT[val]
            self.write_bits(code, nb)
        else:
            code, nb = _ue_code(val)
            self.write_bits(code, nb)

    def write_se(self, val: int) -> None:
        entry = _SE_LUT.get(val)
        if entry is not None:
            self.write_bits(entry[0], entry[1])
        else:
            self.write_ue(0 if val == 0 else (2 * val - 1 if val > 0 else -2 * val))

    def write_te(self, val: int, max_val: int) -> None:
        if max_val == 1:
            self.write_bit(1 - val)
        else:
            self.write_ue(val)

    def align_zero(self) -> None:
        if self.nbits > 0:
            self.buf.append(self.cur << (8 - self.nbits))
            self.cur = 0
            self.nbits = 0

    def write_bytes_aligned(self, data: bytes) -> None:
        self.align_zero()
        self.buf.extend(data)

    def write_rbsp_trailing(self) -> None:
        self.write_bit(1)
        self.align_zero()

    def to_bytes(self) -> bytes:
        if self.nbits > 0:
            return bytes(self.buf) + bytes([self.cur << (8 - self.nbits)])
        return bytes(self.buf)


def rbsp_to_nal(nal_header: int, rbsp: bytes) -> bytes:
    """Wrap RBSP with NAL header and insert 0x03 emulation prevention bytes."""
    if b"\x00\x00" not in rbsp:
        return bytes([nal_header]) + rbsp
    out = bytearray([nal_header])
    zeros = 0
    for b in rbsp:
        if zeros == 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def encode_sps(width: int = 2048, height: int = 512, max_ref_frames: int = 9) -> bytes:
    assert width % 16 == 0 and height % 16 == 0
    w_mbs = width // 16
    h_mbs = height // 16
    bw = BitWriter()
    bw.write_bits(77, 8)   # profile_idc = Main
    bw.write_bit(0)        # constraint_set0_flag
    bw.write_bit(1)        # constraint_set1_flag
    bw.write_bits(0, 4)    # constraint_set2..5
    bw.write_bits(0, 2)    # reserved_zero_2bits
    bw.write_bits(51, 8)   # level_idc = 5.1
    bw.write_ue(0)         # seq_parameter_set_id
    bw.write_ue(4)         # log2_max_frame_num_minus4 -> 8-bit frame_num
    bw.write_ue(0)         # pic_order_cnt_type = 0
    bw.write_ue(4)         # log2_max_pic_order_cnt_lsb_minus4 -> 8-bit poc_lsb
    bw.write_ue(max_ref_frames)
    bw.write_bit(0)        # gaps_in_frame_num_allowed_flag
    bw.write_ue(w_mbs - 1)
    bw.write_ue(h_mbs - 1)
    bw.write_bit(1)        # frame_mbs_only_flag
    bw.write_bit(1)        # direct_8x8_inference_flag
    bw.write_bit(0)        # frame_cropping_flag
    # VUI parameters with bitstream_restriction_flag so decoder allocates exact DPB
    bw.write_bit(1)        # vui_parameters_present_flag
    bw.write_bit(0)        # aspect_ratio_info_present_flag
    bw.write_bit(0)        # overscan_info_present_flag
    bw.write_bit(0)        # video_signal_type_present_flag
    bw.write_bit(0)        # chroma_loc_info_present_flag
    bw.write_bit(0)        # timing_info_present_flag
    bw.write_bit(0)        # nal_hrd_parameters_present_flag
    bw.write_bit(0)        # vcl_hrd_parameters_present_flag
    bw.write_bit(0)        # pic_struct_present_flag
    bw.write_bit(1)        # bitstream_restriction_flag
    bw.write_bit(1)        # motion_vectors_over_pic_boundaries_flag
    bw.write_ue(0)         # max_bytes_per_pic_denom
    bw.write_ue(0)         # max_bits_per_mb_denom
    bw.write_ue(13)        # log2_max_mv_length_horizontal
    bw.write_ue(11)        # log2_max_mv_length_vertical
    bw.write_ue(0)         # max_num_reorder_frames
    bw.write_ue(max_ref_frames)  # max_dec_frame_buffering
    bw.write_rbsp_trailing()
    return rbsp_to_nal(0x67, bw.to_bytes())


def encode_pps() -> bytes:
    bw = BitWriter()
    bw.write_ue(0)         # pic_parameter_set_id
    bw.write_ue(0)         # seq_parameter_set_id
    bw.write_bit(0)        # entropy_coding_mode_flag = CAVLC
    bw.write_bit(0)        # bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0)         # num_slice_groups_minus1
    bw.write_ue(0)         # num_ref_idx_l0_default_active_minus1
    bw.write_ue(0)         # num_ref_idx_l1_default_active_minus1
    bw.write_bit(0)        # weighted_pred_flag
    bw.write_bits(1, 2)    # weighted_bipred_idc = 1 (explicit)
    bw.write_se(0)         # pic_init_qp_minus26
    bw.write_se(0)         # pic_init_qs_minus26
    bw.write_se(0)         # chroma_qp_index_offset
    bw.write_bit(1)        # deblocking_filter_control_present_flag
    bw.write_bit(0)        # constrained_intra_pred_flag
    bw.write_bit(0)        # redundant_pic_cnt_present_flag
    bw.write_rbsp_trailing()
    return rbsp_to_nal(0x68, bw.to_bytes())


def encode_i_pcm_frame(
    y_plane: bytes,
    u_plane: bytes,
    v_plane: bytes,
    width: int,
    height: int,
    frame_num: int,
    poc_lsb: int,
    lt_idx: int,
    max_lt_plus1: Optional[int] = None,
    is_idr: bool = False,
) -> bytes:
    """Encode an all-I_PCM I-slice and pin it as long-term reference lt_idx."""
    w_mbs = width // 16
    h_mbs = height // 16
    assert len(y_plane) == width * height
    assert len(u_plane) == (width // 2) * (height // 2)
    assert len(v_plane) == (width // 2) * (height // 2)

    bw = BitWriter()
    bw.write_ue(0)                  # first_mb_in_slice
    bw.write_ue(7)                  # slice_type = I (all I)
    bw.write_ue(0)                  # pic_parameter_set_id
    bw.write_bits(frame_num & 0xFF, 8)
    if is_idr:
        bw.write_ue(0)              # idr_pic_id
    bw.write_bits(poc_lsb & 0xFF, 8)
    if is_idr:
        bw.write_bit(0)             # no_output_of_prior_pics_flag
        bw.write_bit(1)             # long_term_reference_flag -> LT0
    else:
        bw.write_bit(1)             # adaptive_ref_pic_marking_mode_flag
        if max_lt_plus1 is not None:
            bw.write_ue(4)          # MMCO 4: max_long_term_frame_idx_plus1
            bw.write_ue(max_lt_plus1)
        bw.write_ue(6)              # MMCO 6: assign long_term_frame_idx
        bw.write_ue(lt_idx)
        bw.write_ue(0)              # MMCO 0: end
    bw.write_se(0)                  # slice_qp_delta
    bw.write_ue(1)                  # disable_deblocking_filter_idc = 1 (disabled)

    cw = width // 2
    for mby in range(h_mbs):
        for mbx in range(w_mbs):
            bw.write_ue(25)         # mb_type = I_PCM
            bw.align_zero()
            # 16x16 luma
            y_off = mby * 16 * width + mbx * 16
            for dy in range(16):
                row_s = y_off + dy * width
                bw.buf.extend(y_plane[row_s : row_s + 16])
            # 8x8 U and V
            u_off = mby * 8 * cw + mbx * 8
            for dy in range(8):
                row_s = u_off + dy * cw
                bw.buf.extend(u_plane[row_s : row_s + 8])
            for dy in range(8):
                row_s = u_off + dy * cw
                bw.buf.extend(v_plane[row_s : row_s + 8])

    bw.write_rbsp_trailing()
    nal_hdr = 0x65 if is_idr else 0x61
    return rbsp_to_nal(nal_hdr, bw.to_bytes())


@dataclass(frozen=True)
class RefSlot:
    """One entry in ref_pic_list_l0 or ref_pic_list_l1."""
    is_long_term: bool
    lt_idx: int = 0                 # used if is_long_term=True
    luma_weight: Optional[int] = None
    luma_offset: int = 0
    chroma_weight_u: Optional[int] = None
    chroma_offset_u: int = 0
    chroma_weight_v: Optional[int] = None
    chroma_offset_v: int = 0


# Macroblock op tuple formats:
#   None -> preserve ST at (0, 0) via identity B_Skip if safe, else explicit B_L0(0, (0,0))
#   ('L0', r0, (mvx_qpel, mvy_qpel))
#   ('L1', r1, (mvx_qpel, mvy_qpel))
#   ('Bi', r0, (mvx0_qpel, mvy0_qpel), r1, (mvx1_qpel, mvy1_qpel))


def _median3(a: int, b: int, c: int) -> int:
    return a + b + c - min(a, b, c) - max(a, b, c)


def _predict_mvp_16x16(
    mbx: int,
    mby: int,
    w_mbs: int,
    target_ref: int,
    grid_ref: List[int],
    grid_mv: List[Tuple[int, int]],
) -> Tuple[int, int]:
    """Exact H.264 16x16 median MV prediction (Section 8.4.1.3.1)."""
    idx_a = mby * w_mbs + (mbx - 1) if mbx > 0 else -1
    idx_b = (mby - 1) * w_mbs + mbx if mby > 0 else -1
    if mby > 0 and mbx + 1 < w_mbs:
        idx_c = (mby - 1) * w_mbs + (mbx + 1)
    elif mby > 0 and mbx > 0:
        idx_c = (mby - 1) * w_mbs + (mbx - 1)  # D substitutes for C
    else:
        idx_c = -1

    avail = []
    mvs = []
    refs = []
    for idx in (idx_a, idx_b, idx_c):
        if idx >= 0:
            avail.append(True)
            mvs.append(grid_mv[idx])
            refs.append(grid_ref[idx])
        else:
            avail.append(False)
            mvs.append((0, 0))
            refs.append(-1)

    # If B and C unavailable and A available -> mvp = mvA
    if avail[0] and not avail[1] and not avail[2]:
        return mvs[0]

    # Directional override: if exactly one neighbor uses target_ref
    matches = [i for i in range(3) if avail[i] and refs[i] == target_ref]
    if len(matches) == 1:
        return mvs[matches[0]]

    return (
        _median3(mvs[0][0], mvs[1][0], mvs[2][0]),
        _median3(mvs[0][1], mvs[1][1], mvs[2][1]),
    )


def _predict_b_skip_state(
    mbx: int,
    mby: int,
    w_mbs: int,
    grid_r0: List[int],
    grid_r1: List[int],
    grid_mv0: List[Tuple[int, int]],
    grid_mv1: List[Tuple[int, int]],
) -> Tuple[int, int, Tuple[int, int], Tuple[int, int]]:
    """Compute exact H.264 spatial direct (B_Skip) ref_idx and MV (Section 8.4.1.2.2)."""
    idx_a = mby * w_mbs + (mbx - 1) if mbx > 0 else -1
    idx_b = (mby - 1) * w_mbs + mbx if mby > 0 else -1
    if mby > 0 and mbx + 1 < w_mbs:
        idx_c = (mby - 1) * w_mbs + (mbx + 1)
    elif mby > 0 and mbx > 0:
        idx_c = (mby - 1) * w_mbs + (mbx - 1)
    else:
        idx_c = -1

    r0_vals = [grid_r0[idx] for idx in (idx_a, idx_b, idx_c) if idx >= 0 and grid_r0[idx] >= 0]
    r1_vals = [grid_r1[idx] for idx in (idx_a, idx_b, idx_c) if idx >= 0 and grid_r1[idx] >= 0]
    r0 = min(r0_vals) if r0_vals else -1
    r1 = min(r1_vals) if r1_vals else -1

    if r0 < 0 and r1 < 0:
        return (0, 0, (0, 0), (0, 0))

    mv0 = _predict_mvp_16x16(mbx, mby, w_mbs, r0, grid_r0, grid_mv0) if r0 >= 0 else (0, 0)
    mv1 = _predict_mvp_16x16(mbx, mby, w_mbs, r1, grid_r1, grid_mv1) if r1 >= 0 else (0, 0)
    return (r0, r1, mv0, mv1)


def _write_ref_mods(bw: BitWriter, slots: List[RefSlot], curr_pic_num: int) -> None:
    """Emit ref_pic_list_modification pointing each slot to ST or LT[k]."""
    bw.write_bit(1)  # ref_pic_list_modification_flag = 1
    pred_pic_num = curr_pic_num
    target_st = (curr_pic_num - 1) & 0xFF
    for slot in slots:
        if slot.is_long_term:
            bw.write_ue(2)
            bw.write_ue(slot.lt_idx)
        else:
            # idc=0: picNumLX = (pred_pic_num - (abs_diff_minus1 + 1)) mod 256
            diff = (pred_pic_num - target_st) & 0xFF
            abs_diff_minus1 = 255 if diff == 0 else diff - 1
            bw.write_ue(0)
            bw.write_ue(abs_diff_minus1)
            pred_pic_num = target_st
    bw.write_ue(3)


def _write_weight_table(
    bw: BitWriter,
    l0_slots: List[RefSlot],
    l1_slots: List[RefSlot],
    luma_denom: int,
    chroma_denom: int,
) -> None:
    bw.write_ue(luma_denom)
    bw.write_ue(chroma_denom)
    for slots in (l0_slots, l1_slots):
        for s in slots:
            if s.luma_weight is not None:
                assert -128 <= s.luma_weight <= 127, f"luma_weight {s.luma_weight} out of [-128, 127]"
                assert -128 <= s.luma_offset <= 127, f"luma_offset {s.luma_offset} out of [-128, 127]"
                bw.write_bit(1)
                bw.write_se(s.luma_weight)
                bw.write_se(s.luma_offset)
            else:
                bw.write_bit(0)
            if s.chroma_weight_u is not None or s.chroma_weight_v is not None:
                bw.write_bit(1)
                cw_u = 1 << chroma_denom if s.chroma_weight_u is None else s.chroma_weight_u
                cw_v = 1 << chroma_denom if s.chroma_weight_v is None else s.chroma_weight_v
                assert -128 <= cw_u <= 127 and -128 <= s.chroma_offset_u <= 127
                assert -128 <= cw_v <= 127 and -128 <= s.chroma_offset_v <= 127
                bw.write_se(cw_u)
                bw.write_se(s.chroma_offset_u)
                bw.write_se(cw_v)
                bw.write_se(s.chroma_offset_v)
            else:
                bw.write_bit(0)


def encode_b_frame(
    mb_ops: List[Optional[tuple]],
    width: int,
    height: int,
    frame_num: int,
    poc_lsb: int,
    l0_slots: List[RefSlot],
    l1_slots: List[RefSlot],
    luma_denom: int = 5,
    chroma_denom: int = 1,
) -> bytes:
    """Encode a reference B-frame (cbp=0, deblocking disabled).

    Note: l0_slots[0] and l1_slots[0] should be ST with identity weights (None)
    so B_Skip preserves unchanged ST blocks cleanly whenever neighbors permit.
    """
    w_mbs = width // 16
    h_mbs = height // 16
    total_mbs = w_mbs * h_mbs
    assert len(mb_ops) == total_mbs
    assert len(l0_slots) >= 1 and len(l1_slots) >= 1
    assert l0_slots[0].luma_weight is None
    assert l1_slots[0].luma_weight is None

    bw = BitWriter()
    bw.write_ue(0)                  # first_mb_in_slice
    bw.write_ue(6)                  # slice_type = B (all B)
    bw.write_ue(0)                  # pic_parameter_set_id
    bw.write_bits(frame_num & 0xFF, 8)
    bw.write_bits(poc_lsb & 0xFF, 8)
    bw.write_bit(1)                 # direct_spatial_mv_pred_flag = 1

    nl0 = len(l0_slots)
    nl1 = len(l1_slots)
    if nl0 == 1 and nl1 == 1:
        bw.write_bit(0)             # num_ref_idx_active_override_flag
    else:
        bw.write_bit(1)
        bw.write_ue(nl0 - 1)
        bw.write_ue(nl1 - 1)

    _write_ref_mods(bw, l0_slots, frame_num)
    _write_ref_mods(bw, l1_slots, frame_num)
    _write_weight_table(bw, l0_slots, l1_slots, luma_denom, chroma_denom)

    bw.write_bit(0)                 # adaptive_ref_pic_marking_mode_flag = 0 (sliding window)
    bw.write_se(0)                  # slice_qp_delta
    bw.write_ue(1)                  # disable_deblocking_filter_idc = 1

    grid_r0 = [-1] * total_mbs
    grid_r1 = [-1] * total_mbs
    grid_mv0: List[Tuple[int, int]] = [(0, 0)] * total_mbs
    grid_mv1: List[Tuple[int, int]] = [(0, 0)] * total_mbs

    skip_run = 0
    w_mbs_m1 = w_mbs - 1
    prev_uniform: Optional[Tuple[int, int]] = (0, 0)  # empty virtual row above y=0 yields (0, 0)

    for mby in range(h_mbs):
        row_s = mby * w_mbs
        row_e = row_s + w_mbs
        row_ops = mb_ops[row_s:row_e]

        if prev_uniform is not None and not any(row_ops):
            ur0, ur1 = prev_uniform
            grid_r0[row_s:row_e] = [ur0] * w_mbs
            grid_r1[row_s:row_e] = [ur1] * w_mbs
            skip_run += w_mbs
            continue

        row_is_uniform = True
        first_r0 = 0
        first_r1 = 0

        for mbx in range(w_mbs):
            idx = row_s + mbx
            op = row_ops[mbx]

            if op is None:
                a_ok = (mbx == 0) or (
                    grid_r0[idx - 1] <= 0
                    and grid_r1[idx - 1] <= 0
                    and grid_mv0[idx - 1] == (0, 0)
                    and grid_mv1[idx - 1] == (0, 0)
                )
                if a_ok:
                    b_ok = (mby == 0) or (
                        grid_r0[idx - w_mbs] <= 0
                        and grid_r1[idx - w_mbs] <= 0
                        and grid_mv0[idx - w_mbs] == (0, 0)
                        and grid_mv1[idx - w_mbs] == (0, 0)
                    )
                    if b_ok:
                        if mby == 0 or (mbx == 0 and mbx == w_mbs_m1):
                            c_ok = True
                        else:
                            ic = idx - w_mbs + 1 if mbx < w_mbs_m1 else idx - w_mbs - 1
                            c_ok = (
                                grid_r0[ic] <= 0
                                and grid_r1[ic] <= 0
                                and grid_mv0[ic] == (0, 0)
                                and grid_mv1[ic] == (0, 0)
                            )
                        if c_ok:
                            idx_a = idx - 1 if mbx > 0 else -1
                            idx_b = idx - w_mbs if mby > 0 else -1
                            idx_c = (idx - w_mbs + 1 if mbx < w_mbs_m1 else idx - w_mbs - 1) if mby > 0 and (mbx < w_mbs_m1 or mbx > 0) else -1
                            has0 = False
                            has1 = False
                            if idx_a >= 0:
                                if grid_r0[idx_a] == 0: has0 = True
                                if grid_r1[idx_a] == 0: has1 = True
                            if idx_b >= 0:
                                if grid_r0[idx_b] == 0: has0 = True
                                if grid_r1[idx_b] == 0: has1 = True
                            if idx_c >= 0:
                                if grid_r0[idx_c] == 0: has0 = True
                                if grid_r1[idx_c] == 0: has1 = True
                            sr0 = 0 if (not has0 and not has1) or has0 else -1
                            sr1 = 0 if (not has0 and not has1) or has1 else -1
                            grid_r0[idx] = sr0
                            grid_r1[idx] = sr1
                            if mbx == 0:
                                first_r0, first_r1 = sr0, sr1
                            elif row_is_uniform and (sr0 != first_r0 or sr1 != first_r1):
                                row_is_uniform = False
                            skip_run += 1
                            continue
                op = ('L0', 0, (0, 0))

            bw.write_ue(skip_run)
            skip_run = 0

            kind = op[0]
            if kind == 'L0':
                _, r0, mv0 = op
                bw.write_ue(1)
                if nl0 > 1:
                    bw.write_te(r0, nl0 - 1)
                mvp0 = _predict_mvp_16x16(mbx, mby, w_mbs, r0, grid_r0, grid_mv0)
                bw.write_se(mv0[0] - mvp0[0])
                bw.write_se(mv0[1] - mvp0[1])
                grid_r0[idx] = r0
                grid_mv0[idx] = mv0
                if r0 > 0 or mv0 != (0, 0):
                    row_is_uniform = False
                elif mbx == 0:
                    first_r0, first_r1 = r0, -1
                elif row_is_uniform and (r0 != first_r0 or -1 != first_r1):
                    row_is_uniform = False
            elif kind == 'L1':
                _, r1, mv1 = op
                bw.write_ue(2)
                if nl1 > 1:
                    bw.write_te(r1, nl1 - 1)
                mvp1 = _predict_mvp_16x16(mbx, mby, w_mbs, r1, grid_r1, grid_mv1)
                bw.write_se(mv1[0] - mvp1[0])
                bw.write_se(mv1[1] - mvp1[1])
                grid_r1[idx] = r1
                grid_mv1[idx] = mv1
                if r1 > 0 or mv1 != (0, 0):
                    row_is_uniform = False
                elif mbx == 0:
                    first_r0, first_r1 = -1, r1
                elif row_is_uniform and (-1 != first_r0 or r1 != first_r1):
                    row_is_uniform = False
            elif kind == 'Bi':
                _, r0, mv0, r1, mv1 = op
                bw.write_ue(3)
                if nl0 > 1:
                    bw.write_te(r0, nl0 - 1)
                if nl1 > 1:
                    bw.write_te(r1, nl1 - 1)
                mvp0 = _predict_mvp_16x16(mbx, mby, w_mbs, r0, grid_r0, grid_mv0)
                mvp1 = _predict_mvp_16x16(mbx, mby, w_mbs, r1, grid_r1, grid_mv1)
                bw.write_se(mv0[0] - mvp0[0])
                bw.write_se(mv0[1] - mvp0[1])
                bw.write_se(mv1[0] - mvp1[0])
                bw.write_se(mv1[1] - mvp1[1])
                grid_r0[idx] = r0
                grid_r1[idx] = r1
                grid_mv0[idx] = mv0
                grid_mv1[idx] = mv1
                row_is_uniform = False
            else:
                raise ValueError(f"Unknown MB op: {op}")

            bw.write_ue(0)

        prev_uniform = (first_r0, first_r1) if row_is_uniform else None

    if skip_run > 0:
        bw.write_ue(skip_run)

    bw.write_rbsp_trailing()
    return rbsp_to_nal(0x41, bw.to_bytes())
