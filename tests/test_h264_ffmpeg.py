"""Verify H.264 bitstream writer, MP4 muxer, and VM against FFmpeg decoder."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h264_llm.h264_bitstream import RefSlot
from h264_llm.h264_vm import H264VM
from h264_llm.mp4_muxer import write_mp4


def test_vm_matches_ffmpeg_exact():
    W, H = 2048, 512
    vm = H264VM(W, H, sim_enabled=True)

    # Populate LT0..LT7 with varied patterns including 0x00,0x00,0x00/01/02/03
    for lt in range(8):
        pat = [((x * 37 + y * 13 + lt * 53) & 0xFF) for y in range(16) for x in range(16)]
        vm.set_lt_rect(lt, 0, 0, 16, 16, pat)
        vm.set_lt_rect(lt, 32, 16, 16, 16, [0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 255, 128, 64, 32] * 16)
        vm.set_lt_rect(lt, 128, 64, 16, 16, [((x * 11 + lt * 29) & 0xFF) for y in range(16) for x in range(16)])

    vm.finalize_roms()
    expected_frames = [bytes(vm.lt_y[i]) for i in range(8)]

    def run_b(ops, l0, l1, d=5):
        vm.emit_b_frame(ops, l0, l1, luma_denom=d)
        expected_frames.append(bytes(vm.st_y))

    total_mbs = vm.total_mbs
    st_id = RefSlot(is_long_term=False, luma_weight=None)

    # Frame 8: B_L0 from LT0 & LT3 with MV offsets, plus B_L1 from LT7, leaving skips
    ops = [None] * total_mbs
    ops[0] = ("L0", 1, (0, 0))           # copy LT0(0,0) -> (0,0)
    ops[1] = ("L0", 2, (16 * 4, 16 * 4)) # copy LT3(32,16) -> (16,0)
    ops[2] = ("L1", 1, (128 * 4 - 32 * 4, 64 * 4)) # copy LT7(128,64) -> (32,0)
    # Row 1 below has B_Skip adjacent to r0!=0 above -> encoder must auto-guard!
    run_b(
        ops,
        [st_id, RefSlot(True, 0, 32, 0), RefSlot(True, 3, 32, 0)],
        [st_id, RefSlot(True, 7, 32, 0)],
        d=5,
    )

    # Frame 9: B_Bi arithmetic (add, sub, weighted avg, d=0, d=6)
    ops = [None] * total_mbs
    ops[0] = ("Bi", 1, (0, 0), 1, (16 * 4, 0))  # (LT0(0,0) + LT3(32,16)) clipped!
    ops[1] = ("Bi", 2, (-16 * 4, 0), 2, (16 * 4, 0))  # (ST(0,0) - ST(32,0) + 127)
    ops[129] = ("L0", 3, (0, -16 * 4))  # clip(ST(16,0) - 63) at d=0
    run_b(
        ops,
        [st_id, RefSlot(False, luma_weight=64, luma_offset=0), RefSlot(False, luma_weight=64, luma_offset=127), RefSlot(False, luma_weight=1, luma_offset=-63)],
        [st_id, RefSlot(False, luma_weight=64, luma_offset=0), RefSlot(False, luma_weight=-64, luma_offset=127)],
        d=5,
    )

    # Frame 10: d=0 B_Bi carry-extract test: s - 64*c with w0=2, w1=-128
    ops = [None] * total_mbs
    ops[3] = ("L0", 1, (0, 0))  # s0 in [0..126] at (0,0) -> (48,0) scaled
    ops[4] = ("Bi", 2, (-64 * 4, 0), 1, (-48 * 4, 0))  # 2*ST(0,0) - 128*ST(16,0) >> 1
    run_b(
        ops,
        [st_id, RefSlot(False, luma_weight=1, luma_offset=-63), RefSlot(False, luma_weight=2, luma_offset=0)],
        [st_id, RefSlot(False, luma_weight=-128, luma_offset=0)],
        d=0,
    )

    # Frame 11: d=6 test (/128) + chroma tint test
    ops = [None] * total_mbs
    ops[128 + 10] = ("Bi", 1, (-10 * 4, -16 * 4), 1, (-9 * 4, -16 * 4))
    run_b(
        ops,
        [st_id, RefSlot(False, luma_weight=64, luma_offset=0, chroma_weight_u=0, chroma_offset_u=50, chroma_weight_v=0, chroma_offset_v=115)],
        [st_id, RefSlot(False, luma_weight=64, luma_offset=0, chroma_weight_u=0, chroma_offset_u=50, chroma_weight_v=0, chroma_offset_v=115)],
        d=6,
    )

    # Frame 12: Verify B_Skip preserves all previous blocks across 3 frames
    for _ in range(3):
        run_b([None] * total_mbs, [st_id], [st_id], d=5)

    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = os.path.join(tmp, "test.mp4")
        raw_path = os.path.join(tmp, "decoded.yuv")
        write_mp4(mp4_path, vm.sps, vm.pps, vm.frames, vm.durations, W, H)

        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", mp4_path, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", raw_path],
            capture_output=True, text=True, check=True,
        )
        # Verify zero h264 decoder errors
        h264_errs = [ln for ln in res.stderr.splitlines() if "[h264" in ln or "Error" in ln]
        assert not h264_errs, f"FFmpeg H.264 errors: {res.stderr}"

        with open(raw_path, "rb") as f:
            dec = f.read()

        y_sz = W * H
        frame_sz = y_sz * 3 // 2
        assert len(dec) == len(expected_frames) * frame_sz, f"Got {len(dec)} bytes, expected {len(expected_frames)*frame_sz}"

        for fi, exp in enumerate(expected_frames):
            got = dec[fi * frame_sz : fi * frame_sz + y_sz]
            if got != exp:
                for p in range(y_sz):
                    if got[p] != exp[p]:
                        x, y = p % W, p // W
                        raise AssertionError(
                            f"Mismatch at frame {fi}, pixel ({x},{y}) [MB({x//16},{y//16})]: got {got[p]}, expected {exp[p]}"
                        )
        print(f"ALL {len(expected_frames)} frames (2048x512) matched FFmpeg H.264 decoder BIT-FOR-BIT (0 byte errors)!")


if __name__ == "__main__":
    test_vm_matches_ffmpeg_exact()
