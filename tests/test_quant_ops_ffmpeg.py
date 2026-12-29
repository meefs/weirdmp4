"""Verify each quantized H.264 tensor primitive and full layer step against FFmpeg."""

import math
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h264_llm.mp4_muxer import write_mp4
from h264_llm.quant_ops import (
    CANVAS_MBX0,
    CANVAS_ROW_MBYS,
    H1_NEG,
    H1_POS,
    H3_NEG,
    H3_POS,
    HB_NEG,
    HB_POS,
    K_NEG,
    K_POS,
    LT0_LUT_INV_SQRT,
    OUT64_NEG,
    OUT64_POS,
    Q_NEG,
    Q_POS,
    SCALAR_CURSOR,
    TOK_ONEHOT,
    V_NEG,
    V_POS,
    W_POS_OFF,
    W_PX,
    XATT_NEG,
    XATT_POS,
    XB_NEG,
    XB_POS,
    X_NEG,
    X_POS,
    H264Compiler,
)
from h264_llm.weights_loader import S_ATT, S_HB, S_QKV, S_X, S_XB, load_model


WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")


def read_row_vec(st_y: bytearray, mbx0: int, mby0: int, length: int) -> list[int]:
    y = mby0 * 16
    x0 = mbx0 * 16
    return [st_y[y * W_PX + x0 + i] for i in range(length)]


def read_dual_vec(st_y: bytearray, p_xy, n_xy, length: int) -> list[int]:
    vp = read_row_vec(st_y, p_xy[0], p_xy[1], length)
    vn = read_row_vec(st_y, n_xy[0], n_xy[1], length)
    return [vp[i] - vn[i] for i in range(length)]


def test_primitives_and_single_token():
    model = load_model(WEIGHTS_DIR)
    comp = H264Compiler(model, sim_enabled=True)
    vm = comp.vm

    # 1. Verify BOS embedding in X_POS/X_NEG
    x_init = read_dual_vec(vm.st_y, X_POS, X_NEG, 64)
    exp_bos = [round(v * S_X) for v in model.emb_float[64:128]]
    assert x_init == exp_bos, "Initial BOS embedding mismatch"

    # 2. Run RMSNorm att_0 and compare against exact math
    comp.rmsnorm(X_POS, X_NEG, "att_0", XB_POS, XB_NEG)
    xb_got = read_dual_vec(vm.st_y, XB_POS, XB_NEG, 64)

    ms_shr = min(255, (sum(v * v for v in x_init) + 256) >> 9)
    inv_q = min(254, round(1024.0 / math.sqrt(max(16.0, 8.0 * ms_shr))))
    xb_exp = []
    for i in range(64):
        D_shr7 = (abs(x_init[i]) * inv_q + 64) >> 7
        Wi = min(127, max(0, round(model.layers[0].rms_att[i] * S_XB)))
        mag = min(127, (D_shr7 * Wi + 4) >> 3)
        xb_exp.append(mag if x_init[i] >= 0 else -mag)
    max_diff = max(abs(a - b) for a, b in zip(xb_got, xb_exp))
    assert max_diff == 0, f"RMSNorm mismatch: max_diff={max_diff}\ngot={xb_got[:8]}\nexp={xb_exp[:8]}"
    print("RMSNorm exactness PASSED (0 error)!")

    # 3. Verify fused QKV matmul
    lw0 = model.layers[0]
    comp._matmul_qkv_fused(1, lw0)
    q_got = read_dual_vec(vm.st_y, Q_POS, Q_NEG, 64)
    k_got = read_dual_vec(vm.st_y, K_POS, K_NEG, 32)
    v_got = read_dual_vec(vm.st_y, V_POS, V_NEG, 32)

    def ref_mm(wq, msc, vec, od, id_, isc, osc):
        K = round(((msc / isc) * osc) * 8192)
        out = []
        for r in range(od):
            diff = sum(wq[r * id_ + c] * vec[c] for c in range(id_))
            D = abs(diff)
            L1 = (D >> 6) & 63
            L2 = D >> 12
            t2 = min(255, (L2 * K + 1) >> 1)
            t1 = min(255, (L1 * K + 64) >> 7)
            mag = min(127, (t2 + t1))
            out.append(mag if diff >= 0 else -mag)
        return out

    q_exp = ref_mm(lw0.wq_q, lw0.wq_sc, xb_got, 64, 64, S_XB, S_QKV)
    k_exp = ref_mm(lw0.wk_q, lw0.wk_sc, xb_got, 32, 64, S_XB, S_QKV)
    v_exp = ref_mm(lw0.wv_q, lw0.wv_sc, xb_got, 32, 64, S_XB, S_QKV)
    assert q_got == q_exp, f"Wq mismatch: {q_got[:8]} vs {q_exp[:8]}"
    assert k_got == k_exp, f"Wk mismatch: {k_got[:8]} vs {k_exp[:8]}"
    assert v_got == v_exp, f"Wv mismatch: {v_got[:8]} vs {v_exp[:8]}"
    print("Fused Wqkv 6-bit 3-limb matmul PASSED (0 error)!")

    # 4. Run full compiler from scratch for 1 token (pos=0) and decode with FFmpeg!
    comp2 = H264Compiler(model, sim_enabled=True)
    comp2.step_token(pos=0)
    onehot = read_row_vec(comp2.vm.st_y, TOK_ONEHOT[0], TOK_ONEHOT[1], 512)
    winners = [i for i, v in enumerate(onehot) if v == 1]
    assert len(winners) == 1, f"Expected 1 hot token, got {winners}"
    tok0 = winners[0]
    print(f"Token 0 generated inside H.264 VM: id={tok0}, str={model.vocab[tok0]!r}, frames={len(comp2.vm.frames)}")
    assert model.vocab[tok0] == " Once", f"Expected ' Once', got {model.vocab[tok0]!r}"

    # Verify FFmpeg decodes the full MP4 via streaming pipe (0 disk bloat) and matches final ST frame byte-for-byte!
    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = os.path.join(tmp, "tok0.mp4")
        err_path = os.path.join(tmp, "ffmpeg.err")
        write_mp4(mp4_path, comp2.vm.sps, comp2.vm.pps, comp2.vm.frames, comp2.vm.durations, 2048, 512)
        with open(err_path, "wb") as err_f:
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-v", "warning", "-i", mp4_path,
                    "-fps_mode", "passthrough", "-enc_time_base", "1/100000",
                    "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
                ],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err_f,
            )
            frame_sz = 2048 * 512 * 3 // 2
            y_sz = 2048 * 512
            count = 0
            last_y = b""
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_sz)
                if not buf:
                    break
                assert len(buf) == frame_sz, f"Truncated frame {count}: {len(buf)} bytes"
                last_y = buf[:y_sz]
                count += 1
            rc = proc.wait()
        with open(err_path, "r", encoding="utf-8", errors="replace") as err_f:
            stderr_out = err_f.read()
        assert rc == 0, f"FFmpeg exit {rc}: {stderr_out}"
        assert not stderr_out.strip(), f"FFmpeg warnings/errors: {stderr_out}"
        assert count == len(comp2.vm.frames), f"Decoded {count} frames, expected {len(comp2.vm.frames)}"

        if last_y != bytes(comp2.vm.st_y):
            for p in range(y_sz):
                if last_y[p] != comp2.vm.st_y[p]:
                    x, y = p % 2048, p // 2048
                    raise AssertionError(
                        f"FFmpeg final frame mismatch at ({x},{y}) [MB({x//16},{y//16})]: ffmpeg={last_y[p]} vm={comp2.vm.st_y[p]}"
                    )
        print(f"FULL TOKEN-0 STEP ({count} frames) matched FFmpeg H.264 decoder BIT-FOR-BIT!")


if __name__ == "__main__":
    test_primitives_and_single_token()