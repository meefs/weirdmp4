"""Verify H.264 Conway's Game of Life weird machine against FFmpeg."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h264_llm.game_of_life import (
    CELL_PX,
    GRID_N,
    H264GameOfLife,
    H_PX,
    PANEL_Y0,
    P_DISP_X,
    W_PX,
    build_initial_grid,
    read_vm_grid,
    step_life_python,
)
from h264_llm.mp4_muxer import write_mp4


def test_game_of_life_ffmpeg():
    gol = H264GameOfLife(sim_enabled=True)
    ref = build_initial_grid()
    n_gens = 25
    for gen in range(n_gens):
        gol.step_generation(hold_duration=5000)
        ref = step_life_python(ref)
        assert read_vm_grid(gol.vm.st_y) == ref, f"VM mismatch at gen {gen}"

    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = os.path.join(tmp, "gol.mp4")
        err_path = os.path.join(tmp, "ffmpeg.err")
        write_mp4(mp4_path, gol.vm.sps, gol.vm.pps, gol.vm.frames, gol.vm.durations)
        with open(err_path, "wb") as err_f:
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-v", "warning", "-i", mp4_path,
                    "-fps_mode", "passthrough", "-enc_time_base", "1/100000",
                    "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
                ],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err_f,
            )
            frame_sz = W_PX * H_PX * 3 // 2
            y_sz = W_PX * H_PX
            count = 0
            last_y = b""
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_sz)
                if not buf:
                    break
                last_y = buf[:y_sz]
                count += 1
            rc = proc.wait()
        with open(err_path, "r", encoding="utf-8", errors="replace") as err_f:
            stderr_out = err_f.read()
        assert rc == 0, f"FFmpeg error rc={rc}: {stderr_out}"
        assert not stderr_out.strip(), f"FFmpeg warnings: {stderr_out}"
        assert count == len(gol.vm.frames)
        assert last_y == bytes(gol.vm.st_y), "FFmpeg decoded final frame != H264VM!"

        # Check visible display panel cells match 0 or 254 on final FFmpeg frame
        y0 = PANEL_Y0 * 16
        dx0 = P_DISP_X * 16
        for gy in range(GRID_N):
            py = y0 + gy * CELL_PX + CELL_PX // 2
            for gx in range(GRID_N):
                px = dx0 + gx * CELL_PX + CELL_PX // 2
                got_px = last_y[py * W_PX + px]
                exp_px = 254 if ref[gy][gx] else 0
                assert got_px == exp_px, f"Display mismatch at ({gx},{gy}): {got_px} vs {exp_px}"
    print(f"H.264 Game of Life ({n_gens} gens, {count} frames) matched FFmpeg BIT-FOR-BIT!")


if __name__ == "__main__":
    test_game_of_life_ffmpeg()
