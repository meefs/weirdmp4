"""End-to-end FFmpeg verification for all 3 GoL workarounds & Supersingular Primes MP4."""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from h264_llm.game_of_life import GRID_N, step_life_python, read_vm_grid
from h264_llm.gol_workarounds import (
    build_chaos_soup_grid,
    build_long_gol_mp4,
    build_patchable_gol_mp4,
    build_random_grid,
    build_uninit_dpb_probe_mp4,
    patch_mp4_seed_bytes,
    read_compact_grid,
    step_grid_python,
)
from h264_llm.supersingular_primes import (
    EXPECTED_SUPERSINGULAR,
    H_PX,
    W_PX,
    build_supersingular_primes_mp4,
    ocr_supersingular_ribbon,
)


def _decode_mp4_last_y(mp4_path: str, width: int, height: int) -> tuple[int, bytes]:
    """Stream-decode MP4 via FFmpeg keeping only frame count and final Y plane."""
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "warning",
            "-i",
            mp4_path,
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "1/100000",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    y_sz = width * height
    frame_sz = y_sz * 3 // 2
    count = 0
    last_y = b""
    while True:
        buf = proc.stdout.read(frame_sz)
        if not buf:
            break
        last_y = buf[:y_sz]
        count += 1
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    assert rc == 0, f"ffmpeg failed: {stderr_out}"
    assert not stderr_out.strip(), f"ffmpeg emitted warnings:\n{stderr_out}"
    return count, last_y


def test_workaround1_long_chaos_soup() -> None:
    """Workaround 1: 120-gen slice (full 550-gen in build script) matches Python + FFmpeg bit-for-bit."""
    out_mp4 = "/tmp/test_gol_long_120.mp4"
    gol = build_long_gol_mp4(out_mp4, generations=120, seed=13, sim_enabled=True)
    ref = build_chaos_soup_grid(GRID_N, seed=13)
    for _ in range(120):
        ref = step_life_python(ref)
    assert read_vm_grid(bytes(gol.vm.st_y)) == ref, "VM state mismatch on 120-gen chaos soup"

    count, last_y = _decode_mp4_last_y(out_mp4, 2048, 512)
    assert count == len(gol.vm.frames)
    assert last_y == bytes(gol.vm.st_y), "FFmpeg final frame mismatch on Workaround 1"
    print(f"Workaround 1 PASSED: 120-gen chaos soup ({count} frames) bit-exact in FFmpeg!")


def test_workaround2_byte_patchable_seeds() -> None:
    """Workaround 2: Patching LT7 seed bytes directly yields bit-exact FFmpeg execution with 0 warnings."""
    tpl_mp4 = "/tmp/test_gol_patchable.mp4"
    tpl_map = "/tmp/test_gol_patch_map.json"
    comp, pmap = build_patchable_gol_mp4(tpl_mp4, tpl_map, generations=12, compact=True)
    raw_tpl = open(tpl_mp4, "rb").read()

    for seed in (5, 42, 101):
        new_grid = build_random_grid(24, seed=seed)
        patched = patch_mp4_seed_bytes(raw_tpl, pmap, new_grid)
        assert len(patched) == len(raw_tpl), "Patched byte length shifted!"
        p_path = f"/tmp/test_gol_patched_{seed}.mp4"
        open(p_path, "wb").write(patched)

        w, h = int(pmap["width"]), int(pmap["height"])
        count, last_y = _decode_mp4_last_y(p_path, w, h)
        assert count == len(comp.vm.frames)
        ff_grid = read_compact_grid(comp, last_y)

        exp = [r[:] for r in new_grid]
        for _ in range(12):
            exp = step_grid_python(exp)
        assert ff_grid == exp, f"Patched seed={seed} FFmpeg output mismatch after 12 generations!"

    with open(tpl_map, "r") as f:
        loaded_map = json.load(f)
    assert len(loaded_map["disp_mb_offsets"]) == 144
    print("Workaround 2 PASSED: 3 distinct patched MP4 seeds decoded bit-exact in FFmpeg!")


def test_workaround3_uninit_dpb_probe() -> None:
    """Workaround 3: Non-IDR uninitialized-DPB probe triggers reference-missing concealment instead of VRAM leaks."""
    probe_mp4 = "/tmp/test_uninit_dpb_probe.mp4"
    build_uninit_dpb_probe_mp4(probe_mp4)
    res = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", probe_mp4, "-fps_mode", "passthrough", "-enc_time_base", "1/100000", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
    )
    stderr_txt = res.stderr.decode("utf-8", errors="replace")
    assert "Missing reference picture" in stderr_txt
    assert len(res.stdout) == 0, "Expected modern decoder to refuse unanchored B-frames"
    print("Workaround 3 PASSED: FFmpeg rejected/concealed unwritten DPB references safely!")


def test_supersingular_primes_mp4() -> None:
    """Supersingular Primes MP4: Computes [2..71] inside B-frames and matches FFmpeg + OCR bit-exact."""
    out_mp4 = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "output",
        "supersingular_primes_h264.mp4",
    )
    if not os.path.exists(out_mp4):
        eng, found = build_supersingular_primes_mp4(out_mp4, max_n=73, sim_enabled=True)
        assert found == EXPECTED_SUPERSINGULAR
        expected_frames = len(eng.vm.frames)
        expected_last_y = bytes(eng.vm.st_y)
    else:
        eng, found = build_supersingular_primes_mp4("/tmp/test_ss_check.mp4", max_n=73, sim_enabled=True)
        assert found == EXPECTED_SUPERSINGULAR
        expected_frames = len(eng.vm.frames)
        expected_last_y = bytes(eng.vm.st_y)

    count, last_y = _decode_mp4_last_y(out_mp4, W_PX, H_PX)
    assert count == expected_frames
    assert last_y == expected_last_y, "Supersingular Primes FFmpeg final frame mismatch!"

    ocr = ocr_supersingular_ribbon(last_y)
    assert ocr == "2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 41, 47, 59, 71", f"OCR mismatch: {ocr}"
    print(f"Supersingular Primes PASSED: {expected_frames} frames decoded bit-exact -> {ocr}")


if __name__ == "__main__":
    test_workaround1_long_chaos_soup()
    test_workaround2_byte_patchable_seeds()
    test_workaround3_uninit_dpb_probe()
    test_supersingular_primes_mp4()
