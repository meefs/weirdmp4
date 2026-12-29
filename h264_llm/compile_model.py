"""Compile stories260K weights into a self-executing H.264 Main Profile MP4."""

import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h264_llm.mp4_muxer import write_mp4
from h264_llm.quant_ops import H264Compiler, SCALAR_CURSOR, TOK_ONEHOT, W_PX
from h264_llm.weights_loader import load_model


def make_preview(raw_mp4: str, preview_mp4: str, speed_scale: float = 0.20) -> None:
    """Transcode VFR compute stream into a snappy 30fps CFR preview MP4."""
    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-i", raw_mp4,
        "-vf", f"setpts={speed_scale}*PTS,fps=30,format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-movflags", "+faststart",
        preview_mp4,
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile stories260K into H.264 MP4.")
    parser.add_argument("--tokens", type=int, default=15, help="Number of autoregressive tokens to emit.")
    parser.add_argument("--sim", action="store_true", help="Simulate DPB state per frame while compiling.")
    parser.add_argument("--weights-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights"))
    parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output"))
    parser.add_argument("--no-preview", action="store_true", help="Skip generating CFR preview MP4.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_mp4 = os.path.join(args.out_dir, "stories260k_h264.mp4")
    preview_mp4 = os.path.join(args.out_dir, "stories260k_preview.mp4")

    t_start = time.time()
    model = load_model(args.weights_dir)
    compiler = H264Compiler(model, sim_enabled=args.sim)

    generated = []
    for pos in range(args.tokens):
        t0 = time.time()
        compiler.step_token(pos=pos, hold_duration=30000)
        if args.sim:
            vm = compiler.vm
            oh = [vm.st_y[TOK_ONEHOT[1] * 16 * W_PX + TOK_ONEHOT[0] * 16 + i] for i in range(512)]
            winners = [i for i, v in enumerate(oh) if v == 1]
            cur = vm.st_y[SCALAR_CURSOR[1] * 16 * W_PX + SCALAR_CURSOR[0] * 16]
            tok_str = model.vocab[winners[0]] if len(winners) == 1 else f"<ERR:{winners}>"
            generated.append(tok_str)
            print(
                f"[pos={pos:2d}] token={winners[0] if winners else -1:3d} {tok_str!r:10s} "
                f"cursor={cur:3d} total_frames={len(vm.frames):6d} ({time.time() - t0:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"[pos={pos:2d}] emitted total_frames={len(compiler.vm.frames):6d} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    write_mp4(raw_mp4, compiler.vm.sps, compiler.vm.pps, compiler.vm.frames, compiler.vm.durations)
    sz_mb = os.path.getsize(raw_mp4) / (1024 * 1024)
    print(f"Wrote {raw_mp4} ({sz_mb:.2f} MB, {len(compiler.vm.frames)} frames) in {time.time() - t_start:.1f}s")
    if generated:
        print(f"Generated story: {''.join(generated)!r}")

    if not args.no_preview:
        make_preview(raw_mp4, preview_mp4)
        psz_mb = os.path.getsize(preview_mp4) / (1024 * 1024)
        print(f"Wrote CFR preview {preview_mp4} ({psz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
