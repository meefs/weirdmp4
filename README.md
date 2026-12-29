# weirdmp4: Running an LLM and Game of Life inside H.264 video

This repository compiles [Andrej Karpathy's](https://github.com/karpathy) [`stories260K`](https://github.com/karpathy/llama2.c) transformer and Conway's Game of Life into standard H.264 Main Profile MP4 files. Every calculation executes inside an unmodified H.264 video decoder with zero residual DCT data and zero shaders.

![Animated stories260K running inside H.264 MP4](docs/assets/stories260k_hero.gif)

Open the live [GitHub Pages interactive explainer](https://meefs.github.io/weirdmp4/) or [docs/index.html](docs/index.html) for playable previews, an interactive 11-frame Game of Life stepper, a pixel-predictor slider lab, and a hoverable macroblock memory map. Download the untouched self-executing MP4 bitstreams from [GitHub Releases v0.1.0](https://github.com/meefs/weirdmp4/releases/tag/v0.1.0).

## For curious readers

If you saw [`@divagr1925`'s original X post](https://x.com/divagr1925/status/2137576973618872464) sharing [`short_full.mp4`](https://drive.google.com/file/d/13EBXYiG-dGbyuwFpEryS0Y3hoJf9LwYi/view), an AI model writing a story inside an MP4 video while bright orange pixel glitches flashed across the screen, it looks like a trick. No hidden JavaScript, shader, or Python script ran alongside that video. The video player itself executed the neural network just by decoding the picture frames.

![Still frame from @divagr1925's short_full.mp4](docs/assets/short_full_still.png)

### What pixel prediction means

In normal video, frame 101 looks almost identical to frame 100. Storing millions of brand-new dots for every single frame would waste huge amounts of disk space. Instead, an H.264 video tells your player to grab a square of pixels from an earlier frame, slide it sideways or up and down, adjust its brightness, blend it with another frame, and patch up small leftover details.

This project throws away all camera footage and all cleanup patches, then feeds each finished frame back in as the input for the next frame. Sliding pixel squares across the screen becomes wiring that moves numbers between memory slots. Scaling and blending brightness becomes multiplication and addition. Clamping brightness so values never drop below 0 or climb above 255 becomes branching logic.

### Why the pixels look glitched

In the language model video, the top-left rectangle is a clean black screen where predicted words appear in white monospace letters. Everything outside that box is live working memory. Bright orange bars are active math registers, lookup tables, and running calculations. In the top-right corner, striped columns grow downward by one pixel row per word. That stripe is the model's short-term memory, its KV cache, storing what it has already read and written.

### What Conway's Game of Life adds

Generating one word of `stories260K` takes 15,837 H.264 frames, which flashes by too fast for a human to trace step by step. To show pixel-prediction computing at human scale, this repository also compiles Conway's Game of Life into the same H.264 format. It runs a 48 by 48 cell universe containing a Gosper glider gun and two oscillators in just 11 B-frames per generation. Cyan cells on the left show the living grid, while orange panels on the right display live neighbor counts and rule thresholds.

### Game of Life variation workarounds

Playing one unchanged `.mp4` twice produces identical output because H.264 prediction math is deterministic. [h264_llm/gol_workarounds.py](h264_llm/gol_workarounds.py) implements and tests three ways to make an MP4 run longer or accept new starting seeds:

1. **Long non-repeating chaos soup.** Seed `13` on a `48x48` toroidal grid evolves without repeating for 617 generations before hitting period 2. Compiling 550 generations into `game_of_life_long_h264.mp4` yields 6,058 frames that stay fresh through an entire playback.
2. **Deterministic byte-patchable `LT7` seed.** Encoding `LT7` seed pixels as `0x10` and `0x11` in state memory and `0x04` and `0xFE` in the display panel eliminates `0x00` through `0x03` bytes so `rbsp_to_nal` never inserts `0x03` emulation-prevention bytes. File byte offsets stay frozen across every possible starting pattern, and one initialization B-frame subtracts `16` and `4` before generation 0. You can edit and play live patched `.mp4` streams right inside the browser on [docs/index.html](docs/index.html) using [docs/assets/gol_patchable_web.mp4](docs/assets/gol_patchable_web.mp4) and [docs/assets/gol_patch_map.json](docs/assets/gol_patch_map.json).
3. **Uninitialized DPB memory probe.** Omitting the `IDR` keyframe and pointing B-frames at unwritten DPB slots in `gol_uninit_probe.mp4` triggers `reference picture missing during reorder` and `Missing reference picture, default is 0` in FFmpeg, confirming modern decoders refuse stale heap reads rather than leaking random seeds.

### Supersingular primes sieve

[h264_llm/supersingular_primes.py](h264_llm/supersingular_primes.py) computes all 15 supersingular primes, `2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 41, 47, 59, 71`, dividing the order of the Monster group directly inside 11,960 H.264 B-frames for candidates `n = 2..73`. Every iteration runs the same loop-invariant subroutine in pixel memory: 6-step parallel binary division for `n mod 2..16`, trial division primality over `2, 3, 5, 7`, Ogg's Riemann-Hurwitz modular-curve genus test over 90 parallel reduced quadratic-form lanes summed by a 7-frame binary adder tree, and data-oblivious output gating by pixel equality against the prime counter `C`.

![Final frame of H.264 Supersingular Primes sieve](docs/assets/primes_final.png)

### What happens on X, YouTube, or Discord

Social platforms always re-encode uploaded videos for streaming. That creates a two-step outcome:

1. The platform's ingest server decodes your MP4 once. During that decode, the server itself executes the weird machine and renders both the story text and the orange compute patterns onto internal frames.
2. The platform's transcoder re-compresses those rendered frames into a new lossy movie with fresh keyframes, smoothing filters, and constant 30 fps frame dropping. The video still looks similar to human eyes, but the executable math engine vanishes.

Even high-quality `libx264` re-encoding at CRF 16, which is much gentler than social media compression, corrupts the 1 by 1 pixel registers. Comparing the final frame of our raw `stories260k_h264.mp4` against our CRF 16 preview `stories260k_preview.mp4`, 46.9% of `X_POS` residual pixels, 30 of 64 pixels, and 30.8% of `KV_CACHE` pixels, 2,953 of 9,600 pixels, suffer up to 5-LSB rounding drift. To let someone run the video locally on their own decoder, share the raw MP4 untouched.

## Technical architecture

### H.264 DPB virtual machine

The compiler emits H.264 Main Profile Level 5.1 streams in `yuv420p` at `2048x512`, or `128x32` macroblocks, with `max_num_ref_frames = 9`:

- **Read-only memory, `LT0` through `LT7`.** Eight lossless `I_PCM` keyframes are pinned permanently as long-term references using `long_term_reference_flag = 1` on the IDR frame and `MMCO=4` and `MMCO=6` on subsequent frames.
- **Working memory, `ST`.** One short-term reference slot acts as read-write RAM updated by CAVLC reference B-frames, with `nal_ref_idc = 2` and `slice_type = 6`. Every compute B-frame sets `cbp = 0`, `disable_deblocking_filter_idc = 1`, `weighted_bipred_idc = 1`, and integer-pel motion vectors. Unchanged macroblocks emit `B_Skip` with neighbor guards in [h264_llm/h264_bitstream.py](h264_llm/h264_bitstream.py) to prevent spatial motion-vector prediction leaks.

### Weighted-prediction instruction set

Standard H.264 explicit weighted prediction evaluates `clip8(p * w + o)` when `denom = 0`, `clip8(((p * w + 2^(d-1)) >> d) + o)` for single-list `B_L0` and `B_L1` when `d >= 1`, and `clip8(((p0 * w0 + p1 * w1 + 2^d) >> (d+1)) + ((o0 + o1 + 1) >> 1))` for bi-list `B_Bi`. Using these exact operations, [h264_llm/quant_ops.py](h264_llm/quant_ops.py) implements:

- Dual-rail signed activations in `[0, 127]` stored as separate positive and negative luma vectors.
- Base-64 3-limb addition across an 18-bit unsigned range with exact carry detection via `d = 0` clamping.
- Static 6-bit matrix multiplies using positive and negative binary weight bit-planes in `LT1` through `LT5` for transformer layers and `LT6` for `lm_head`, reduced with base-64 trees and `16x16` block transposes.
- Bit-serial runtime 14-bit multiplication for RMSNorm squaring, `Q @ K^T`, `probs @ V`, and SwiGLU.
- Lookup tables in `LT0` for inverse square root, `exp`, reciprocal sum, and SiLU.
- Tournament max argmax, one-hot embedding lookup, 5-layer KV-cache append, and `16x32` monospace text rendering onto the top-left canvas.

### Compiled programs

- **`stories260K` transformer.** Configured in [h264_llm/weights_loader.py](h264_llm/weights_loader.py) with `dim = 64`, `hidden_dim = 172`, `n_layers = 5`, `n_heads = 8`, `n_kv_heads = 4`, `head_size = 8`, `vocab_size = 512`, `seq_len = 512`, 6-bit weights in `[-63, 63]`, and activation scales `S_X = 14.0`, `S_XB = 28.0`, `S_QKV = 16.0`, `S_ATT = 28.0`, `S_HB = 16.0`, and `S_LOGIT = 8.0`. Compiling 15 tokens emits 8 ROM frames plus 15,837 compute B-frames per token, for 237,563 total frames.
- **Conway's Game of Life.** Implemented in [h264_llm/game_of_life.py](h264_llm/game_of_life.py) on a `48x48` grid of `8x8`-pixel cells. Each generation averages 8 shifted grid copies in 4 B-frames to compute the exact neighbor count `S`, forms `V = 2*S + G`, and isolates `V` in `{5, 6, 7}` via `d = 0` clamp thresholds in 11 B-frames per generation, producing 888 total frames for 80 generations.

## Repository map

| File | Role |
| --- | --- |
| [h264_llm/h264_bitstream.py](h264_llm/h264_bitstream.py) | H.264 Main Profile SPS, PPS, `I_PCM` long-term reference encoder, and CAVLC B-slice encoder with `B_Skip` neighbor safety |
| [h264_llm/mp4_muxer.py](h264_llm/mp4_muxer.py) | Pure-Python ISO BMFF variable-frame-rate MP4 muxer with `avcC`, `stts`, `stss`, `stsc`, `stsz`, and `co64` |
| [h264_llm/h264_vm.py](h264_llm/h264_vm.py) | Bit-exact H.264 DPB simulator tracking `LT0` through `LT7` and `ST` |
| [h264_llm/weights_loader.py](h264_llm/weights_loader.py) | Loads `weights/stories260K.bin` and `weights/tok512.bin`, quantizes 6-bit weights, and builds the `16x32` ASCII font |
| [h264_llm/quant_ops.py](h264_llm/quant_ops.py) | Compiles neural primitives, quantized transformer layers, argmax, KV-cache updates, and text rendering into B-frames |
| [h264_llm/compile_model.py](h264_llm/compile_model.py) | CLI compiler for `stories260K` producing `output/stories260k_h264.mp4` and `output/stories260k_preview.mp4` |
| [h264_llm/game_of_life.py](h264_llm/game_of_life.py) | CLI compiler for the 11-frame-per-generation Game of Life producing `output/game_of_life_h264.mp4` and `output/game_of_life_preview.mp4` |
| [h264_llm/gol_workarounds.py](h264_llm/gol_workarounds.py) | Implements long chaos soups, deterministic byte-patchable `.mp4` seeds, and uninitialized DPB probes |
| [h264_llm/supersingular_primes.py](h264_llm/supersingular_primes.py) | Compiles the Ogg genus-zero supersingular primes sieve `[2..71]` into H.264 B-frames |
| [tests/test_h264_ffmpeg.py](tests/test_h264_ffmpeg.py) | Verifies `I_PCM`, `B_L0`, `B_L1`, `B_Bi`, `B_Skip`, and chroma offsets byte-for-byte against FFmpeg |
| [tests/test_quant_ops_ffmpeg.py](tests/test_quant_ops_ffmpeg.py) | Verifies RMSNorm, fused QKV matmul, and full token 0 generation byte-for-byte against FFmpeg |
| [tests/test_gol_ffmpeg.py](tests/test_gol_ffmpeg.py) | Verifies 25 generations of the Game of Life weird machine against Python reference state and FFmpeg |
| [tests/test_workarounds_and_primes.py](tests/test_workarounds_and_primes.py) | Verifies all three Game of Life workarounds and the Supersingular Primes MP4 bit-for-bit against FFmpeg and OCR |
| [weights/stories260K.bin](weights/stories260K.bin) | Pre-trained `stories260K` model weights |
| [weights/tok512.bin](weights/tok512.bin) | 512-token vocabulary file |
| [docs/index.html](docs/index.html) | Interactive GitHub Pages explainer and live demos |

## CLI reproduction guide

Run all commands from the repository root directory with Python 3 and `ffmpeg` available on `PATH`.

Run the four FFmpeg verification tests:

```bash
python3 tests/test_h264_ffmpeg.py
python3 tests/test_quant_ops_ffmpeg.py
python3 tests/test_gol_ffmpeg.py
python3 tests/test_workarounds_and_primes.py
```

Compile 15 tokens of `stories260K` with live VM verification and transcode the 30 fps preview:

```bash
python3 h264_llm/compile_model.py --tokens 15 --sim
```

Pass `--no-preview` to skip generating `output/stories260k_preview.mp4`, or omit `--sim` to skip per-frame simulation during compilation.

Compile 80 generations of Conway's Game of Life:

```bash
python3 h264_llm/game_of_life.py --generations 80
```

Verify any raw compute MP4 directly in FFmpeg with zero decoder warnings:

```bash
ffmpeg -v warning -i output/game_of_life_h264.mp4 -fps_mode passthrough -f null -
```

To host the explainer on GitHub Pages, set your repository Pages source to the `docs` directory on your default branch. The empty [docs/.nojekyll](docs/.nojekyll) file lets GitHub serve [docs/index.html](docs/index.html) and `docs/assets/` directly without Jekyll processing.

## License

Released under the [MIT License](LICENSE).
