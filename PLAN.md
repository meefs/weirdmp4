# H.264 Codec LLM Implementation Plan

This project implements an autoregressive transformer (`stories260K`) whose entire forward pass, KV cache, argmax sampling, token embedding lookup, and bitmap text rendering execute inside a standard H.264 Main Profile video stream (`yuv420p`, `2048x512`). Every B-frame has zero DCT residuals (`cbp = 0`), deblocking disabled (`disable_deblocking_filter_idc = 1`), and integer-pel motion vectors, so any compliant H.264 decoder executes the neural network bit-for-bit deterministically.

## 1. H.264 Decoder as a SIMD Machine

The H.264 Decoded Picture Buffer (`max_num_ref_frames = 9`) maps directly to read-only memory and read-write working memory:

- **ROM (`LT0..LT7`, 8 Long-Term Reference I-frames).** Encoded losslessly with `I_PCM` macroblocks (`mb_type = 25` in I-slices) and pinned permanently via `long_term_reference_flag = 1` (IDR) and `MMCO=4` / `MMCO=6` (`long_term_frame_idx = 1..7`). Holds quantized weights (`[-63, +63]` as positive/negative binary bit-planes), identity transpose masks, bitmap font glyphs, RoPE tables, and initial prompt token selector.
- **RAM (`ST`, 1 Short-Term Reference B-frame slot).** Every compute frame is a reference B-frame (`nal_ref_idc = 2`, `slice_type = 6`, `weighted_bipred_idc = 1`, `entropy_coding_mode_flag = 0` CAVLC). Skipped macroblocks (`B_Skip`) and identity copies preserve unchanged RAM (text canvas, KV cache, residual stream). Coded `16x16` macroblocks read `16x16` patches from `ST` or `LT0..LT7` at integer-pel motion vectors and apply H.264 explicit weighted prediction clipped to `[0, 255]`.
- **Visual Glitch and Text Layout (`2048x512` = `128x32` macroblocks).**
  - Top-left (`mbx = 1..80, mby = 1..8`, `1280x128` pixels): black text canvas (`U=128, V=128`) where predicted tokens render in white `8x16` monospace font.
  - Right and lower bands: activation workspace, 5-layer KV cache columns (`mbx = 85..124`), scratch reduction buffers, and logits buffer, tinted orange/red via `chroma_offset` (`U=50, V=115`).

## 2. Exact Arithmetic Primitives in H.264

Standard H.264 weighted prediction (`denom = d` in `0..7`) computes:

- **Single-list (`B_L0` / `B_L1`):** `clip8(p * w + o)` when `d = 0`, or `clip8(((p * w + 2^(d-1)) >> d) + o)` when `d >= 1`.
- **Bi-list (`B_Bi`):** `clip8(((p0 * w0 + p1 * w1 + 2^d) >> (d+1)) + ((o0 + o1 + 1) >> 1))`.

Using these exact equations, we build the full arithmetic instruction set:

1. **Dual-rail signed values.** Every signed activation `x in [-127, 127]` is stored as `(x_pos, x_neg)` where `x_pos = max(0, x)` and `x_neg = max(0, -x)` in `[0, 127]`.
2. **Exact base-64 2-limb addition (`a + b`).** `lo in [0, 63]`, `hi in [0, 255]` (`14`-bit unsigned range up to `16,383`). Carry detection uses 3 `d=0` clip ops (`excess = clip8(s0 - 63)`, `not_c = clip8(1 - excess)`, `c = clip8(1 - not_c)`), followed by `lo = clip8(s0 - 64*c)` via `B_Bi(d=0, w0=2, w1=-128)`. This prevents the precision loss of naive `>> 1` tree averaging across 64- and 172-element dot products.
3. **Static bit-serial matmul (`W @ x`).** Weights quantized to `[-63, 63]` are stored in `LT` as 6 positive and 6 negative binary masks (`0` = active, `255` = masked). Masking `x` by a weight bit takes 1 frame (`clip8(x - 2*mask)`). Reduction uses base-64 2-limb trees along `X` followed by a `16x16`-only column-to-row transpose (`6` broadcast frames + identity mask + `6` vertical sum frames). Bit-planes combine cleanly with `(1, 2, 4, 8, 16, 32)` weights and scale down via `d in {5, 6, 7}`.
4. **Bit-serial runtime multiply (`a * b`).** Decomposes `a in [0, 127]` into 7 binary bits using iterative threshold subtraction (`rem -= thresh * bit`), then masks and Horner-accumulates `b` in base-64 (`14`-bit exact product). Used for `x^2` in RMSNorm, `x * inv_rms`, `Q @ K^T`, `probs @ V`, and `silu(h1) * h3`.
5. **Piecewise-linear ReLU basis (`1/sqrt(s)`, `exp(x)`, `silu(x)`, `1/sum`).** Evaluates `M` knots `ReLU(x - t_k) = clip8(x - t_k)` in parallel inside a single B-frame using multiple `ref_idx` entries pointing to `ST` with distinct offsets `o = -t_k`, then combines weighted slopes.
6. **Argmax, one-hot lookup, KV append, and font rendering.** Tournament max tree (`max(a,b) = b + clip8(a - b)`) finds `M = max(logits)`, derives a one-hot mask (`clip8(127 - 127*(M - logit_i))`, breaking ties cleanly), masks and reduces `W_embed` for the next token's input vector and `Font_Glyphs` for rendering onto the display canvas, and appends `(K, V)` into slot `pos` of the KV cache.

## 3. Target Architecture (`stories260K`)

- `dim = 64`, `hidden_dim = 172`, `n_layers = 5`, `n_heads = 8`, `n_kv_heads = 4`, `head_dim = 8`, `vocab_size = 512`, `max_seq_len = 512`, `shared_weights = True`.
- Fixed quantization scales verified to reproduce the float32 greedy story `"Once upon a time, there was a little girl named Lily. She loved to play with her toys"`: `qmax_w = 63` (6-bit signed magnitude), `S_X = 12.0`, `S_XB = 24.0`, `S_QKV = 16.0`, `S_ATT = 24.0`, `S_HB = 16.0`.

## 4. Module Breakdown and Verification Gates

1. `h264_llm/h264_bitstream.py` and `h264_llm/mp4_muxer.py`: SPS/PPS, `I_PCM` IDR/non-IDR long-term frames, CAVLC B-slice macroblocks with exact H.264 spatial MV prediction and `B_Skip` neighbor safety, ISO BMFF VFR MP4 writer. Gate: `ffprobe` validates stream and `ffmpeg` decodes `I_PCM` + `B_L0`/`B_Bi`/`B_Skip` test frames with 0-byte error.
2. `h264_llm/h264_vm.py`: Exact H.264 DPB simulator and frame compiler. Gate: every emitted B-frame matches `ffmpeg -fps_mode passthrough` decoded YUV pixels byte-for-byte.
3. `h264_llm/quant_ops.py`: Compiler passes for dual-rail arithmetic, base-64 tree reduction, transpose, static matmul, bit-serial multiply, PWL nonlinearities, RMSNorm, RoPE, GQA softmax attention, SwiGLU, argmax, and font rendering. Gate: runs `stories260K` inside the H.264 VM and matches expected tokens.
4. `h264_llm/compile_model.py`: Compiles `stories260K.bin` + `tok512.bin` into `output/stories260k_h264.mp4` (~1000 FPS raw VFR MP4) and `output/stories260k_preview.mp4` (CFR playback MP4). Gate: full decode via `ffmpeg` produces the exact expected story frames and zero decoder errors/warnings.
