# candle-audio-rs

A Rust engine for running LFM2 Audio, Moshi and other advanced voice models.

Native Rust speech-to-speech: a faithful [candle](https://github.com/huggingface/candle)
port of Liquid AI's **LFM2.5-Audio** — the full model, processor, and realtime
conversation machinery — plus the custom conv kernels it needs. No Python, no ONNX
runtime, no browser: threads, tensors, and a microphone.

As far as we know this is the first native Rust implementation of an interleaved
text+audio conversational model with a persistent cross-turn KV cache.

## Crates

| Crate | What it is |
|---|---|
| [`liquid-audio`](crates/liquid-audio) | LFM2.5-Audio on candle: mel frontend → Conformer encoder → LFM2 hybrid backbone (short-conv + GQA) → text head + Depthformer → Mimi / LFM2 detokenizer audio out. Includes the chat/turn state machine, interleaved + sequential (ASR/TTS) generation, realtime voice engines, and an in-process voice runtime (VAD, barge-in, audio rings). |
| [`candle-flashfftconv`](crates/candle-flashfftconv) | Depthwise causal conv1d kernels (Metal + CPU) with streaming state — the LFM2 short-conv path, supporting single-step decode, full prefill, and multi-token continuation chunks. |

## Highlights

- **Faithful port, proven numerically.** Written line-for-line against the Python
  reference and validated by golden-file parity tests (token-exact greedy generation,
  mel/conformer/backbone/depthformer numerics). See `crates/liquid-audio/PARITY.md`.
- **Persistent cross-turn KV cache.** Each turn forwards only the context suffix the
  cache hasn't seen — per-turn latency stays flat instead of growing with conversation
  length. Continuation is equivalence-tested against full re-prefill (bit-exact suffix
  embedding construction; chunked-vs-full forward within bf16 noise; first greedy text
  run token-identical).
- **The model's files are the source of truth.** Interleave schedule, codebooks, and
  backbone hyperparameters flow from `config.json`; generation-control token ids
  (`<|im_end|>`, `<|text_end|>`, `<|audio_start|>`) resolve by name from the snapshot's
  tokenizer; and `ChatState`'s turn format is verified at load against the snapshot's
  own `chat_template.jinja` (rendered via minijinja) — template drift fails the load
  rather than prompting the model off-distribution.
- **Streaming audio out.** Mimi's streaming decoder carries codec state across frames
  for gapless real-time playback (the reference demos decode only at end-of-turn).
- **Conversation-as-context.** The model's own generated text and audio tokens are
  committed back into the conversation unconditionally — a reply interrupted by
  barge-in is still a prior thought, so context never depends on I/O timing.
- **bf16 on Apple Metal** (the deployed numerics) and bf16 CPU via an in-tree NEON
  BFMMLA matmul kernel.

## Quickstart

```bash
# Two-turn spoken conversation against a local LFM2.5-Audio snapshot (Metal):
cd crates/liquid-audio
LFM_DEVICE=metal cargo run --release --features metal --example chat_multiturn

# Live microphone chat:
LFM_DEVICE=metal cargo run --release --features metal,audio-io --example mic_chat
```

Model weights: download the `LiquidAI/LFM2.5-Audio-1.5B` snapshot from Hugging Face
(the loader takes a local snapshot directory; nothing is fetched at run time).

## Parity goldens

Most golden reference files ship in `crates/liquid-audio/parity/golden/`. Two large
ones (`subsampling_schemes_refs.safetensors`, `batched_logits_refs.safetensors`) are
excluded from the repo; regenerate them against the Python reference with the
matching `parity/dump_*.py` scripts (see `parity/GOLDENS.md`).

## Provenance & licensing

The Rust code in this repository is licensed under [LICENSE](LICENSE). It is a port
of Liquid AI's `liquid-audio` Python package, whose source is distributed under the
LFM Open License v1.0 — see [NOTICE](NOTICE). Model weights remain governed by
Liquid AI's model licensing.

## Status

Extracted from a working desktop voice application; the realtime engines and voice
runtime run in production there. APIs are not yet stable. Issues and comparisons
against the Python/transformers-js references are welcome.
