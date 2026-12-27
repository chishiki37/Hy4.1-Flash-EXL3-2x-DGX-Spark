# Quantization: abliterated Hy4.1 Flash → EXL3 4.0 bpw

This documents how the test checkpoint in the [matched TP2 comparison](README.md) was produced, so the quant can be reproduced and audited independently of the serving run. Raw verification manifest: [`quantization-verified.json`](quantization-verified.json).

## Provenance

| Stage | Artifact |
|---|---|
| Base model | `tencent/Hy4.1-flash` architecture (`hy_v4_flash` / HYV4Flash, 220B-class MoE) |
| Abliterated BF16 source | [`mazinb/Hy4.1-flash-Abliterated`](https://huggingface.co/mazinb/Hy4.1-flash-Abliterated) @ `423ba68b157413317a3650da001a8b1c62129c09` — 132 shards, 440.5 GB, includes `realignment-edit.npz` |
| Quant target spec | [`Xylolabs/Hy4.1-flash-EXL3-4.0bpw`](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw/tree/64ce14a20b3bf5836e819db0b2cc232310eef619) `quantization_config.json` |
| Published EXL3 output | [`vikassridhar/Hy4.1-flash-Abliterated-EXL3-4.0bpw`](https://huggingface.co/vikassridhar/Hy4.1-flash-Abliterated-EXL3-4.0bpw) @ `b3b59bce0ad0937061dbe0fd80681429b8920e30` (25 files, 115.5 GB) |

The ablation is a Lucid-style directional edit with a saved realignment edit (`realignment-edit.npz`). The BF16 source was deleted after the EXL3 output passed verification; the edit file is preserved inside the output directory.

## Conversion recipe

Tool: [ExLlamaV3](https://github.com/turboderp-org/exllamav3) @ `a7c9ade2940f58281d77a556699ccb3c1bfe8454`, converter **1.7.6** (the Xylolabs reference was produced with 1.7.5).

```bash
# Inside an ARM64 CUDA 13 / sm_121a development container (tested: vllm-dsv41:ours-a5),
# sources mounted read-only, output on local NVMe. TORCH_CUDA_ARCH_LIST=12.1a, EXL3_MOE_DP4A=0.
python3 /ex/convert.py \
  -i /source \                 # mazinb/Hy4.1-flash-Abliterated (BF16)
  -w /out/.job/work \          # resumable work/checkpoint dir
  -o /out \                    # Hy4.1-flash-Abliterated-EXL3-4.0bpw
  -b 4 -hq 1 \                 # 4-bit base, high-quality rounding
  -hb 6 -vb 6 \                # 6-bit head and vision
  -ngb 4 \                     # 4-bit Engram n-gram tables
  -cr 283 -cc 2048 \           # calibration: 283 windows x 2048 tokens
  -cb mul1 \                   # codebook mul1
  --out_scales auto \
  -d 0 -ss 8192
```

Container limits used: `--gpus all --network none --memory=94g --memory-swap=94g --shm-size=1g`, `OMP_NUM_THREADS=6`. The Engram n-gram quantization is the memory peak; see the recovery appendix.

## Target-spec match

Every field below matches the Xylolabs reference except the converter version. All **63,407** explicitly bit-rated entries in the reference allocation matched with **zero mismatches**; ExLlamaV3 computed **4.07135 bpw** excluding the head (rounds to 4.07).

| Field | Reference (Xylolabs) | Abliterated output |
|---|---|---|
| `quant_method` | exl3 | exl3 |
| `bits` | 4.07 | 4.07 |
| `head_bits` | 6 | 6 |
| `vision_bits` | 6 | 6 |
| `codebook` | mul1 | mul1 |
| `out_scales` | auto | auto |
| calibration | 283 × 2048 | 283 × 2048 |
| converter `version` | 1.7.5 | 1.7.6 |

## Output and verification

- **11 model shards** + separate `ngram_embedding.safetensors` (33,000,337,152 bytes); 12 safetensors total.
- Indexed tensors: **255,577** / total keys **255,597**. The output index carries **223 DFly entries** absent from the reference index; the serving run did **not** instantiate DFly/MTP (see comparison README).
- Weight bytes: **115,383,246,676**; all top-level files: **115,497,051,797** per node.
- Structural checks passed: index, tensor extents, `quantization_config.json`, `config.json`, tokenizer, chat template.
- CUDA generation smoke returned exactly **`Paris`** for the capital-of-France probe.
- `realignment-edit.npz` SHA-256: `ecad1200785f92bbc8856a87ae1b188c8b4b7540174fdd36705f191414f7f923` (identical to source).
- Local model index SHA-256 (index only, not a weight digest): `ae7eb8edce32424a532cce118d224706b7fce8113cc71c72ed152dcc2bd04394`.

**Not tested:** long-context serving and realignment efficacy. The throughput comparison is a speed measurement, not a quality or refusal evaluation.

## Appendix: conversion failures and recovery

These are process notes, not part of the recipe above.

1. **Engram OOM (exit 137).** The first conversion was SIGKILLed at ~78 min while quantizing the Engram n-gram tables at 76.8% (row 506,724,352 / 660,006,416). Kernel logs confirmed the container exceeded its 94 GiB memory cgroup. Resumed from `.job/work/ckpt`, preserving the completed 76.8%; resumption released the accumulated memory, so the original cap was retained.
2. **Host reboot.** A reboot of `edgexpert-9105` at 08:58 local interrupted the decoder quantization at layer 28 of 42. Recovered via a checkpoint-resume service; the completed Engram table was reused without recomputation.
3. **Completion.** Final shard assembly + structural verification + CUDA generation smoke passed at 11:29 UTC+7. `verified.json` is written only after the generation smoke passes.
