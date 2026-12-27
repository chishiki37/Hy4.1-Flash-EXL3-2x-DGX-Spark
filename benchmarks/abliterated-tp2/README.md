# Hy4.1 Flash EXL3: matched TP2 comparison without DFly

On two NVIDIA GB10 nodes, the abliterated quant delivered **24.92 tokens/s for one request** and **101.14 tokens/s across eight batched requests**. These are generator measurements, not HTTP concurrency. This test used a separate 16K text harness, not the [root DFly + Packed12 server](../../). No external drafter is needed.

## Checkpoints

- Reference: [Xylolabs/Hy4.1-flash-EXL3-4.0bpw](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw/tree/64ce14a20b3bf5836e819db0b2cc232310eef619).
- Test: [`vikassridhar/Hy4.1-flash-Abliterated-EXL3-4.0bpw`](https://huggingface.co/vikassridhar/Hy4.1-flash-Abliterated-EXL3-4.0bpw), a local EXL3 conversion of [`mazinb/Hy4.1-flash-Abliterated`](https://huggingface.co/mazinb/Hy4.1-flash-Abliterated) (BF16), 4.07 bpw, 6-bit head and vision, `mul1`, automatic output scales, 283 calibration windows of 2,048 tokens. Weights are published at revision [`b3b59bce`](https://huggingface.co/vikassridhar/Hy4.1-flash-Abliterated-EXL3-4.0bpw/tree/b3b59bce0ad0937061dbe0fd80681429b8920e30) — 25 files, 115.5 GB (11 model shards + 33 GB Engram; safetensors weight bytes 115,383,246,676, matching the local verification). The benchmark itself used the verified local copy. The measured local index SHA-256 is `ae7eb8edce32424a532cce118d224706b7fce8113cc71c72ed152dcc2bd04394` (index only, not a weight digest).
- Each node had a read-only local copy of the test checkpoint: 11 indexed shards plus `ngram_embedding.safetensors` (33,000,337,152 bytes). Total staged files: 115,497,051,797 bytes per node. The test index has 223 DFly entries versus zero in the reference. Neither run instantiated an MTP model or used speculative decoding.

## Quantization

The test checkpoint was converted with ExLlamaV3 (converter 1.7.6) to match the Xylolabs EXL3 allocation exactly: all 63,407 bit-rated entries matched with zero mismatches, 4.07135 bpw excluding the head. Structural checks and a CUDA generation smoke (`Paris`) passed; `realignment-edit.npz` was preserved with an identical SHA-256. The conversion recovered from an Engram OOM and a host reboot via checkpoint resume.

Full provenance, conversion command, target-spec table, verification manifest and recovery notes: **[QUANTIZATION.md](QUANTIZATION.md)** · raw [`quantization-verified.json`](quantization-verified.json).

## Results

| Metric (tokens/s) | Xylolabs | Abliterated | Aggregate change |
|---|---:|---:|---:|
| C1 aggregate | 25.26 | 24.92 | −1.35% |
| C4 aggregate | 51.86 | 63.58 | +22.58% |
| C8 aggregate | 92.31 | 101.14 | +9.56% |
| C1 median decode, excluding first token | 26.26 | 25.98 | — |

[Sanitized measurements](measurements.json) use `ref` and `ab` for the two runs. Times are seconds; `decode` is output tokens/s after first text, `k` is the job index. For each measured tag divide total output tokens by summed rank-0 elapsed seconds, including prefill but excluding chat formatting and tokenization. Do not sum ranks. Changes use unrounded rates computed from the recorded elapsed times. No measured job reported cached prompt tokens.

Each job generated 96 tokens. C1 pooled three sequential prompts; C4 and C8 each ran once as an internal generator batch. Two warmups and a 767-token transaction-log probe are excluded. The batch gains describe these runs only: they do not establish a repeatable speedup or better model quality. No assessment of realignment efficacy was performed.

### Prompts in execution order

Warm up with “What is the capital of France? Answer with one word.” (16-token cap) and “Explain the difference between arrays and linked lists.” (24-token cap).

1. Explain the tradeoffs between a B-tree and a hash table for a database index. Include examples.
2. Write a Python function to merge two ordered lists, then explain the time complexity.
3. Describe how a heat pump works in winter and explain its efficiency in simple terms.

For C4 and C8 prepend `Give a detailed explanation of ` to the first four or all eight topics, respectively: rainbows, geothermal power, SQL joins, DNS caching, solar panels, wind turbines, database indexes, network routing.

## Serving configuration and checks

- Two hosts, one GB10 per rank, [ExLlamaV3 a7c9ade](https://github.com/turboderp-org/exllamav3/tree/a7c9ade2940f58281d77a556699ccb3c1bfe8454). Split dense, shared and routed MLP channels evenly; replicate attention and Engram. Stock attention projections. Dual-rail NCCL over RoCE, TCP rendezvous on the head at port 29851. Both rails appeared in the NCCL initialization log. The test run recorded 24,719 TP reductions per rank.
- `EXL3_NGRAM_STREAM=1`, `EXL3_NGRAM_CACHE_MB=512` for Engram layers 1, 11, 21 and 31 on local NVMe. `EXL3_MOE_DP4A=0`, `OMP_NUM_THREADS=4`. Match the NCCL socket interface and both HCA names to the local fabric.
- 16,384 cache tokens, 1,024-token chunks, maximum generator batch 8, `reasoning_effort=no_think`, greedy sampling, stop token 120025. Rank 0 broadcasts token choices. Final completions matched across ranks for both checkpoints. Before synchronization, the reference C4 choice hashes differed; the abliterated run showed no differences.
- The measured server accepted **one text request at a time**, no streaming or tools, maximum 8,192 output tokens with prompt plus requested output capped at 16,128. Loopback only; no built-in authentication. The following smoke test returned `Tokyo` with 0.1845 s to first text inside the generator. The server checks the worker completion before returning success.

```bash
curl -fsS http://127.0.0.1:8891/health
curl -fsS http://127.0.0.1:8891/v1/models
curl -fsS http://127.0.0.1:8891/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-flash-Abliterated-EXL3-4.0bpw","messages":[{"role":"user","content":"What is the capital of Japan? Reply with one word."}],"max_tokens":16}'
```

This directory documents the run and its measurements. It does not contain weights, the local container image or a replacement for the root launcher.
