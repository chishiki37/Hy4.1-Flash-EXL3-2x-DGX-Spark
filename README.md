# Hy4.1 Flash on two DGX Sparks: EXL3 + DFly 4

> **Single-Spark counterpart:** [chishiki37/Hy4.1-Flash-EXL3-1x-DGX-Spark](https://github.com/chishiki37/Hy4.1-Flash-EXL3-1x-DGX-Spark) — one GB10, TabbyAPI + ExLlamaV3 1.7.6, 360K Q8 context, ~26 tok/s prose / 27.7 code, plus a 1M-context stress test.

> **Separate no-draft comparison:** [Abliterated EXL3 vs. Xylolabs on two GB10s](benchmarks/abliterated-tp2/) — 16K cache, C1/C4/C8 throughput, settings and rank validation, plus the [quantization recipe and verification](benchmarks/abliterated-tp2/QUANTIZATION.md) and [published weights](https://huggingface.co/vikassridhar/Hy4.1-flash-Abliterated-EXL3-4.0bpw). This is not the DFly setup below.

## Required checkpoints

1. **Target:** [Xylolabs/Hy4.1-flash-EXL3-4.0bpw](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw/tree/64ce14a20b3bf5836e819db0b2cc232310eef619) — download the full EXL3 checkpoint on each node.
2. **DFly draft layers:** [orcarouter/Hy4.1-flash-abliterated-NVFP4](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-NVFP4) — request access on the model page and run `hf auth login` before downloading [only `model-extra-00001-of-00001.safetensors`](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-NVFP4/blob/73349a24c5c7e87dda50c89bf4e964286946cc2c/model-extra-00001-of-00001.safetensors). The donor is gated. Its NVFP4 target weights are not used.

No merged checkpoint is required. `prepare.sh` builds the local index and compiled extensions on each node. Bring your own compatible ARM64 development image; the tested container is not hosted here. See the pinned download commands below.

**Experimental inference code, not a checkpoint.** This runs a single streaming text request across two NVIDIA GB10 GPUs. It uses ExLlamaV3, splits MLP and MoE channels across ranks via NCCL, streams Engram tables from local storage with a 512 MB cache, and uses custom packed FP16 CUDA projections for MLA. The target verifies up to four draft tokens at once. Rank 0 broadcasts draft and greedy decisions; the server compares final results before completing each request. This is not a TensorFold release.

**Limits:** 1,048,576 tokens including the answer, 65,536 maximum output, 16 MiB HTTP body, temperature 0, no thinking, one request at a time. No tool calling, auth or TLS. Keep HTTP and distributed ports on a trusted isolated network. A busy request can also delay health checks. This is not a production multi-user server.

**Correctness caveat:** TP rank agreement does not mean reproduction of non-speculative decoding. In two internal eight-prompt trials only 1/8 completions each exactly equaled the greedy baseline. The baseline itself also varied on repeat. Do not use this as a bit-exact reference. Earlier long-context tests recovered three synthetic codes at 524,288 and 1,048,512 input tokens; this is not a broad quality evaluation or a cold-prefill benchmark. Allow many minutes for a million-token input.

## Warm streaming API results (2 × GB10)

Mia essay median **25.08 tok/s**, median first token **0.25 s**. Tony mixed aggregate **33.20 tok/s** over 2,602 tokens; conventional median **31.49**, script upper middle **34.42**. No sustained 50–60 tok/s across prompts. The draft is much more effective on some tasks than others.

| Tony prompt | Output tokens | Accepted draft tokens | First token (s) | Decode tok/s |
|---|---:|---:|---:|---:|
| ISO date Python | 413 | 295 | 0.261 | 47.52 |
| Refrigerator | 481 | 250 | 0.235 | 28.57 |
| Retail tips | 375 | 159 | 0.244 | 24.57 |
| Train arithmetic | 489 | 368 | 1.091 | 54.88 |
| Boot description | 332 | 142 | 0.258 | 23.73 |
| Translation | 512 | 309 | 0.255 | 34.42 |

Mia median estimated prefill: **751, 1,104 and 1,182 tok/s** for nominal 2K, 8K and 32K. Actual inputs were approximately 1,990, 7,880 and 31,430 tokens. See [per-request measurements](./results.json). All 18 benchmark requests returned nonempty completions and matched server token counts. The outer shell reported exit 1 after writing results; both Mia summaries report zero errors. A separate 32,768-token exact retrieval check passed, as did rejection of an oversized request.

## Benchmark protocol

`benchmark.py` downloads, SHA-256 checks and runs these pinned Python clients sequentially in isolated Python mode. Review the upstream code before running. Use a separate client without other traffic, an already warm server and a new output directory. The command expects the base URL **without** `/v1`. We used these clients on Hy4.1, not the models in the linked repos. These are our measurements, not results from the authors.

* [MiaAI-Lab](https://raw.githubusercontent.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/1035d447827b390a0c5e188dbb744d1b74265940/tools/bench.py): `--suite decode --salt hy41c1` (printing press essay, 3 × 256 tokens), then after Tony, `--suite prefill --salt hy41pp` (3 runs per size, 1 generated token). Prefill is prompt tokens / time to first token, including overhead, not a pure GPU measurement. This API does not expose cached-token counts, so cache effects cannot be ruled out.
* [TonyD2Wild](https://raw.githubusercontent.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark/2fe0eb57429013c0ccb1c6535339ae61a9e44d9a/bench/bench_decode.py): six prompts with a 512-token cap. Only the JSON output location is redirected. No Prometheus `/metrics` endpoint, so no acceptance ratio from this client. The script reports the upper middle of six sorted rates as “median” and divides total tokens by summed decode spans for its aggregate.
* Both use streaming, concurrency one and `(completion_tokens - 1) / (last - first)` per request. Decode excludes first-token latency. The server reports token usage, not one token per SSE chunk. Output files: `mia.json`, `bench_hy41.json`, `prefill.json`. Raw logs may include local hostnames, URLs and generated text; review before sharing.


## Reproduce on two dedicated nodes

Run the following on **each** Spark with its own local NVMe workspace and a copy of both inputs. Obtain any necessary access and accept upstream licenses separately. Only the extra file is needed from the second repo. `view.py` checks that it contributes 91 disjoint DFly tensors, then creates a symlink view and new index, without modifying the target.

```bash
set -eu
LAB="$HOME/hy41-lab"
MODEL="$HOME/models/Hy4.1-flash-EXL3-4.0bpw"
mkdir -p "$LAB" "$MODEL"
git clone https://github.com/chishiki37/Hy4.1-Flash-EXL3-2x-DGX-Spark.git "$LAB/hy41-spark"
hf download Xylolabs/Hy4.1-flash-EXL3-4.0bpw --revision 64ce14a20b3bf5836e819db0b2cc232310eef619 --local-dir "$MODEL"
hf download orcarouter/Hy4.1-flash-abliterated-NVFP4 model-extra-00001-of-00001.safetensors --revision 73349a24c5c7e87dda50c89bf4e964286946cc2c --local-dir "$LAB/donor"
cp "$LAB/donor/model-extra-00001-of-00001.safetensors" "$LAB/dfly.safetensors"
```

Bring a compatible **ARM64 PyTorch development image** with Git, build tools, nvcc supporting sm_121a, CUDA headers, pip, setuptools, NCCL and RDMA libraries. Tested runtime: Python 3.12.3, PyTorch 2.13.0+cu130, Triton 3.7.1, Transformers 5.16.1, tokenizers 0.23.2, marisa-trie 1.4.2, llguidance 1.7.6, NumPy 2.2.6, safetensors 0.8.0, NCCL 2.30.7. The local base image is not distributed. The patch was checked against the deployed source; a fresh build on a different image is not yet validated.

```bash
: "${IMAGE:?export IMAGE to your CUDA 13 PyTorch development image}"
docker run -d --name hy41-wide --gpus all --network host --shm-size 6g \
  --device=/dev/infiniband --ulimit memlock=-1 \
  -v "$LAB:/lab" -v "$MODEL:/model:ro" --entrypoint sleep "$IMAGE" infinity
docker exec hy41-wide bash /lab/hy41-spark/prepare.sh
```

Preparation requires internet access. It checks the donor SHA-256, checks out [ExLlamaV3 a7c9ade](https://github.com/turboderp-org/exllamav3/tree/a7c9ade2940f58281d77a556699ccb3c1bfe8454), patches `bc_mla.py`, compiles the CUDA kernels and extension and runs a projection test. Use a fresh workspace. Do not disable Python assertions.

Start both ranks around the same time, using the **same** head fabric IP. Check local interface names with `ip -br addr` and `rdma link`. Permit TCP 29649 and NCCL traffic between ranks. Set `RANK=0` on the head and `RANK=1` on the worker.

```bash
: "${HEAD_IP:?export HEAD_IP to the head fabric IPv4 address}"
: "${RANK:?set RANK on this host}"
HEAD_IP="$HEAD_IP" BIND="$HEAD_IP" IFACE=enp1s0f0np0 HCA=rocep1s0f0,roceP2p1s0f0 \
  bash "$LAB/hy41-spark/start.sh" "$RANK"
tail -f "$LAB/hy41-serve.log"
```

Loading and warmup take several minutes. On the head, after warmup:

```bash
BASE="http://$HEAD_IP:8892"
curl -fsS "$BASE/health"
curl -fsS "$BASE/v1/models"
curl -NsS "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Hy4.1-flash-EXL3-4.0bpw","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":64,"stream":true}'
# From an empty output directory, with internet access:
python3 "$LAB/hy41-spark/benchmark.py" "$BASE"
# Optional: long retrieval tests, run separately from timing tests.
docker exec -e URL="$BASE" hy41-wide python3 -u /lab/hy41-spark/retrieve.py 32768 524288 1048512
```

Stop with `docker stop hy41-wide` on both nodes. To resume, `docker start hy41-wide` on each and repeat the rank launch commands, not preparation. If a rank fails, restart both together.

## Attribution

See `LICENSE` and `LICENSE-ExLlamaV3`. The patch adapts the MIT-licensed ExLlamaV3 attention path. [Ash Hart’s TensorFold](https://github.com/ashhart/TensorFold/tree/fdefcdf8cf74a71f466d6a09af6d235be9d85813) inspired the packed projection approach. Benchmark scripts remain upstream. No models, credentials or precompiled binaries are included.