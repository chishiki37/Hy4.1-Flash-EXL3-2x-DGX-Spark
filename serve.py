import os, time, json, statistics, torch, sys
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job, GreedySampler
from transformers.utils.chat_template_utils import _compile_jinja_template
from pathlib import Path

clock = time.perf_counter
cfg = Config.from_directory("/lab/view")
model = Model.from_config(cfg)
cache = Cache(model, max_num_tokens=1048576 + 1024, max_batch_size=1, max_history=4)
dm = Model.from_config(cfg, component="mtp")
print("DFLY", dm.block_size, cfg.dfly_num_layers, cfg.dfly_mtp_fusion, flush=True)
rank = int(os.getenv("HY_RANK", "-1"))
if rank >= 0:
    from shard import install

    backend = install(model, rank)
print(
    "Engram",
    cfg.engram_layer_ids,
    "stream",
    cfg.infer_params.ngram_stream_from_disk,
    "cache MB",
    cfg.infer_params.ngram_cache_mb,
    flush=True,
)
t0 = clock()
model.load(draft_model=dm, device=torch.device("cuda:0"), progressbar=False)
if rank >= 0:
    backend.release()
print("Loaded", clock() - t0, torch.cuda.memory_allocated() / 2**30, flush=True)
tok = Tokenizer.from_config(cfg)
template = _compile_jinja_template(Path("/lab/view/chat_template.jinja").read_text())


def encode(messages):
    p = template.render(
        messages=messages,
        add_generation_prompt=True,
        reasoning_effort="no_think",
        tools=None,
    )
    return tok.encode(p, encode_special_tokens=True)


def sync(ids):
    if ids is None:
        return None
    data = ids.to("cuda").contiguous()
    torch.distributed.broadcast(data, src=0)
    return data.to(ids.device)


def aligned():
    sampler = GreedySampler()
    orig = sampler.forward
    sampler.forward = lambda *args, **kw: sync(orig(*args, **kw))
    return sampler


import datetime, uuid
from http.server import HTTPServer, BaseHTTPRequestHandler
from torch import distributed as dist
from functools import partial

name = "Hy4.1-flash-EXL3-4.0bpw"
gen = Generator(
    model=model,
    cache=cache,
    tokenizer=tok,
    max_batch_size=1,
    max_chunk_size=2048,
    draft_model=dm,
    draft_cache=cache,
    num_draft_tokens=4,
)
original = gen.iterate_gen


def verify(results, draft_tokens=None):
    return original(results, sync(draft_tokens))


gen.iterate_gen = verify


def generate(m, n, emit=None):
    job = Job(
        input_ids=encode(m),
        max_new_tokens=n,
        sampler=aligned(),
        stop_conditions=[120025],
    )
    gen.enqueue([job])
    last = None
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r["stage"] != "streaming":
                continue
            if emit and r.get("text"):
                emit(r["text"])
            if r["eos"]:
                last = r
    assert last is not None
    return (
        last["full_completion"],
        last["prompt_tokens"],
        last["new_tokens"],
        last.get("accepted_draft_tokens", 0),
    )


assert (
    "Paris"
    in generate(
        [
            dict(
                role="user",
                content="What is the capital of France? Answer with one word.",
            )
        ],
        16,
    )[0]
)
store = dist.distributed_c10d._get_default_store()
store.set_timeout(datetime.timedelta(days=90))
seq = 0
if rank == 1:
    print("Worker ready")
    while True:
        seq += 1
        k = f"req.{seq}"
        m, n = json.loads(store.get(k))
        store.delete_key(k)
        store.set(k + ".done", json.dumps(generate(m, n)))


class Chat(BaseHTTPRequestHandler):
    def send(self, data):
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError:
            pass

    def reply(self, obj, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.send(json.dumps(obj).encode())

    def do_GET(self):
        if self.path == "/health":
            return self.reply(dict(status="ok", draft=4))
        if self.path == "/v1/models":
            return self.reply(
                dict(
                    object="list",
                    data=[
                        dict(
                            id=name,
                            object="model",
                            owned_by="Xylolabs",
                            max_model_len=1048576,
                        )
                    ],
                )
            )
        self.send_error(404)

    def do_POST(self):
        global seq
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        try:
            size = int(self.headers["Content-Length"])
            assert 0 < size <= 16777216
            b = json.loads(self.rfile.read(size))
            m = b["messages"]
            n = int(b.get("max_tokens", b.get("max_completion_tokens", 512)))
            stream = b.get("stream", False)
            assert (
                not b.get("tools")
                and b.get("temperature", 0) == 0
                and b.get("n", 1) == 1
                and m
                and all(
                    isinstance(x["content"], str)
                    and x["role"] in ("system", "user", "assistant")
                    for x in m
                )
            )
            assert 0 < n <= 65536 and encode(m).shape[-1] + n <= 1048576
        except Exception:
            return self.reply(
                {
                    "error": "Expected text chat, greedy temperature 0, within token limits"
                },
                400,
            )
        base = dict(
            id="chatcmpl-" + uuid.uuid4().hex, model=name, created=int(time.time())
        )

        def chunk(choices, **kw):
            self.send(
                (
                    "data: "
                    + json.dumps(
                        dict(
                            **base,
                            object="chat.completion.chunk",
                            choices=choices,
                            **kw,
                        )
                    )
                    + "\n\n"
                ).encode()
            )

        def emit(t):
            chunk([dict(index=0, delta=dict(content=t), finish_reason=None)])

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
        seq += 1
        k = f"req.{seq}"
        store.set(k, json.dumps([m, n]))
        start = clock()
        try:
            result = generate(m, n, emit if stream else None)
            text, p, c, accepted = result
            done = k + ".done"
            store.wait([done], datetime.timedelta(seconds=60))
            assert list(result) == json.loads(store.get(done))
            store.delete_key(done)
        except Exception:
            import traceback

            traceback.print_exc()
            os._exit(1)
        print("served", p, c, accepted, clock() - start)
        usage = dict(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)
        reason = "length" if c >= n else "stop"
        if not stream:
            return self.reply(
                dict(
                    **base,
                    object="chat.completion",
                    usage=usage,
                    choices=[
                        dict(
                            index=0,
                            message=dict(role="assistant", content=text),
                            finish_reason=reason,
                        )
                    ],
                )
            )
        chunk([dict(index=0, delta={}, finish_reason=reason)])
        if (b.get("stream_options") or {}).get("include_usage"):
            chunk([], usage=usage)
        self.send(b"data: [DONE]\n\n")


HTTPServer((os.getenv("BIND", "127.0.0.1"), 8892), Chat).serve_forever()
