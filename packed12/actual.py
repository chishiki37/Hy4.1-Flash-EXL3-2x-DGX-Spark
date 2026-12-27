import torch, ctypes as c, statistics as s
from exllamav3.modules.attention_fn.mla_triton import mla_absorb, mla_unfold
from packed import pack, load

lib = c.CDLL("/lab/packed12/proj.so")
torch.manual_seed(21)
torch.cuda.set_device(0)
load()


def measure(fn):
    g = torch.cuda.CUDAGraph()
    fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        fn()
    times = []
    for i in range(13):
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(10):
            g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 100 / len(ws))
    return round(s.median(times[3:]), 3)


import glob
from safetensors import safe_open

weights = []
for f in glob.glob("/model/*.safetensors"):
    with safe_open(f, framework="pt") as m:
        for k in m.keys():
            if k.endswith("kv_b_proj.weight"):
                weights.append(m.get_tensor(k).cuda().view(-1, 448, 512))
assert len(weights) == 42
for H in (32, 64):
    for q in (True, False):
        rand = lambda *size: torch.randn(*size, dtype=torch.half, device="cuda")
        ws = [
            (w[:, :192, :] if q else w[:, 192:, :])
            .permute(2, 0, 1)
            .contiguous()
            .view(512, -1)
            for w in weights
            if len(w) == H
        ]
        print("layers", len(ws))
        ps = [pack(w, q) for w in ws]
        for R in [1, 2, 4, 9]:
            x = rand(R, H, 256) if q else rand(H, R, 512)
            ref = lambda w: mla_absorb(x, w, H, 192) if q else mla_unfold(x, w, 256)
            y = torch.empty_like(ref(ws[0]))
            ptr = lambda t: c.c_void_p(t.data_ptr())

            def custom(w):
                assert not lib.launch(
                    int(q),
                    H,
                    R,
                    ptr(x),
                    ptr(w),
                    ptr(y),
                    c.c_void_p(torch.cuda.current_stream().cuda_stream),
                )

            for w, p in zip(ws, ps):
                custom(p)
                torch.testing.assert_close(y, ref(w), atol=0, rtol=0)
            if R in (1, 4):
                print(
                    H,
                    q,
                    R,
                    measure(lambda: [ref(w) for w in ws]),
                    measure(lambda: [custom(w) for w in ps]),
                )
print("PASS")
