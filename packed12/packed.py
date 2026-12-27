import torch
from functools import lru_cache
from pathlib import Path
from exllamav3.ext import exllamav3_ext as ext


def pack(w, q):
    h = w.shape[1] // (192 if q else 256)
    assert w.dtype == torch.float16 and w.shape[0] == 512 and h in (32, 64)
    m = (
        w.view(512, h, -1).permute(1, 0, 2)
        if q
        else w.view(512, h, -1).permute(1, 2, 0)
    )
    H, N, K = m.shape
    z = (
        m.reshape(H, N // 16, 2, 8, K // 16, 2, 4, 2)
        .permute(0, 1, 4, 3, 6, 5, 2, 7)
        .contiguous()
        .view(torch.int16)
        .reshape(-1, 32, 8)
        .int()
        & 65535
    )
    assert not (z & 0x4000).any()
    # Keep 11 magnitude bits and sign; spare exponent 15 marks rare subnormals.
    assert not ((z & 0x7FFF) >= 0x3800).any()
    lo = z & 7
    if ((lo != 0) & ((z & 32767) >= 1024)).any():
        raise ValueError("unexpected mantissa")
    code = ((z >> 3) & 2047) | ((z >> 4) & 2048) | ((lo != 0).int() * 0x780)
    pairs = code[:, :, ::2] | (code[:, :, 1::2] << 16)
    aux = sum(lo[:, :, i] << (i * 3) for i in range(8))
    u = pairs[:, :, 3]
    a = pairs[:, :, 0] | ((u & 0x000F000F) << 12)
    b = pairs[:, :, 1] | ((u & 0x00F000F0) << 8)
    c = pairs[:, :, 2] | ((u & 0x0F000F00) << 4)
    return (
        torch.cat((torch.stack((a, b), -1).reshape(-1, 64), c, aux), 1)
        .view(torch.float16)
        .view_as(w)
    )


@lru_cache(None)
def load():
    cubin = Path(__file__).with_name("proj.cubin").read_bytes()
    return tuple(ext.TritonKernel(cubin, "tf_hy41_" + k, 4, 0) for k in "qv")
