"""Retrieve immutable upstream clients and run C1 sequentially. No client keys needed."""

import hashlib, os, subprocess, sys, tempfile, urllib.request, pathlib

clients = [
    (
        "tony.py",
        "https://raw.githubusercontent.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark/2fe0eb57429013c0ccb1c6535339ae61a9e44d9a/bench/bench_decode.py",
        "2152ba41b5bcf5d5e5a117abe989912c5c02303884745a316dce3b709a51c983",
    ),
    (
        "mia.py",
        "https://raw.githubusercontent.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/1035d447827b390a0c5e188dbb744d1b74265940/tools/bench.py",
        "bb747a9bea6dee9611b30636eed77e8040ae72c4f5a4464872950b15b6a05d51",
    ),
    (
        "served_model.py",
        "https://raw.githubusercontent.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/1035d447827b390a0c5e188dbb744d1b74265940/tools/served_model.py",
        "f19ead392c58c74d82a932f1b66dd7765ab4a6827beeb2e7348e81d8d99b8de8",
    ),
]
base = sys.argv[1].rstrip("/")
model = "Hy4.1-flash-EXL3-4.0bpw"
with tempfile.TemporaryDirectory() as td:
    for n, url, sha in clients:
        data = urllib.request.urlopen(url, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(url)
        if n == "tony.py":
            data = data.replace(b"/tmp/bench_", b"bench_")  # redirect output only
        (pathlib.Path(td) / n).write_bytes(data)

    def run(n, *args):
        subprocess.run(
            [sys.executable, "-I", "-u", td + "/" + n, *args],
            check=True,
            env=dict(PATH=os.environ["PATH"], HOME=td, API_KEY_FILE=os.devnull),
        )

    run(
        "mia.py",
        "--url",
        base,
        "--model",
        model,
        "--suite",
        "decode",
        "--salt",
        "hy41c1",
        "--out",
        "mia.json",
    )
    run("tony.py", base + "/v1", model, "512", "hy41")
    run(
        "mia.py",
        "--url",
        base,
        "--model",
        model,
        "--suite",
        "prefill",
        "--salt",
        "hy41pp",
        "--out",
        "prefill.json",
    )
