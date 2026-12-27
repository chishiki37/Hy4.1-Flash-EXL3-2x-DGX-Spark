from pathlib import Path
import json, struct

p = Path("/lab/view")
p.mkdir(exist_ok=True)
for f in Path("/model").iterdir():
    if (
        f.is_file()
        and f.name != "model.safetensors.index.json"
        and not (p / f.name).is_symlink()
    ):
        (p / f.name).symlink_to(f)
d = Path("/lab/dfly.safetensors")
with d.open("rb") as fp:
    keys = json.loads(fp.read(struct.unpack("<Q", fp.read(8))[0]))
keys.pop("__metadata__", None)
assert len(keys) == 91 and all(k.startswith("model.dfly_layers.") for k in keys)
if not (p / d.name).is_symlink():
    (p / d.name).symlink_to(d)
idx = "model.safetensors.index.json"
t = json.loads((Path("/model") / idx).read_text())
assert not set(t["weight_map"]).intersection(keys)
t["weight_map"].update({k: d.name for k in keys})
t.get("metadata", {}).pop("total_size", None)
(p / idx).write_text(json.dumps(t))
