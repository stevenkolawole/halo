"""Merge a PEFT LoRA adapter (no DoRA, no rsLoRA) into a safetensors base, shard by shard on the CPU, without peft (10 Dec: sk-p4d's images have no
peft and no Halo training image). W += (B @ A) * alpha / r in float32, saved in the base dtype; the same formula as PEFT's merge.
Usage: python lora_merge.py <base dir> <adapter dir> <out dir> [--check <merged dir> <n>]  (--check compares n merged tensors with another merge)"""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
base, adapter, out = map(Path, sys.argv[1:4])
config = json.loads((adapter / "adapter_config.json").read_text())
assert not config.get("use_dora") and not config.get("use_rslora"), config
scale = config["lora_alpha"] / config["r"]
lora = load_file(str(adapter / "adapter_model.safetensors"))
pairs = {}
for key in lora:
    if key.endswith(".lora_A.weight"):
        module = key[len("base_model.model."):-len(".lora_A.weight")]
        pairs[module + ".weight"] = (lora[key], lora[key.replace("lora_A", "lora_B")])
check = sys.argv[5:7] if len(sys.argv) > 4 and sys.argv[4] == "--check" else None
index = json.loads((base / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
done, worst = 0, 0.0
part = out.with_name(out.name + ".part")
if not check:
    shutil.rmtree(part, ignore_errors=True); part.mkdir(parents=True)
for shard in shards:
    tensors = load_file(str(base / shard))
    for name in list(tensors):
        if name in pairs:
            a, b = pairs[name]
            w = tensors[name]
            tensors[name] = (w.float() + (b.float() @ a.float()) * scale).to(w.dtype)
            done += 1
    if check:
        from safetensors import safe_open
        where = json.loads((Path(check[0]) / "model.safetensors.index.json").read_text())["weight_map"]
        for name in [n for n in tensors if n in pairs][: int(check[1])]:
            with safe_open(str(Path(check[0]) / where[name]), "pt") as f:
                other = f.get_tensor(name)
            worst = max(worst, (tensors[name].float() - other.float()).abs().max().item())
            moved = (tensors[name].float() - load_file(str(base / shard))[name].float()).abs().max().item() if name == [n for n in tensors if n in pairs][0] else None
            if moved is not None:
                print(f"first merged tensor moved by {moved:.3g} from the base", flush=True)
        if done >= int(check[1]):
            break
    else:
        save_file(tensors, str(part / shard), metadata={"format": "pt"})
if check:
    print(f"CHECK {done} merged tensors, largest difference from the other merge {worst:.3g}", flush=True); sys.exit(0)
assert done == len(pairs), (done, len(pairs))
for f in base.iterdir():
    if not f.name.endswith(".safetensors") and f.is_file():
        shutil.copy(f, part / f.name)
for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "processor_config.json"):
    if (adapter / name).exists():
        shutil.copy(adapter / name, part / name)
shutil.rmtree(out, ignore_errors=True); part.rename(out)
print(f"DONE merged {done} tensors into {out}", flush=True)
