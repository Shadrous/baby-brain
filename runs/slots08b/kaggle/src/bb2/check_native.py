"""Validate native-state injection: layer-0 DeltaNet output on D[k:] after injecting the state captured
from D[:k] must match a single pass over D (up to the 3-token conv history)."""
import torch, random
from . import core, world, native
tok, model = core.load("Qwen/Qwen3.5-0.8B-Base")
nat = native.get(model)
lines, _, _ = world.episode(random.Random(0), 8, 1)
ids = [t for s in core.segments(tok, lines) for t in s][:300]
k = 150
L0 = core.tm(model).layers[0].linear_attn
outs = {}
h = L0.register_forward_hook(lambda m, i, o: outs.__setitem__("o", o.detach()))
with torch.no_grad():
    core.tm(model)(input_ids=torch.tensor([ids], device="cuda")); full = outs["o"][0, k:]
    st = nat.read(model, [ids[:k]], "whole")
    nat.inject(st); core.tm(model)(input_ids=torch.tensor([ids[k:]], device="cuda")); inj = outs["o"][0]; nat.inject(None)
    core.tm(model)(input_ids=torch.tensor([ids[k:]], device="cuda")); cold = outs["o"][0]
def rel(a, b): return ((a - b).norm(dim=-1) / b.norm(dim=-1)).tolist()
r_inj, r_cold = rel(inj, full), rel(cold, full)
print("layer0 rel err, injected vs full: first4", [round(x, 3) for x in r_inj[:4]], "mean(after 4)", round(sum(r_inj[4:]) / len(r_inj[4:]), 4))
print("layer0 rel err, cold     vs full: first4", [round(x, 3) for x in r_cold[:4]], "mean(after 4)", round(sum(r_cold[4:]) / len(r_cold[4:]), 4))
print("state layers", len(st), "shape", tuple(next(iter(st.values())).shape), next(iter(st.values())).dtype)
