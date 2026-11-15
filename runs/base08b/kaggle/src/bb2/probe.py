"""Probe Qwen3.5 internals: module layout, cache structure, kernels, dtype behaviour, and whether
carrying only the DeltaNet state (no attention KV) into a new context transfers information."""
import os, time, json, inspect, sys
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B-Base"
OUT = os.environ.get("BB_OUT", "out"); os.makedirs(OUT, exist_ok=True)
rep = {"model": MODEL, "transformers": transformers.__version__, "torch": torch.__version__,
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
try:
    import fla; rep["fla"] = fla.__version__
except Exception as e:
    rep["fla"] = f"missing: {e}"

tok = AutoTokenizer.from_pretrained(MODEL)
res = {}
for dt in ("float16", "float32", "bfloat16"):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=getattr(torch, dt)).cuda().eval()
    txt = "The river flows slowly through the old town, past the market and the cathedral. Photosynthesis converts light energy into chemical energy."
    ids = tok(txt, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        torch.cuda.synchronize(); t = time.time()
        out = model(ids, labels=ids)
        torch.cuda.synchronize()
    res[dt] = {"loss": out.loss.item(), "sec": time.time() - t}
    if dt != "float32":
        del model; torch.cuda.empty_cache()
    else:
        keep = model
rep["dtype_loss"] = res
model = keep
rep["class"] = type(model).__name__
rep["inner"] = type(model.model).__name__
rep["children"] = [n for n,_ in model.named_children()] + [n for n,_ in model.model.named_children()]
layers = getattr(model.model, "language_model", model.model).layers
rep["n_layers"] = len(layers)
rep["layer0"] = repr(layers[0])[:3000]
rep["layer3"] = repr(layers[3])[:3000]
rep["layer0_attr_names"] = [n for n, _ in layers[0].named_children()]
lin = getattr(layers[0], "linear_attn", None)
if lin is not None:
    rep["linear_attn_forward_src"] = inspect.getsource(type(lin).forward)[:6000]
    rep["linear_attn_params"] = {n: list(p.shape) for n, p in lin.named_parameters()}
full = getattr(layers[3], "self_attn", None)
if full is not None:
    rep["self_attn_forward_src"] = inspect.getsource(type(full).forward)[:4000]

# cache structure
doc = "Kalo Venmira was born in the city of Ostrava. Kalo Venmira works as a potter. Kalo Venmira was born in the year 1957.\n"
q = "Kalo Venmira was born in the city of"
d_ids = tok(doc, return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    o = model(d_ids, use_cache=True)
pkv = o.past_key_values
rep["cache_class"] = type(pkv).__name__
rep["cache_attrs"] = {k: (type(v).__name__, (len(v) if isinstance(v, (list, tuple)) else None)) for k, v in vars(pkv).items()}
try:
    rep["cache_src"] = inspect.getsource(type(pkv))[:8000]
except Exception as e:
    rep["cache_src"] = str(e)
shapes = {}
for k, v in vars(pkv).items():
    if isinstance(v, (list, tuple)):
        shapes[k] = [list(x.shape) if torch.is_tensor(x) else type(x).__name__ for x in v[:8]]
    elif hasattr(v, "__dict__") and not torch.is_tensor(v):
        shapes[k] = str(v)[:300]
rep["cache_shapes"] = shapes
if hasattr(pkv, "layers"):
    rep["cache_layers"] = [{a: (list(b.shape) if torch.is_tensor(b) else type(b).__name__) for a, b in vars(L).items()} for L in pkv.layers[:5]]
(open(f"{OUT}/probe.json", "w")).write(json.dumps(rep, indent=1, default=str))
print(json.dumps({k: v for k, v in rep.items() if "src" not in k and "layer0" != k and "layer3" != k}, indent=1, default=str))
