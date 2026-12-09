"""Push a baby-brain job to Kaggle as a script kernel (GPU T4 x2).

The kernel script is self-contained: it unpacks an embedded tar of bb2/ + configs/ + tools/,
installs deps, and runs the given command. Outputs land in /kaggle/working (download with --pull).

  python tools/kaggle_run.py push  NAME [--data=DATASET_SLUG] -- python -m bb2.probe   (dataset mounted at /kaggle/input/SLUG)
  python tools/kaggle_run.py status NAME
  python tools/kaggle_run.py pull  NAME          # -> runs/NAME/kaggle/
"""
import base64, io, json, subprocess, sys, tarfile, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("KAGGLE_USERNAME", "your-kaggle-username")
KDIR = ROOT / ".kaggle_jobs"
PREP = [
    "pip install -q -U 'transformers @ git+https://github.com/huggingface/transformers.git@main' accelerate",
    "pip install -q -U datasets",
]


def slug(name):
    return f"bb-{name}".lower().replace("_", "-")


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for d in ("bb2", "configs", "tools"):
            if (ROOT / d).exists():
                t.add(ROOT / d, arcname=d, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return base64.b64encode(buf.getvalue()).decode()


def push(name, cmd, gpu="NvidiaTeslaT4", prep=True, data=()):
    d = KDIR / name
    d.mkdir(parents=True, exist_ok=True)
    script = f'''import base64, io, tarfile, subprocess, os, sys
os.chdir("/kaggle/working")
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{bundle()}")), mode="r:gz").extractall("/kaggle/working/src")
os.chdir("/kaggle/working/src")
os.environ["BB_OUT"] = "/kaggle/working/out"
os.environ["PYTHONUNBUFFERED"] = "1"
for c in {PREP if prep else []!r}:
    print("+", c, flush=True); subprocess.run(c, shell=True)
cmd = {cmd!r}
print("+", cmd, flush=True)
r = subprocess.run(cmd, shell=True)
sys.exit(r.returncode)
'''
    (d / "run.py").write_text(script)
    meta = {"id": f"{USER}/{slug(name)}", "title": slug(name), "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "dataset_sources": [f"{USER}/{d}" for d in data], "competition_sources": [], "kernel_sources": [],
            "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(d), "--accelerator", gpu], check=True)


def status(name):
    subprocess.run(["kaggle", "kernels", "status", f"{USER}/{slug(name)}"])


def pull(name):
    out = ROOT / "runs" / name / "kaggle"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", f"{USER}/{slug(name)}", "-p", str(out), "-o"])
    print(out)


if __name__ == "__main__":
    op, name = sys.argv[1], sys.argv[2]
    if op == "push":
        i = sys.argv.index("--")
        opts = sys.argv[3:i]
        data = [o.split("=", 1)[1] for o in opts if o.startswith("--data=")]
        push(name, " ".join(sys.argv[i + 1:]), prep="--noprep" not in opts, data=data)
    elif op == "status":
        status(name)
    else:
        pull(name)
