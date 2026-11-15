#!/usr/bin/env python3
"""One-shot health snapshot of remote GPU work (Colab CLI sessions + recent Kaggle kernels).

Used by the job-health mod (pane + tool in Claude Code) and runnable by hand:
    python3 jobhealth.py            # human-readable
    python3 jobhealth.py --json     # machine-readable (one JSON line)
    python3 jobhealth.py --save     # also write .jobhealth.json in the current directory

Optional per-project config, .claude/jobhealth.json in the current directory (all keys optional):
    {"proc": "regex a job's command line matches on the VM",
     "logs": ["globs of job logs on the VM"],
     "done": "regex in a log's last lines that means the job finished"}

Per Colab session it runs one short probe on the VM (GPU use, job processes, newest logs) and classifies:
  RUNNING  a job process is alive and its log moved recently
  STALLED  a process is alive, no log has moved for > STALL_S, and the GPU is idle
  CRASHED  newest log shows a Traceback / OOM and nothing runs
  DONE     newest log shows the done marker and nothing runs
  IDLE     nothing runs: the VM is billing compute units for nothing
  UNREACHABLE  the probe did not answer (connection lost / kernel busy)
Every external call has a hard timeout, so the snapshot itself never hangs.
"""
import json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = dict(os.environ, PATH=f"{Path.home()}/.local/bin:/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", ""))
STALL_S = 600
BUSY_UTIL = 30  # a process with the GPU this busy is working, even if its log is quiet
CONFIG = {"proc": r"python3?\s+(-m\s+\S+|\S+\.py)",
          "skip": r"colab_kernel_launcher|ipykernel|jupyter|debugpy|pydevd|jobhealth",
          "logs": ["/content/*.out", "/content/*.log", "/content/*/runs/*/*.log", "/content/*/*.log"],
          "done": r"ALLDONE|^DONE\b|Training complete"}
try:
    CONFIG |= json.loads(Path(".claude/jobhealth.json").read_text())
except (OSError, ValueError):
    pass

PROBE = r'''
import subprocess, glob, os, re, time, json
CFG = json.loads(%r)
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
gpu = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits").strip()
procs = []
for l in sh("ps -eo pid,etimes,args").splitlines()[1:]:
    p = l.split(None, 2)
    if len(p) == 3 and re.search(CFG["proc"], p[2]) and not re.search(CFG["skip"], p[2]) \
            and not p[2].startswith(("/bin/sh", "sh -c", "bash -c")):
        procs.append({"pid": p[0], "secs": int(p[1]), "cmd": p[2][:200]})
logs = []
files = sorted({f for g in CFG["logs"] for f in glob.glob(g) if os.path.isfile(f)})
for f in sorted(files, key=os.path.getmtime)[-5:]:
    lines = open(f, errors="ignore").read().splitlines()
    step = [l for l in lines if l.startswith("step ")]
    tail = [l for l in lines if l.strip()][-1:] or [""]
    logs.append({"path": f, "age": int(time.time() - os.path.getmtime(f)),
                 "last": (step[-1] if step else tail[0])[:200], "tail": tail[0][:200],
                 "crash": any(("Traceback" in l or "OutOfMemoryError" in l) for l in lines[-60:]),
                 "done": any(re.search(CFG["done"], l) for l in lines[-20:])})
print("JOBHEALTH" + json.dumps({"gpu": gpu, "procs": procs, "logs": logs}))
'''


def run(argv, timeout):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=ENV)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    except FileNotFoundError as e:
        return 127, str(e)


def colab_sessions():
    code, out = run(["colab", "sessions"], 30)
    if code == 127:
        return None, "colab CLI not found"
    return [m.group(1, 2) for m in re.finditer(r"^\[([^\]]+)\]\s+\S+\s+\|\s+Hardware:\s*(\S+)", out, re.M)], None


def colab_usage():
    _, out = run(["colab", "usage"], 30)
    bal = re.search(r"balance:\s*([\d.]+)", out)
    rate = re.search(r"rate:\s*([\d.]+)", out)
    return {"balance": float(bal.group(1)) if bal else None, "rate_per_h": float(rate.group(1)) if rate else None}


def probe_session(name, hw, probe_file):
    t0 = time.time()
    for attempt in range(2):  # one retry: a probe that lands while another exec holds the kernel can time out
        code, out = run(["colab", "exec", "-s", name, "-f", probe_file, "--timeout", "40"], 50)
        m = re.search(r"JOBHEALTH(\{.*\})", out)
        if m:
            break
    s = {"name": name, "hardware": hw, "probe_s": round(time.time() - t0, 1)}
    if not m:
        why = "connection lost" if "Connection was lost" in out else ("probe timed out (kernel busy?)" if code == 124 else out.strip()[-160:])
        return s | {"state": "UNREACHABLE", "why": why}
    d = json.loads(m.group(1))
    util = mem = tot = None
    try:
        util, mem, tot = (int(x) for x in d["gpu"].split(",")[:3])
    except Exception:
        pass
    s |= {"gpu_util": util, "gpu_mem_mb": mem, "gpu_mem_total_mb": tot, "procs": d["procs"], "logs": d["logs"]}
    newest = d["logs"][-1] if d["logs"] else None
    if d["procs"]:
        fresh = min((l["age"] for l in d["logs"]), default=10 ** 9)
        busy = util is not None and util >= BUSY_UTIL
        s["state"] = "STALLED" if fresh > STALL_S and not busy else "RUNNING"
        if s["state"] == "STALLED":
            s["why"] = f"no log written for {fresh // 60} min while a process is alive and the GPU is idle"
        elif fresh > STALL_S:
            s["why"] = f"quiet: no log for {fresh // 60} min, but GPU {util}% busy (e.g. an eval that logs per cell)"
    elif newest and newest["crash"] and not newest["done"]:
        s["state"], s["why"] = "CRASHED", newest["tail"]
    elif newest and newest["done"]:
        s["state"], s["why"] = "DONE", "finished; VM still billing"
    else:
        s["state"], s["why"] = "IDLE", "no job running; VM still billing"
    return s


def kaggle_kernels(n=4):
    code, out = run(["kaggle", "kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", str(n), "--csv"], 40)
    if code == 127:
        return None, "kaggle CLI not found"
    rows = [l.split(",") for l in out.strip().splitlines()[1:] if "," in l]
    refs = [(r[0], r[3] if len(r) > 3 else "") for r in rows if "/" in r[0]][:n]

    def status(ref_time):
        ref, when = ref_time
        _, o = run(["kaggle", "kernels", "status", ref], 40)
        m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', o)
        return {"ref": ref, "last_run": when, "state": m.group(1).upper() if m else "UNKNOWN"}

    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(status, refs)), None


def snapshot():
    t0 = time.time()
    snap = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "colab": {}, "kaggle": {}}
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(PROBE % json.dumps(CONFIG))
        probe_file = f.name
    with ThreadPoolExecutor(6) as ex:
        f_sess, f_use, f_kag = ex.submit(colab_sessions), ex.submit(colab_usage), ex.submit(kaggle_kernels)
        sessions, err = f_sess.result()
        if sessions is None:
            snap["colab"]["error"] = err
        else:
            snap["colab"]["sessions"] = list(ex.map(lambda s: probe_session(*s, probe_file), sessions))
        snap["colab"]["usage"] = f_use.result()
        kern, kerr = f_kag.result()
        snap["kaggle"] = {"kernels": kern} if kern is not None else {"error": kerr}
    os.unlink(probe_file)
    alerts = []
    for s in snap["colab"].get("sessions", []):
        if s["state"] in ("IDLE", "DONE", "CRASHED", "STALLED", "UNREACHABLE"):
            alerts.append(f"colab {s['name']}: {s['state']} - {s.get('why', '')}")
    from datetime import datetime, timezone
    for k in snap["kaggle"].get("kernels") or []:
        try:
            age_m = (datetime.now(timezone.utc) - datetime.fromisoformat(k["last_run"][:19]).replace(tzinfo=timezone.utc)).total_seconds() / 60
        except ValueError:
            age_m = None
        k["age_min"] = None if age_m is None else int(age_m)
        name = k["ref"].split("/")[-1]
        if k["state"] == "ERROR" and age_m is not None and age_m < 180:
            alerts.append(f"kaggle {name}: ERROR")
        if k["state"] == "QUEUED" and age_m is not None and age_m > 30:
            alerts.append(f"kaggle {name}: QUEUED for {int(age_m)} min (no GPU given)")
    snap["alerts"], snap["took_s"] = alerts, round(time.time() - t0, 1)
    return snap


def text(snap):
    out = [f"Job health @ {snap['at']} ({snap['took_s']}s)"]
    u = snap["colab"].get("usage") or {}
    out.append(f"Colab: balance {u.get('balance')} CU, burning {u.get('rate_per_h')} CU/h")
    if "error" in snap["colab"]:
        out.append("  " + snap["colab"]["error"])
    for s in snap["colab"].get("sessions", []):
        gpu = f" gpu {s.get('gpu_util')}% {s.get('gpu_mem_mb')}/{s.get('gpu_mem_total_mb')}MB" if s.get("gpu_util") is not None else ""
        out.append(f"  [{s['state']}] {s['name']} ({s['hardware']}){gpu}" + (f" - {s['why']}" if s.get("why") else ""))
        for p in s.get("procs", []):
            out.append(f"    proc {p['secs'] // 60}m: {p['cmd'][:110]}")
        for l in s.get("logs", [])[-3:]:
            out.append(f"    {os.path.basename(os.path.dirname(l['path'])) if l['path'].endswith('train.log') else os.path.basename(l['path'])} ({l['age'] // 60}m ago): {l['last'][:110]}")
    out.append("Kaggle:")
    if "error" in snap["kaggle"]:
        out.append("  " + snap["kaggle"]["error"])
    for k in snap["kaggle"].get("kernels") or []:
        out.append(f"  [{k['state']}] {k['ref'].split('/')[-1]}  last run {k['last_run'][:16]}")
    if snap["alerts"]:
        out.append("ALERTS: " + " | ".join(snap["alerts"]))
    return "\n".join(out)


if __name__ == "__main__":
    snap = snapshot()
    snap["text"] = text(snap)
    if "--save" in sys.argv:
        Path(".jobhealth.json").write_text(json.dumps(snap, indent=1))
    print(json.dumps(snap) if "--json" in sys.argv else snap["text"])
