"""Overnight queue for the early-warning study: gen -> states -> monitor -> intervene, one model after another.
A stage is skipped when its DONE file exists; a failed stage is logged and its dependants are skipped.
Run:  setsid nohup .venv/bin/python code/mon_pipeline.py > runs/_mon_pipeline.log 2>&1 &"""
import json, os, subprocess, sys, time

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(P, ".venv", "bin", "python")
RUN = os.path.join(P, "code", "fb_monitor.py")
DEFAULT = ("Qwen/Qwen3-4B,Qwen/Qwen2.5-7B-Instruct,microsoft/Phi-3.5-mini-instruct,Qwen/Qwen3-8B,"
           "01-ai/Yi-1.5-9B-Chat,meta-llama/Llama-3.1-8B-Instruct,mistralai/Mistral-7B-Instruct-v0.3")   # Qwen3-32B paused: 65 GB, needs persistent storage
MODELS = [m for m in os.environ.get("FB_MODELS", DEFAULT).split(",") if m]
STATUS = os.path.join(P, "runs", "_mon_status.json")
status = json.load(open(STATUS)) if os.path.exists(STATUS) else {}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def save():
    json.dump(status, open(STATUS, "w"), indent=1)


def stage(name, args, needs=(), env_extra=None):
    out = os.path.join(P, "runs", name)
    if os.path.exists(os.path.join(out, "DONE")):
        log("skip (done)", name); return True
    for n in needs:
        if not os.path.exists(n):
            log("skip (missing)", name, n); status[name] = "skipped"; save(); return False
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log("START", name); status[name] = "running"; save(); t0 = time.time()
    env = dict(os.environ, HF_HOME=os.path.join(P, "hf"), TOKENIZERS_PARALLELISM="false", VLLM_WORKER_MULTIPROC_METHOD="spawn")
    env.update(env_extra or {})
    with open(os.path.join(out, "logs", "run.log"), "a") as f:
        rc = subprocess.call([PY, RUN] + args + ["--out", out], stdout=f, stderr=subprocess.STDOUT, cwd=P, env=env)
    ok = rc == 0 and os.path.exists(os.path.join(out, "DONE"))
    status[name] = ("done" if ok else f"FAILED rc={rc}") + f" ({(time.time() - t0) / 60:.1f} min)"; save()
    log("END", name, status[name]); time.sleep(20)
    return ok


def free_model(m):
    """Low-storage mode: delete a model's downloaded weights once its stages are done (the container disk is not persistent)."""
    import shutil
    d = os.path.join(P, "hf", "hub", "models--" + m.replace("/", "--"))
    shutil.rmtree(d, ignore_errors=True)
    log("freed", m)


def run_model(m):
    t = m.split("/")[-1]
    R = lambda n: os.path.join(P, "runs", n)
    big = "32B" in m
    env = {"FB_QUANT": "bnb", "FB_GPU_MEM": "0.85"} if big else {}
    q4 = ["--quant4", "1"] if big else []
    stage(f"mgen__{t}", ["gen", "--model", m], env_extra=env)
    stage(f"mstates__{t}", ["states", "--model", m, "--gen", R(f"mgen__{t}")] + q4, needs=[R(f"mgen__{t}/DONE")])
    stage(f"mmon__{t}", ["monitor", "--model", m, "--gen", R(f"mgen__{t}"), "--states", R(f"mstates__{t}")],
          needs=[R(f"mstates__{t}/DONE")])
    stage(f"mint__{t}", ["intervene", "--model", m, "--gen", R(f"mgen__{t}"), "--states", R(f"mstates__{t}"),
                         "--monitor", R(f"mmon__{t}")], needs=[R(f"mmon__{t}/DONE")], env_extra=env)
    global RUN
    old = RUN
    # disagreement signal (backup detector)
    RUN = os.path.join(P, "code", "fb_disagree.py")
    stage(f"mdis__{t}", ["run", "--model", m, "--gen", R(f"mgen__{t}"), "--states", R(f"mstates__{t}"), "--monitor", R(f"mmon__{t}")],
          needs=[R(f"mmon__{t}/DONE")], env_extra=env)
    # real maths (GSM8K): ledger prompting with step checks and local repair
    RUN = os.path.join(P, "code", "fb_math.py")
    stage(f"math__{t}", ["run", "--model", m, "--n", "500"], env_extra=env)
    # causal test on real maths: inject an error into the model's own ledger
    RUN = os.path.join(P, "code", "fb_mathdtmi.py")
    stage(f"mathdtmi__{t}", ["run", "--model", m, "--math", R(f"math__{t}")], needs=[R(f"math__{t}/DONE")], env_extra=env)
    # monitor on GSM8K + transfer of the graph-trained monitor
    RUN = os.path.join(P, "code", "fb_mathmon.py")
    q4 = ["--quant4", "1"] if big else []
    stage(f"mathmon__{t}", ["run", "--model", m, "--math", R(f"math__{t}"), "--mon", R(f"mmon__{t}")] + q4,
          needs=[R(f"math__{t}/DONE"), R(f"mmon__{t}/DONE")])
    RUN = old
    free_model(m)


if __name__ == "__main__":
    log("MON PIPELINE START", MODELS)
    for m in MODELS:
        run_model(m)
    log("MON PIPELINE END")
    open(os.path.join(P, "runs", "_MON_PIPELINE_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
