"""CPU queue beside the GPU queue: builds the benchmark once, then every 5 minutes runs the statistics
(fb_cpu.py boot) for each model whose monitor finished, and refreshes the why-analysis."""
import os, subprocess, time
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(P, ".venv", "bin", "python")
import mon_pipeline as MP


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
if not os.path.exists(os.path.join(P, "bench", "DONE")):
    log("bench start"); subprocess.call([PY, os.path.join(P, "code", "fb_cpu.py"), "bench"], cwd=os.path.join(P, "code"), env=env); log("bench end")
while True:
    for m in MP.MODELS:
        t = m.split("/")[-1]
        if os.path.exists(os.path.join(P, "runs", f"mmon__{t}", "DONE")) and not os.path.exists(os.path.join(P, "runs", f"mboot__{t}", "DONE")):
            log("boot", t)
            os.makedirs(os.path.join(P, "runs", f"mboot__{t}", "logs"), exist_ok=True)
            with open(os.path.join(P, "runs", f"mboot__{t}", "logs", "run.log"), "a") as f:
                subprocess.call([PY, os.path.join(P, "code", "fb_cpu.py"), "boot", "--model", t], cwd=os.path.join(P, "code"),
                                env=env, stdout=f, stderr=subprocess.STDOUT)
    subprocess.call([PY, os.path.join(P, "code", "fb_explain.py")], cwd=os.path.join(P, "code"), env=env,
                    stdout=open(os.path.join(P, "runs", "_explain_last.log"), "w"), stderr=subprocess.STDOUT)
    if os.path.exists(os.path.join(P, "runs", "_POST_DONE")):
        log("all done"); break
    time.sleep(300)
