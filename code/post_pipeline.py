"""Second queue: waits for the main monitor queue to finish, then for every model runs the GSM8K monitor
(fb_mathmon.py) and finally the why-analysis (fb_explain.py).  Same skip/DONE rules as the main queue."""
import os, subprocess, time
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(P, ".venv", "bin", "python")
import mon_pipeline as MP


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


while not os.path.exists(os.path.join(P, "runs", "_MON_PIPELINE_DONE")):
    time.sleep(120)
log("main queue finished; starting post queue")
for m in MP.MODELS:
    t = m.split("/")[-1]
    R = lambda n: os.path.join(P, "runs", n)
    MP.RUN = os.path.join(P, "code", "fb_mathmon.py")
    q4 = ["--quant4", "1"] if "32B" in m else []
    MP.stage(f"mathmon__{t}", ["run", "--model", m, "--math", R(f"math__{t}"), "--mon", R(f"mmon__{t}")] + q4,
             needs=[R(f"math__{t}/DONE"), R(f"mmon__{t}/DONE")])
subprocess.call([PY, os.path.join(P, "code", "fb_explain.py")], cwd=P)
log("POST QUEUE END")
open(os.path.join(P, "runs", "_POST_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
