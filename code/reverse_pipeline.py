"""CPU queue for answer reverse engineering (fb_reverse.py): runs on every finished maths run, keeps scanning
for new ones until phase 2 is done.  CPU only; never touches the GPU."""
import glob, os, subprocess, time
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(P, "runs"); PY = os.path.join(P, ".venv", "bin", "python")


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


while True:
    for d in sorted(glob.glob(os.path.join(RUNS, "math__*"))):
        name = os.path.basename(d)
        if "checker" in name or not os.path.exists(os.path.join(d, "DONE")):
            continue
        out = os.path.join(RUNS, "reverse__" + name[len("math__"):])
        if os.path.exists(os.path.join(out, "DONE")):
            continue
        os.makedirs(os.path.join(out, "logs"), exist_ok=True)
        log("START", name); t0 = time.time()
        with open(os.path.join(out, "logs", "run.log"), "a") as f:
            rc = subprocess.call([PY, os.path.join(P, "code", "fb_reverse.py"), "run", "--math", d, "--out", out, "--procs", "24"],
                                 stdout=f, stderr=subprocess.STDOUT, cwd=P)
        log("END", name, "rc", rc, f"{(time.time() - t0) / 60:.1f} min")
    if os.path.exists(os.path.join(RUNS, "_PHASE2_DONE")):
        break
    time.sleep(600)
log("REVERSE QUEUE END")
