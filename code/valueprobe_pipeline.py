"""Option A for the supervisor's probabilistic rollback (2026-10-11): a much larger training set for the value probe.
For each model: ledgers on 3,000 GSM8K TRAIN problems -> exhaustive rewrites from every step of the failing ledgers
(4 plain rewrites per step, no hints) -> hidden states of those ledgers -> value probe trained on TRAIN data only and
tested on the existing GSM8K TEST rollback data (fb_valueprobe2.py, CPU).  Runs after the multi-model self-training."""
import os, subprocess, time
os.environ["FB_GPU_MEM"] = "0.72"          # ~9 GB of the GPU is held by a process outside this project (2026-10-11)
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import mon_pipeline as MP
R = lambda n: os.path.join(P, "runs", n)


def busy():
    ps = subprocess.run("ps -eo args", shell=True, capture_output=True, text=True).stdout
    return "selftrain_pipeline.py" in ps or any(f"--out {P}/runs/" in l for l in ps.split("\n"))


while busy():
    time.sleep(120)
for m in ["mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-4B"]:
    t = m.split("/")[-1]
    MP.RUN = os.path.join(P, "code", "fb_math.py")
    MP.stage(f"math__{t}__gsmtrain", ["run", "--model", m, "--n", "3000", "--data", "gsm8k_train"])
    MP.RUN = os.path.join(P, "code", "fb_rollback.py")
    MP.stage(f"rollback__{t}__train", ["explore", "--model", m, "--math", R(f"math__{t}__gsmtrain"), "--mh", "0", "--max-fail", "2500"],
             needs=[R(f"math__{t}__gsmtrain/DONE")])
    MP.RUN = os.path.join(P, "code", "fb_mathmon.py")
    MP.stage(f"mathmon__{t}__gsmtrain", ["run", "--model", m, "--math", R(f"math__{t}__gsmtrain"), "--mon", R(f"mmon__{t}")],
             needs=[R(f"math__{t}__gsmtrain/DONE"), R(f"mmon__{t}/DONE")])
    MP.free_model(m)
os.makedirs(R("valueprobe2"), exist_ok=True)
subprocess.call(f"cd {P}/code && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 {P}/.venv/bin/python fb_valueprobe2.py Mistral-7B-Instruct-v0.3 Qwen3-4B >> {R('valueprobe2/run.log')} 2>&1", shell=True)
open(R("_VALUEPROBE2_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
# rerun of the one self-training eval that failed (vLLM out of memory at start, 2026-10-11)
MP.RUN = os.path.join(P, "code", "fb_math.py")
MP.stage("math__Yi-1.5-9B-Chat__stctl_gsm_hard", ["run", "--model", "01-ai/Yi-1.5-9B-Chat", "--n", "500", "--data", "gsm_hard",
         "--lora", R("stsctl__Yi-1.5-9B-Chat/adapter")], needs=[R("stsctl__Yi-1.5-9B-Chat/DONE")])
MP.free_model("01-ai/Yi-1.5-9B-Chat")
