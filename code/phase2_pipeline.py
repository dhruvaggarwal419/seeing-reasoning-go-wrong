"""Phase 2 GPU queue (starts when the main queue has finished):
  for every model: ledger + step checks + local repair on SVAMP, ASDiv, GSM-Hard and our GraphWord;
  error injection on GraphWord ledgers; strongest existing baseline (Qwen2.5-Math-PRM-7B) on the GSM8K ledgers."""
import os, time
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import mon_pipeline as MP


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


while not os.path.exists(os.path.join(P, "runs", "_RETRY_DONE")):        # main queue AND its retry pass are finished
    time.sleep(120)
log("PHASE2 START")
R = lambda n: os.path.join(P, "runs", n)
import subprocess


def gpu_stage_running():
    ps = subprocess.run("ps -eo args", shell=True, capture_output=True, text=True).stdout
    return any(f"--out {P}/runs/" in l and "grep" not in l for l in ps.split("\n"))


while gpu_stage_running():                 # a stage started by an earlier copy of this queue is still on the GPU
    time.sleep(60)


def rollback(m, t):
    MP.RUN = os.path.join(P, "code", "fb_rollback.py")
    MP.stage(f"rollback__{t}", ["explore", "--model", m, "--math", R(f"math__{t}"), "--mathmon", R(f"mathmon__{t}")],
             needs=[R(f"math__{t}/DONE")])


# PRIORITY (user, 2026-10-09): probabilistic rollback first on the models whose GSM8K runs are done
for m in ["Qwen/Qwen3-4B", "microsoft/Phi-3.5-mini-instruct", "Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct"]:
    if m in MP.MODELS:
        rollback(m, m.split("/")[-1]); MP.free_model(m)


def rollback2(m, t):
    MP.RUN = os.path.join(P, "code", "fb_rollback.py")
    MP.stage(f"rollback2__{t}", ["explore2", "--model", m, "--math", R(f"math__{t}"), "--prev", R(f"rollback__{t}")],
             needs=[R(f"rollback__{t}/DONE")])


# TURNAROUND (2026-10-09): hinted restart + reason hint arms, then the dynamic portfolio policy (rank2)
for m in ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B", "Qwen/Qwen2.5-7B-Instruct", "microsoft/Phi-3.5-mini-instruct"]:
    if m in MP.MODELS:
        rollback2(m, m.split("/")[-1]); MP.free_model(m)


def chr_(m, t, ds=""):
    MP.RUN = os.path.join(P, "code", "fb_chr.py")
    MP.stage(f"chr__{t}{ds}", ["run", "--model", m, "--math", R(f"math__{t}{ds}")], needs=[R(f"math__{t}{ds}/DONE")])


CHR_MODELS = ["Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-4B", "microsoft/Phi-3.5-mini-instruct",
              "01-ai/Yi-1.5-9B-Chat", "mistralai/Mistral-7B-Instruct-v0.3"]


def selftrain(m, t):
    """Checker-in-the-loop self-training: collect on GSM8K train -> LoRA SFT -> evaluate on GSM8K test (+ GSM-Hard)."""
    MP.RUN = os.path.join(P, "code", "fb_selftrain.py")
    MP.stage(f"stc__{t}", ["collect", "--model", m, "--n", "4000"])
    MP.RUN = os.path.join(P, "code", "fb_run.py")
    MP.stage(f"sts__{t}", ["sft", "--model", m, "--data", R(f"stc__{t}/sft.jsonl"), "--out-adapter", R(f"sts__{t}/adapter"),
                           "--epochs", "1", "--accum", "8", "--lr", "1e-4", "--max-len", "1024"], needs=[R(f"stc__{t}/DONE")])
    MP.RUN = os.path.join(P, "code", "fb_math.py")
    for ds in ("gsm8k", "gsm_hard"):
        MP.stage(f"math__{t}__st_{ds}", ["run", "--model", m, "--n", "500", "--data", ds, "--lora", R(f"sts__{t}/adapter")],
                 needs=[R(f"sts__{t}/DONE")])


# PENDING ITEMS (user, 2026-10-10 morning): (1) STaR-style answer-only control for self-training (Qwen2.5);
# (2) GSM8K hidden states + PRM baseline for Qwen3-8B (6th model for early warning vs PRM)
t25 = "Qwen2.5-7B-Instruct"
MP.RUN = os.path.join(P, "code", "fb_selftrain.py")
MP.stage(f"stcans__{t25}", ["collect", "--model", "Qwen/" + t25, "--n", "4000", "--control", "answer_only", "--match", R(f"stc__{t25}/sft.jsonl")],
         needs=[R(f"stc__{t25}/DONE")])
MP.RUN = os.path.join(P, "code", "fb_run.py")
MP.stage(f"stsans__{t25}", ["sft", "--model", "Qwen/" + t25, "--data", R(f"stcans__{t25}/sft.jsonl"), "--out-adapter", R(f"stsans__{t25}/adapter"),
                            "--epochs", "1", "--accum", "8", "--lr", "1e-4", "--max-len", "1024"], needs=[R(f"stcans__{t25}/DONE")])
MP.RUN = os.path.join(P, "code", "fb_math.py")
for ds in ("gsm8k", "gsm_hard"):
    MP.stage(f"math__{t25}__stans_{ds}", ["run", "--model", "Qwen/" + t25, "--n", "500", "--data", ds, "--lora", R(f"stsans__{t25}/adapter")],
             needs=[R(f"stsans__{t25}/DONE")])
MP.free_model("Qwen/" + t25)
MP.RUN = os.path.join(P, "code", "fb_mathmon.py")
MP.stage("mathmon__Qwen3-8B", ["run", "--model", "Qwen/Qwen3-8B", "--math", R("math__Qwen3-8B"), "--mon", R("mmon__Qwen3-8B")],
         needs=[R("math__Qwen3-8B/DONE"), R("mmon__Qwen3-8B/DONE")])
MP.RUN = os.path.join(P, "code", "fb_prm.py")
MP.stage("prm__Qwen3-8B", ["run", "--model", "Qwen/Qwen3-8B", "--math", R("math__Qwen3-8B"), "--mathmon", R("mathmon__Qwen3-8B")],
         needs=[R("mathmon__Qwen3-8B/DONE")])
MP.free_model("Qwen/Qwen3-8B"); MP.free_model("Qwen/Qwen2.5-Math-PRM-7B")

# PRIORITY (user, 2026-10-09 23:45): base Qwen3-8B on the other datasets first (needed for the trained-vs-base
# comparison on GSM-Hard and for CHR on these datasets), then CHR on them
MP.RUN = os.path.join(P, "code", "fb_math.py")
for ds in ("gsm_hard", "svamp", "asdiv", "graphword"):
    MP.stage(f"math__Qwen3-8B__{ds}", ["run", "--model", "Qwen/Qwen3-8B", "--n", "500", "--data", ds])
for ds in ("__gsm_hard", "__svamp", "__asdiv", "__graphword"):
    chr_("Qwen/Qwen3-8B", "Qwen3-8B", ds)
MP.free_model("Qwen/Qwen3-8B")

# CHECK -> HINT -> RESTART end to end (2026-10-09 17:45): GSM8K for every model first
for m in CHR_MODELS:
    if m in MP.MODELS:
        chr_(m, m.split("/")[-1]); MP.free_model(m)
# SELF-TRAINING (2026-10-09 18:00): Qwen2.5, then its control, then Qwen3-8B
selftrain("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct")
# CONTROL for self-training: same recipe, same number of examples, but NO checker/gold filter (is the checker the cause?)
for m in ["Qwen/Qwen2.5-7B-Instruct"]:
    if m in MP.MODELS:
        t = m.split("/")[-1]
        MP.RUN = os.path.join(P, "code", "fb_selftrain.py")
        MP.stage(f"stcctl__{t}", ["collect", "--model", m, "--n", "4000", "--control", "unfiltered", "--match", R(f"stc__{t}/sft.jsonl")],
                 needs=[R(f"stc__{t}/DONE")])
        MP.RUN = os.path.join(P, "code", "fb_run.py")
        MP.stage(f"stsctl__{t}", ["sft", "--model", m, "--data", R(f"stcctl__{t}/sft.jsonl"), "--out-adapter", R(f"stsctl__{t}/adapter"),
                                  "--epochs", "1", "--accum", "8", "--lr", "1e-4", "--max-len", "1024"], needs=[R(f"stcctl__{t}/DONE")])
        MP.RUN = os.path.join(P, "code", "fb_math.py")
        MP.stage(f"math__{t}__stctl_gsm8k", ["run", "--model", m, "--n", "500", "--data", "gsm8k", "--lora", R(f"stsctl__{t}/adapter")],
                 needs=[R(f"stsctl__{t}/DONE")])
        MP.free_model(m)
selftrain("Qwen/Qwen3-8B", "Qwen3-8B"); MP.free_model("Qwen/Qwen3-8B")
# CHR on the other datasets
for m in CHR_MODELS:
    if m in MP.MODELS:
        t = m.split("/")[-1]
        for ds in ("__gsm_hard", "__svamp", "__asdiv", "__graphword"):
            chr_(m, t, ds)
        MP.free_model(m)


def dtmi2(m, t, ds=""):
    MP.RUN = os.path.join(P, "code", "fb_mathdtmi.py")
    MP.stage(f"mathdtmi2__{t}{ds}", ["run", "--model", m, "--math", R(f"math__{t}{ds}")], needs=[R(f"math__{t}{ds}/DONE")])


def mint3(m, t, env=None):
    MP.RUN = os.path.join(P, "code", "fb_monitor.py")
    MP.stage(f"mint3__{t}", ["intervene2", "--model", m, "--gen", R(f"mgen__{t}"), "--states", R(f"mstates__{t}"),
                             "--monitor", R(f"mmon__{t}"), "--equal-budget", "1"], needs=[R(f"mmon__{t}/DONE")], env_extra=env)


# FIXES (2026-10-09, after the analysis audit): error injection only on computed lines + tolerant parsing (mathdtmi2),
# and the where-to-go-back study with an equal total token budget for every policy (mint3)
for m in MP.MODELS:
    t = m.split("/")[-1]
    dtmi2(m, t); dtmi2(m, t, "__graphword")
for m in ["Qwen/Qwen3-4B", "Qwen/Qwen2.5-7B-Instruct", "microsoft/Phi-3.5-mini-instruct"]:
    if m in MP.MODELS:
        mint3(m, m.split("/")[-1]); MP.free_model(m)
for attempt in (1, 2):                    # second pass retries stages that failed in the first
  log("phase 2 pass", attempt)
  for m in MP.MODELS:
      t = m.split("/")[-1]
      env = {"FB_QUANT": "bnb", "FB_GPU_MEM": "0.85"} if "32B" in m else {}
      # GSM8K stages with checker v2 (skipped when already done with v2; Qwen3-4B v1 results were kept as *_checkerv1)
      MP.RUN = os.path.join(P, "code", "fb_math.py")
      MP.stage(f"math__{t}", ["run", "--model", m, "--n", "500"], env_extra=env)
      MP.RUN = os.path.join(P, "code", "fb_mathdtmi.py")
      MP.stage(f"mathdtmi__{t}", ["run", "--model", m, "--math", R(f"math__{t}")], needs=[R(f"math__{t}/DONE")], env_extra=env)
      MP.RUN = os.path.join(P, "code", "fb_mathmon.py")
      MP.stage(f"mathmon__{t}", ["run", "--model", m, "--math", R(f"math__{t}"), "--mon", R(f"mmon__{t}")] + (["--quant4", "1"] if "32B" in m else []),
               needs=[R(f"math__{t}/DONE"), R(f"mmon__{t}/DONE")])
      mint3(m, t, env)                        # equal-budget version replaces mint2 for the remaining models
      for ds in ("svamp", "asdiv", "gsm_hard", "graphword"):
          MP.RUN = os.path.join(P, "code", "fb_math.py")
          MP.stage(f"math__{t}__{ds}", ["run", "--model", m, "--n", "500", "--data", ds], env_extra=env)
      MP.RUN = os.path.join(P, "code", "fb_mathdtmi.py")
      MP.stage(f"mathdtmi__{t}__graphword", ["run", "--model", m, "--math", R(f"math__{t}__graphword")],
               needs=[R(f"math__{t}__graphword/DONE")], env_extra=env)
      MP.RUN = os.path.join(P, "code", "fb_prm.py")
      MP.stage(f"prm__{t}", ["run", "--model", m, "--math", R(f"math__{t}"), "--mathmon", R(f"mathmon__{t}")],
               needs=[R(f"mathmon__{t}/DONE")])
      rollback(m, t)
      rollback2(m, t)
      dtmi2(m, t); dtmi2(m, t, "__graphword")
      MP.free_model(m)
      MP.free_model("Qwen/Qwen2.5-Math-PRM-7B")
log("PHASE2 END")
open(os.path.join(P, "runs", "_PHASE2_DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
