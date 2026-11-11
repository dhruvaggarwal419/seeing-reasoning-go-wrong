"""Numbers that need the raw per-item files (not only summary.json).  CPU only, reads JSONL, runs no model.

Writes derived/derived.json with
  selftrain   paired comparisons on the SAME test problem ids, recomputed from math.jsonl with the current
              answer parser and checker (code/fb_math.py): verified-correct, ledger accuracy, plain accuracy, flag rate;
              repair/restart verified are read from the stored rows (their texts are not saved).
  rollback_hint  restart-with-hint minus restart on held-out failures (odd problem ids), with every one of the
              4 samples per arm used (expected one-try accuracy); CIs by failure and by problem (cluster bootstrap).
  chr_gate    the gate replay of code/fb_chr_gate.py (rule chosen on even ids, reported on odd ids).
Refresh:  python3 derived_results.py   (then collect_results.py)
"""
import json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RUNS = os.path.join(ROOT, "dgx_runs", "runs")
sys.path.insert(0, os.path.join(ROOT, "code"))
import fb_math as FM  # noqa: E402  (read-only use of the project's parser and checker)

OUT = os.path.join(HERE, "derived")
os.makedirs(OUT, exist_ok=True)
NB = 2000


def rows(run):
    f = os.path.join(RUNS, run, "math.jsonl")
    if not os.path.exists(f):
        return None
    return {r["id"]: r for r in (json.loads(l) for l in open(f) if l.strip())}


def rescore(r):
    ans_l = FM.parse_answer(r["ledger_text"])
    flag = FM.check_ledger(r["q"], r["ledger_text"])[1] is not None
    led = bool(FM.correct(ans_l, r["gold"]))
    plain = bool(FM.correct(FM.parse_answer(r.get("plain_text") or ""), r["gold"]))
    return dict(verified_correct=float(led and not flag), ledger=float(led), plain=float(plain), flag=float(flag),
                repair_verified=float(r["repair_verified"]), restart_verified=float(r["restart_verified"]))


def paired(a, b, rng):
    d = np.array(b) - np.array(a)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB)]
    return dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def selftrain():
    pairs = {  # name: (base run, trained run)
        "q25_gsm8k_st": ("math__Qwen2.5-7B-Instruct", "math__Qwen2.5-7B-Instruct__st_gsm8k"),
        "q25_gsm8k_ctl": ("math__Qwen2.5-7B-Instruct", "math__Qwen2.5-7B-Instruct__stctl_gsm8k"),
        "q25_gsm8k_st_vs_ctl": ("math__Qwen2.5-7B-Instruct__stctl_gsm8k", "math__Qwen2.5-7B-Instruct__st_gsm8k"),
        "q25_gsmhard_st": ("math__Qwen2.5-7B-Instruct__gsm_hard", "math__Qwen2.5-7B-Instruct__st_gsm_hard"),
        "q25_gsm8k_ans": ("math__Qwen2.5-7B-Instruct", "math__Qwen2.5-7B-Instruct__stans_gsm8k"),
        "q25_gsm8k_st_vs_ans": ("math__Qwen2.5-7B-Instruct__stans_gsm8k", "math__Qwen2.5-7B-Instruct__st_gsm8k"),
        "q25_gsmhard_ans": ("math__Qwen2.5-7B-Instruct__gsm_hard", "math__Qwen2.5-7B-Instruct__stans_gsm_hard"),
        "q25_gsmhard_st_vs_ans": ("math__Qwen2.5-7B-Instruct__stans_gsm_hard", "math__Qwen2.5-7B-Instruct__st_gsm_hard"),
        "q3_8b_gsm8k_st": ("math__Qwen3-8B", "math__Qwen3-8B__st_gsm8k"),
        "q3_8b_gsmhard_st": ("math__Qwen3-8B__gsm_hard", "math__Qwen3-8B__st_gsm_hard"),
    }
    out = {}
    for name, (ra, rb) in pairs.items():
        A, B = rows(ra), rows(rb)
        if not A or not B:
            out[name] = None
            continue
        ids = sorted(set(A) & set(B))
        same_q = all(A[i]["q"] == B[i]["q"] and A[i]["gold"] == B[i]["gold"] for i in ids)
        SA = {i: rescore(A[i]) for i in ids}; SB = {i: rescore(B[i]) for i in ids}
        rng = np.random.default_rng(0)
        res = dict(base_run=ra, new_run=rb, n=len(ids), same_questions=same_q,
                   ledger_text_changed=int(sum(A[i]["ledger_text"] != B[i]["ledger_text"] for i in ids)))
        for k in ("verified_correct", "ledger", "plain", "flag", "repair_verified", "restart_verified"):
            a = [SA[i][k] for i in ids]; b = [SB[i][k] for i in ids]
            res[k] = dict(base=float(np.mean(a)), new=float(np.mean(b)), diff=paired(a, b, rng))
        # agreement of the recomputation with the stored fields
        res["stored_vs_recomputed_verified_mismatch"] = int(
            sum(bool(A[i]["verified_correct"]) != bool(SA[i]["verified_correct"]) for i in ids) +
            sum(bool(B[i]["verified_correct"]) != bool(SB[i]["verified_correct"]) for i in ids))
        out[name] = res
    for run in ("stc__Qwen2.5-7B-Instruct", "stc__Qwen3-8B", "stcctl__Qwen2.5-7B-Instruct", "stcans__Qwen2.5-7B-Instruct"):
        try:
            s = json.load(open(os.path.join(RUNS, run, "summary.json")))
            kinds = defaultdict(int)
            for l in open(os.path.join(RUNS, run, "sft.jsonl")):
                kinds[json.loads(l).get("kind", "?")] += 1
            s["kinds"] = dict(kinds)
            out[run] = s
        except Exception:
            out[run] = None
    return out


def rollback_hint():
    out = {}
    for m in ("Qwen3-8B", "Qwen2.5-7B-Instruct", "Phi-3.5-mini-instruct", "Qwen3-4B", "Yi-1.5-9B-Chat", "Mistral-7B-Instruct-v0.3"):
        p1 = os.path.join(RUNS, f"rollback__{m}"); p2 = os.path.join(RUNS, f"rollback2__{m}")
        if not os.path.exists(os.path.join(p2, "explore2.jsonl")):
            out[m] = None
            continue
        F = json.load(open(os.path.join(p1, "failures.json")))
        T = defaultdict(lambda: defaultdict(list))
        for l in open(os.path.join(p1, "explore.jsonl")):
            e = json.loads(l)
            if e["mode"] == "plain" and e["c"] == 0:
                T[e["fi"]]["restart"].append(e)
            if e["mode"] == "plain" and e["c"] == F[e["fi"]]["f"]:
                T[e["fi"]]["fail_line"].append(e)
        for l in open(os.path.join(p2, "explore2.jsonl")):
            e = json.loads(l)
            T[e["fi"]][e["mode"]].append(e)
        te = [fi for fi in range(len(F)) if F[fi]["id"] % 2 == 1 and T[fi]["restart"] and T[fi]["restart_hint"]]
        ids = np.array([F[fi]["id"] for fi in te]); uniq = np.unique(ids)
        res = dict(n_failures=len(te), n_problems=int(len(uniq)),
                   samples_per_arm=sorted({(len(T[fi]["restart"]), len(T[fi]["restart_hint"])) for fi in te}))
        for arm in ("restart_hint", "reason_hint", "fail_line"):
            ok = [fi for fi in te if T[fi][arm]]
            d = np.array([np.mean([x["correct"] for x in T[fi][arm]]) - np.mean([x["correct"] for x in T[fi]["restart"]]) for fi in ok])
            first = np.array([float(T[fi][arm][0]["correct"]) - float(T[fi]["restart"][0]["correct"]) for fi in ok])
            rng = np.random.default_rng(0)
            bf = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB)]
            oid = np.array([F[fi]["id"] for fi in ok]); u = np.unique(oid); grp = {i: d[oid == i] for i in u}
            rng = np.random.default_rng(0)
            bc = [np.concatenate([grp[i] for i in rng.choice(u, len(u))]).mean() for _ in range(NB)]
            res[arm] = dict(
                acc_all_samples=float(np.mean([np.mean([x["correct"] for x in T[fi][arm]]) for fi in ok])),
                restart_all_samples=float(np.mean([np.mean([x["correct"] for x in T[fi]["restart"]]) for fi in ok])),
                diff_all_samples=float(d.mean()),
                ci_by_failure=[float(np.percentile(bf, 2.5)), float(np.percentile(bf, 97.5))],
                ci_by_problem=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                diff_first_sample=float(first.mean()))
        out[m] = res
    return out


def chr_gate():
    sys.path.insert(0, os.path.join(ROOT, "code"))
    import fb_chr_gate as G
    out = {}
    for m in ("Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B-Instruct", "Phi-3.5-mini-instruct", "Yi-1.5-9B-Chat",
              "Mistral-7B-Instruct-v0.3", "Qwen2.5-7B-Instruct__gsm_hard"):
        d = os.path.join(RUNS, f"chr__{m}")
        if os.path.exists(os.path.join(d, "chr_items.jsonl")):
            out[m] = G.run(d, os.path.join(RUNS, f"math__{m}"))
    return out


def main():
    D = dict(selftrain=selftrain(), rollback_hint=rollback_hint(), chr_gate=chr_gate())
    json.dump(D, open(os.path.join(OUT, "derived.json"), "w"), indent=1)
    st = D["selftrain"]
    for k, v in st.items():
        if v and "verified_correct" in v:
            vc = v["verified_correct"]
            print(k, v["n"], "changed", v["ledger_text_changed"], "VCR", round(vc["base"], 3), "->", round(vc["new"], 3),
                  "diff", round(vc["diff"]["mean"], 3), [round(x, 3) for x in vc["diff"]["ci"]], "mismatch", v["stored_vs_recomputed_verified_mismatch"])
    for m, v in D["rollback_hint"].items():
        if v:
            r = v["restart_hint"]
            print(m, v["n_failures"], v["n_problems"], round(r["diff_all_samples"], 3), [round(x, 3) for x in r["ci_by_failure"]],
                  [round(x, 3) for x in r["ci_by_problem"]], "first", round(r["diff_first_sample"], 3))


if __name__ == "__main__":
    main()
