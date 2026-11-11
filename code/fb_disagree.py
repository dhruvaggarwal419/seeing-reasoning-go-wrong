"""Disagreement signal for the early-warning monitor (backup if the hidden-state probe only matches entropy).

At every monitored statement t of a CoT, sample 4 short continuations from the prefix that ends at t and read
the NEXT statement each one writes (node, value).  Disagreement = 1 - (share of the most common next statement).
No ground truth is used.  Compared with the probe and entropy on the same examples, and combined with the probe.
"""
import argparse, json, os, pickle, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_monitor as M


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--monitor", required=True)
    ap.add_argument("--m", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in M.jload(os.path.join(a.gen, "cots.jsonl"))}
    srows = M.jload(os.path.join(a.states, "state_rows.jsonl"))
    rows = [cots[(s["task_id"], s["kind"], s["j"])] for s in srows]
    for r in rows:
        M.add_support(M.prob(r["task_id"]), r)
    Z = np.load(os.path.join(a.states, "states.npz"))
    ex = M._examples(rows, Z["meta"], None)
    from fb_llm import Runner
    from vllm import SamplingParams
    R = Runner(a.model)
    texts = []
    for e in ex:
        r = rows[e["row"]]; p = M.prob(r["task_id"])
        texts.append(R.chat(p["prompt"], r["text"][:r["statements"][e["t"]]["end"]] + "\n"))
    log("disagreement prompts", len(texts))
    res = R.llm.generate(texts, SamplingParams(n=a.m, temperature=0.8, top_p=0.95, max_tokens=48, seed=5), use_tqdm=False)
    for e, o in zip(ex, res):
        r = rows[e["row"]]; p = M.prob(r["task_id"]); end = r["statements"][e["t"]]["end"]
        nxt = []
        for c in o.outputs:
            st = M.statements(p, r["text"][:end] + "\n" + c.text)
            later = [s for s in st if s["pos"] > end]
            nxt.append((later[0]["node"], later[0]["value"]) if later else ("none", c.text[:12]))
        e["disagree"] = 1 - Counter(nxt).most_common(1)[0][1] / len(nxt)
    mon = pickle.load(open(os.path.join(a.monitor, "monitor.pkl"), "rb"))
    X = Z[f"L{mon['layer']}"].astype(np.float32)
    probe = mon["clf"].decision_function((X - mon["mu"]) / mon["sd"])
    for e in ex:
        e["probe"] = float(probe[e["xi"]])
    auc = lambda y, s: float(roc_auc_score(y, s)) if len(set(y)) == 2 else None
    rep = {}
    tr = [e for e in ex if e["split"] == "train"]
    for target in ("y_next", "y_next_dep", "y_final"):
        rep[target] = {}
        ytr = np.array([e[target] for e in tr])
        F = lambda S: np.array([[e["probe"], e["disagree"], e["ent"]] for e in S])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(F(tr), ytr) if len(set(ytr)) == 2 else None
        for gname, fams in (("test_in", M.MON_TRAIN), ("test_ood_circuit", ["circuit_value"])):
            g = [e for e in ex if e["split"] == "test" and e["family"] in fams]
            y = [e[target] for e in g]
            rep[target][gname] = dict(n=len(g), disagreement=auc(y, [e["disagree"] for e in g]), probe=auc(y, [e["probe"] for e in g]),
                                      entropy=auc(y, [e["ent"] for e in g]),
                                      probe_plus_disagreement=(auc(y, clf.decision_function(F(g))) if clf is not None else None))
    json.dump(rep, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(a.out, "examples.jsonl"), "w") as f:
        for e in ex:
            f.write(json.dumps({k: e[k] for k in ("row", "t", "task_id", "family", "split", "y_next", "y_next_dep", "y_final", "ent", "probe", "disagree")}) + "\n")
    log("DISAGREE", json.dumps(rep))
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


if __name__ == "__main__":
    main()
