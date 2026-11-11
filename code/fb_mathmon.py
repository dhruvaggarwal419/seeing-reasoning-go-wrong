"""Monitor on real maths (GSM8K ledgers).  Labels come free from the deterministic ledger checker:
the first failing line is the divergence point; the final answer is right or wrong.

For every ledger line t before the first failing line we read, at the end of line t:
  hidden states (same layers as the synthetic monitor), full-softmax token entropy and min log-prob of line t.
Targets: y_next = a failing line within the next 3 lines; y_final = the final answer is wrong.
Problems with even id train, odd id test.

Compared detectors (AUROC on the test half):
  entropy, -min log-prob, position, confidence combo (fit on the train half)
  probe trained on GSM8K checker labels (per layer)
  TRANSFER: the monitor trained only on exact-graph tasks (no GSM8K data), used as is,
            and with its features re-standardised on GSM8K (weights unchanged)
"""
import argparse, json, os, pickle, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_math as FM

K_AHEAD = 3
FAILS = ("arithmetic", "grounding", "order", "unparsable")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--math", required=True)
    ap.add_argument("--mon", required=True)
    ap.add_argument("--quant4", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=4)
    ap.add_argument("--C", type=float, default=0.01)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from fb_run import chat_prefix
    mon = pickle.load(open(os.path.join(a.mon, "monitor.pkl"), "rb"))
    Lmon = int(mon["layer"])
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    kw = dict(dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False)
    if a.quant4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    m = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    nL = m.config.num_hidden_layers
    layers = sorted({nL // 4, nL // 2, (3 * nL) // 4, nL - 1, Lmon})
    data = [json.loads(l) for l in open(os.path.join(a.math, "math.jsonl"))]
    qs = {d["id"]: d["q"] for d in data}
    ex, feats = [], {l: [] for l in layers}
    with torch.no_grad():
        for d in data:
            q = qs[d["id"]]
            texts = [("greedy", 0, d["ledger_text"])] + [("sample", j, t) for j, t in enumerate(d["ledger_samples"][:a.max_samples])]
            for kind, j, text in texts:
                lines, f, why = FM.check_ledger(q, text)
                if len(lines) < 2:
                    continue
                if why not in FAILS:
                    f = None
                ans_ok = FM.correct(FM.parse_answer(text), d["gold"])
                pre = chat_prefix(tok, FM.LEDGER.format(q=q))
                enc = tok(pre + text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=3072)
                offs = enc["offset_mapping"]; ids = torch.tensor([enc["input_ids"]], device=m.device)
                out = m(input_ids=ids, output_hidden_states=True, use_cache=False)
                logits = out.logits[0].float()
                lp = torch.log_softmax(logits, -1)
                ent = -(lp.exp() * lp).sum(-1)                         # entropy of the next-token distribution
                chosen = lp[:-1].gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
                n = len(lines)
                for t in range(n):
                    if f is not None and t >= f:
                        break
                    st = len(pre) + lines[t]["start"]
                    nl = text.find("\n", lines[t]["start"]); en = len(pre) + (nl if nl != -1 else len(text))
                    tix = [i for i, (s0, s1) in enumerate(offs) if st <= s0 < en]
                    if not tix:
                        continue
                    last = tix[-1]
                    for l in layers:
                        feats[l].append(out.hidden_states[l + 1][0, last].float().cpu().numpy().astype(np.float16))
                    cl = [chosen[i - 1].item() for i in tix if i >= 1]
                    ex.append(dict(id=d["id"], kind=kind, j=j, t=t, n=n, div=f,
                                   y_next=int(f is not None and f - t <= K_AHEAD), y_final=int(not ans_ok),
                                   ent=float(ent[[i - 1 for i in tix if i >= 1]].mean().item()) if cl else 0.0,
                                   minlp=float(min(cl)) if cl else 0.0, posfrac=t / max(1, n)))
            if d["id"] % 50 == 0:
                log("problem", d["id"], "examples", len(ex))
    X = {l: np.stack(feats[l]).astype(np.float32) for l in layers}
    tr = np.array([e["id"] % 2 == 0 for e in ex]); te = ~tr

    def auc(y, s):
        return float(roc_auc_score(y, s)) if len(set(y)) == 2 else None

    rep = {"n_examples": len(ex), "n_train": int(tr.sum()), "n_test": int(te.sum()), "monitor_layer": Lmon, "auroc": {}}
    for target in ("y_next", "y_final"):
        y = np.array([e[target] for e in ex]); r = {}
        r["pos_rate_test"] = float(y[te].mean())
        r["entropy"] = auc(y[te], [e["ent"] for e, k in zip(ex, te) if k])
        r["neg_min_logprob"] = auc(y[te], [-e["minlp"] for e, k in zip(ex, te) if k])
        r["position"] = auc(y[te], [e["posfrac"] for e, k in zip(ex, te) if k])
        F = np.array([[e["ent"], e["minlp"], e["posfrac"]] for e in ex])
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit((F[tr] - mu) / sd, y[tr])
        r["confidence_combo"] = auc(y[te], clf.decision_function((F[te] - mu) / sd))
        for l in layers:
            mu, sd = X[l][tr].mean(0), X[l][tr].std(0) + 1e-6
            clf = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced").fit((X[l][tr] - mu) / sd, y[tr])
            r[f"probe_gsm8k_L{l}"] = auc(y[te], clf.decision_function((X[l][te] - mu) / sd))
        # transfer: synthetic-graph monitor, no GSM8K training
        Xm = X[Lmon][te]
        r["transfer_graph_monitor"] = auc(y[te], mon["clf"].decision_function((Xm - mon["mu"]) / mon["sd"]))
        mu2, sd2 = X[Lmon][tr].mean(0), X[Lmon][tr].std(0) + 1e-6
        r["transfer_graph_monitor_restd"] = auc(y[te], mon["clf"].decision_function((Xm - mu2) / sd2))
        rep["auroc"][target] = r
    json.dump(rep, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(a.out, "examples.jsonl"), "w") as fo:
        for e in ex:
            fo.write(json.dumps(e) + "\n")
    np.savez_compressed(os.path.join(a.out, "states.npz"), **{f"L{l}": X[l].astype(np.float16) for l in layers})
    log("MATHMON", json.dumps(rep))
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


if __name__ == "__main__":
    main()
