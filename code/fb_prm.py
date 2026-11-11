"""Strongest existing baseline: a trained process reward model (Qwen/Qwen2.5-Math-PRM-7B) scores every ledger step.
Compared with our free detectors on the same examples as fb_mathmon (same lines, same test half):
  y_next  (a failing line within the next 3 lines) and y_final (final answer wrong)
PRM risk at line t = 1 - P(step t is good).  CoT-level: min step score vs final answer wrong, compared with the
deterministic checker flag."""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_math as FM

PRM = "Qwen/Qwen2.5-Math-PRM-7B"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)       # the model whose ledgers are scored (for bookkeeping)
    ap.add_argument("--out", required=True)
    ap.add_argument("--math", required=True)
    ap.add_argument("--mathmon", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    import torch, torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    from sklearn.metrics import roc_auc_score
    tok = AutoTokenizer.from_pretrained(PRM, trust_remote_code=True)
    m = AutoModel.from_pretrained(PRM, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
    m.config.use_cache = False                        # its remote code uses DynamicCache.get_usable_length (gone in transformers 4.56)
    sep = tok.encode("<extra_0>")[0]
    data = {d["id"]: d for d in (json.loads(l) for l in open(os.path.join(a.math, "math.jsonl")))}
    ex = [json.loads(l) for l in open(os.path.join(a.mathmon, "examples.jsonl"))]
    need = {(e["id"], e["kind"], e["j"]) for e in ex}
    scores = {}
    with torch.no_grad():
        for (i, kind, j) in sorted(need):
            d = data[i]
            text = d["ledger_text"] if kind == "greedy" else d["ledger_samples"][j]
            lines, f, why = FM.check_ledger(d["q"], text)
            steps = [text[l["start"]:].split("\n")[0] for l in lines]
            if not steps:
                continue
            msgs = [{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
                    {"role": "user", "content": d["q"]},
                    {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"}]
            conv = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            ids = tok.encode(conv, return_tensors="pt").to(m.device)
            out = m(input_ids=ids, use_cache=False)
            prob = F.softmax(out[0].float(), dim=-1)[0]
            mask = (ids[0] == sep)
            pos = prob[mask][:, 1].cpu().tolist()
            scores[(i, kind, j)] = pos
    log("scored", len(scores))
    for e in ex:
        s = scores.get((e["id"], e["kind"], e["j"]))
        e["prm_risk"] = (1 - s[e["t"]]) if s and e["t"] < len(s) else None
        e["prm_min_so_far"] = (1 - min(s[:e["t"] + 1])) if s and e["t"] < len(s) else None
    te = [e for e in ex if e["id"] % 2 == 1 and e["prm_risk"] is not None]
    auc = lambda y, v: float(roc_auc_score(y, v)) if len(set(y)) == 2 else None
    rep = {"n_test": len(te)}
    for target in ("y_next", "y_final"):
        y = [e[target] for e in te]
        rep[target] = dict(prm_step=auc(y, [e["prm_risk"] for e in te]), prm_min_so_far=auc(y, [e["prm_min_so_far"] for e in te]))
    # CoT level on the greedy ledgers: PRM min score vs the deterministic checker flag
    yl, pr, ck = [], [], []
    for i, d in data.items():
        s = scores.get((i, "greedy", 0))
        if not s or i % 2 == 0:
            continue
        yl.append(int(not d["ledger"])); pr.append(1 - min(s)); ck.append(int(d["flagged"]))
    rep["cot_level_wrong_answer"] = dict(n=len(yl), prm_min=auc(yl, pr), checker_flag=auc(yl, ck))
    with open(os.path.join(a.out, "prm_items.jsonl"), "w") as fo:          # per-line proof of every number
        for e in ex:
            fo.write(json.dumps({k: e.get(k) for k in ("id", "kind", "j", "t", "y_next", "y_final", "prm_risk", "prm_min_so_far")}) + "\n")
    json.dump(rep, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("PRM", json.dumps(rep))
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


if __name__ == "__main__":
    main()
