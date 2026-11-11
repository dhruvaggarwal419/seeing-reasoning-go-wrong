"""Check -> Hint -> Restart (CHR): one end-to-end test-time method built from what worked (2026-10-09).

Per problem (saved: plain greedy CoT, greedy ledger, 5 sampled ledgers):
  1. answer = plain greedy CoT (the most accurate format)
  2. the ledgers are only a free CHECKER: if at least one checker-passing ledger agrees with the plain answer -> accept
  3. otherwise restart WITH A HINT naming the first failing line and the checker's reason (from the greedy ledger;
     if the greedy ledger passes but disagrees, the hint says the answer could not be verified), m hinted ledgers
  4. final = first hinted ledger that passes the checker; else majority over {plain, hinted answers, passing ledgers}
Baseline generated in the same run for a fair, equal-cost comparison: plain self-consistency (plain greedy + n plain
samples, majority).  Token cost of every policy is counted from the generated texts.
Reported on odd ids with paired bootstrap CIs; nothing is tuned on odd ids."""
import argparse, json, os, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_math as FM

WHY_TEXT = {"arithmetic": "arithmetic", "grounding": "number-source", "order": "line-order", "unparsable": "format",
            "no_answer": "final-answer"}
HINT_FAIL = ("\n\nNote: an earlier attempt at this problem made a mistake at line [{k}] ({why} check failed). "
             "Solve the whole problem again from the start, carefully checking every number.")
HINT_UNVER = ("\n\nNote: an earlier attempt at this problem gave an answer that could not be verified. "
              "Solve the whole problem again from the start, carefully checking every number.")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def key(v):
    return None if v is None else round(v, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--math", required=True)
    ap.add_argument("--n-plain", type=int, default=4)
    ap.add_argument("--m-hint", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    rows = [json.loads(l) for l in open(os.path.join(a.math, "math.jsonl"))]
    from fb_llm import Runner
    from vllm import SamplingParams
    R = Runner(a.model)
    # plain samples (for the self-consistency baseline at known cost)
    ptexts = [R.chat(FM.PLAIN.format(q=r["q"]), "") for r in rows]
    pres = R.llm.generate(ptexts, SamplingParams(n=a.n_plain, temperature=a.temp, top_p=0.95, max_tokens=768, seed=7), use_tqdm=False)
    plain_samples = [[(o.text, len(o.token_ids)) for o in res.outputs] for res in pres]
    log("plain samples done")
    # decide which problems need the hinted restart
    need, hints, info = [], [], []
    for i, r in enumerate(rows):
        pa = FM.parse_answer(r.get("plain_text") or "")
        leds = [r["ledger_text"]] + list(r.get("ledger_samples", []))
        chk = [(FM.parse_answer(t), FM.check_ledger(r["q"], t)) for t in leds]
        passing = [x for x, (_, f, _) in chk if f is None and x is not None]
        backed = pa is not None and any(FM.correct(x, pa) for x in passing)
        lines, f, why = chk[0][1]
        info.append(dict(pa=pa, passing=passing, backed=backed))
        if not backed:
            h = HINT_FAIL.format(k=f + 1, why=WHY_TEXT.get(why, why)) if f is not None else HINT_UNVER
            need.append(i); hints.append(FM.LEDGER.format(q=r["q"]) + h)
    log("need hinted restart", len(need), "of", len(rows))
    hres = R.llm.generate([R.chat(h, "") for h in hints], SamplingParams(n=a.m_hint, temperature=a.temp, top_p=0.95, max_tokens=768, seed=11), use_tqdm=False) if need else []
    hmap = {i: [(o.text, len(o.token_ids)) for o in res.outputs] for i, res in zip(need, hres)}
    items = []
    for i, r in enumerate(rows):
        g = r["gold"]; ok = lambda v: v is not None and bool(FM.correct(v, g))
        I = info[i]; pa = I["pa"]
        plain_tok = r.get("plain_tok", 0); ledger_tok = r.get("ledger_sc_tok", 0) + r.get("ledger_tok", 0)
        # self-consistency over plain greedy + n samples
        sc_ans = [pa] + [FM.parse_answer(t) for t, _ in plain_samples[i]]
        sc_votes = Counter(key(x) for x in sc_ans if x is not None)
        sc = sc_votes.most_common(1)[0][0] if sc_votes else None
        sc_tok = plain_tok + sum(n for _, n in plain_samples[i])
        # CHR
        if I["backed"]:
            chr_ans, chr_tok, path = pa, plain_tok + ledger_tok, "accepted"
        else:
            hs = hmap.get(i, []); chr_tok = plain_tok + ledger_tok + sum(n for _, n in hs)
            chr_ans, path = None, "vote"
            for t, _ in hs:
                if FM.check_ledger(r["q"], t)[1] is None and FM.parse_answer(t) is not None:
                    chr_ans, path = FM.parse_answer(t), "hint_passed"; break
            if chr_ans is None:
                v = Counter(key(x) for x in [pa] + [FM.parse_answer(t) for t, _ in hs] + I["passing"] if x is not None)
                chr_ans = v.most_common(1)[0][0] if v else None
        items.append(dict(id=r["id"], plain=ok(pa), sc=ok(sc), chr=ok(chr_ans), path=path, backed=I["backed"],
                          sc_tok=sc_tok, chr_tok=chr_tok, plain_tok=plain_tok,
                          hinted=[t for t, _ in hmap.get(i, [])], plain_samples=[t for t, _ in plain_samples[i]]))
    with open(os.path.join(a.out, "chr_items.jsonl"), "w") as f:
        for x in items:
            f.write(json.dumps(x) + "\n")
    import numpy as np
    rng = np.random.default_rng(0)
    te = [x for x in items if x["id"] % 2 == 1]
    summ = dict(n_test=len(te), share_accepted=float(np.mean([x["backed"] for x in te])))
    for k in ("plain", "sc", "chr"):
        summ[k] = float(np.mean([x[k] for x in te]))
    for k in ("plain_tok", "sc_tok", "chr_tok"):
        summ[k] = float(np.mean([x[k] for x in te]))
    summ["chr_acc_when_accepted"] = float(np.mean([x["chr"] for x in te if x["backed"]] or [0]))
    summ["chr_acc_when_hinted"] = float(np.mean([x["chr"] for x in te if not x["backed"]] or [0]))
    for ref in ("plain", "sc"):
        d = np.array([x["chr"] for x in te], float) - np.array([x[ref] for x in te], float)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        summ[f"chr_minus_{ref}"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("CHR", json.dumps(summ))
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


if __name__ == "__main__":
    main()
