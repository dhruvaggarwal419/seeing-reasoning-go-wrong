"""Gate study for Check->Hint->Restart (CPU replay of saved chr_items + math.jsonl; no generation).
For problems where no checker-passing ledger backs the plain answer, choose the final answer with one of several rules;
the rule (and its threshold) is chosen on EVEN ids, reported once on ODD ids against plain self-consistency (sc).
Candidates in that case: plain greedy, plain samples (n), hinted ledgers (m, with checker pass flag), sampled ledgers.
Rules:
  keep_plain        : always keep the plain greedy answer (CHR = plain + verification tag)
  sc                : plain self-consistency
  vote_all          : majority over plain greedy + plain samples + passing hinted ledgers (weight w_h)
  override_if_agree : override plain only if >= j passing hinted ledgers agree with each other AND with >= 1 plain sample
Cost of each rule is counted."""
import glob, json, os, sys
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fb_math as FM
key = lambda v: None if v is None else round(v, 4)


def run(chr_dir, math_dir):
    items = {x["id"]: x for x in (json.loads(l) for l in open(os.path.join(chr_dir, "chr_items.jsonl")))}
    rows = {r["id"]: r for r in (json.loads(l) for l in open(os.path.join(math_dir, "math.jsonl")))}
    P = []
    for i, x in items.items():
        r = rows[i]; g = r["gold"]
        pa = FM.parse_answer(r.get("plain_text") or "")
        ps = [FM.parse_answer(t) for t in x["plain_samples"]]
        hs = [(FM.parse_answer(t), FM.check_ledger(r["q"], t)[1] is None) for t in x["hinted"]]
        P.append(dict(id=i, g=g, pa=pa, ps=ps, hs=hs, backed=x["backed"], plain_tok=x["plain_tok"], sc_tok=x["sc_tok"], chr_tok=x["chr_tok"]))
    ok = lambda v, g: v is not None and bool(FM.correct(v, g))

    def decide(p, rule, w=1.0, j=1):
        if p["backed"] or rule == "keep_plain":
            return p["pa"]
        if rule == "sc":
            v = Counter(key(a) for a in [p["pa"]] + p["ps"] if a is not None); return v.most_common(1)[0][0] if v else None
        if rule == "vote_all":
            v = Counter()
            for a in [p["pa"]] + p["ps"]:
                if a is not None: v[key(a)] += 1
            for a, ok_ in p["hs"]:
                if a is not None and ok_: v[key(a)] += w
            return v.most_common(1)[0][0] if v else None
        if rule == "override_if_agree":
            hv = Counter(key(a) for a, ok_ in p["hs"] if a is not None and ok_)
            if hv:
                a, c = hv.most_common(1)[0]
                if c >= j and any(x is not None and key(x) == a for x in p["ps"]):
                    return a
            return p["pa"]
    configs = [("keep_plain", 1, 1), ("sc", 1, 1)] + [("vote_all", w, 1) for w in (0.5, 1, 2, 3)] + [("override_if_agree", 1, j) for j in (1, 2)]
    tr = [p for p in P if p["id"] % 2 == 0]; te = [p for p in P if p["id"] % 2 == 1]
    acc = lambda S, c: np.mean([ok(decide(p, *c), p["g"]) for p in S])
    best = max(configs, key=lambda c: acc(tr, c))
    rng = np.random.default_rng(0)
    out = dict(chosen=best, n_test=len(te))
    sc_c = ("sc", 1, 1)
    for name, c in (("plain", ("keep_plain", 1, 1)), ("sc_full", None), ("gated", best)):
        if c is None:
            out[name] = float(np.mean([ok(Counter(key(a) for a in [p["pa"]] + p["ps"] if a is not None).most_common(1)[0][0] if any(a is not None for a in [p["pa"]] + p["ps"]) else None, p["g"]) for p in te]))
        else:
            out[name] = float(acc(te, c))
    sc_ok = np.array([ok(Counter(key(a) for a in [p["pa"]] + p["ps"] if a is not None).most_common(1)[0][0] if any(a is not None for a in [p["pa"]] + p["ps"]) else None, p["g"]) for p in te], float)
    g_ok = np.array([ok(decide(p, *best), p["g"]) for p in te], float)
    d = g_ok - sc_ok; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    out["gated_minus_sc_full"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    # cost: plain only for backed problems is not possible (ledgers are needed to check), so report both
    out["tokens_sc_full"] = float(np.mean([p["sc_tok"] for p in te])); out["tokens_chr"] = float(np.mean([p["chr_tok"] for p in te]))
    out["verified_share"] = float(np.mean([p["backed"] for p in te]))
    out["acc_verified"] = float(np.mean([ok(p["pa"], p["g"]) for p in te if p["backed"]] or [0]))
    return out


if __name__ == "__main__":
    base = sys.argv[1]
    for d in sorted(glob.glob(os.path.join(base, "chr__*"))):
        if not os.path.exists(os.path.join(d, "chr_items.jsonl")):
            continue
        t = os.path.basename(d)[5:]
        print(t, json.dumps(run(d, os.path.join(base, f"math__{t}"))))
