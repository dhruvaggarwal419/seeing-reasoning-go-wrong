"""N1 / N2 (turnaround plan 2026-10-09): plain CoT answer + ledger samples used only as a VERIFIER.  CPU replay of saved texts.

For every run math__<model>[__dataset]/math.jsonl (fixed parser FM.parse_answer, checker FM.check_ledger v3):
  rules     plain greedy | ledger greedy | ledger majority (5 samples) | verified vote (majority among checker-passing
            samples, fallback = majority of all samples) |
            HYB-switch(j, pool): keep the plain answer unless >= j checker-passing ledgers in the pool agree on ONE other
                                 answer (and it has more verified votes than the plain answer)
            HYB-weight(w, u, pool): weighted vote, plain answer weight w, checker-passing ledger 1, failing ledger u
            pool = the 5 sampled ledgers, or greedy ledger + 5 samples (6)
  selection all settings (j, w, u, pool) are chosen on EVEN ids, reported once on ODD ids; paired bootstrap CIs (2000)
            vs plain greedy and vs ledger majority.
  N2        accuracy vs number of ledger samples k = 1..5 (first k samples) for majority, verified vote, HYB-switch
            (j re-chosen on train for each k), with mean tokens.  Per-sample tokens are NOT saved: only the sum over the 5
            samples (ledger_sc_tok) is; one sample's tokens are estimated as ledger_sc_tok * len(sample) / sum(len).
  'verified' : the chosen answer is backed by at least one checker-passing ledger in the pool.
usage: python3 fb_hybrid.py <runs_dir> <out.json>"""
import glob, json, os, sys
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fb_math as FM

K = lambda v: None if v is None else round(v, 4)


def prep(r):
    q = r["q"]
    def info(t):
        return dict(ans=K(FM.parse_answer(t or "")), ok=FM.check_ledger(q, t or "")[1] is None, L=len(t or ""))
    S = [info(t) for t in r["ledger_samples"]]
    tot = sum(s["L"] for s in S) or 1
    for s in S:
        s["tok"] = r["ledger_sc_tok"] * s["L"] / tot
    G = info(r["ledger_text"]); G["tok"] = r["ledger_tok"]
    return dict(id=r["id"], gold=r["gold"], plain=K(FM.parse_answer(r.get("plain_text") or "")), plain_tok=r["plain_tok"],
                G=G, S=S, plain_sc_old=bool(r.get("plain_sc")), plain_sc_tok=r.get("plain_sc_tok"))


def pool(x, p, k=5):
    return ([x["G"]] if p == 6 else []) + x["S"][:k]


def majority(P):
    c = Counter(s["ans"] for s in P if s["ans"] is not None)
    return c.most_common(1)[0][0] if c else None


def verified(P):
    c = Counter(s["ans"] for s in P if s["ans"] is not None and s["ok"])
    return c.most_common(1)[0][0] if c else majority(P)


def hyb_switch(x, P, j):
    a = x["plain"]
    V = Counter(s["ans"] for s in P if s["ans"] is not None and s["ok"])
    if a is None:
        return verified(P)
    if V:
        b, n = V.most_common(1)[0]
        if b != a and n >= j and n > V.get(a, 0):
            return b
    return a


def hyb_weight(x, P, w, u):
    sc = Counter()
    if x["plain"] is not None:
        sc[x["plain"]] += w
    for s in P:
        if s["ans"] is not None:
            sc[s["ans"]] += 1.0 if s["ok"] else u
    if not sc:
        return None
    best = max(sc.values())
    tops = [v for v in sc if sc[v] == best]
    return x["plain"] if x["plain"] in tops else tops[0]


def is_ver(x, P, a):
    return a is not None and any(s["ok"] and s["ans"] == a for s in P)


def ok(a, g):
    return bool(a is not None and FM.correct(a, g))


def boot(d, rng, B=2000):
    d = np.asarray(d, float)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def tokens(x, rule, p, k=5):
    lt = sum(s["tok"] for s in pool(x, p, k))
    return {"plain": x["plain_tok"], "ledger": x["G"]["tok"]}.get(rule, lt + (x["plain_tok"] if rule.startswith("hyb") else 0))


def run_one(rows):
    X = [prep(r) for r in rows]
    tr = [x for x in X if x["id"] % 2 == 0]; te = [x for x in X if x["id"] % 2 == 1]
    rng = np.random.default_rng(0)
    rules = {
        "plain": lambda x, c: x["plain"],
        "ledger": lambda x, c: x["G"]["ans"],
        "ledger_majority": lambda x, c: majority(pool(x, 5)),
        "verified_vote": lambda x, c: verified(pool(x, c["p"])),
        "hyb_switch": lambda x, c: hyb_switch(x, pool(x, c["p"]), c["j"]),
        "hyb_weight": lambda x, c: hyb_weight(x, pool(x, c["p"]), c["w"], c["u"]),
    }
    grids = {"plain": [{}], "ledger": [{}], "ledger_majority": [{}],
             "verified_vote": [dict(p=p) for p in (5, 6)],
             "hyb_switch": [dict(p=p, j=j) for p in (5, 6) for j in range(1, p + 1)],
             "hyb_weight": [dict(p=p, w=w, u=u) for p in (5, 6) for w in (0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5)
                            for u in (0, 0.25, 0.5, 1)]}
    acc = lambda S, f, c: np.mean([ok(f(x, c), x["gold"]) for x in S])
    out = {"n_train": len(tr), "n_test": len(te), "rules": {}}
    corr = {}
    for name, f in rules.items():
        cfg = max(grids[name], key=lambda c: (acc(tr, f, c), -c.get("j", 0)))  # ties: first in grid (j: larger)
        cv = [ok(f(x, cfg), x["gold"]) for x in te]; corr[name] = cv
        P = lambda x: pool(x, cfg.get("p", 5))
        ans = [f(x, cfg) for x in te]
        ver = [is_ver(x, P(x), a) for x, a in zip(te, ans)]
        out["rules"][name] = dict(cfg=cfg, train_acc=float(acc(tr, f, cfg)), test_acc=float(np.mean(cv)),
                                  test_verified_share=float(np.mean(ver)),
                                  test_verified_and_correct=float(np.mean([v and c for v, c in zip(ver, cv)])),
                                  acc_when_verified=float(np.mean([c for v, c in zip(ver, cv) if v])) if any(ver) else None,
                                  mean_tokens=float(np.mean([tokens(x, name if name in ("plain", "ledger") else ("hyb" if name.startswith("hyb") else "l"), cfg.get("p", 5)) for x in te])),
                                  switched_from_plain=float(np.mean([a != x["plain"] for x, a in zip(te, ans)])) if name.startswith("hyb") else None)
    for name in rules:
        out["rules"][name]["diff_vs_plain"] = boot(np.array(corr[name], float) - np.array(corr["plain"], float), rng)
        out["rules"][name]["diff_vs_ledger_majority"] = boot(np.array(corr[name], float) - np.array(corr["ledger_majority"], float), rng)
    # switches of the chosen hyb_switch: help / hurt counts on test
    c = out["rules"]["hyb_switch"]["cfg"]
    hs = [(ok(x["plain"], x["gold"]), ok(hyb_switch(x, pool(x, c["p"]), c["j"]), x["gold"])) for x in te]
    out["hyb_switch_test_fixes"] = sum(1 for a, b in hs if not a and b)
    out["hyb_switch_test_breaks"] = sum(1 for a, b in hs if a and not b)
    out["oracle_plain_or_any_ledger_test"] = float(np.mean([ok(x["plain"], x["gold"]) or any(ok(s["ans"], x["gold"]) for s in pool(x, 6)) for x in te]))
    out["plain_sc_OLD_PARSER_test"] = float(np.mean([x["plain_sc_old"] for x in te]))
    out["plain_sc_tok_test"] = float(np.mean([x["plain_sc_tok"] for x in te]))
    # N2: k = 1..5 samples (pool = first k samples only, greedy ledger not used)
    curve = []
    for k in range(1, 6):
        jbest = max(range(1, k + 1), key=lambda j: (np.mean([ok(hyb_switch(x, x["S"][:k], j), x["gold"]) for x in tr]), -j))
        row = dict(k=k, j_train=jbest,
                   majority=float(np.mean([ok(majority(x["S"][:k]), x["gold"]) for x in te])),
                   verified=float(np.mean([ok(verified(x["S"][:k]), x["gold"]) for x in te])),
                   hyb_switch=float(np.mean([ok(hyb_switch(x, x["S"][:k], jbest), x["gold"]) for x in te])),
                   hyb_verified_share=float(np.mean([is_ver(x, x["S"][:k], hyb_switch(x, x["S"][:k], jbest)) for x in te])),
                   tok_ledgers=float(np.mean([sum(s["tok"] for s in x["S"][:k]) for x in te])),
                   tok_hyb=float(np.mean([x["plain_tok"] + sum(s["tok"] for s in x["S"][:k]) for x in te])))
        hv = np.array([ok(hyb_switch(x, x["S"][:k], jbest), x["gold"]) for x in te], float)
        row["hyb_minus_plain"] = boot(hv - np.array(corr["plain"], float), rng)
        curve.append(row)
    out["N2_curve"] = curve
    # plain answer + verification TAG (no change of answer): accuracy when >=1 checker-passing ledger agrees vs not
    for p in (5, 6):
        v = [is_ver(x, pool(x, p), x["plain"]) for x in te]; c = [ok(x["plain"], x["gold"]) for x in te]
        out[f"plain_tag_p{p}"] = dict(share_verified=float(np.mean(v)),
                                      acc_verified=float(np.mean([a for a, b in zip(c, v) if b])) if any(v) else None,
                                      acc_unverified=float(np.mean([a for a, b in zip(c, v) if not b])) if not all(v) else None,
                                      n_unverified=int(len(v) - sum(v)))
    return out, X


def main(runs, outp):
    res, allX = {}, {}
    for d in sorted(glob.glob(os.path.join(runs, "math__*"))):
        f = os.path.join(d, "math.jsonl")
        if "checker" in d or not os.path.exists(f) or os.path.getsize(f) == 0:
            continue
        rows = [json.loads(l) for l in open(f)]
        res[os.path.basename(d)[6:]], allX[os.path.basename(d)[6:]] = run_one(rows)
        r = res[os.path.basename(d)[6:]]["rules"]
        print(f"{os.path.basename(d)[6:]:36s} " + "  ".join(f"{k} {v['test_acc']:.3f}" for k, v in r.items()), flush=True)
    res["_GLOBAL"] = global_rule(allX)
    json.dump(res, open(outp, "w"), indent=1)


def global_rule(allX):
    """One setting for ALL runs: chosen on the pooled even ids, tested on the pooled odd ids (paired bootstrap)."""
    tr = [x for X in allX.values() for x in X if x["id"] % 2 == 0]; te = [x for X in allX.values() for x in X if x["id"] % 2 == 1]
    rng = np.random.default_rng(1)
    acc = lambda S, f: np.mean([ok(f(x), x["gold"]) for x in S])
    out = dict(n_train=len(tr), n_test=len(te))
    base = np.array([ok(x["plain"], x["gold"]) for x in te], float)
    maj = np.array([ok(majority(pool(x, 5)), x["gold"]) for x in te], float)
    cands = {f"switch p{p} j{j}": (lambda p, j: lambda x: hyb_switch(x, pool(x, p), j))(p, j) for p in (5, 6) for j in range(1, p + 1)}
    cands.update({f"weight p{p} w{w} u{u}": (lambda p, w, u: lambda x: hyb_weight(x, pool(x, p), w, u))(p, w, u)
                  for p in (5, 6) for w in (0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4) for u in (0, 0.25, 0.5, 1)})
    for fam in ("switch", "weight"):
        best = max((k for k in cands if k.startswith(fam)), key=lambda k: acc(tr, cands[k]))
        f = cands[best]; v = np.array([ok(f(x), x["gold"]) for x in te], float)
        p = int(best.split()[1][1:])
        out[fam] = dict(cfg=best, train_acc=float(acc(tr, f)), test_acc=float(v.mean()), plain_test=float(base.mean()),
                        majority_test=float(maj.mean()), vs_plain=boot(v - base, rng), vs_majority=boot(v - maj, rng),
                        verified_share=float(np.mean([is_ver(x, pool(x, p), f(x)) for x in te])),
                        fixes=int(((v == 1) & (base == 0)).sum()), breaks=int(((v == 0) & (base == 1)).sum()))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
