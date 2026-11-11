"""Reverse engineering of answers (user idea, 2026-10-09).

If a model answers 3, how could 3 have been made from the numbers in the question?  1+1+1, 2+1, 3+0, 6/2, ...
This is a coin-change / Countdown style search, solved with dynamic programming and memoization:

  elements   every number in the question (each occurrence usable once; "20%" can be 20 or 0.2; words such as
             "half", "twice", "dozen" become numbers) plus ONE optional unit constant (2, 3, 4, 7, 12, 24, 52, 60, 100)
  forward    vals[S] = every value one expression over the element set S can take, built from smaller sets
             (memoized on S, sets of up to FWD elements, + - x / both orders)
  backward   reach(t): the smallest set S such that t = f(A) op f(B) for a split S = A + B, found by looking up the
             NEEDED partner value y (y = t - x, t / x, x - t, t + x, x / t, t * x) in the memo table of B
             -> answers "how can t be made" without enumerating all expressions of large sets

For every GSM8K problem and every candidate answer (greedy ledger, 5 sampled ledgers, plain greedy answer) it records
  min_ops   fewest operations that make the answer from the question numbers (None if not within MAXSET elements)
  ways      how many (set, split, operation) derivations reach it at that size  (ambiguity)
  sets      the element sets that reach it  -> which question numbers the answer used

Uses (summary.json):
  E1 coverage    : share of gold answers that are derivable (how often the search can explain the true answer)
  E2 selection   : choose among sampled answers with backward evidence; compare with majority vote and verified vote
                   (rule and weights fitted on even problem ids, tested on odd ids)
  E3 diagnosis   : for a wrong answer, compare the number sets it used with the gold answer's sets:
                   omission (uses a strict subset of a gold set), extra number (uses a number no gold set uses),
                   same numbers different operations, over-computation (strict superset), not derivable (slip or
                   invented number).  Compared with the checker's failure types.
CPU only.  Runs on the DGX CPU with a process pool."""
import argparse, itertools, json, math, os, re, sys, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_math as FM

WORDS = {"half": [0.5, 2], "twice": [2], "double": [2], "triple": [3], "dozen": [12], "quarter": [0.25, 4], "third": [3],
         "one": [1], "two": [2], "three": [3], "four": [4], "five": [5], "six": [6], "seven": [7], "eight": [8], "nine": [9],
         "ten": [10], "eleven": [11], "twelve": [12], "fifteen": [15], "twenty": [20], "thirty": [30], "fifty": [50], "hundred": [100]}
CONSTS = [2, 3, 4, 7, 12, 24, 52, 60, 100]
FWD, MAXSET, VCAP, MAXEL = 3, 6, 4000, 11
key = lambda v: round(v, 6)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def elements(q):
    els = []
    for m in re.finditer(r"(\d[\d,]*\.?\d*)\s*(%|percent)?", q):
        v = FM.num(m.group(1))
        if v is None:
            continue
        els.append([v, v / 100] if m.group(2) else [v])
    low = q.lower()
    for w, vs in WORDS.items():
        for _ in re.finditer(r"\b" + w + r"\b", low):
            els.append(list(vs))
    return els[:MAXEL]


def combine(xs, ys):
    out = {}
    for x, cx in xs.items():
        for y, cy in ys.items():
            c = cx * cy
            for v in (x + y, x * y, x - y, y - x) + ((x / y,) if y else ()) + ((y / x,) if x else ()):
                if abs(v) < 1e7:
                    k = key(v); out[k] = out.get(k, 0) + c
    return out


class Search:
    def __init__(self, q):
        self.els = elements(q) + [CONSTS]          # last element = optional unit constant
        n = self.n = len(self.els)
        self.vals = {}
        for i in range(n):
            self.vals[1 << i] = {key(v): 1 for v in self.els[i]}
        masks = sorted((m for m in range(1, 1 << n) if 2 <= bin(m).count("1") <= FWD), key=lambda m: bin(m).count("1"))
        for m in masks:
            low = m & -m; acc = {}
            sub = (m - 1) & m
            while sub:
                if sub & low and sub != m:
                    for k, c in combine(self.vals[sub], self.vals[m ^ sub]).items():
                        acc[k] = acc.get(k, 0) + c
                sub = (sub - 1) & m
            if len(acc) > VCAP:                     # keep the most often reached values
                acc = dict(sorted(acc.items(), key=lambda kv: -kv[1])[:VCAP])
            self.vals[m] = acc

    def reach(self, t):
        """All element-set sizes that make t.  Returns {size: (ways, sets)} for sizes 1..MAXSET.
        Small sets alone can be coincidences (16 + 2 = 18), so both the smallest and the LARGEST explaining set are kept:
        real solutions tend to use most of the question's numbers."""
        t = key(t); n = self.n; res = {}
        for size in range(1, MAXSET + 1):
            ways, sets = 0, []
            for comb in itertools.combinations(range(n), size):
                m = sum(1 << i for i in comb)
                w = 0
                if size <= FWD:
                    w = self.vals[m].get(t, 0)
                else:
                    sub = (m - 1) & m; low = m & -m
                    while sub:
                        if sub & low and bin(sub).count("1") <= FWD and bin(m ^ sub).count("1") <= FWD:
                            A, B = self.vals[sub], self.vals[m ^ sub]
                            if len(A) > len(B):
                                A, B = B, A
                            for x, cx in A.items():
                                for y in (t - x, x - t, t + x, t * x) + ((t / x,) if x else ()) + ((x / t,) if t else ()):
                                    cy = B.get(key(y))
                                    if cy:
                                        w += cx * cy
                        sub = (sub - 1) & m
                if w:
                    ways += w; sets.append(comb)
            if ways:
                res[size] = (ways, sets)
        return res


def analyse_problem(r):
    S = Search(r["q"])
    cands = {}
    texts = [("greedy", r["ledger_text"])] + [(f"s{j}", t) for j, t in enumerate(r.get("ledger_samples", []))] + [("plain", r.get("plain_text", ""))]
    for name, t in texts:
        a = FM.parse_answer(t or "")
        flag = FM.check_ledger(r["q"], t)[1] is not None if name != "plain" else None
        cands[name] = dict(ans=a, passed=(None if flag is None else not flag))
    out = dict(id=r["id"], gold=r["gold"], n_el=S.n, cands=cands, reach={})
    g0 = r["gold"]
    decoys = [v for v in (g0 + 1, g0 - 1, g0 + 10, round(g0 * 1.5, 2), g0 * 2) if v > 0 and not FM.correct(v, g0)]
    out["decoys"] = [str(key(v)) for v in decoys]      # null control: how often is a WRONG nearby value also derivable?
    for a in {c["ans"] for c in cands.values() if c["ans"] is not None} | {r["gold"]} | set(decoys):
        R = S.reach(a); const = S.n - 1
        if not R:
            out["reach"][str(key(a))] = dict(ops=None, ways=0, sets=[], cover=None, cover_sets=[], n_q=const)
            continue
        smin = min(R)
        # coverage = how many QUESTION numbers (not the unit constant) an explaining set uses
        cov = {sz: max(len(set(c) - {const}) for c in R[sz][1]) for sz in R}
        cmax = max(cov.values()); szc = min(sz for sz in R if cov[sz] == cmax)
        out["reach"][str(key(a))] = dict(ops=smin - 1, ways=min(R[smin][0], 10 ** 9), sets=[list(c) for c in R[smin][1][:50]],
                                         cover=cmax, cover_sets=[list(c) for c in R[szc][1] if len(set(c) - {const}) == cmax][:50],
                                         cover_ops=szc - 1, n_q=const)
    return out


def stage_run(a):
    from multiprocessing import Pool
    rows = [json.loads(l) for l in open(os.path.join(a.math, "math.jsonl"))]
    log("problems", len(rows), "procs", a.procs)
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(analyse_problem, rows, chunksize=2)
    log("search done", round(time.time() - t0), "s")
    with open(os.path.join(a.out, "reverse_items.jsonl"), "w") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")
    summarise(a, res, {r["id"]: r for r in rows})


def summarise(a, res, rows):
    import numpy as np
    ok = lambda v, g: v is not None and FM.correct(v, g)
    rp = lambda x, v: x["reach"].get(str(key(v))) if v is not None else None
    summ = {"n": len(res)}
    # E1 coverage
    gd = [rp(x, x["gold"]) for x in res]
    summ["E1_gold_derivable"] = float(np.mean([g["ops"] is not None for g in gd]))
    summ["E1_gold_min_ops_hist"] = dict(Counter(str(g["ops"]) for g in gd))
    summ["E1_gold_cover_share_mean"] = float(np.mean([g["cover"] / max(1, g["n_q"]) for g in gd if g["ops"] is not None])) if any(g["ops"] is not None for g in gd) else None
    dec = [x["reach"][k] for x in res for k in x.get("decoys", [])]
    summ["E1_null_decoy_derivable"] = float(np.mean([d["ops"] is not None for d in dec])) if dec else None
    summ["E1_null_decoy_cover_share_mean"] = float(np.mean([d["cover"] / max(1, d["n_q"]) for d in dec if d["ops"] is not None])) if dec else None
    summ["E1_null_decoy_full_cover"] = float(np.mean([d["ops"] is not None and d["cover"] == d["n_q"] for d in dec])) if dec else None
    summ["E1_gold_full_cover"] = float(np.mean([g["ops"] is not None and g["cover"] == g["n_q"] for g in gd]))
    summ["E1_gold_ways_median"] = float(np.median([g["ways"] for g in gd if g["ops"] is not None])) if any(g["ops"] is not None for g in gd) else None
    # E2 selection among the 6 ledger answers (greedy + 5 samples) and the plain answer
    names = lambda x: [k for k in x["cands"] if k != "plain"]

    def choose(x, rule, w=(1.0, 1.0, 0.3)):
        votes = Counter(key(x["cands"][k]["ans"]) for k in names(x) if x["cands"][k]["ans"] is not None)
        if not votes:
            return None
        if rule == "majority":
            return votes.most_common(1)[0][0]
        if rule == "verified":
            vv = Counter(key(x["cands"][k]["ans"]) for k in names(x) if x["cands"][k]["ans"] is not None and x["cands"][k]["passed"])
            return (vv or votes).most_common(1)[0][0]
        if rule == "derivable":
            dv = Counter({v: c for v, c in votes.items() if (rp(x, v) or {}).get("ops") is not None})
            return (dv or votes).most_common(1)[0][0]
        if rule == "score":                         # votes + verified votes + backward evidence (fewer ops is better)
            vv = Counter(key(x["cands"][k]["ans"]) for k in names(x) if x["cands"][k]["ans"] is not None and x["cands"][k]["passed"])

            def sc(v):
                r_ = rp(x, v) or {}
                cv = (r_.get("cover") or 0) / max(1, r_.get("n_q") or 1)      # share of question numbers the answer can use
                return w[0] * votes[v] + w[1] * vv.get(v, 0) + w[2] * 6 * cv
            return max(votes, key=sc)
    tr = [x for x in res if x["id"] % 2 == 0]; te = [x for x in res if x["id"] % 2 == 1]
    grid = [(w0, w1, w2) for w0 in (1.0,) for w1 in (0.0, 0.5, 1.0, 2.0) for w2 in (0.0, 0.1, 0.3, 0.6, 1.0, 2.0)]
    best = max(grid, key=lambda w: np.mean([ok(choose(x, "score", w), x["gold"]) for x in tr]))
    summ["E2_score_weights_fitted_on_even"] = best
    rng = np.random.default_rng(0)
    for rule in ("majority", "verified", "derivable", "score"):
        acc = np.array([ok(choose(x, rule, best), x["gold"]) for x in te], float)
        summ[f"E2_{rule}_acc_test"] = float(acc.mean())
    for ref in ("majority", "verified"):
        d = np.array([ok(choose(x, "score", best), x["gold"]) - ok(choose(x, ref, best), x["gold"]) for x in te], float)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        summ[f"E2_score_minus_{ref}"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    summ["E2_greedy_ledger_acc_test"] = float(np.mean([ok(x["cands"]["greedy"]["ans"], x["gold"]) for x in te]))
    summ["E2_oracle_any_candidate_test"] = float(np.mean([any(ok(c["ans"], x["gold"]) for c in x["cands"].values()) for x in te]))
    # E2b: is a candidate that is NOT derivable more often wrong?
    dv, nd = [], []
    for x in res:
        for k, c in x["cands"].items():
            if c["ans"] is None:
                continue
            (dv if (rp(x, c["ans"]) or {}).get("ops") is not None else nd).append(ok(c["ans"], x["gold"]))
    summ["E2_acc_of_derivable_answers"] = float(np.mean(dv)) if dv else None
    summ["E2_acc_of_non_derivable_answers"] = float(np.mean(nd)) if nd else None
    summ["E2_share_answers_derivable"] = len(dv) / max(1, len(dv) + len(nd))
    # E3 diagnosis of wrong greedy ledger answers (and plain answers)
    for src in ("greedy", "plain"):
        cat = Counter(); why_by = defaultdict(Counter)
        for x in res:
            c = x["cands"][src]; v = c["ans"]
            if v is None or ok(v, x["gold"]):
                continue
            g, w = rp(x, x["gold"]), rp(x, v)
            if not w or w["ops"] is None:
                k = "not_derivable"
            elif not g or g["ops"] is None:
                k = "gold_not_derivable"
            else:
                G = [set(s) for s in g["cover_sets"]]; W = [set(s) for s in w["cover_sets"]]
                n_const = x["n_el"] - 1
                strip = lambda s: s - {n_const}
                if any(strip(ws) < strip(gs) for ws in W for gs in G):
                    k = "omission"
                elif any(strip(ws) == strip(gs) for ws in W for gs in G):
                    k = "same_numbers_other_ops"
                elif any(strip(ws) > strip(gs) for ws in W for gs in G):
                    k = "over_computation"
                else:
                    k = "other_numbers"
            cat[k] += 1
            if src == "greedy":
                why_by[k][rows[x["id"]].get("why") or "passed_checker"] += 1
        tot = sum(cat.values())
        summ[f"E3_{src}_wrong_n"] = tot
        summ[f"E3_{src}_categories"] = {k: v / max(1, tot) for k, v in cat.most_common()}
        if src == "greedy":
            summ["E3_greedy_category_x_checker"] = {k: dict(v) for k, v in why_by.items()}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("REVERSE", json.dumps(summ)[:2500])
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--math", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--procs", type=int, default=min(32, os.cpu_count() or 4))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    {"run": stage_run}[a.stage](a)
    log("DONE")


if __name__ == "__main__":
    main()
