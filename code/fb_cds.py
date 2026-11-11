"""Consensus Derivation Search (CDS): reverse-engineer the solution from the STEPS of several sampled solutions.

Idea (user's reverse-engineering idea, 2026-10-09): every sampled ledger may contain a different mistake, but most of
its individual steps are right.  So vote on steps, not on final answers:
  support(v)   = number of sampled ledgers (greedy + samples) that write a line with value v  (each ledger counts once)
  elements     = numbers in the question (+ one optional unit constant), as in fb_reverse
  best[S][v]   = highest total support of an expression tree over element set S whose root value is v, where every
                 internal node adds the support of its value (coin-change style max-sum DP with memoization on S):
                 best[S][v] = max over splits S = A + B, x in best[A], y in best[B], op with x op y = v of
                              best[A][x] + best[B][y] + support(v)
                 (beam: the top K values per element set are kept)
  answer       = root value r maximising  best[S][r] + LAMBDA * votes(r) over all S, ties -> more question numbers used
The tree is the reverse-engineered solution; its root can be an answer that NO single sample reached.
Compared on held-out problems (odd ids; K and LAMBDA chosen on even ids) with: greedy ledger, majority vote over the
6 ledgers, verified vote (checker-passing ledgers), plain greedy CoT.  CPU only."""
import argparse, json, os, re, sys, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_math as FM
import fb_reverse as RV

key = RV.key


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def line_values(text):
    out = set()
    for raw in (text or "").split("\n"):
        m = FM._LINE2.match(re.sub(r"\[\s*(\d+)\s*\]", r"[\1]", raw))
        if not m:
            continue
        segs = [x.strip() for x in m.group(3).split("=") if x.strip()]
        mm = re.findall(r"-?[\d,]*\.?\d+", segs[-1]) if segs else []
        v = FM.num(mm[-1]) if mm else None
        if v is not None:
            out.add(key(v))
    return out


def reexec(text):
    """Re-execute a ledger: every line is recomputed from its expression with the RECOMPUTED values of the lines it
    cites, so an arithmetic slip is corrected and the correction flows to later lines.  Returns (answer, line values).
    The answer is the recomputed value of the line whose written value equals the stated answer (else the last line)."""
    vals, wrote, order = {}, {}, []
    for raw in (text or "").split("\n"):
        m = FM._LINE2.match(re.sub(r"\[\s*(\d+)\s*\]", r"[\1]", raw))
        if not m:
            continue
        k = int(m.group(1)); segs = [x.strip() for x in m.group(3).split("=") if x.strip()]
        mm = re.findall(r"-?[\d,]*\.?\d+", segs[-1]) if segs else []
        w = FM.num(mm[-1]) if mm else None
        v = None
        for sg in segs[:-1][::-1]:
            e = FM._norm(sg, vals)
            if e and FM._SAFE2.match(e):
                try:
                    v = float(eval(e, {"__builtins__": {}, "round": round}, {})); break
                except Exception:
                    pass
        if v is None:
            v = w
        if v is None:
            continue
        vals[k] = v; wrote[k] = w; order.append(k)
    if not order:
        return None, set()
    a = FM.parse_answer(text or "")
    tgt = next((k for k in order[::-1] if a is not None and wrote.get(k) is not None and abs(wrote[k] - a) < 1e-6), order[-1])
    return vals[tgt], {key(v) for v in vals.values()}


def cds(q, ledgers, K=40, LAMBDA=None, maxset=6):
    els = RV.elements(q) + [RV.CONSTS]
    n = len(els); const = n - 1
    sup = Counter(); votes = Counter()
    for t in ledgers:
        ra, rv = reexec(t)
        for v in rv | line_values(t):
            sup[v] += 1
        a = FM.parse_answer(t or "")
        if a is not None:
            votes[key(a)] += 1
        if ra is not None:
            votes[key(ra)] += 1                      # re-executed answer also counts (may be a NEW answer)
    best = {}
    for i in range(n):
        best[1 << i] = {key(v): float(sup.get(key(v), 0)) * 0.0 for v in els[i]}      # leaves: given numbers, no support
    import itertools
    cand = []
    for size in range(2, maxset + 1):
        for comb in itertools.combinations(range(n), size):
            m = sum(1 << i for i in comb)
            acc = {}
            sub = (m - 1) & m; low = m & -m
            while sub:
                if sub & low:
                    A, B = best.get(sub), best.get(m ^ sub)
                    if A and B:
                        for x, sx in A.items():
                            for y, sy in B.items():
                                base = sx + sy
                                for v in (x + y, x * y, x - y, y - x) + ((x / y,) if y else ()) + ((y / x,) if x else ()):
                                    if abs(v) >= 1e7:
                                        continue
                                    kv = key(v); s = base + sup.get(kv, 0)
                                    if s > acc.get(kv, -1):
                                        acc[kv] = s
                sub = (sub - 1) & m
            if len(acc) > K:
                acc = dict(sorted(acc.items(), key=lambda kv: -kv[1])[:K])
            best[m] = acc
            nq = len(set(comb) - {const})
            for v, s in acc.items():
                if v in votes:                       # roots restricted to stated or re-executed answers
                    cand.append((s, nq, v))
    return cand, votes


def pick(cand, votes, LAMBDA):
    if not cand:
        return None
    return max(cand, key=lambda c: (c[0] + LAMBDA * votes.get(c[2], 0), c[1]))[2]


LAMBDAS = (0.5, 1.0, 2.0, 4.0)


def run_file(path, K):
    rows = [json.loads(l) for l in open(path)]
    out = defaultdict(list)
    for r in rows:
        led = [r["ledger_text"]] + list(r.get("ledger_samples", []))
        cand, votes = cds(r["q"], led, K)
        for LAMBDA in LAMBDAS:
            ans = pick(cand, votes, LAMBDA)
            out[LAMBDA].append(one(r, led, ans, votes))
    return out


def one(r, led, ans, votes):
    if True:
        maj = votes.most_common(1)[0][0] if votes else None
        ver = Counter(key(FM.parse_answer(t)) for t in led if FM.parse_answer(t) is not None and FM.check_ledger(r["q"], t)[1] is None)
        vv = (ver or votes).most_common(1)[0][0] if (ver or votes) else None
        ok = lambda v: v is not None and bool(FM.correct(v, r["gold"]))
        rx = Counter(key(x) for x in (reexec(t)[0] for t in led) if x is not None)
        rxv = rx.most_common(1)[0][0] if rx else None
        return dict(id=r["id"], cds=ok(ans), cds_ans=ans, majority=ok(maj), verified=ok(vv), reexec_vote=ok(rxv),
                    greedy=ok(FM.parse_answer(r["ledger_text"])), plain=ok(FM.parse_answer(r.get("plain_text") or "")),
                    any_sample_right=any(ok(FM.parse_answer(t)) for t in led),
                    cds_new_answer=(ans is not None and ans not in votes))


def _prob(args):
    """One problem, both beam sizes and all lambdas (per-problem parallelism, 2026-10-09 fix)."""
    path, i, r = args
    led = [r["ledger_text"]] + list(r.get("ledger_samples", []))
    big = "graphword" in path                    # stories with many numbers: smaller search
    res = {}
    for K in ((15,) if big else (25, 50)):
        cand, votes = cds(r["q"], led, K, maxset=(5 if big else 6))
        for L in LAMBDAS:
            res[(K, L)] = one(r, led, pick(cand, votes, L), votes)
    return path, i, res


def summarise_file(name, by, rng):
    import numpy as np
    tr_acc = {g: np.mean([x["cds"] for x in o if x["id"] % 2 == 0]) for g, o in by.items()}
    g = max(tr_acc, key=tr_acc.get)                       # chosen on even ids only
    te = [x for x in by[g] if x["id"] % 2 == 1]
    s = dict(chosen_K=g[0], chosen_lambda=g[1], n_test=len(te))
    for k in ("cds", "reexec_vote", "majority", "verified", "greedy", "plain", "any_sample_right"):
        s[k] = float(np.mean([x[k] for x in te]))
    for meth, ref in (("cds", "majority"), ("cds", "verified"), ("reexec_vote", "majority"), ("reexec_vote", "verified")):
        d = np.array([x[meth] for x in te], float) - np.array([x[ref] for x in te], float)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        s[f"{meth}_minus_{ref}"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    s["cds_right_when_no_sample_right"] = int(sum(1 for x in te if x["cds"] and not x["any_sample_right"]))
    s["cds_new_answer_rate"] = float(np.mean([x["cds_new_answer"] for x in te]))
    return s, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import glob, numpy as np
    from multiprocessing import Pool
    files = [p for p in sorted(glob.glob(os.path.join(a.runs, "math__*", "math.jsonl"))) if "checker" not in p]
    rows = {p: [json.loads(l) for l in open(p)] for p in files}
    tasks = [(p, i, r) for p in sorted(files, key=lambda p: "graphword" in p) for i, r in enumerate(rows[p])]
    left = Counter(p for p, _, _ in tasks)
    log("files", len(files), "problems", len(tasks))
    res = defaultdict(lambda: defaultdict(list)); summ = {}
    rng = np.random.default_rng(0)
    with Pool(a.procs) as pool:
        for p, i, r_ in pool.imap_unordered(_prob, tasks, chunksize=4):
            for g, x in r_.items():
                res[p][g].append(x)
            left[p] -= 1
            if left[p] == 0:                          # file finished -> its summary is written right away
                name = os.path.basename(os.path.dirname(p))
                summ[name], g = summarise_file(name, res[p], rng)
                with open(os.path.join(a.out, f"items__{name}.jsonl"), "w") as f:
                    for x in sorted(res[p][g], key=lambda x: x["id"]):
                        f.write(json.dumps(x) + "\n")
                json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
                log("file done", name, json.dumps(summ[name])[:300])
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
