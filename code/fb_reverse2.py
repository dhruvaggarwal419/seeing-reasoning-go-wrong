"""B10 (turnaround plan 2026-10-09): STRICT reverse search + structural diagnosis of wrong ledgers.  CPU only.

fb_reverse.py (v1) was too loose on GSM8K: 93% of wrong decoy values (gold+-1, +10, x1.5, x2) were also derivable
from the question numbers, against 98.6% of gold answers.  This version is stricter:

 (1) unit constants: at most ONE, only from CONSTS = [7, 12, 24, 52, 60, 100]          # unit conversions only (week, months, hours, weeks/year, minutes, percent), and the constant is an element, so
     it costs one operation.  Every derivation is tagged with whether it used the constant.
 (2) exact length: a value passes the strict test only if it is derivable with EXACTLY k operations, where
     k = number of computed lines of the model's own greedy ledger (k_lines; lines '[j] x: expr = v'), or
     k = number of binary operators in those lines (k_ops).  Each question number (each occurrence) is used at most
     once, so a derivation with k operations uses k+1 elements.  Sizes up to 8 elements (7 operations) are searched
     when the problem has <= 10 elements (forward table of 4-element sets); otherwise up to 6 (5 operations).
     Larger k are 'out of range' and counted as such.
 (3) structural diagnosis of a wrong greedy ledger.  G = all sub-results (element set, value) that lie on some
     derivation tree of the gold answer (memo table of sub-results by element set, recursive split of every gold
     derivation found at sizes 1..6).  The ledger's lines are parsed (FM._LINE2) and their own expressions evaluated.
     The first line whose stated value is not in G (and not a gold element) is the divergence line; it is classified
       arithmetic_slip      its expression evaluates to a different value than stated (sub-flag: evaluated value in G)
       wrong_number         it uses a literal that is not an element of any gold derivation
                            (sub: question number not used by gold = distractor | not in the question = invented)
       wrong_operation      changing one operator in the expression gives a value in G
       skipped_step         an operand lies on a gold tree, but its parent sub-result in every gold tree is never made
                            by the ledger
       other_combination    none of the above
     If every line is in G but the answer is wrong: stopped_early (answer is a gold sub-result, i.e. the ledger never
     makes the remaining steps = skipped steps at the end) or answer_not_from_ledger.
     The same diagnosis is run on CORRECT ledgers as a false-alarm control (should find no divergence).
 (4) null control as in v1: decoys gold+1, gold-1, gold+10, gold*1.5, gold*2; pass rates of gold vs decoys under the
     loose test (any size <= 6, constant allowed), no-constant test, and the exact-k tests.

usage: python3 fb_reverse2.py --data NAME --math DIR1 [DIR2 ...] --out OUTDIR [--procs 32]
       (DIRs are math__<model>[__data] run folders of the SAME problem set; the search is done once per problem)"""
import argparse, ast, itertools, json, math, os, re, sys, time, bisect
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_math as FM

WORDS = {"half": [0.5, 2], "twice": [2], "double": [2], "triple": [3], "dozen": [12], "quarter": [0.25, 4], "third": [3],
         "one": [1], "two": [2], "three": [3], "four": [4], "five": [5], "six": [6], "seven": [7], "eight": [8], "nine": [9],
         "ten": [10], "eleven": [11], "twelve": [12], "fifteen": [15], "twenty": [20], "thirty": [30], "fifty": [50], "hundred": [100]}
CONSTS = [7, 12, 24, 52, 60, 100]          # unit conversions only (week, months, hours, weeks/year, minutes, percent)
MAXEL, VCAP = 11, 30000
key = lambda v: round(v, 6)
TOL = lambda a, b: abs(a - b) <= max(1e-2, 1e-4 * abs(b))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def elements(q):
    els = []
    for m in re.finditer(r"(\d[\d,]*\.?\d*|(?<![\d.])\.\d+)\s*(%|percent)?", q):
        v = FM.num(m.group(1))
        if v is None:
            continue
        els.append([v, v / 100] if m.group(2) else [v])
    low = q.lower()
    for w, vs in WORDS.items():
        for _ in re.finditer(r"\b" + w + r"\b", low):
            els.append(list(vs))
    return els[:MAXEL]


def ops(x, y):
    out = [x + y, x * y, x - y, y - x]
    if y:
        out.append(x / y)
    if x:
        out.append(y / x)
    return out


def partners(t, x):
    """values y with  x op y = t  for some op (both orders)."""
    ys = [t - x, x - t, t + x, t * x]
    if x:
        ys.append(t / x)
    if t:
        ys.append(x / t)
    return ys


pc = lambda m: bin(m).count("1")


class Search:
    def __init__(self, q):
        self.els = elements(q) + [CONSTS]
        n = self.n = len(self.els); self.C = 1 << (n - 1)          # constant bit
        self.FWD = 4 if n <= 10 else 3
        self.MAXS = 2 * self.FWD
        self.vals = {}
        for i in range(n):
            self.vals[1 << i] = {key(v): 1 for v in self.els[i]}
        masks = sorted((m for m in range(1, 1 << n) if 2 <= pc(m) <= self.FWD), key=pc)
        self.capped = 0
        for m in masks:
            low = m & -m; acc = {}
            sub = (m - 1) & m
            while sub:
                if sub & low:
                    A, B = self.vals[sub], self.vals[m ^ sub]
                    for x, cx in A.items():
                        for y, cy in B.items():
                            for v in ops(x, y):
                                if abs(v) < 1e7:
                                    k = key(v); acc[k] = acc.get(k, 0) + cx * cy
                sub = (sub - 1) & m
            if len(acc) > VCAP:
                self.capped += 1
                acc = dict(sorted(acc.items(), key=lambda kv: -kv[1])[:VCAP])
            self.vals[m] = acc
        self.memo = {}

    def at_size(self, t, size):
        """list of (mask, ways) of element sets of exactly `size` elements whose expressions make t."""
        t = key(t)
        if (t, size) in self.memo:
            return self.memo[(t, size)]
        res = []
        if size > self.MAXS or size > self.n:
            self.memo[(t, size)] = None            # out of range
            return None
        for comb in itertools.combinations(range(self.n), size):
            m = sum(1 << i for i in comb)
            w = 0
            if size <= self.FWD:
                w = self.vals[m].get(t, 0)
            else:
                sub = (m - 1) & m; low = m & -m
                while sub:
                    if sub & low and pc(sub) <= self.FWD and pc(m ^ sub) <= self.FWD:
                        A, B = self.vals[sub], self.vals[m ^ sub]
                        if len(A) > len(B):
                            A, B = B, A
                        for x, cx in A.items():
                            for y in partners(t, x):
                                cy = B.get(key(y))
                                if cy:
                                    w += cx * cy
                    sub = (sub - 1) & m
            if w:
                res.append((m, w))
        self.memo[(t, size)] = res
        return res

    # ---- gold sub-results for the diagnosis ----
    def decompose(self, m, t, G, parents, budget):
        """add every (set, value) on some derivation tree of t over set m to G; parents[(child set, value)] |= {(m, t)}"""
        t = key(t)
        if (m, t) in G or budget[0] <= 0:
            G.add((m, t)); return
        G.add((m, t)); budget[0] -= 1
        if pc(m) == 1:
            return
        sub = (m - 1) & m; low = m & -m
        while sub:
            if sub & low and pc(sub) <= self.FWD and pc(m ^ sub) <= self.FWD:
                A, B = sub, m ^ sub
                for x in list(self.vals[A]):
                    for y in partners(t, x):
                        if key(y) in self.vals[B]:
                            parents[(A, x)].add((m, t)); parents[(B, key(y))].add((m, t))
                            self.decompose(A, x, G, parents, budget)
                            self.decompose(B, key(y), G, parents, budget)
            sub = (sub - 1) & m


def count_binops(expr):
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return None
    return sum(isinstance(n, ast.BinOp) for n in ast.walk(tree))


def parse_ledger(q, text):
    """lines: dict(k, given, stated, evald, refs(values), lits, expr_norm, binops)"""
    vals, out = {}, []
    for raw in (text or "").split("\n"):
        m = FM._LINE2.match(raw)
        if not m:
            continue
        k, rhs = int(m.group(1)), m.group(3)
        segs = [x.strip() for x in rhs.split("=") if x.strip()]
        if not segs:
            continue
        mm = re.findall(r"-?[\d,]*\.?\d+", segs[-1]); stated = FM.num(mm[-1]) if mm else None
        if stated is None:
            continue
        if len(segs) == 1:
            out.append(dict(k=k, given=True, stated=stated, evald=stated, refs=[], ref_ids=[], lits=[stated], expr=None, binops=0))
            vals[k] = stated; continue
        expr = segs[0]
        if re.search(r"[a-zA-Z]", re.sub(r"\bof\b|\[\d+\]|round", " ", expr)):
            vals[k] = stated; continue                 # algebra line (unknown x): not diagnosable, left out
        ref_ids = [int(r) for r in re.findall(r"\[(\d+)\]", expr) if int(r) in vals]
        refs = [vals.get(int(r)) for r in re.findall(r"\[(\d+)\]", expr)]
        e2 = FM._norm(expr, vals)
        evald = None
        if e2 and FM._SAFE2.match(e2):
            try:
                evald = float(eval(e2, {"__builtins__": {}, "round": round}, {}))
            except Exception:
                evald = None
        for sg in segs[1:-1]:                          # chain 'expr = expr = value': any matching expression is enough
            if evald is not None and TOL(evald, stated):
                break
            e3 = FM._norm(sg, vals)
            if e3 and FM._SAFE2.match(e3):
                try:
                    v3 = float(eval(e3, {"__builtins__": {}, "round": round}, {}))
                    if TOL(v3, stated):
                        evald = v3
                except Exception:
                    pass
        lit_src = re.sub(r"\[\d+\]", " ", expr)
        lits = [FM.num(x) for x in FM._NUM.findall(FM._PCT.sub(lambda z: " " + str(float(z.group(1)) / 100) + " ", lit_src))]
        lits = [x for x in lits if x is not None]
        out.append(dict(k=k, given=False, stated=stated, evald=evald, refs=[r for r in refs if r is not None], ref_ids=ref_ids, lits=lits,
                        expr=e2 if (e2 and FM._SAFE2.match(e2)) else None, binops=count_binops(e2) if e2 and FM._SAFE2.match(e2) else None))
        vals[k] = stated
    return out


class VSet:
    """tolerant membership for floats"""
    def __init__(self, xs):
        self.s = sorted(set(float(x) for x in xs))

    def has(self, v):
        if v is None:
            return False
        tol = max(1e-2, 1e-4 * abs(v))
        i = bisect.bisect_left(self.s, v - tol)
        return i < len(self.s) and self.s[i] <= v + tol


def swap_ops(expr):
    """values of expr with ONE operator replaced by another"""
    out = []
    pos = [i for i, c in enumerate(expr) if c in "+-*/" and not (c == "-" and (i == 0 or expr[:i].rstrip()[-1:] in "(+-*/"))]
    for i in pos:
        for o in "+-*/":
            if o == expr[i]:
                continue
            e = expr[:i] + o + expr[i + 1:]
            try:
                out.append(float(eval(e, {"__builtins__": {}, "round": round}, {})))
            except Exception:
                pass
    return out


r2 = lambda v: round(v, 2)


class GIndex:
    """gold sub-results by element set: has(v, within) = some gold sub-result with value v whose set is inside `within`"""
    def __init__(self, G, parents):
        self.byv = defaultdict(list); self.par = defaultdict(set)
        for m, v in G:
            self.byv[r2(v)].append(m)
        for (cm, cv), P in parents.items():
            self.par[(cm, r2(cv))] |= {pv for _, pv in P}

    def _keys(self, v):
        return {r2(v), r2(v + 0.005), r2(v - 0.005)}

    def has(self, v, within=None):
        if v is None:
            return False
        for kk in self._keys(v):
            for m in self.byv.get(kk, ()):
                if within is None or not (m & ~within):
                    return True
        return False

    def parents_of(self, m, v):
        out = set()
        for kk in self._keys(v):
            out |= self.par.get((m, kk), set())
        return out


def line_masks(S, L):
    """element set of every ledger line: its cited lines' sets + the question elements its literals match
    (a re-typed earlier value counts as citing that line).  Also: literals that match nothing, and element reuse."""
    masks, info = {}, []
    for l in L:
        lm, unknown, reuse = 0, [], False
        for j in l["ref_ids"]:
            lm |= masks.get(j, 0)
        earlier = [(x["stated"], masks.get(x["k"], 0)) for x in L[:L.index(l)]]
        for x in l["lits"]:
            hit = next((em for ev, em in earlier if TOL(x, ev) and not l["given"]), None)
            if hit is not None:
                lm |= hit; continue
            cand = [i for i in range(S.n - 1) if any(TOL(x, v) for v in S.els[i])]
            free = [i for i in cand if not (lm >> i & 1)]
            if free:
                lm |= 1 << free[0]
            elif cand:
                reuse = True
            elif x in CONSTS:
                if lm & S.C:
                    reuse = True
                lm |= S.C
            elif x in FM.UNIT_CONSTS or any(TOL(x, 1 + v) or TOL(x, 1 - v) for e in S.els[:-1] for v in e if v < 1):
                pass                                   # glue literal (x 1, / 2, 1 - 0.25): no element, not an error by itself
            else:
                unknown.append(x)
        masks[l["k"]] = lm
        info.append(dict(mask=lm, unknown=unknown, reuse=reuse))
    return masks, info


def diagnose(S, q, text, ans, gold, GI, goldU, ref=None):
    """ref = (VSet of reference line values, dict value -> parent values) or None"""
    L = parse_ledger(q, text)
    masks, info = line_masks(S, L)
    made = VSet([l["stated"] for l in L])
    rv, rpar = ref if ref else (VSet([]), {})
    on = lambda v, m: GI.has(v, m) or rv.has(v)
    slip = lambda l: (not l["given"]) and l["evald"] is not None and not TOL(l["evald"], l["stated"]) \
        and not TOL(l["evald"] * 100, l["stated"]) and not TOL(l["evald"], l["stated"] * 100)   # '... * 100% = 60%'
    off = lambda i: not on(L[i]["stated"], info[i]["mask"])
    first = next((i for i, l in enumerate(L) if slip(l) or off(i)), None)
    res = dict(n_lines=len(L), div_line=first, reuse=any(x["reuse"] for x in info))
    if first is None:
        if ans is not None and FM.correct(ans, gold):
            res["cat"] = "none"
        elif L and ans is not None and TOL(ans, L[-1]["stated"]):
            res["cat"] = "stopped_early"           # every line is a gold sub-result, the answer is one too
        elif ans is not None and L:
            res["cat"] = "answer_not_from_ledger"
        else:
            res["cat"] = "other_no_divergence"
        return res
    l, inf = L[first], info[first]; res["div_k"] = l["k"]
    if slip(l):
        res["cat"] = "arithmetic_slip"; res["slip_eval_in_G"] = bool(on(l["evald"], inf["mask"]))
        return res
    outside = inf["mask"] & ~goldU
    if inf["unknown"] or outside:
        res["cat"] = "wrong_number"
        if inf["unknown"]:
            res["sub"] = "unit_const" if all(x in FM.UNIT_CONSTS for x in inf["unknown"]) else "invented"
        else:
            res["sub"] = "unit_const" if outside == S.C else "distractor"
        return res
    if l["expr"] and any(on(v, inf["mask"]) for v in swap_ops(l["expr"])):
        res["cat"] = "wrong_operation"; return res
    ops_ = [(masks.get(j, 0), L[[x["k"] for x in L].index(j)]["stated"]) for j in l["ref_ids"] if j in [x["k"] for x in L]]
    for x in l["lits"]:
        cand = [i for i in range(S.n - 1) if any(TOL(x, v) for v in S.els[i])]
        ops_.append((1 << cand[0] if cand else 0, x))
    for om, ov in ops_:
        P = GI.parents_of(om, ov) | set(rpar.get(r2(ov), ()))
        if P and not any(made.has(p) for p in P):
            res["cat"] = "skipped_step"; return res
    res["cat"] = "other_combination"
    return res


def ledger_k(q, text):
    L = parse_ledger(q, text)
    comp = [l for l in L if not l["given"]]
    kl = len(comp)
    ko = sum((l["binops"] or 1) for l in comp) if comp else 0
    return kl, ko


def analyse(item):
    q, gold = item["q"], item["gold"]
    t0 = time.time()
    S = Search(q)
    C = S.C
    decoys = [v for v in (gold + 1, gold - 1, gold + 10, round(gold * 1.5, 2), gold * 2) if v > 0 and not FM.correct(v, gold)]
    out = dict(id=item["id"], gold=gold, n_el=S.n, FWD=S.FWD, capped=S.capped, decoys=decoys, models={}, reach={})

    def rec(v, size):
        r = S.at_size(v, size)
        if r is None:
            return None
        return dict(any=bool(r), noconst=any(not (m & C) for m, _ in r), const=any(m & C for m, _ in r))

    def loose(v):
        rs = [rec(v, s) for s in range(1, 7)]
        rs = [r for r in rs if r]
        return dict(any=any(r["any"] for r in rs), noconst=any(r["noconst"] for r in rs),
                    minsize=next((s for s in range(1, 7) if (rec(v, s) or {}).get("any")), None))

    targets = [("gold", gold)] + [(nm, v) for nm, v in (("p1", gold + 1), ("m1", gold - 1), ("p10", gold + 10), ("x1.5", round(gold * 1.5, 2)), ("x2", gold * 2))
                                  if v > 0 and not FM.correct(v, gold)]
    out["loose"] = {name: loose(v) for name, v in targets}
    # gold sub-results G (all gold derivations at sizes 1..6)
    # principal gold derivations: element sets that use the MOST question numbers (sizes 1..MAXS), without the unit
    # constant when possible, smallest such size; small coincidental derivations (16 + 2 = 18) are left out
    G, parents = set(), defaultdict(set); budget = [20000]
    allm = [m for s in range(1, S.MAXS + 1) for m, w in (S.at_size(gold, s) or [])]
    gold_masks = []
    if allm:
        cov = lambda m: pc(m & ~C)
        best = max(cov(m) for m in allm)
        cand = [m for m in allm if cov(m) == best]
        if any(not (m & C) for m in cand):
            cand = [m for m in cand if not (m & C)]
        smin = min(pc(m) for m in cand)
        gold_masks = [m for m in cand if pc(m) == smin][:200]
    for m in gold_masks:
        S.decompose(m, gold, G, parents, budget)
    out["gold_masks_n"] = len(gold_masks); out["gold_cover"] = pc(gold_masks[0] & ~C) if gold_masks else None
    GI = GIndex(G, parents)
    goldU = 0
    for m in gold_masks:
        goldU |= m
    out["G_size"] = len(G); out["G_budget_hit"] = budget[0] <= 0
    # reference variant: trees cannot reuse a value (a DAG such as 40 * 10 + (45 - 40) * 12 uses 40 twice), so G is
    # widened with the line values of OTHER ledgers of this problem (any model, greedy or sample) that are correct AND
    # pass the checker; parents from their lines are added too
    refs = []
    for mname, mi in item["models"].items():
        for t in [mi["greedy"]] + list(mi["samples"]):
            a = FM.parse_answer(t or "")
            if a is not None and FM.correct(a, gold) and FM.check_ledger(q, t)[1] is None:
                refs.append(t)
    for mname, mi in item["models"].items():
        mo = {}
        for src in ["greedy"] + [f"s{j}" for j in range(len(mi["samples"]))]:
            text = mi["greedy"] if src == "greedy" else mi["samples"][int(src[1:])]
            a = FM.parse_answer(text or "")
            kl, ko = ledger_k(q, text)
            r = dict(ans=a, kl=kl, ko=ko, correct=bool(a is not None and FM.correct(a, gold)))
            if a is not None:
                r["L"] = loose(a)
                r["EL"] = rec(a, kl + 1) if kl >= 0 else None
                r["EO"] = rec(a, ko + 1)
            if src == "greedy":
                r["flag_why"] = FM.check_ledger(q, text)[2]
                r["check_first"] = FM.check_ledger(q, text)[1]
                r["diag"] = diagnose(S, q, text, a, gold, GI, goldU)
                rv, rpar = [], defaultdict(set)
                others = [t for t in refs if t != text]
                for t in others:
                    for l in parse_ledger(q, t):
                        rv.append(l["stated"])
                        for o in l["refs"] + l["lits"]:
                            rpar[r2(o)].add(l["stated"])
                r["n_ref"] = len(others)
                r["diag_ref"] = diagnose(S, q, text, a, gold, GI, goldU, (VSet(rv), rpar)) if others else None
                # null control at this ledger's k
                r["null"] = {name: dict(EL=rec(v, kl + 1), EO=rec(v, ko + 1)) for name, v in targets}
            mo[src] = r
        out["models"][mname] = mo
    out["sec"] = round(time.time() - t0, 2)
    return out


def stage_run(a):
    from multiprocessing import Pool
    runs = {}
    for d in a.math:
        name = os.path.basename(d.rstrip("/"))[6:]
        runs[name] = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(d, "math.jsonl"))}
    ids = sorted(set.intersection(*[set(r) for r in runs.values()]))
    if a.limit:
        ids = ids[:a.limit]
    items = []
    for i in ids:
        r0 = next(iter(runs.values()))[i]
        items.append(dict(id=i, q=r0["q"], gold=r0["gold"],
                          models={m: dict(greedy=R[i]["ledger_text"], samples=R[i]["ledger_samples"]) for m, R in runs.items()}))
    log("problems", len(items), "models", list(runs), "procs", a.procs)
    t0 = time.time()
    res = []
    with Pool(a.procs) as pool:
        for j, x in enumerate(pool.imap_unordered(analyse, items, chunksize=1)):
            res.append(x)
            if j % 50 == 0:
                log("done", j + 1, round(time.time() - t0), "s")
    res.sort(key=lambda x: x["id"])
    log("search done", round(time.time() - t0), "s")
    with open(os.path.join(a.out, "reverse2_items.jsonl"), "w") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")
    summ = summarise(res, list(runs))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("SUMMARY", json.dumps(summ)[:3000])
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def rate(xs):
    xs = [x for x in xs if x is not None]
    return dict(rate=sum(xs) / len(xs), n=len(xs)) if xs else dict(rate=None, n=0)


def summarise(res, models):
    S = {"n": len(res), "consts": CONSTS, "sec_mean": sum(x["sec"] for x in res) / max(1, len(res)),
         "FWD4_share": sum(x["FWD"] == 4 for x in res) / max(1, len(res)), "G_budget_hit": sum(x["G_budget_hit"] for x in res)}
    for t in ("p1", "m1", "p10", "x1.5", "x2"):
        S[f"loose_decoy_{t}"] = rate([x["loose"][t]["any"] for x in res if t in x["loose"]])
        S[f"noconst_decoy_{t}"] = rate([x["loose"][t]["noconst"] for x in res if t in x["loose"]])
    S["gold_not_found"] = sum(not x["gold_masks_n"] for x in res)
    gl = [x["loose"]["gold"] for x in res]; dl = [v for x in res for k, v in x["loose"].items() if k != "gold"]
    S["loose_gold"] = rate([g["any"] for g in gl]); S["loose_decoy"] = rate([d["any"] for d in dl])
    S["noconst_gold"] = rate([g["noconst"] for g in gl]); S["noconst_decoy"] = rate([d["noconst"] for d in dl])
    S["models"] = {}
    for m in models:
        M = {}
        for which in ("all", "ledger_correct"):
            sel = [x for x in res if which == "all" or x["models"][m]["greedy"]["correct"]]
            for test in ("EL", "EO"):
                for flav in ("any", "noconst"):
                    g = [(x["models"][m]["greedy"]["null"]["gold"][test] or {}).get(flav) if x["models"][m]["greedy"]["null"]["gold"][test] is not None else None for x in sel]
                    d = [(v[test] or {}).get(flav) if v[test] is not None else None for x in sel for k, v in x["models"][m]["greedy"]["null"].items() if k != "gold"]
                    M[f"{which}_{test}_{flav}_gold"] = rate(g); M[f"{which}_{test}_{flav}_decoy"] = rate(d)
            for t in ("p1", "m1", "p10", "x1.5", "x2"):
                M[f"{which}_EL_noconst_decoy_{t}"] = rate([(x["models"][m]["greedy"]["null"][t]["EL"] or {}).get("noconst") if x["models"][m]["greedy"]["null"][t]["EL"] is not None else None
                                                           for x in sel if t in x["models"][m]["greedy"]["null"]])
                M[f"{which}_EL_any_decoy_{t}"] = rate([(x["models"][m]["greedy"]["null"][t]["EL"] or {}).get("any") if x["models"][m]["greedy"]["null"][t]["EL"] is not None else None
                                                       for x in sel if t in x["models"][m]["greedy"]["null"]])
            M[f"{which}_out_of_range_EL"] = sum(x["models"][m]["greedy"]["null"]["gold"]["EL"] is None for x in sel)
        # const tag for gold derivations at exact k_lines
        g = [x["models"][m]["greedy"]["null"]["gold"]["EL"] for x in res]
        M["EL_gold_only_with_const"] = rate([(r["any"] and not r["noconst"]) if r else None for r in g])
        # answer-level: accuracy of candidate answers passing / failing the strict test
        for test in ("EL", "EO"):
            pas, fail = [], []
            for x in res:
                for src, r in x["models"][m].items():
                    if r["ans"] is None or r.get(test) is None:
                        continue
                    (pas if r[test]["any"] else fail).append(r["correct"])
            M[f"answers_{test}_pass_acc"] = rate(pas); M[f"answers_{test}_fail_acc"] = rate(fail)
            M[f"answers_{test}_pass_share"] = len(pas) / max(1, len(pas) + len(fail))
        # diagnosis
        wrong = [x["models"][m]["greedy"] for x in res if not x["models"][m]["greedy"]["correct"]]
        right = [x["models"][m]["greedy"] for x in res if x["models"][m]["greedy"]["correct"]]
        M["diag_wrong_n"] = len(wrong)
        M["diag_wrong_cats"] = dict(Counter(r["diag"]["cat"] for r in wrong).most_common())
        M["diag_wrong_wrongnumber_sub"] = dict(Counter(r["diag"].get("sub") for r in wrong if r["diag"]["cat"] == "wrong_number"))
        M["diag_wrong_slip_eval_in_G"] = dict(Counter(r["diag"].get("slip_eval_in_G") for r in wrong if r["diag"]["cat"] == "arithmetic_slip"))
        M["diag_right_n"] = len(right)
        M["diag_right_false_divergence"] = rate([r["diag"]["div_line"] is not None for r in right])
        M["diag_right_cats"] = dict(Counter(r["diag"]["cat"] for r in right).most_common())
        xt = defaultdict(Counter)
        agree = []
        for r in wrong:
            xt[r["diag"]["cat"]][r["flag_why"] or "passed_checker"] += 1
            if r["check_first"] is not None and r["diag"]["div_line"] is not None:
                agree.append((r["diag"]["div_line"] > r["check_first"]) - (r["diag"]["div_line"] < r["check_first"]))
        M["diag_x_checker"] = {k: dict(v) for k, v in xt.items()}
        # reference-widened variant (only problems with >= 1 other correct, checker-passing ledger)
        wr = [r for r in wrong if r.get("diag_ref")]; rr = [r for r in right if r.get("diag_ref")]
        M["diagref_wrong_n"] = len(wr)
        M["diagref_wrong_cats"] = dict(Counter(r["diag_ref"]["cat"] for r in wr).most_common())
        M["diagref_wrong_wrongnumber_sub"] = dict(Counter(r["diag_ref"].get("sub") for r in wr if r["diag_ref"]["cat"] == "wrong_number"))
        M["diagref_right_n"] = len(rr)
        M["diagref_right_false_divergence"] = rate([r["diag_ref"]["div_line"] is not None for r in rr])
        M["diagref_right_cats"] = dict(Counter(r["diag_ref"]["cat"] for r in rr).most_common())
        xt2 = defaultdict(Counter); ag2 = []
        for r in wr:
            xt2[r["diag_ref"]["cat"]][r["flag_why"] or "passed_checker"] += 1
            if r["check_first"] is not None and r["diag_ref"]["div_line"] is not None:
                ag2.append((r["diag_ref"]["div_line"] > r["check_first"]) - (r["diag_ref"]["div_line"] < r["check_first"]))
        M["diagref_x_checker"] = {k: dict(v) for k, v in xt2.items()}
        M["diagref_vs_checker_first_line"] = dict(same=ag2.count(0), diag_earlier=ag2.count(-1), diag_later=ag2.count(1))
        M["diag_vs_checker_first_line"] = dict(same=agree.count(0), diag_earlier=agree.count(-1), diag_later=agree.count(1))
        S["models"][m] = M
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--math", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=min(32, os.cpu_count() or 4))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    stage_run(a)
    log("DONE")


if __name__ == "__main__":
    main()
