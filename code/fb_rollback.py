"""Probabilistic rollback: when a ledger line fails, WHERE should the model go back to?

Idea (user, 2026-10-09): the line where the checker fails is only where the error SHOWS.  The error may start at an
earlier line.  So give every earlier line a probability "going back here fixes it", go back to the most probable line,
and if the new text still fails the checker, go to the second most probable line, and so on.

stage explore (GPU): for every failing ledger (greedy and samples) with first failing line f, and for EVERY candidate
  line c in 0..f (c = 0 is a full restart), keep lines 0..c-1 and let the model write again from line c:
    m  plain resamples                 (no hint)
    mh resamples with a hint           ("line [c] or a later line may be wrong; recompute from [c] carefully")
  Each continuation is checked with the free ledger checker and against the gold answer.  Saved raw in explore.jsonl.
  Exhaustive exploration gives the ground truth "fix probability" of every candidate.

stage rank (CPU): learn P(fix | candidate features) on the train half (even problem ids) and test ranked policies on
  the odd half by replaying the explored continuations (each try uses the next unused sample of that candidate).
  Features: distance to the failing line, is the failing line, is a written ancestor of it (via [k] references),
  is a direct parent, how many later lines cite it, failure type, and the hidden-state risk / entropy / min log-prob of
  the line (from the GSM8K monitor run, when available).
  Policies with a budget of B tries (accept the first try that passes the checker):
    restart          all tries from the start              (baseline)
    fail_line        all tries at the failing line          (= the existing local repair)
    ancestors_risk   written ancestors of f ordered by risk, then f
    random           random order of 0..f
    learned          order by learned P(fix)                (the proposal)
    learned_hint     learned order, hint continuations
    oracle           best order using the true outcomes     (upper bound)
Hypotheses written to summary.json:
  H1 the best line to go back to is often NOT the failing line
  H2 learned ranking beats every fixed rule at the same budget
  H3 ranked retries reach close to oracle accuracy with fewer tokens than restart
  H4 written dependencies ([k] references) carry the signal
  H5 hidden-state risk adds over text-only features
  H6 a hint at the rollback point helps (the model otherwise repeats the same error)
"""
import argparse, json, os, re, sys, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_math as FM

_REF = re.compile(r"\[(\d+)\]")
HINT = ("\n\nNote: an earlier attempt at this problem went wrong at line [{c}] or after it. "
        "Recompute from line [{c}] on, carefully checking every number.")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ledger_lines(text):
    """Raw ledger lines in order: (start offset, k, refs)."""
    out, pos = [], 0
    for raw in text.split("\n"):
        start = pos; pos += len(raw) + 1
        m = FM._LINE2.match(raw)
        if m:
            out.append(dict(start=start, k=int(m.group(1)), refs={int(x) for x in _REF.findall(m.group(3))}))
    return out


def ancestors(lines, f):
    """Indices of lines that line f depends on through written [k] references (transitively)."""
    kidx = {l["k"]: i for i, l in enumerate(lines)}
    seen, stack = set(), [f]
    while stack:
        i = stack.pop()
        if i >= len(lines):
            continue
        for r in lines[i]["refs"]:
            j = kidx.get(r)
            if j is not None and j < i and j not in seen:
                seen.add(j); stack.append(j)
    return seen


def failures(rows, max_fail):
    out = []
    for r in rows:
        texts = [("greedy", 0, r["ledger_text"])] + [("sample", j, t) for j, t in enumerate(r.get("ledger_samples", []))]
        for kind, j, t in texts:
            lines, f, why = FM.check_ledger(r["q"], t)
            if f is None:
                continue
            out.append(dict(id=r["id"], kind=kind, j=j, q=r["q"], gold=r["gold"], text=t, f=f, why=why, starts=[l["start"] for l in lines]))
    out.sort(key=lambda x: (x["id"], x["kind"] != "greedy", x["j"]))
    return out[:max_fail]


def stage_explore(a):
    from fb_llm import Runner
    from vllm import SamplingParams
    rows = [json.loads(l) for l in open(os.path.join(a.math, "math.jsonl"))]
    F = failures(rows, a.max_fail)
    log("failures", len(F), "from", len(rows), "problems")
    jobs = []
    for fi, x in enumerate(F):
        n = len(x["starts"])
        for c in range(0, min(x["f"], n) + 1):
            pre = x["text"][:x["starts"][c]] if c < n else x["text"]
            k_c = c + 1
            for s in range(a.m):
                jobs.append((fi, c, "plain", s, FM.LEDGER.format(q=x["q"]), pre))
            for s in range(a.mh):
                jobs.append((fi, c, "hint", s, FM.LEDGER.format(q=x["q"]) + HINT.format(c=k_c), pre))
    log("jobs", len(jobs))
    R = Runner(a.model)
    # resume (2026-10-11, the DGX container was reset twice): jobs are built in a fixed order and every job has a fixed seed,
    # so complete lines already in explore.jsonl are kept and generation restarts at the first missing job.
    path = os.path.join(a.out, "explore.jsonl"); done = []
    if os.path.exists(path):
        for l in open(path):
            try:
                done.append(json.loads(l))
            except Exception:
                break
    with open(path, "w") as f0:
        for e in done:
            f0.write(json.dumps(e) + "\n")
    if done:
        log("resume: keeping", len(done), "of", len(jobs), "jobs")
    out = open(path, "a")
    B = 1024
    for b in range(len(done), len(jobs), B):
        chunk = jobs[b:b + B]
        texts = [R.chat(p, pre) for (_, _, _, _, p, pre) in chunk]
        sps = [SamplingParams(n=1, temperature=a.temp, top_p=0.95, max_tokens=768, seed=1000 + 17 * s + (7 if kd == "hint" else 0))
               for (_, _, kd, s, _, _) in chunk]
        res = R.llm.generate(texts, sps, use_tqdm=False)
        for (fi, c, kd, s, _, pre), o in zip(chunk, res):
            x = F[fi]; full = pre + o.outputs[0].text
            lines, f2, why2 = FM.check_ledger(x["q"], full)
            ans = FM.parse_answer(full)
            out.write(json.dumps(dict(fi=fi, id=x["id"], kind=x["kind"], j=x["j"], f=x["f"], why=x["why"], c=c, mode=kd, s=s,
                                      passed=f2 is None, correct=bool(FM.correct(ans, x["gold"])), ans=ans,
                                      tokens=len(o.outputs[0].token_ids))) + "\n")
        out.flush()
        log("explore batch", b // B + 1, "of", (len(jobs) + B - 1) // B)
    out.close()
    json.dump([{k: v for k, v in x.items() if k != "q"} for x in F], open(os.path.join(a.out, "failures.json"), "w"))
    stage_rank(a)


def stage_rank(a):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    F = json.load(open(os.path.join(a.out, "failures.json")))
    E = [json.loads(l) for l in open(os.path.join(a.out, "explore.jsonl"))]
    tries = defaultdict(lambda: defaultdict(list))            # (fi) -> (c, mode) -> list of outcomes in sample order
    for e in sorted(E, key=lambda e: e["s"]):
        tries[e["fi"]][(e["c"], e["mode"])].append(e)
    # hidden-state risk per (id, kind, j, t) from the GSM8K monitor run (optional)
    risk = {}
    if a.mathmon and os.path.exists(os.path.join(a.mathmon, "states.npz")):
        ex = [json.loads(l) for l in open(os.path.join(a.mathmon, "examples.jsonl"))]
        Z = np.load(os.path.join(a.mathmon, "states.npz"))
        L = sorted(Z.files, key=lambda s: int(s[1:]))[len(Z.files) // 2]           # middle layer: fixed, not tuned on test
        X = Z[L].astype(np.float32); y = np.array([e["y_next"] for e in ex]); tr = np.array([e["id"] % 2 == 0 for e in ex])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
        sc = clf.decision_function((X - mu) / sd)
        for e, v in zip(ex, sc):
            risk[(e["id"], e["kind"], e["j"], e["t"])] = (float(v), e["ent"], e["minlp"])
        log("risk features from", a.mathmon, "layer", L, "n", len(risk))
    WHY = ["arithmetic", "grounding", "order", "unparsable", "no_answer"]

    def feats(fi, c, use_state=True):
        x = F[fi]; f = x["f"]
        lines = ledger_lines(x["text"]); anc = ancestors(lines, f) if f < len(lines) else set(range(len(lines)))
        par = set()
        if f < len(lines):
            kidx = {l["k"]: i for i, l in enumerate(lines)}
            par = {kidx[r] for r in lines[f]["refs"] if r in kidx and kidx[r] < f}
        nchild = sum(1 for l in lines if c < len(lines) and lines[c]["k"] in l["refs"])
        v = [f - c, (f - c) / max(1, f), float(c == f), float(c == 0), float(c in anc), float(c in par), nchild]
        v += [float(x["why"] == w) for w in WHY]
        if use_state:
            r = risk.get((x["id"], x["kind"], x["j"], c)); r0 = risk.get((x["id"], x["kind"], x["j"], c - 1))
            v += [r[0] if r else 0.0, (r[0] - r0[0]) if (r and r0) else 0.0, r[1] if r else 0.0, r[2] if r else 0.0, float(r is None)]
        return v

    def fixrate(fi, c, mode="plain"):
        t = tries[fi].get((c, mode), [])
        return float(np.mean([e["passed"] and e["correct"] for e in t])) if t else 0.0

    tr_f = [fi for fi in range(len(F)) if F[fi]["id"] % 2 == 0 and tries[fi]]
    te_f = [fi for fi in range(len(F)) if F[fi]["id"] % 2 == 1 and tries[fi]]
    models = {}
    for name, us in (("learned", True), ("learned_text_only", False)):
        Xtr, ytr, wtr = [], [], []
        for fi in tr_f:
            for c in range(F[fi]["f"] + 1):
                for e in tries[fi].get((c, "plain"), []):
                    Xtr.append(feats(fi, c, us)); ytr.append(int(e["passed"] and e["correct"]))
        Xtr = np.array(Xtr); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(max_iter=3000).fit((Xtr - mu) / sd, ytr) if len(set(ytr)) == 2 else None
        models[name] = (clf, mu, sd, us)
    rng = np.random.default_rng(0)

    def order(fi, pol):
        f = F[fi]["f"]; cands = list(range(f + 1))
        if pol == "restart":
            return [0]
        if pol == "fail_line":
            return [f]
        if pol == "random":
            return list(rng.permutation(cands))
        if pol == "ancestors_risk":
            lines = ledger_lines(F[fi]["text"]); anc = sorted(ancestors(lines, f)) if f < len(lines) else []
            rk = lambda c: -(risk.get((F[fi]["id"], F[fi]["kind"], F[fi]["j"], c), (0,))[0])
            return sorted(anc, key=rk) + [f] + [0]
        if pol.startswith("learned"):
            clf, mu, sd, us = models["learned_text_only" if pol == "learned_text_only" else "learned"]
            if clf is None:
                return [f]
            p = clf.predict_proba((np.array([feats(fi, c, us) for c in cands]) - mu) / sd)[:, 1]
            return [cands[i] for i in np.argsort(-p)]
        if pol == "oracle":
            return sorted(cands, key=lambda c: -fixrate(fi, c))
        raise ValueError(pol)

    def play(fi, pol, budget):
        """Try candidates in order; a candidate listed once is retried with its next sample when the order is short."""
        mode = "hint" if pol.endswith("_hint") else "plain"
        base = pol[:-5] if pol.endswith("_hint") else pol
        od = order(fi, base); used = defaultdict(int); tok = 0; last = None
        for b in range(budget):
            c = od[b % len(od)]
            t = tries[fi].get((c, mode), [])
            if used[c] >= len(t):
                continue
            e = t[used[c]]; used[c] += 1; tok += e["tokens"]; last = e
            if e["passed"]:
                return e["correct"], True, tok, b + 1
        return (last["correct"] if last else False), False, tok, budget

    summ = dict(n_failures=len(F), n_train=len(tr_f), n_test=len(te_f), policies={})
    pols = ["restart", "fail_line", "random", "ancestors_risk", "learned_text_only", "learned", "learned_hint", "fail_line_hint", "oracle"]
    for B in (1, 2, 3, 4):
        for pol in pols:
            if pol.endswith("_hint") and B > a.mh:
                continue
            res = [play(fi, pol, B) for fi in te_f]
            acc = np.array([r[0] for r in res], float)
            bs = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(1000)]
            summ["policies"].setdefault(pol, {})[f"B{B}"] = dict(acc=float(acc.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                                 verified=float(np.mean([r[1] and r[0] for r in res])),
                                                                 tokens=float(np.mean([r[2] for r in res])), tries=float(np.mean([r[3] for r in res])))
    # paired difference learned vs fixed rules at each budget
    summ["paired"] = {}
    for B in (1, 2, 3):
        L_ = np.array([play(fi, "learned", B)[0] for fi in te_f], float)
        for ref in ("restart", "fail_line", "ancestors_risk", "learned_text_only"):
            R_ = np.array([play(fi, ref, B)[0] for fi in te_f], float)
            d = L_ - R_; bs = [d[idx].mean() for idx in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
            summ["paired"][f"learned_minus_{ref}_B{B}"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    # H1: where is the best line?  H4: are ancestors better than non-ancestors?
    best_is_fail, rel, anc_fix, non_fix = [], [], [], []
    for fi in te_f + tr_f:
        f = F[fi]["f"]; fr = {c: fixrate(fi, c) for c in range(f + 1)}
        if max(fr.values()) == 0:
            continue
        top = max(fr.values()); best = [c for c, v in fr.items() if v == top]
        best_is_fail.append(float(f in best)); rel.append(min(best) / max(1, f))
        lines = ledger_lines(F[fi]["text"]); anc = ancestors(lines, f) if f < len(lines) else set()
        for c, v in fr.items():
            if c == f or c == 0:
                continue
            (anc_fix if c in anc else non_fix).append(v)
    summ["H1_best_line_is_failing_line"] = float(np.mean(best_is_fail)) if best_is_fail else None
    summ["H1_best_line_relative_position_mean"] = float(np.mean(rel)) if rel else None
    summ["H1_n_fixable"] = len(best_is_fail)
    summ["H4_fix_rate_ancestor_lines"] = float(np.mean(anc_fix)) if anc_fix else None
    summ["H4_fix_rate_other_earlier_lines"] = float(np.mean(non_fix)) if non_fix else None
    summ["fix_rate_by_offset"] = {}
    for d in range(0, 6):
        v = [fixrate(fi, F[fi]["f"] - d) for fi in te_f + tr_f if F[fi]["f"] - d >= 0]
        summ["fix_rate_by_offset"][f"f-{d}"] = (float(np.mean(v)) if v else None, len(v))
    summ["fix_rate_hint_vs_plain_same_line"] = dict(
        plain=float(np.mean([fixrate(fi, c) for fi in te_f + tr_f for c in range(F[fi]["f"] + 1) if tries[fi].get((c, "hint"))])),
        hint=float(np.mean([fixrate(fi, c, "hint") for fi in te_f + tr_f for c in range(F[fi]["f"] + 1) if tries[fi].get((c, "hint"))])))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("ROLLBACK", json.dumps(summ)[:3000])
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--math", required=True)
    ap.add_argument("--mathmon", default="")
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--mh", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-fail", type=int, default=600)
    ap.add_argument("--prev", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    {"explore": stage_explore, "rank": stage_rank, "explore2": stage_explore2, "rank2": stage_rank2}[a.stage](a)



# ===================================================================== 2026-10-09 turnaround: explore2 + dynamic portfolio
HINT_RESTART = ("\n\nNote: an earlier attempt at this problem made a mistake at line [{k}] ({why} check failed). "
                "Solve the whole problem again from the start, carefully checking every number.")
HINT_REASON = ("\n\nNote: an earlier attempt went wrong at line [{k}]: the {why} check failed there. "
               "Recompute from line [{k}] on, carefully checking every number.")
WHY_TEXT = {"arithmetic": "arithmetic", "grounding": "number-source", "order": "line-order", "unparsable": "format",
            "no_answer": "final-answer"}


def stage_explore2(a):
    """New arms for every failing ledger: restart WITH a hint naming the failing line and the checker's reason, and
    go-back to the failing line with the reason.  m samples each.  Same failures (same order) as stage explore."""
    from fb_llm import Runner
    from vllm import SamplingParams
    rows = [json.loads(l) for l in open(os.path.join(a.math, "math.jsonl"))]
    F = failures(rows, a.max_fail)
    jobs = []
    for fi, x in enumerate(F):
        n = len(x["starts"]); f = x["f"]; k = f + 1; why = WHY_TEXT.get(x["why"], x["why"])
        pre_f = x["text"][:x["starts"][f]] if f < n else x["text"]
        for s in range(a.m):
            jobs.append((fi, 0, "restart_hint", s, FM.LEDGER.format(q=x["q"]) + HINT_RESTART.format(k=k, why=why), ""))
            jobs.append((fi, f, "reason_hint", s, FM.LEDGER.format(q=x["q"]) + HINT_REASON.format(k=k, why=why), pre_f))
    log("explore2 jobs", len(jobs))
    R = Runner(a.model)
    with open(os.path.join(a.out, "explore2.jsonl"), "w") as out:
        for b in range(0, len(jobs), 1024):
            chunk = jobs[b:b + 1024]
            texts = [R.chat(p, pre) for (_, _, _, _, p, pre) in chunk]
            sps = [SamplingParams(n=1, temperature=a.temp, top_p=0.95, max_tokens=768, seed=5000 + 17 * s + (3 if kd == "reason_hint" else 0))
                   for (_, _, kd, s, _, _) in chunk]
            for (fi, c, kd, s, _, pre), o in zip(chunk, R.llm.generate(texts, sps, use_tqdm=False)):
                x = F[fi]; full = pre + o.outputs[0].text
                f2 = FM.check_ledger(x["q"], full)[1]; ans = FM.parse_answer(full)
                out.write(json.dumps(dict(fi=fi, id=x["id"], f=x["f"], why=x["why"], c=c, mode=kd, s=s, passed=f2 is None,
                                          correct=bool(FM.correct(ans, x["gold"])), ans=ans, tokens=len(o.outputs[0].token_ids))) + "\n")
            log("explore2 batch", b // 1024 + 1, "of", (len(jobs) + 1023) // 1024)
    stage_rank2(a)


def stage_rank2(a):
    """Dynamic portfolio.  Arms: restart, restart_hint, fail_line (plain), fail_hint (generic hint), reason_hint,
    back_k (best fixed offset chosen on train).  For each failure the policy orders the arms by a classifier's
    predicted success P(pass and correct | failure features, arm), fitted on even ids, and tries them in that order;
    the first ledger that passes the checker is accepted, otherwise the majority answer of the tries.
    Compared at equal number of tries with every single arm and with the arm that is best on the train half."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    base = getattr(a, "prev", "") or a.out                 # the first rollback run (failures + explore) of this model
    F = json.load(open(os.path.join(base, "failures.json")))
    E = [json.loads(l) for l in open(os.path.join(base, "explore.jsonl"))]
    E2 = [json.loads(l) for l in open(os.path.join(a.out, "explore2.jsonl"))] if os.path.exists(os.path.join(a.out, "explore2.jsonl")) else []
    T = defaultdict(lambda: defaultdict(list))
    for e in sorted(E + E2, key=lambda e: e["s"]):
        fi, f = e["fi"], F[e["fi"]]["f"]
        if e["mode"] == "plain" and e["c"] == 0:
            T[fi]["restart"].append(e)
        if e["mode"] == "plain" and e["c"] == f:
            T[fi]["fail_line"].append(e)
        if e["mode"] == "hint" and e["c"] == f:
            T[fi]["fail_hint"].append(e)
        if e["mode"] in ("restart_hint", "reason_hint"):
            T[fi][e["mode"]].append(e)
        if e["mode"] == "plain" and 0 < e["c"] < f:
            T[fi][f"back{min(f - e['c'], 3)}"].append(e)
    tr = [fi for fi in range(len(F)) if F[fi]["id"] % 2 == 0 and T[fi]]
    te = [fi for fi in range(len(F)) if F[fi]["id"] % 2 == 1 and T[fi]]
    arms = sorted({k for fi in tr for k in T[fi]})
    WHY = ["arithmetic", "grounding", "order", "unparsable", "no_answer"]

    def fx(fi, arm):
        x = F[fi]; n = max(1, len(x["starts"]))
        base = [x["f"], x["f"] / n, n] + [float(x["why"] == w) for w in WHY]
        return base + [float(arm == r) for r in arms] + [b * float(arm == r) for r in arms for b in base[:3]]
    X, y = [], []
    for fi in tr:
        for arm, lst in T[fi].items():
            for e in lst:
                X.append(fx(fi, arm)); y.append(int(e["passed"] and e["correct"]))
    X = np.array(X, float); mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(max_iter=4000, C=0.5).fit((X - mu) / sd, y)
    rate = lambda fis, arm: float(np.mean([e["passed"] and e["correct"] for fi in fis for e in T[fi].get(arm, [])] or [0]))
    best_train_arm = max(arms, key=lambda r: rate(tr, r))

    def play(fi, order, B):
        used = defaultdict(int); tok = 0; tried = []
        for b in range(B):
            arm = order[b % len(order)]
            lst = T[fi].get(arm, [])
            if used[arm] >= len(lst):
                continue
            e = lst[used[arm]]; used[arm] += 1; tok += e["tokens"]; tried.append(e)
            if e["passed"]:
                return e["correct"], tok
        if not tried:
            return False, tok
        votes = Counter(round(e["ans"], 4) for e in tried if e["ans"] is not None)
        if not votes:
            return False, tok
        top = votes.most_common(1)[0][0]
        return any(e["correct"] for e in tried if e["ans"] is not None and round(e["ans"], 4) == top), tok

    def dyn_order(fi):
        av = [r for r in arms if T[fi].get(r)]
        p = clf.predict_proba((np.array([fx(fi, r) for r in av]) - mu) / sd)[:, 1]
        return [av[i] for i in np.argsort(-p)]
    rng = np.random.default_rng(0)
    summ = dict(n_test=len(te), arms=arms, best_train_arm=best_train_arm, single_arm_rate_test={r: rate(te, r) for r in arms}, policies={}, paired={})
    pols = {f"only_{r}": (lambda fi, r=r: [r]) for r in arms}
    pols["best_train_arm"] = lambda fi: [best_train_arm]
    pols["dynamic_portfolio"] = dyn_order
    for B in (1, 2, 3, 4):
        res = {}
        for name, od in pols.items():
            res[name] = [play(fi, od(fi), B) for fi in te]
            acc = np.array([r[0] for r in res[name]], float)
            bs = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(1000)]
            summ["policies"].setdefault(name, {})[f"B{B}"] = dict(acc=float(acc.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                                  tokens=float(np.mean([r[1] for r in res[name]])))
        for ref in ("only_restart", "best_train_arm"):
            d = np.array([r[0] for r in res["dynamic_portfolio"]], float) - np.array([r[0] for r in res[ref]], float)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            summ["paired"][f"dynamic_minus_{ref}_B{B}"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        if "only_restart_hint" in res:
            d = np.array([r[0] for r in res["only_restart_hint"]], float) - np.array([r[0] for r in res["only_restart"]], float)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            summ["paired"][f"restart_hint_minus_restart_B{B}"] = dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    json.dump(summ, open(os.path.join(a.out, "summary2.json"), "w"), indent=1)
    log("RANK2", json.dumps(summ)[:3000])
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
