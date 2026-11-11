"""Supervisor's probabilistic rollback (2026-10-11): where to go back when the answer at Y is wrong.

For a failing ledger with lines X1..Xf (Y = the failing point), going back to candidate c keeps X1..X_{c} and rewrites
the rest.  The supervisor's quantity is
    p_c = P(Y right | X1, ..., X_c)        estimated by rewriting from c a few times
computed in REVERSE order (c = f, f-1, ..., 0; c = 0 keeps nothing = restart).  At test time "right" cannot use the
gold answer, so p_c is estimated with the free checker: the share of rewrites from c whose ledger passes every check.

Data: the exhaustive rollback runs (rollback__<model>/explore.jsonl: 4 plain rewrites from every candidate line,
plus failures.json).  Every policy is replayed on the same rewrites.  Settings are chosen on even problem ids and
reported on odd ids.  Cost is counted in generations (rewrites), and every policy is compared with restart at the
SAME number of generations.

Policies
  restart@G        : G rewrites from the start, accept the first that passes the checker (else majority)
  prob_argmax      : estimate p_c for every c with s rewrites each (checker signal), go to argmax_c p_c, then use
                     the remaining rewrites at that c (accept first passing, else majority)
  prob_drop        : same estimates; walk in reverse order and go back to just before the largest drop
                     p_{c-1} - p_c  (the step where the reasoning breaks), then final rewrites there
  prob_first_ok    : reverse order; stop at the first c whose estimated p_c >= tau (tau chosen on train)
  oracle_argmax    : argmax of the true fix rate (uses gold; upper bound)
"""
import glob, json, os, sys
from collections import Counter, defaultdict
import numpy as np

S_EST = 1          # rewrites per candidate used to estimate p_c (the rest are used for the final answer)


def load(d):
    F = json.load(open(os.path.join(d, "failures.json")))
    T = defaultdict(lambda: defaultdict(list))
    for l in open(os.path.join(d, "explore.jsonl")):
        e = json.loads(l)
        if e["mode"] == "plain":
            T[e["fi"]][e["c"]].append(e)
    for fi in T:
        for c in T[fi]:
            T[fi][c].sort(key=lambda e: e["s"])
    return F, T


def final(tries):
    """accept the first rewrite that passes the checker, else the majority answer of the tries"""
    for e in tries:
        if e["passed"]:
            return e["correct"]
    v = Counter(round(e["ans"], 4) for e in tries if e["ans"] is not None)
    if not v:
        return False
    top = v.most_common(1)[0][0]
    return any(e["correct"] for e in tries if e["ans"] is not None and round(e["ans"], 4) == top)


def policy(F, T, fi, name, tau=0.5):
    f = F[fi]["f"]; cands = [c for c in range(f, -1, -1) if T[fi].get(c)]       # reverse order
    if not cands:
        return None, 0
    est = {c: np.mean([e["passed"] for e in T[fi][c][:S_EST]]) for c in cands}
    gens_est = S_EST * len(cands)
    if name == "prob_argmax":
        c = max(cands, key=lambda c: (est[c], c))
    elif name == "prob_drop":
        drops = [(est[cands[i + 1]] - est[cands[i]], cands[i + 1]) for i in range(len(cands) - 1)]   # earlier minus later
        c = max(drops)[1] if drops and max(drops)[0] > 0 else cands[-1]
    elif name == "prob_first_ok":
        c = next((c for c in cands if est[c] >= tau), cands[-1])
    elif name == "oracle_argmax":
        c = max(cands, key=lambda c: np.mean([e["passed"] and e["correct"] for e in T[fi][c]]))
        return final(T[fi][c]), len(T[fi][c])
    rest = T[fi][c][S_EST:] or T[fi][c]
    return final(rest), gens_est + len(rest)


def restart(T, fi, G):
    tries = T[fi].get(0, [])[:max(1, G)]
    return (final(tries) if tries else False), len(tries)


def run_model(d):
    F, T = load(d)
    fis = [fi for fi in range(len(F)) if T[fi]]
    tr = [fi for fi in fis if F[fi]["id"] % 2 == 0]; te = [fi for fi in fis if F[fi]["id"] % 2 == 1]
    # tau for prob_first_ok chosen on train
    taus = [0.25, 0.5, 0.75, 1.0]
    tau = max(taus, key=lambda t: np.mean([policy(F, T, fi, "prob_first_ok", t)[0] or 0 for fi in tr]))
    rng = np.random.default_rng(0); out = {"n_test": len(te), "tau": tau}
    for name in ("prob_argmax", "prob_drop", "prob_first_ok", "oracle_argmax"):
        res = [policy(F, T, fi, name, tau) for fi in te]
        acc = np.array([float(r[0] or 0) for r in res]); gens = np.array([r[1] for r in res])
        # restart with the SAME number of generations per failure (capped by the 4 restart rewrites available)
        rs = np.array([float(restart(T, fi, int(g))[0]) for fi, g in zip(te, gens)])
        d_ = acc - rs; bs = [d_[rng.integers(0, len(d_), len(d_))].mean() for _ in range(3000)]
        out[name] = dict(acc=float(acc.mean()), restart_same_gens=float(rs.mean()), gens=float(gens.mean()),
                         diff=float(d_.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    out["restart_1"] = float(np.mean([restart(T, fi, 1)[0] for fi in te]))
    out["restart_4"] = float(np.mean([restart(T, fi, 4)[0] for fi in te]))
    return out


if __name__ == "__main__":
    roots = sys.argv[1:]
    res = {}
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "rollback__*"))):
            name = os.path.basename(d)[10:]
            if name in res or not os.path.exists(os.path.join(d, "explore.jsonl")):
                continue
            res[name] = run_model(d)
            r = res[name]
            print(f"{name:28s} n={r['n_test']:3d} tau={r['tau']}")
            for k in ("prob_argmax", "prob_drop", "prob_first_ok", "oracle_argmax"):
                x = r[k]
                print(f"   {k:14s} acc {x['acc']:.3f} | restart same gens {x['restart_same_gens']:.3f} | gens {x['gens']:.1f} | diff {x['diff']:+.3f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}]")
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes", "probroll_results.json"), "w"), indent=1)
