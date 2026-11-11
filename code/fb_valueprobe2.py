"""Supervisor's probabilistic rollback with probabilities read from the hidden state (value probe), 2026-10-11.

p_c = P(Y right | X1..X_c) for a failing ledger, where going back to candidate c keeps lines 1..c and rewrites the rest.
Training labels (exhaustive rollback runs): F(c) = share of the 4 plain rewrites from c that pass the checker AND are
correct.  Features: the hidden state at the end of the last kept line (from the GSM8K monitor run, mathmon states),
plus the relative position of c.  c = 0 (restart) has no kept line; its p is the mean restart fix rate on train.
A ridge regression (alpha and layer chosen by 3-fold CV on train problems) predicts p_c.  Train = even problem ids,
test = odd.  Policies on test, all with the SAME budget of 4 rewrites per failure (no estimation rewrites needed):
  restart          : 4 rewrites from the start
  value_argmax     : go back to argmax_c p_hat(c)
  value_drop       : reverse order, go back to just before the largest predicted drop p_hat(c-1) - p_hat(c)
  oracle_argmax    : argmax of the true F(c) (upper bound)
Final answer at the chosen c: the first rewrite that passes the checker, else the majority answer."""
import json, os, sys
from collections import Counter, defaultdict
import numpy as np

R = "/workspace/faithboost/runs/"


def final(tries):
    for e in tries:
        if e["passed"]:
            return float(e["correct"])
    v = Counter(round(e["ans"], 4) for e in tries if e["ans"] is not None)
    if not v:
        return 0.0
    top = v.most_common(1)[0][0]
    return float(any(e["correct"] for e in tries if e["ans"] is not None and round(e["ans"], 4) == top))


def run(t, train_suffix="__train", train_mon_suffix="__gsmtrain"):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from scipy.stats import spearmanr
    def part(roll, mon):
        F = json.load(open(R + f"{roll}/failures.json"))
        T = defaultdict(lambda: defaultdict(list))
        for l in open(R + f"{roll}/explore.jsonl"):
            e = json.loads(l)
            if e["mode"] == "plain":
                T[e["fi"]][e["c"]].append(e)
        ex = [json.loads(l) for l in open(R + f"{mon}/examples.jsonl")]
        Z = np.load(R + f"{mon}/states.npz")
        key = {(e["id"], e["kind"], e["j"], e["t"]): i for i, e in enumerate(ex)}
        rows = []
        for fi, x in enumerate(F):
            for c, lst in T[fi].items():
                if c == 0 or not lst:
                    continue
                i = key.get((x["id"], x["kind"], x["j"], c - 1))
                if i is not None:
                    rows.append((fi, c, i, float(np.mean([e["passed"] and e["correct"] for e in lst])), x["id"]))
        return F, T, Z, rows
    Ftr, Ttr, Ztr, tr = part(f"rollback__{t}{train_suffix}", f"mathmon__{t}{train_mon_suffix}")
    F, T, Z, te = part(f"rollback__{t}", f"mathmon__{t}")
    layers = sorted(set(Ztr.files) & set(Z.files), key=lambda s: int(s[1:]))
    if len(tr) < 200:
        return {"error": f"too few train rows ({len(tr)})"}
    def feats(L, rs, ZZ=None, FF=None):
        ZZ = Z if ZZ is None else ZZ; FF = F if FF is None else FF
        X = ZZ[L][[r[2] for r in rs]].astype(np.float32)
        pos = np.array([[r[1] / max(1, FF[r[0]]["f"])] for r in rs], np.float32)
        return np.hstack([X, pos])
    ytr = np.array([r[3] for r in tr]); gtr = np.array([r[4] for r in tr])
    best = None
    for L in layers:
        Xtr = feats(L, tr, Ztr, Ftr); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xs = (Xtr - mu) / sd
        for a in (10.0, 100.0, 1000.0, 10000.0):
            sc = []
            for a_i, b_i in GroupKFold(3).split(Xs, ytr, gtr):
                m = Ridge(alpha=a).fit(Xs[a_i], ytr[a_i]); p = m.predict(Xs[b_i])
                sc.append(spearmanr(p, ytr[b_i]).correlation)
            s = float(np.nanmean(sc))
            if best is None or s > best[0]:
                best = (s, L, a)
    _, L, a = best
    Xtr = feats(L, tr, Ztr, Ftr); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    model = Ridge(alpha=a).fit((Xtr - mu) / sd, ytr)
    p_restart = float(np.mean([np.mean([e["passed"] and e["correct"] for e in Ttr[fi][0]]) for fi in {r[0] for r in tr} if Ttr[fi].get(0)]))
    pred = {}
    Xte = feats(L, te); pte = model.predict((Xte - mu) / sd)
    for r, p in zip(te, pte):
        pred[(r[0], r[1])] = float(p)
    rho = float(spearmanr(pte, [r[3] for r in te]).correlation)
    test_fis = sorted({r[0] for r in te})
    res = defaultdict(list); picked_best = []
    for fi in test_fis:
        cands = sorted(c for c in T[fi] if T[fi][c] and (c == 0 or (fi, c) in pred))
        if 0 not in cands or len(cands) < 2:
            continue
        ph = {c: (p_restart if c == 0 else pred[(fi, c)]) for c in cands}
        true = {c: np.mean([e["passed"] and e["correct"] for e in T[fi][c]]) for c in cands}
        c_arg = max(cands, key=lambda c: ph[c])
        rev = sorted(cands, reverse=True)
        drops = [(ph[rev[i + 1]] - ph[rev[i]], rev[i + 1]) for i in range(len(rev) - 1)]
        c_drop = max(drops)[1] if drops and max(drops)[0] > 0 else 0
        c_or = max(cands, key=lambda c: true[c])
        res["restart"].append(final(T[fi][0][:4])); res["value_argmax"].append(final(T[fi][c_arg][:4]))
        res["value_drop"].append(final(T[fi][c_drop][:4])); res["oracle_argmax"].append(final(T[fi][c_or][:4]))
        picked_best.append(float(true[c_arg] >= max(true.values()) - 1e-9))
    rng = np.random.default_rng(0); out = dict(layer=L, alpha=a, cv_spearman=best[0], test_spearman=rho, n_rows_train=len(tr),
                                               n_test_failures=len(res["restart"]), picked_best_share=float(np.mean(picked_best)))
    base = np.array(res["restart"])
    for k in ("restart", "value_argmax", "value_drop", "oracle_argmax"):
        v = np.array(res[k]); d = v - base; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(3000)]
        out[k] = dict(acc=float(v.mean()), diff_vs_restart=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    return out


if __name__ == "__main__":
    allres = {}
    for t in sys.argv[1:] or ["Mistral-7B-Instruct-v0.3", "Qwen3-4B"]:
        try:
            allres[t] = run(t)
        except Exception as e:
            allres[t] = {"error": repr(e)[:300]}
        print(t, json.dumps(allres[t]), flush=True)
    os.makedirs(R + "valueprobe2", exist_ok=True)
    json.dump(allres, open(R + "valueprobe2/summary.json", "w"), indent=1)
    print("DONE", flush=True)
