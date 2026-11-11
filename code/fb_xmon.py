"""xmon: fair second methods for the weak early-warning monitor results (TURNAROUND_PLAN items B4/N5, B7, B1, B2).
CPU only.  Every setting is chosen on the TRAIN side (group CV over problems / inner leave-one-family-out);
the test side is scored once.  Bootstrap 95% CIs resample test problems (task_id or GSM8K id).

  b4  stronger probes (synthetic test_in + GSM8K): (d) layer x C by group CV, (a) concatenated layers,
      (b) small MLP (early stopping, grid chosen by group CV), (c) probe + confidence features (stacking on
      out-of-fold probe scores).  'selected' = the one with the best train-CV AUROC.  Paired vs the saved best probe
      (mboot fixed probe; its layer was picked on test) and vs the confidence combo.
  b7  false alarms: out-of-fold train scores, persistence rule r = 1,2,3, threshold so that 10% of CLEAN train CoTs warn.
  b1  few-label GSM8K adaptation of the synthetic monitor (k = 0, 25, 50, 100, 200 train problems, 5 draws).
  b2  leave-one-family-out with per-family centring/standardisation, inner-LOFO layer/C/rank choice.

usage: python fb_xmon.py --model <tag> [--parts b4,b7,b1,b2] [--workers 7]
"""
import argparse, json, os, pickle, sys, time
from collections import defaultdict
from multiprocessing import get_context

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
P = os.path.dirname(HERE)
RUNS = os.path.join(P, "runs")
import numpy as np
import warnings
warnings.filterwarnings("ignore")

CS = (0.001, 0.01, 0.1)
NBOOT = 1000
G = {}          # global arrays shared with forked workers
_VER = [0]


def gset(clear=False, **kw):
    """Every change of G bumps a version so the lazy pool re-forks its workers with the new arrays."""
    if clear:
        G.clear()
    G.update(kw); _VER[0] += 1


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def R(n):
    return os.path.join(RUNS, n)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else None


# ------------------------------------------------------------------ workers
def _feat(fname, idx):
    if fname == "cat":
        return np.hstack([G["X"][l][idx] for l in G["layers"]])
    if fname == "F":
        return G["F"][idx]
    if fname.startswith("L"):
        return G["X"][int(fname[1:])][idx]
    if fname.startswith("V"):                     # per-family standardised view (b2)
        return G["V"][int(fname[1:])][idx]
    if fname.startswith("C"):                     # per-family centred view (b2)
        return G["Cn"][int(fname[1:])][idx]
    if fname == "Fv":
        return G["Fv"][idx]
    raise KeyError(fname)


def _std(A, Bs):
    mu, sd = A.mean(0), A.std(0) + 1e-6
    return (A - mu) / sd, [(B - mu) / sd for B in Bs]


def job(spec):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    kind = spec["kind"]
    tr, tes = spec["tr"], spec["tes"]
    y = G[spec.get("y", "y")][tr]
    if kind in ("lr", "mlp", "pca_lr"):
        A, Bs = _std(_feat(spec["f"], tr), [_feat(spec["f"], t) for t in tes])
        if kind == "pca_lr":
            from sklearn.decomposition import PCA
            pca = PCA(n_components=min(spec["k"], A.shape[0] - 1, A.shape[1]), random_state=0).fit(A)
            A, Bs = pca.transform(A), [pca.transform(B) for B in Bs]
            A, Bs = _std(A, Bs)
        if kind == "mlp":
            outs = []
            for seed in spec.get("seeds", (0,)):
                m = MLPClassifier(hidden_layer_sizes=spec["h"], alpha=spec["alpha"], early_stopping=True, validation_fraction=0.15,
                                  n_iter_no_change=10, max_iter=200, random_state=seed).fit(A, y)
                outs.append([m.predict_proba(B)[:, 1] for B in Bs])
            return [np.mean([o[i] for o in outs], 0) for i in range(len(Bs))]
        clf = LogisticRegression(C=spec["C"], max_iter=3000, class_weight="balanced").fit(A, y)
        return [clf.decision_function(B) for B in Bs]
    if kind == "prior_l2":
        # L2 toward the synthetic direction: features [c*s, X]; the large scale c makes the weight on the synthetic score
        # almost unpenalised, so the fit is  w = a*w_syn + delta  with ||delta||^2 penalised (an L2 prior centred on a*w_syn)
        Xg = G["Xg"]; s = G["s"]; c = 30.0
        mk = lambda I: np.hstack([c * s[I][:, None], Xg[I]])
        clf = LogisticRegression(C=spec["C"], max_iter=3000, class_weight="balanced").fit(mk(tr), y)
        return [clf.decision_function(mk(t)) for t in tes]
    if kind == "scratch_g":                       # probe on globally (label-free) standardised GSM8K states
        clf = LogisticRegression(C=spec["C"], max_iter=3000, class_weight="balanced").fit(G["Xg"][tr], y)
        return [clf.decision_function(G["Xg"][t]) for t in tes]
    if kind == "small_lr":                        # low-dimensional features given as a G key, C=1
        Fm = G[spec["f"]]
        A, Bs = _std(Fm[tr], [Fm[t] for t in tes])
        clf = LogisticRegression(C=spec.get("C", 1.0), max_iter=3000, class_weight="balanced").fit(A, y)
        return [clf.decision_function(B) for B in Bs]
    raise KeyError(kind)


def run_jobs(pool, specs):
    return pool.map(job, specs, chunksize=1)


# ------------------------------------------------------------------ helpers
def group_folds(groups, n=3):
    """Deterministic group folds: unique groups sorted, assigned round-robin."""
    u = sorted(set(groups))
    f = {g: i % n for i, g in enumerate(u)}
    a = np.array([f[g] for g in groups])
    return [(np.where(a != k)[0], np.where(a == k)[0]) for k in range(n)]


def boot_ci(y, groups, scores, refs, n_boot=NBOOT, seed=0):
    """scores: name -> test score array; refs: names to pair against.  Resamples groups."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    byg = defaultdict(list)
    for i, g in enumerate(groups):
        byg[g].append(i)
    gids = list(byg); rng = np.random.default_rng(seed)
    A = defaultdict(list); D = defaultdict(list)
    for _ in range(n_boot):
        idx = np.concatenate([byg[gids[j]] for j in rng.integers(0, len(gids), len(gids))])
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        a = {k: roc_auc_score(yy, s[idx]) for k, s in scores.items()}
        for k, v in a.items():
            A[k].append(v)
            for r in refs:
                if r in a and r != k:
                    D[(k, r)].append(v - a[r])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {}
    for k, s in scores.items():
        out[k] = dict(auc=auc(y, s), ci=ci(A[k]))
        for r in refs:
            if (k, r) in D:
                d = np.array(D[(k, r)])
                out[k][f"minus_{r}"] = dict(mean=float(d.mean()), ci=ci(d), excl0=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0))
    return out


# ------------------------------------------------------------------ data
def load_synth(tag):
    import fb_monitor as M
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in M.jload(R(f"mgen__{tag}/cots.jsonl"))}
    srows = M.jload(R(f"mstates__{tag}/state_rows.jsonl"))
    rows = [cots[(s["task_id"], s["kind"], s["j"])] for s in srows]
    Z = np.load(R(f"mstates__{tag}/states.npz"))
    ex = M._examples(rows, Z["meta"], None)
    layers = [int(l) for l in Z["layers"]]
    xi = np.array([e["xi"] for e in ex])
    X = {l: Z[f"L{l}"][xi].astype(np.float32) for l in layers}       # rows aligned with ex
    F = np.array([[e["ent"], e["minlp"], e["posfrac"]] for e in ex], dtype=np.float32)
    return ex, X, F, layers


def load_math(tag):
    ex = [json.loads(l) for l in open(R(f"mathmon__{tag}/examples.jsonl"))]
    Z = np.load(R(f"mathmon__{tag}/states.npz"))
    layers = sorted(int(k[1:]) for k in Z.files)
    X = {l: Z[f"L{l}"].astype(np.float32) for l in layers}
    assert len(ex) == len(X[layers[0]])
    F = np.array([[e["ent"], e["minlp"], e["posfrac"]] for e in ex], dtype=np.float32)
    for e in ex:
        e["task_id"] = e["id"]; e["cot"] = (e["id"], e["kind"], e["j"]); e["split"] = "train" if e["id"] % 2 == 0 else "test"
    return ex, X, F, layers


# ------------------------------------------------------------------ B4 stronger probes
def b4_one(pool, ex, tr, te, layers, target, ref_specs, tag):
    """tr/te: index arrays into ex (and G arrays). ref_specs: name -> (feature, C) for existing reference probes."""
    y = np.array([e[target] for e in ex]); gset(y=y)
    gtr = [ex[i]["task_id"] for i in tr]
    folds = [(tr[a], tr[b]) for a, b in group_folds(gtr, 3)]
    cvauc = lambda scores_per_fold: float(np.mean([auc(y[b], s) for (a, b), s in zip(folds, scores_per_fold) if auc(y[b], s) is not None]))
    res = {"cv": {}}
    # (d) layer x C by group CV ;  (a) concat x C
    specs, keys = [], []
    for l in layers:
        for C in CS:
            for a, b in folds:
                specs.append(dict(kind="lr", f=f"L{l}", tr=a, tes=[b], C=C)); keys.append(("L", l, C))
    for C in CS:
        for a, b in folds:
            specs.append(dict(kind="lr", f="cat", tr=a, tes=[b], C=C)); keys.append(("cat", 0, C))
    outs = run_jobs(pool, specs)
    per = defaultdict(list)
    for k, o in zip(keys, outs):
        per[k].append(o[0])
    cv = {k: cvauc(v) for k, v in per.items()}
    bestL = max((k for k in cv if k[0] == "L"), key=lambda k: cv[k])
    bestCat = max((k for k in cv if k[0] == "cat"), key=lambda k: cv[k])
    res["cv"]["layer_C_grid"] = {f"L{k[1]}|C{k[2]}": v for k, v in cv.items() if k[0] == "L"}
    res["cv"]["cat_C_grid"] = {f"C{k[2]}": v for k, v in cv.items() if k[0] == "cat"}
    oof = np.zeros(len(y), dtype=np.float64)
    for (a, b), s in zip(folds, per[bestL]):
        oof[b] = s
    # (b) MLP grid on the chosen layer
    specs, keys = [], []
    for h in ((64,), (256,)):
        for al in (0.01, 1.0, 10.0):
            for a, b in folds:
                specs.append(dict(kind="mlp", f=f"L{bestL[1]}", tr=a, tes=[b], h=h, alpha=al)); keys.append((h, al))
    outs = run_jobs(pool, specs)
    perm = defaultdict(list)
    for k, o in zip(keys, outs):
        perm[k].append(o[0])
    cvm = {k: cvauc(v) for k, v in perm.items()}
    bestM = max(cvm, key=lambda k: cvm[k])
    res["cv"]["mlp_grid"] = {f"h{k[0][0]}|a{k[1]}": v for k, v in cvm.items()}
    # (c) stacking: [oof probe score, ent, minlp, posfrac] -> LR (2nd-level CV on the same folds)
    gset(STK=np.hstack([oof[:, None], G["F"]]).astype(np.float64))
    outs = run_jobs(pool, [dict(kind="small_lr", f="STK", tr=a, tes=[b]) for a, b in folds])
    cv_stack = cvauc([o[0] for o in outs])
    outs = run_jobs(pool, [dict(kind="small_lr", f="F", tr=a, tes=[b]) for a, b in folds])
    cv_combo = cvauc([o[0] for o in outs])
    # final fits on full train, score test once
    finals = [dict(kind="lr", f=f"L{bestL[1]}", tr=tr, tes=[te], C=bestL[2]),
              dict(kind="lr", f="cat", tr=tr, tes=[te], C=bestCat[2]),
              dict(kind="mlp", f=f"L{bestL[1]}", tr=tr, tes=[te], h=bestM[0], alpha=bestM[1], seeds=(0, 1, 2)),
              dict(kind="small_lr", f="F", tr=tr, tes=[te])]
    for name, (f, C) in ref_specs.items():
        finals.append(dict(kind="lr", f=f, tr=tr, tes=[te], C=C))
    outs = run_jobs(pool, finals)
    sc = {"d_layerCV": outs[0][0], "a_concat": outs[1][0], "b_mlp": outs[2][0], "combo": outs[3][0]}
    for (name, _), o in zip(ref_specs.items(), outs[4:]):
        sc[name] = o[0]
    # stacking test: probe (full train) score + F, stacker trained on oof
    Ftr = np.hstack([oof[tr][:, None], G["F"][tr]]); Fte = np.hstack([sc["d_layerCV"][:, None], G["F"][te]])
    from sklearn.linear_model import LogisticRegression
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    stk = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit((Ftr - mu) / sd, y[tr])
    sc["c_probe_plus_conf"] = stk.decision_function((Fte - mu) / sd)
    cvsel = {"d_layerCV": cv[bestL], "a_concat": cv[bestCat], "b_mlp": cvm[bestM], "c_probe_plus_conf": cv_stack}
    sel = max(cvsel, key=lambda k: cvsel[k])
    sc["selected"] = sc[sel]
    res["chosen"] = dict(layer=bestL[1], C=bestL[2], concat_C=bestCat[2], mlp=dict(h=bestM[0], alpha=bestM[1]),
                         cv_auc=cvsel, cv_auc_combo=cv_combo, selected=sel,
                         stacker_coef=dict(zip(["probe", "ent", "minlp", "posfrac"], stk.coef_[0].round(4).tolist())))
    refs = ["combo"] + list(ref_specs)
    res["test"] = boot_ci(y[te], [ex[i]["task_id"] for i in te], sc, refs)
    res["n_test"] = int(len(te)); res["pos_rate_test"] = float(y[te].mean()); res["n_train"] = int(len(tr))
    log(tag, target, "B4 chosen", json.dumps(res["chosen"]))
    log(tag, target, "B4 test", json.dumps({k: (round(v["auc"], 3), v.get("minus_combo", {}).get("ci")) for k, v in res["test"].items()}))
    return res, oof, sc


def part_b4_b7(tag, pool, out, parts):
    import fb_monitor as M
    res = {}
    mon = pickle.load(open(R(f"mmon__{tag}/monitor.pkl"), "rb"))
    bsum = json.load(open(R(f"mboot__{tag}/summary.json")))
    # ---------------- synthetic
    ex, X, F, layers = load_synth(tag)
    gset(clear=True, X=X, F=F, layers=layers)
    tr = np.array([i for i, e in enumerate(ex) if e["split"] == "train"])
    te = np.array([i for i, e in enumerate(ex) if e["split"] == "test" and e["family"] in M.MON_TRAIN])
    tec = np.array([i for i, e in enumerate(ex) if e["split"] == "test" and e["family"] == "circuit_value"])
    res["synthetic"] = {}
    oof_next = None
    if "b4" in parts:
        for target in ("y_next", "y_final"):
            fx = bsum[target]["test_in"]["fixed_probe"]
            refs = {"saved_best_probe": (f"L{int(fx[0])}", float(fx[1])), "mmon_probe": (f"L{int(mon['layer'])}", 0.01)}
            r, oof, sc = b4_one(pool, ex, tr, te, layers, target, refs, tag + "/synth")
            r["saved_boot"] = {k: bsum[target]["test_in"][k] for k in ("probe", "combo", "probe_minus_combo", "fixed_probe")}
            res["synthetic"][target] = r
            json.dump(res, open(os.path.join(out, "part_b4.json"), "w"), indent=1, default=str)
    if "b7" in parts:
        res["b7_synthetic"] = b7(tag, pool, ex, tr, {"test_in": te, "test_ood_circuit": tec}, mon)
        json.dump(res, open(os.path.join(out, "part_b4.json"), "w"), indent=1, default=str)
    # ---------------- GSM8K
    if not os.path.exists(R(f"mathmon__{tag}/states.npz")):
        res["gsm8k"] = "no mathmon states for this model"
        return res
    msum = json.load(open(R(f"mathmon__{tag}/summary.json")))
    ex, X, F, layers = load_math(tag)
    gset(clear=True, X=X, F=F, layers=layers)
    tr = np.array([i for i, e in enumerate(ex) if e["split"] == "train"])
    te = np.array([i for i, e in enumerate(ex) if e["split"] == "test"])
    res["gsm8k"] = {}
    if "b4" in parts:
        for target in ("y_next", "y_final"):
            pr = {k: v for k, v in msum["auroc"][target].items() if k.startswith("probe_gsm8k_L")}
            bestk = max(pr, key=pr.get)
            refs = {"saved_best_probe": (f"L{int(bestk.split('_L')[1])}", 0.01), "mmon_probe": (f"L{int(mon['layer'])}", 0.01)}
            r, oof, sc = b4_one(pool, ex, tr, te, layers, target, refs, tag + "/gsm8k")
            r["saved"] = dict(best_probe_key=bestk, best_probe=pr[bestk], combo=msum["auroc"][target]["confidence_combo"])
            res["gsm8k"][target] = r
            json.dump(res, open(os.path.join(out, "part_b4.json"), "w"), indent=1, default=str)
    if "b7" in parts:
        res["b7_gsm8k"] = b7(tag + "/gsm8k", pool, ex, tr, {"test": te}, None, gsm=True)
    json.dump(res, open(os.path.join(out, "part_b4.json"), "w"), indent=1, default=str)
    return res


# ------------------------------------------------------------------ B7 false alarms
def _cot_key(e, gsm):
    return e["cot"] if gsm else e["row"]


def _runs(lst, r):
    """lst: [(t, score)] sorted. Per CoT: r-run score = max over t of min(score[t-r+1..t]) (statements consecutive)."""
    best = -np.inf
    for i in range(r - 1, len(lst)):
        w = lst[i - r + 1:i + 1]
        if w[-1][0] - w[0][0] != r - 1:
            continue
        best = max(best, min(x[1] for x in w))
    return best


def _first_warn(lst, r, th):
    """First statement t at which r consecutive statements (ending at t) all have score > th."""
    c, prev = 0, None
    for t, s in lst:
        if s > th:
            c = c + 1 if (c > 0 and prev is not None and t == prev + 1) else 1
        else:
            c = 0
        prev = t
        if c >= r:
            return t
    return None


def _cots(ex, idx, score, gsm):
    by = defaultdict(list); info = {}
    for i, s in zip(idx, score):
        e = ex[i]; k = _cot_key(e, gsm)
        by[k].append((e["t"], float(s)))
        info[k] = (e["div"], e["y_final"], e["task_id"])
    for k in by:
        by[k].sort()
    return by, info


def _ew(by, info, r, th):
    rows = []
    for k, lst in by.items():
        d, yf, g = info[k]
        f = _first_warn(lst, r, th)
        rows.append(dict(g=g, div=d is not None, clean=(d is None and yf == 0), wrongfinal=(yf == 1),
                         hit=(d is not None and f is not None and f < d), lead=(d - f) if (d is not None and f is not None and f < d) else None,
                         warned=f is not None))
    return rows


def _ew_summary(rows, n_boot=NBOOT):
    def stats(rs):
        nd = sum(r["div"] for r in rs); nc = sum(r["clean"] for r in rs); nw = sum(r["wrongfinal"] for r in rs)
        lead = [r["lead"] for r in rs if r["lead"] is not None]
        return dict(recall_divergent=sum(r["hit"] for r in rs) / max(1, nd), false_alarm_clean=sum(r["warned"] for r in rs if r["clean"]) / max(1, nc),
                    recall_wrong_final=sum(r["warned"] for r in rs if r["wrongfinal"]) / max(1, nw), mean_lead=float(np.mean(lead)) if lead else None,
                    n_divergent=nd, n_clean=nc)
    s = stats(rows)
    byg = defaultdict(list)
    for r in rows:
        byg[r["g"]].append(r)
    gids = list(byg); rng = np.random.default_rng(0); bs = defaultdict(list)
    for _ in range(n_boot):
        rs = [x for j in rng.integers(0, len(gids), len(gids)) for x in byg[gids[j]]]
        st = stats(rs)
        for k in ("recall_divergent", "false_alarm_clean", "mean_lead"):
            if st[k] is not None:
                bs[k].append(st[k])
    for k in ("recall_divergent", "false_alarm_clean", "mean_lead"):
        s[k + "_ci"] = [float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))] if bs[k] else None
    return s


def b7(tag, pool, ex, tr, test_groups, mon, gsm=False):
    """Probe = the saved monitor (synthetic) or a C=0.01 probe at the train-CV layer (GSM8K, layer chosen on train CV for y_next).
    Thresholds: (old) in-sample train scores, FPR over examples (as fb_monitor); (new) out-of-fold train scores, persistence r,
    threshold = 90th percentile of the r-run score over CLEAN train CoTs (target 10% false alarms)."""
    y = np.array([e["y_next"] for e in ex]); gset(y=y)
    gtr = [ex[i]["task_id"] for i in tr]
    folds = [(tr[a], tr[b]) for a, b in group_folds(gtr, 5)]
    if gsm:
        specs = [dict(kind="lr", f=f"L{l}", tr=a, tes=[b], C=0.01) for l in G["layers"] for a, b in folds]
        outs = run_jobs(pool, specs); cv = {}
        for j, l in enumerate(G["layers"]):
            cv[l] = np.mean([auc(y[b], outs[j * len(folds) + i][0]) for i, (a, b) in enumerate(folds)])
        L = max(cv, key=cv.get)
    else:
        L = int(mon["layer"])
    allte = np.concatenate(list(test_groups.values()))
    specs = [dict(kind="lr", f=f"L{L}", tr=a, tes=[b], C=0.01) for a, b in folds] + [dict(kind="lr", f=f"L{L}", tr=tr, tes=[tr, allte], C=0.01)]
    outs = run_jobs(pool, specs)
    oof = np.zeros(len(y))
    for (a, b), o in zip(folds, outs[:-1]):
        oof[b] = o[0]
    ins, te_s = outs[-1][0], outs[-1][1]
    if mon is not None:            # use the saved monitor itself for test scores (identical fit up to solver noise)
        Xl = G["X"][L]
        te_s = mon["clf"].decision_function((Xl[allte] - mon["mu"]) / mon["sd"])
        ins = mon["clf"].decision_function((Xl[tr] - mon["mu"]) / mon["sd"])
    smap = dict(zip(allte.tolist(), te_s))
    res = {"layer": L, "rules": {}}
    # old rule: in-sample, example-level 10% FPR (fb_monitor), r=1
    neg = np.sort(ins[y[tr] == 0]); th_old = float(neg[int(0.9 * (len(neg) - 1))])
    for name, (scores, how) in {"old_insample_exampleFPR": (ins, "ex"), "insample_cleanCoT": (ins, "cot"), "oof_cleanCoT": (oof[tr], "cot")}.items():
        bytr, infotr = _cots(ex, tr, scores, gsm)
        clean = [k for k in bytr if infotr[k][0] is None and infotr[k][1] == 0]
        for r, fa in (((1, None),) if how == "ex" else [(r_, f_) for r_ in (1, 2, 3) for f_ in (0.1, 0.2, 0.3)]):
            if how == "ex":
                th = th_old
            else:
                rs = np.array([_runs(bytr[k], r) for k in clean])      # -inf = CoT too short for r consecutive statements
                th = float(np.quantile(rs, 1 - fa)) if len(rs) else float("inf")
                if not np.isfinite(th):
                    th = float(np.min(rs[np.isfinite(rs)])) - 1e-9 if np.isfinite(rs).any() else float("inf")
            tr_rows = _ew(bytr, infotr, r, th)
            ent = dict(threshold=th, n_clean_train=len(clean), train_false_alarm_clean=float(np.mean([x["warned"] for x in tr_rows if x["clean"]])) if clean else None)
            for gname, idx in test_groups.items():
                by, info = _cots(ex, idx, [smap[i] for i in idx], gsm)
                ent[gname] = _ew_summary(_ew(by, info, r, th))
            res["rules"][f"{name}|r{r}" + (f"|fa{fa}" if fa else "")] = ent
    log(tag, "B7", json.dumps({k: {g: (round(v[g]["recall_divergent"], 3), round(v[g]["false_alarm_clean"], 3)) for g in test_groups} for k, v in res["rules"].items()}))
    return res


# ------------------------------------------------------------------ B1 few-label transfer
def part_b1(tag, pool, out):
    if not os.path.exists(R(f"mathmon__{tag}/states.npz")):
        return "no mathmon states for this model"
    mon = pickle.load(open(R(f"mmon__{tag}/monitor.pkl"), "rb"))
    L = int(mon["layer"])
    ex, X, F, layers = load_math(tag)
    assert L in X, (L, layers)
    tr = np.array([i for i, e in enumerate(ex) if e["split"] == "train"])
    te = np.array([i for i, e in enumerate(ex) if e["split"] == "test"])
    Xl = X[L]
    mu, sd = Xl[tr].mean(0), Xl[tr].std(0) + 1e-6          # label-free standardisation on all GSM8K train states
    Xg = ((Xl - mu) / sd).astype(np.float32)
    w0 = mon["clf"].coef_[0]; b0 = float(mon["clf"].intercept_[0])
    s = Xg @ w0 + b0
    s = (s - s[tr].mean()) / (s[tr].std() + 1e-9)
    gset(clear=True, X=X, F=F, layers=layers, Xg=Xg, s=s.astype(np.float64),
         SF=np.hstack([s[:, None], F]).astype(np.float64), S1=s[:, None].astype(np.float64))
    out_r = {"layer": L}
    pids = sorted({ex[i]["task_id"] for i in tr})
    byp = defaultdict(list)
    for i in tr:
        byp[ex[i]["task_id"]].append(i)
    gte = [ex[i]["task_id"] for i in te]
    for target in ("y_next", "y_final"):
        y = np.array([e[target] for e in ex]); gset(y=y)
        res = {"k0_synthetic_restd": auc(y[te], s[te]), "curve": {}}
        ks = [25, 50, 100, 200, len(pids)]
        draws = {}
        rng = np.random.default_rng(1234)
        for k in ks:
            nd = 1 if k == len(pids) else 5
            for d in range(nd):
                while True:
                    ch = sorted(rng.choice(pids, k, replace=False).tolist()) if k < len(pids) else pids
                    idx = np.array([i for p in ch for i in byp[p]])
                    if len(set(y[idx].tolist())) == 2 and y[idx].sum() >= 3:
                        break
                draws[(k, d)] = idx
        # C for scratch and prior_l2 chosen by 3-fold group CV inside the k labelled problems
        specs, keys = [], []
        for (k, d), idx in draws.items():
            fo = [(idx[a], idx[b]) for a, b in group_folds([ex[i]["task_id"] for i in idx], 3)]
            for C in CS:
                for j, (a, b) in enumerate(fo):
                    if len(set(y[a].tolist())) < 2:
                        continue
                    specs.append(dict(kind="scratch_g", tr=a, tes=[b], C=C)); keys.append((k, d, "scratch", C, j, b))
                    specs.append(dict(kind="prior_l2", tr=a, tes=[b], C=C)); keys.append((k, d, "prior_l2", C, j, b))
        outs = run_jobs(pool, specs)
        cvs = defaultdict(list)
        for key, o in zip(keys, outs):
            a_ = auc(y[key[5]], o[0])
            if a_ is not None:
                cvs[key[:4]].append(a_)
        finals, fk = [], []
        for (k, d), idx in draws.items():
            for m in ("scratch", "prior_l2"):
                c = [(np.mean(cvs[(k, d, m, C)]), C) for C in CS if cvs[(k, d, m, C)]]
                C = max(c)[1] if c else 0.01
                finals.append(dict(kind="scratch_g" if m == "scratch" else "prior_l2", tr=idx, tes=[te], C=C)); fk.append((k, d, m, C))
            finals.append(dict(kind="small_lr", f="SF", tr=idx, tes=[te])); fk.append((k, d, "prior_stack_conf", 1.0))
            finals.append(dict(kind="small_lr", f="S1", tr=idx, tes=[te])); fk.append((k, d, "prior_only_recal", 1.0))
            finals.append(dict(kind="small_lr", f="F", tr=idx, tes=[te])); fk.append((k, d, "conf_combo", 1.0))
        outs = run_jobs(pool, finals)
        sc = defaultdict(dict); chosenC = defaultdict(list)
        for key, o in zip(fk, outs):
            sc[key[0]].setdefault(key[2], []).append(o[0]); chosenC[(key[0], key[2])].append(key[3])
        for k in ks:
            meth = sc[k]
            kk = "all" if k == len(pids) else str(k)
            ent = {"n_problems": k, "n_draws": len(meth["scratch"])}
            for m, lst in meth.items():
                a_ = [auc(y[te], v) for v in lst]
                ent[m] = dict(mean=float(np.mean(a_)), sd=float(np.std(a_)), per_draw=[round(v, 4) for v in a_], C=chosenC[(k, m)])
            # paired bootstrap of draw-averaged AUROC difference: prior_l2 / prior_stack_conf vs scratch and vs conf_combo
            from sklearn.metrics import roc_auc_score
            byg = defaultdict(list)
            for i, g in enumerate(gte):
                byg[g].append(i)
            gids = list(byg); r2 = np.random.default_rng(0); D = defaultdict(list)
            yt = y[te]
            for _ in range(500):
                ii = np.concatenate([byg[gids[j]] for j in r2.integers(0, len(gids), len(gids))])
                if len(set(yt[ii].tolist())) < 2:
                    continue
                av = {m: np.mean([roc_auc_score(yt[ii], v[ii]) for v in lst]) for m, lst in meth.items()}
                for m in ("prior_l2", "prior_stack_conf"):
                    for r_ in ("scratch", "conf_combo"):
                        D[(m, r_)].append(av[m] - av[r_])
            ent["paired"] = {f"{m}-{r_}": dict(mean=float(np.mean(v)), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]) for (m, r_), v in D.items()}
            res["curve"][kk] = ent
            log(tag, "B1", target, kk, json.dumps({m: round(v["mean"], 3) for m, v in ent.items() if isinstance(v, dict) and "mean" in v}))
        out_r[target] = res
        json.dump(out_r, open(os.path.join(out, "part_b1.json"), "w"), indent=1, default=str)
    return out_r


# ------------------------------------------------------------------ B2 leave-one-family-out
def part_b2(tag, pool, out):
    ex, X, F, layers = load_synth(tag)
    mmon = json.load(open(R(f"mmon__{tag}/summary.json"))); Lm = int(mmon["best_layer"])
    saved = json.load(open(R(f"mmulti__{tag}/summary.json")))["lofo"]
    circ = sorted({e["task_id"] for e in ex if e["family"] == "circuit_value"})
    halfA = set(circ[::2])                       # deterministic (saved multifam used Python's salted hash())

    def pool_of(e):
        if e["family"] == "circuit_value":
            return "train" if e["task_id"] in halfA else "test"
        return e["split"]
    grp = defaultdict(list)
    for i, e in enumerate(ex):
        grp[(e["family"], pool_of(e))].append(i)
    V, Cn = {}, {}
    for l in layers:
        V[l] = X[l].copy(); Cn[l] = X[l].copy()
        for idx in grp.values():
            m = X[l][idx].mean(0); s_ = X[l][idx].std(0) + 1e-6
            Cn[l][idx] = X[l][idx] - m; V[l][idx] = (X[l][idx] - m) / s_
    Fv = F.copy()
    for idx in grp.values():
        Fv[idx] = (F[idx] - F[idx].mean(0)) / (F[idx].std(0) + 1e-6)
    y = np.array([e["y_next"] for e in ex])
    gset(clear=True, X=X, V=V, Cn=Cn, F=F, Fv=Fv, layers=layers, y=y)
    fams = ["lis", "shortest_path", "circuit_value"]
    P_ = {f: (np.array(grp[(f, "train")]), np.array(grp[(f, "test")])) for f in fams}
    res = {"layer_mmon": Lm, "saved_multifam": saved, "lofo": {}}
    for held in fams:
        trf = [f for f in fams if f != held]
        tr = np.concatenate([P_[f][0] for f in trf]); te = P_[held][1]
        # inner LOFO among the two training families: train on one family's train pool, validate on the other's
        inner = [(P_[a][0], P_[b][0]) for a in trf for b in trf if a != b]
        specs, keys = [], []
        for l in layers:
            for C in CS:
                for j, (a, b) in enumerate(inner):
                    specs.append(dict(kind="lr", f=f"V{l}", tr=a, tes=[b], C=C)); keys.append(("famstd", l, C, 0))
            for kp in (8, 32, 128):
                for C in (0.01, 1.0):
                    for j, (a, b) in enumerate(inner):
                        specs.append(dict(kind="pca_lr", f=f"V{l}", tr=a, tes=[b], C=C, k=kp)); keys.append(("pca", l, C, kp))
        outs = run_jobs(pool, specs)
        cv = defaultdict(list)
        for key, o, sp in zip(keys, outs, specs):
            a_ = auc(y[sp["tes"][0]], o[0])
            if a_ is not None:
                cv[key].append(a_)
        cvm = {k: float(np.mean(v)) for k, v in cv.items() if v}
        bfs = max((k for k in cvm if k[0] == "famstd"), key=lambda k: cvm[k])
        bpc = max((k for k in cvm if k[0] == "pca"), key=lambda k: cvm[k])
        sel = bfs if cvm[bfs] >= cvm[bpc] else bpc
        finals = [dict(kind="lr", f=f"L{Lm}", tr=tr, tes=[te], C=0.01),
                  dict(kind="lr", f=f"C{Lm}", tr=tr, tes=[te], C=0.01),
                  dict(kind="lr", f=f"V{Lm}", tr=tr, tes=[te], C=0.01),
                  dict(kind="lr", f=f"V{bfs[1]}", tr=tr, tes=[te], C=bfs[2]),
                  dict(kind="pca_lr", f=f"V{bpc[1]}", tr=tr, tes=[te], C=bpc[2], k=bpc[3]),
                  dict(kind="small_lr", f="F", tr=tr, tes=[te]),
                  dict(kind="small_lr", f="Fv", tr=tr, tes=[te])]
        outs = run_jobs(pool, finals)
        names = ["raw_Lmmon", "famcenter_Lmmon", "famstd_Lmmon", "famstd_innerCV", "famstd_pca_innerCV", "combo_raw", "combo_famstd"]
        sc = {n: o[0] for n, o in zip(names, outs)}
        sc["selected"] = sc["famstd_innerCV"] if sel is bfs else sc["famstd_pca_innerCV"]
        sc["entropy"] = F[te, 0].astype(np.float64)
        ent = dict(n_test=int(len(te)), pos_rate=float(y[te].mean()), n_train=int(len(tr)),
                   chosen=dict(famstd=dict(layer=bfs[1], C=bfs[2], cv=cvm[bfs]), pca=dict(layer=bpc[1], C=bpc[2], k=bpc[3], cv=cvm[bpc]),
                               selected="famstd_innerCV" if sel is bfs else "famstd_pca_innerCV"),
                   test=boot_ci(y[te], [ex[i]["task_id"] for i in te], sc, ["raw_Lmmon", "combo_famstd", "entropy"]))
        res["lofo"][held] = ent
        log(tag, "B2", held, json.dumps({k: round(v["auc"], 3) if v["auc"] else None for k, v in ent["test"].items()}))
        json.dump(res, open(os.path.join(out, "part_b2.json"), "w"), indent=1, default=str)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--parts", default="b4,b7,b1,b2")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    parts = a.parts.split(",")
    out = R(f"xmon__{a.model}"); os.makedirs(out, exist_ok=True)
    log("START", vars(a))
    summ = {}
    sp = os.path.join(out, "summary.json")
    if os.path.exists(sp):
        summ = json.load(open(sp))
    ctx = get_context("fork")
    t0 = time.time()

    def save():
        json.dump(summ, open(sp, "w"), indent=1, default=str)
    if "b4" in parts or "b7" in parts:
        # the pool is forked after data is loaded inside each part, so open pools lazily per data set
        summ["b4_b7"] = part_b4_b7_pooled(a.model, ctx, a.workers, out, parts); save()
    if "b2" in parts:
        summ["b2"] = with_pool(ctx, a.workers, lambda pool: part_b2(a.model, pool, out), prep=lambda: None); save()
    if "b1" in parts:
        summ["b1"] = with_pool(ctx, a.workers, lambda pool: part_b1(a.model, pool, out), prep=lambda: None); save()
    log("DONE", round(time.time() - t0), "s")
    open(os.path.join(out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


class LazyPool:
    """Forks workers on first use, after G has been filled, and re-forks whenever G changes (new data set)."""
    def __init__(self, ctx, n):
        self.ctx, self.n, self.pool, self.ver = ctx, n, None, None

    def map(self, f, specs, chunksize=1):
        v = _VER[0]
        if self.pool is None or v != self.ver:
            self.close()
            self.pool = self.ctx.Pool(self.n); self.ver = v
        return self.pool.map(f, specs, chunksize=chunksize)

    def close(self):
        if self.pool is not None:
            self.pool.close(); self.pool.join(); self.pool = None


def with_pool(ctx, n, fn, prep):
    p = LazyPool(ctx, n)
    try:
        return fn(p)
    finally:
        p.close()


def part_b4_b7_pooled(tag, ctx, n, out, parts):
    return with_pool(ctx, n, lambda pool: part_b4_b7(tag, pool, out, parts), prep=None)


if __name__ == "__main__":
    main()
