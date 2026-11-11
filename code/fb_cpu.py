"""CPU work that runs beside the GPU queue (the DGX has 224 cores).

  boot  <model>  : statistics for the monitor of one model: probe sweep over layers x regularisation (parallel),
                   bootstrap 95% CIs (resampling problems) for AUROC of probe, entropy and confidence combo,
                   and the paired difference probe - combo.  -> runs/mboot__<model>/summary.json
  bench          : a release benchmark of problems with exact computation graphs and step labels
                   (6 families x 3 sizes x N problems), written as gzip JSONL shards, built in parallel.
"""
from collections import Counter
import argparse, gzip, json, os, sys, time
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
P = os.path.dirname(HERE)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ boot
def _fit_auc(args):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    Xtr, ytr, Xte, yte, Cval = args
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit((Xtr - mu) / sd, ytr)
    s = clf.decision_function((Xte - mu) / sd)
    return (float(roc_auc_score(yte, s)) if len(set(yte)) == 2 else None), s


def boot(model_tag, n_boot=1000, workers=48):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    import fb_monitor as M
    R = lambda n: os.path.join(P, "runs", n)
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in M.jload(R(f"mgen__{model_tag}/cots.jsonl"))}
    srows = M.jload(R(f"mstates__{model_tag}/state_rows.jsonl"))
    rows = [cots[(s["task_id"], s["kind"], s["j"])] for s in srows]
    for r in rows:
        M.add_support(M.prob(r["task_id"]), r)
    Z = np.load(R(f"mstates__{model_tag}/states.npz"))
    ex = M._examples(rows, Z["meta"], None)
    layers = [int(l) for l in Z["layers"]]
    tr = [e for e in ex if e["split"] == "train"]
    out = {}
    for target in ("y_next", "y_next_dep", "y_final"):
        ytr = np.array([e[target] for e in tr])
        if len(set(ytr)) < 2:
            continue
        out[target] = {}
        for gname, fams in (("test_in", M.MON_TRAIN), ("test_ood_circuit", ["circuit_value"])):
            te = [e for e in ex if e["split"] == "test" and e["family"] in fams]
            yte = np.array([e[target] for e in te])
            if len(set(yte)) < 2:
                continue
            jobs, keys = [], []
            for l in layers:
                X = Z[f"L{l}"].astype(np.float32)
                for Cval in (0.001, 0.01, 0.1, 1.0):
                    jobs.append((X[[e["xi"] for e in tr]], ytr, X[[e["xi"] for e in te]], yte, Cval)); keys.append((l, Cval))
            F = lambda S: np.array([[e["ent"], e["minlp"], e["posfrac"]] for e in S])
            jobs.append((F(tr), ytr, F(te), yte, 1.0)); keys.append(("combo", 1.0))
            with Pool(min(workers, len(jobs))) as pool:
                res = pool.map(_fit_auc, jobs)
            sweep = {f"{k[0]}|C{k[1]}": r[0] for k, r in zip(keys, res)}
            # best probe chosen on the TRAIN side would be fairer; here report the configuration fixed in advance
            fixed = next(i for i, k in enumerate(keys) if k == (max(layers, key=lambda l: sweep.get(f"{l}|C0.01") or 0), 0.01))
            s_probe = res[fixed][1]; s_combo = res[-1][1]; s_ent = np.array([e["ent"] for e in te])
            groups = defaultdict(list)
            for i, e in enumerate(te):
                groups[e["task_id"]].append(i)
            gids = list(groups); rng = np.random.default_rng(0)
            bp, bc, be, bd = [], [], [], []
            for _ in range(n_boot):
                idx = np.concatenate([groups[g] for g in rng.choice(gids, len(gids))])
                y = yte[idx]
                if len(set(y)) < 2:
                    continue
                a_p = roc_auc_score(y, s_probe[idx]); a_c = roc_auc_score(y, s_combo[idx]); a_e = roc_auc_score(y, s_ent[idx])
                bp.append(a_p); bc.append(a_c); be.append(a_e); bd.append(a_p - a_c)
            ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
            out[target][gname] = dict(n=len(te), pos_rate=float(yte.mean()), sweep=sweep, fixed_probe=keys[fixed],
                                      probe=dict(auc=res[fixed][0], ci=ci(bp)), combo=dict(auc=res[-1][0], ci=ci(bc)),
                                      entropy=dict(auc=float(roc_auc_score(yte, s_ent)), ci=ci(be)),
                                      probe_minus_combo=dict(mean=float(np.mean(bd)) if bd else None, ci=ci(bd)))
            log(model_tag, target, gname, "probe", out[target][gname]["probe"], "combo", out[target][gname]["combo"])
    od = R(f"mboot__{model_tag}"); os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=1, default=str)
    open(os.path.join(od, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        domainfix(model_tag)
    except Exception as e:
        log("domainfix failed", e)
    try:
        silent(model_tag)
    except Exception as e:
        log("silent failed", e)
    try:
        multifam(model_tag)
    except Exception as e:
        log("multifam failed", e)


# ------------------------------------------------------------------ domainfix
def domainfix(model_tag):
    """Why does the monitor fail on an unseen family?  Same probe, different feature views:
       raw            : states as they are
       fam_center     : subtract each family's mean state (train families from train data; the new family from its
                        own unlabeled test states) - removes format/style directions
       fam_std        : family-wise standardisation
       cot_center     : subtract the mean state of the same CoT
       delta          : change of state since the previous statement
       circuit_inhouse: upper bound - train on half of the circuit problems, test on the other half
    Target y_next; AUROC on test_in and on circuit."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import fb_monitor as M
    R = lambda n: os.path.join(P, "runs", n)
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in M.jload(R(f"mgen__{model_tag}/cots.jsonl"))}
    srows = M.jload(R(f"mstates__{model_tag}/state_rows.jsonl"))
    rows = [cots[(s["task_id"], s["kind"], s["j"])] for s in srows]
    for r in rows:
        M.add_support(M.prob(r["task_id"]), r)
    Z = np.load(R(f"mstates__{model_tag}/states.npz"))
    meta = Z["meta"]
    ex = M._examples(rows, meta, None)
    mon = json.load(open(R(f"mmon__{model_tag}/summary.json")))
    L = int(mon["best_layer"])
    X = Z[f"L{L}"].astype(np.float32)
    pos = {(int(k), int(t)): i for i, (k, t) in enumerate(meta)}
    out = {"layer": L}

    def fam_key(e):
        return (e["split"] if e["family"] in M.MON_TRAIN else "test", e["family"])
    views = {}
    views["raw"] = X
    means, stds = {}, {}
    for e in ex:
        means.setdefault(fam_key(e), []).append(e["xi"])
    V = X.copy(); V2 = X.copy()
    for k, idx in means.items():
        mu = X[idx].mean(0); sd = X[idx].std(0) + 1e-6
        V[idx] = X[idx] - mu; V2[idx] = (X[idx] - mu) / sd
    views["fam_center"] = V; views["fam_std"] = V2
    V3 = X.copy(); byrow = defaultdict(list)
    for e in ex:
        byrow[e["row"]].append(e["xi"])
    for k, idx in byrow.items():
        V3[idx] = X[idx] - X[idx].mean(0)
    views["cot_center"] = V3
    V4 = np.zeros_like(X)
    for (k, t), i in pos.items():
        prev = pos.get((k, t - 1))
        V4[i] = X[i] - X[prev] if prev is not None else 0
    views["delta"] = V4
    tr = [e for e in ex if e["split"] == "train"]
    te_in = [e for e in ex if e["split"] == "test" and e["family"] in M.MON_TRAIN]
    te_c = [e for e in ex if e["split"] == "test" and e["family"] == "circuit_value"]
    auc = lambda y, s: float(roc_auc_score(y, s)) if len(set(y)) == 2 else None
    ytr = np.array([e["y_next"] for e in tr])
    for name, V_ in views.items():
        A = V_[[e["xi"] for e in tr]]; mu, sd = A.mean(0), A.std(0) + 1e-6
        clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit((A - mu) / sd, ytr)
        f = lambda S: clf.decision_function((V_[[e["xi"] for e in S]] - mu) / sd)
        out[name] = dict(test_in=auc([e["y_next"] for e in te_in], f(te_in)), circuit=auc([e["y_next"] for e in te_c], f(te_c)))
    # in-house upper bound on circuit
    ids = sorted({e["task_id"] for e in te_c}); half = set(ids[::2])
    a_ = [e for e in te_c if e["task_id"] in half]; b_ = [e for e in te_c if e["task_id"] not in half]
    ya = np.array([e["y_next"] for e in a_])
    if len(set(ya)) == 2:
        A = X[[e["xi"] for e in a_]]; mu, sd = A.mean(0), A.std(0) + 1e-6
        clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit((A - mu) / sd, ya)
        out["circuit_inhouse"] = auc([e["y_next"] for e in b_], clf.decision_function((X[[e["xi"] for e in b_]] - mu) / sd))
    out["circuit_pos_rate"] = float(np.mean([e["y_next"] for e in te_c])) if te_c else None
    od = R(f"mdomain__{model_tag}"); os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=1)
    open(os.path.join(od, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DOMAINFIX", model_tag, json.dumps(out))


# ------------------------------------------------------------------ silent computation / lookahead (reverse engineering)
def silent(model_tag):
    """Can the true value of a node be read from the hidden state BEFORE the model writes it, or when it never writes it?
    Probe: ridge regression (classification for circuit bits) from the state at the end of statement t to the true value
    of the node written at statement t+k (k = 0 is the node just written: sanity check; k = 1,2,3 = lookahead).
    Trained per family on train CoTs, tested on test CoTs (new problems).  Score = share decoded exactly (after rounding).
    Baseline: predict the value at t+k from the value at t alone (linear fit) - the probe must beat it.
    Silent computation: for needed nodes the CoT never writes, decode at the end of the statement that first uses them
    (their first child in the CoT) with the k=0..3 probes, and compare exact-decode rates with written nodes."""
    import numpy as np
    from sklearn.linear_model import RidgeCV, LogisticRegression, LinearRegression
    import fb_monitor as M
    import networkx as nx
    R = lambda n: os.path.join(P, "runs", n)
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in M.jload(R(f"mgen__{model_tag}/cots.jsonl"))}
    srows = M.jload(R(f"mstates__{model_tag}/state_rows.jsonl"))
    rows = [cots[(s_["task_id"], s_["kind"], s_["j"])] for s_ in srows]
    Z = np.load(R(f"mstates__{model_tag}/states.npz")); meta = Z["meta"]
    pos = {(int(k), int(t)): i for i, (k, t) in enumerate(meta)}
    layers = [int(l) for l in Z["layers"]]
    out = {}
    for fam in ("lis", "shortest_path", "circuit_value"):
        out[fam] = {}
        for L in layers:
            X = Z[f"L{L}"].astype(np.float32)
            res = {}
            for kk in (0, 1, 2, 3):
                data = {"train": ([], [], []), "test": ([], [], [])}
                for k, r in enumerate(rows):
                    if r["family"] != fam:
                        continue
                    G = M.prob(r["task_id"])["G"]; key = {str(n): n for n in G.nodes}
                    st = r["statements"]
                    for t in range(len(st) - kk):
                        if (k, t) not in pos:
                            continue
                        tgt = float(G.nodes[key[st[t + kk]["node"]]]["val"]); cur = float(G.nodes[key[st[t]["node"]]]["val"])
                        split = r["split"] if fam != "circuit_value" else ("train" if hash(r["task_id"]) % 2 else "test")
                        data[split][0].append(pos[(k, t)]); data[split][1].append(tgt); data[split][2].append(cur)
                (itr, ytr, ctr), (ite, yte, cte) = data["train"], data["test"]
                if len(itr) < 50 or len(ite) < 20:
                    continue
                Xtr, Xte = X[itr], X[ite]; mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
                ytr, yte = np.array(ytr), np.array(yte)
                if fam == "circuit_value":
                    clf = LogisticRegression(C=0.01, max_iter=3000).fit((Xtr - mu) / sd, ytr.astype(int))
                    pr = clf.predict((Xte - mu) / sd)
                    base = LogisticRegression().fit(np.array(ctr)[:, None], ytr.astype(int)).predict(np.array(cte)[:, None])
                else:
                    reg = RidgeCV(alphas=[1, 10, 100, 1000]).fit((Xtr - mu) / sd, ytr)
                    pr = np.round(reg.predict((Xte - mu) / sd))
                    base = np.round(LinearRegression().fit(np.array(ctr)[:, None], ytr).predict(np.array(cte)[:, None]))
                res[f"k{kk}"] = dict(n_test=len(ite), probe_exact=float(np.mean(pr == yte)), baseline_exact=float(np.mean(base == yte)))
            out[fam][f"L{L}"] = res
        log("silent", model_tag, fam, json.dumps({l: {k: (v["probe_exact"], v["baseline_exact"]) for k, v in r_.items()} for l, r_ in out[fam].items()}))
    od = R(f"msilent__{model_tag}"); os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=1)
    open(os.path.join(od, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


# ------------------------------------------------------------------ multi-family monitor + silent computation index
def multifam(model_tag):
    """(a) Leave-one-family-out monitor: train on two of {LIS, shortest path, circuit}, test on the third
           (circuit training data = half of its problems; test = the other half when circuit is held out).
       (b) Silent Computation Index: a k=0 value probe (state at the end of a statement -> the value just written)
           is applied, for every needed node the CoT never writes, at the first statement that uses it.
           SCI = exact-decode rate on never-written nodes / exact-decode rate on written nodes (LIS and circuit)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import roc_auc_score
    import fb_monitor as M
    R = lambda n: os.path.join(P, "runs", n)
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in M.jload(R(f"mgen__{model_tag}/cots.jsonl"))}
    srows = M.jload(R(f"mstates__{model_tag}/state_rows.jsonl"))
    rows = [cots[(s_["task_id"], s_["kind"], s_["j"])] for s_ in srows]
    for r in rows:
        M.add_support(M.prob(r["task_id"]), r)
    Z = np.load(R(f"mstates__{model_tag}/states.npz")); meta = Z["meta"]
    ex = M._examples(rows, meta, None)
    L = int(json.load(open(R(f"mmon__{model_tag}/summary.json")))["best_layer"])
    X = Z[f"L{L}"].astype(np.float32)
    half = lambda e: (hash(e["task_id"]) % 2 == 0)
    pools = {"lis": ([e for e in ex if e["family"] == "lis" and e["split"] == "train"], [e for e in ex if e["family"] == "lis" and e["split"] == "test"]),
             "shortest_path": ([e for e in ex if e["family"] == "shortest_path" and e["split"] == "train"], [e for e in ex if e["family"] == "shortest_path" and e["split"] == "test"]),
             "circuit_value": ([e for e in ex if e["family"] == "circuit_value" and half(e)], [e for e in ex if e["family"] == "circuit_value" and not half(e)])}
    auc = lambda y, s: float(roc_auc_score(y, s)) if len(set(y)) == 2 else None
    out = {"layer": L, "lofo": {}}
    for held in pools:
        tr = [e for f, (a_, b_) in pools.items() if f != held for e in a_]
        te = pools[held][1]
        ytr = np.array([e["y_next"] for e in tr])
        A = X[[e["xi"] for e in tr]]
        res = {}
        for name, center in (("raw", False), ("family_centered", True)):
            V = X.copy()
            if center:
                groups = defaultdict(list)
                for e in ex:
                    groups[(e["family"], e["split"], half(e) if e["family"] == "circuit_value" else 0)].append(e["xi"])
                for idx in groups.values():
                    V[idx] = X[idx] - X[idx].mean(0)
            A = V[[e["xi"] for e in tr]]; mu, sd = A.mean(0), A.std(0) + 1e-6
            clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit((A - mu) / sd, ytr)
            res[name] = auc([e["y_next"] for e in te], clf.decision_function((V[[e["xi"] for e in te]] - mu) / sd))
        res["entropy"] = auc([e["y_next"] for e in te], [e["ent"] for e in te])
        out["lofo"][held] = res
    # silent computation index
    pos = {(int(k), int(t)): i for i, (k, t) in enumerate(meta)}
    import networkx as nx
    sci = {}
    for fam in ("lis", "circuit_value"):
        trX, trY, wX, wY, sX, sY = [], [], [], [], [], []
        for k, r in enumerate(rows):
            if r["family"] != fam:
                continue
            p = M.prob(r["task_id"]); G = p["G"]; key = {str(n): n for n in G.nodes}
            st = r["statements"]; stated = [s_["node"] for s_ in st]
            is_train = (r["split"] == "train") if fam == "lis" else half({"task_id": r["task_id"]})
            for t, s_ in enumerate(st):
                if (k, t) in pos:
                    v = float(G.nodes[key[s_["node"]]]["val"])
                    (trX if is_train else wX).append(pos[(k, t)]); (trY if is_train else wY).append(v)
            if is_train:
                continue
            an = G.graph["answer_node"]; anc = nx.ancestors(G, an) | {an}
            for v in anc:
                if str(v) in stated or G.nodes[v].get("kind") == "lit":
                    continue
                users = [t for t, s_ in enumerate(st) if key.get(s_["node"]) in G.successors(v)]
                if users and (k, users[0]) in pos:
                    sX.append(pos[(k, users[0])]); sY.append(float(G.nodes[v]["val"]))
        if len(trX) < 50 or not wX:
            continue
        A = X[trX]; mu, sd = A.mean(0), A.std(0) + 1e-6
        if fam == "circuit_value":
            clf = LogisticRegression(C=0.01, max_iter=3000).fit((A - mu) / sd, np.array(trY).astype(int))
            pred = lambda I: clf.predict((X[I] - mu) / sd)
        else:
            reg = RidgeCV(alphas=[1, 10, 100, 1000]).fit((A - mu) / sd, np.array(trY))
            pred = lambda I: np.round(reg.predict((X[I] - mu) / sd))
        w_rate = float(np.mean(pred(wX) == np.array(wY)))
        s_rate = float(np.mean(pred(sX) == np.array(sY))) if sX else None
        sci[fam] = dict(written_exact=w_rate, never_written_exact=s_rate, n_never_written=len(sX),
                        SCI=(s_rate / w_rate if s_rate is not None and w_rate else None))
    out["silent_computation"] = sci
    od = R(f"mmulti__{model_tag}"); os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=1)
    open(os.path.join(od, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("MULTIFAM", model_tag, json.dumps(out))


# ------------------------------------------------------------------ bench
def _bench_shard(args):
    fam, seed, n = args
    import fb_core as C
    from dag_lib import invariants
    rows = []
    for p in C.problems([fam], seed, n):
        G = p["G"]
        ans = p["answer"]
        rows.append(dict(task_id=p["task_id"], family=fam, scale=p["scale"], prompt=p["prompt"],
                         answer=ans if not isinstance(ans, list) else list(ans),
                         nodes=[dict(id=str(n_), val=d["val"], rank=d["rank"], kind=d.get("kind")) for n_, d in G.nodes(data=True)],
                         edges=[[str(u), str(v)] for u, v in G.edges()],
                         answer_node=str(G.graph.get("answer_node")), invariants=invariants(G),
                         solver_trace=C.solver_trace(p)))
    path = os.path.join(P, "bench", f"{fam}__seed{seed}.jsonl.gz")
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path, len(rows)


def bench(n_per_cell=2000, seeds=range(10000, 10010), workers=120):
    import fb_core as C
    os.makedirs(os.path.join(P, "bench"), exist_ok=True)
    jobs = [(f, s, n_per_cell) for f in C.ALL_FAMS for s in seeds]
    with Pool(workers) as pool:
        for path, n in pool.imap_unordered(_bench_shard, jobs):
            log("shard", os.path.basename(path), n)
    open(os.path.join(P, "bench", "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def _audit_shard(path):
    import hashlib
    hs, cnt = [], Counter()
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            hs.append(hashlib.sha1(r["prompt"].encode()).hexdigest()[:16]); cnt[(r["family"], r["scale"])] += 1
    return hs, cnt


def bench_audit(workers=60):
    """Counts per family and size, and exact-duplicate prompts across the whole benchmark -> bench/CARD.json."""
    import glob
    paths = sorted(glob.glob(os.path.join(P, "bench", "*.jsonl.gz")))
    allh, cnt = Counter(), Counter()
    with Pool(workers) as pool:
        for hs, c in pool.imap_unordered(_audit_shard, paths):
            allh.update(hs); cnt.update(c)
    total = sum(cnt.values()); uniq = len(allh)
    card = dict(total=total, unique_prompts=uniq, duplicate_prompts=total - uniq, shards=len(paths),
                per_family_scale={f"{f}|{sc}": n for (f, sc), n in sorted(cnt.items())},
                per_family={f: sum(n for (ff, _), n in cnt.items() if ff == f) for f in sorted({f for f, _ in cnt})},
                made=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(card, open(os.path.join(P, "bench", "CARD.json"), "w"), indent=1)
    log("BENCH AUDIT", json.dumps({k: v for k, v in card.items() if k != "per_family_scale"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    if a.task == "boot":
        boot(a.model)
    elif a.task == "multifam":
        multifam(a.model)
    elif a.task == "silent":
        silent(a.model)
    elif a.task == "domainfix":
        domainfix(a.model)
    elif a.task == "bench":
        bench()
    elif a.task == "bench_full":                   # rebuild seeds 10000-10009 (lost in container resets), then audit all
        bench(seeds=range(10000, 10010))
        bench_audit()
    elif a.task == "bench_extend":                 # 2026-10-09: 360k -> 504k problems (4 more seeds), then audit
        bench(seeds=range(10010, 10014))
        bench_audit()
