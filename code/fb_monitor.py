"""Early warning of reasoning failure, grounded in the exact computation graph G*.

For families where every written intermediate value can be checked exactly (LIS, shortest path,
circuit value), each CoT is cut into *value statements* (one per node the model writes, in order).
Each statement is right or wrong against G*.  The *divergence point* is the first wrong statement.

Stages (one process each):
  gen        greedy + k sampled CoTs with token log-probs (vLLM); statements and labels
  states     teacher-forced hidden states at the end of every statement (HF)
  monitor    train probes on LIS + shortest path, test on new problems and on circuit value;
             baselines: token entropy, token log-prob, position; metrics: AUROC, lead time, false alarms
  intervene  on test greedy CoTs: act at the first warning (backtrack + resample, verify), compared with
             full restart, a random cut point and an oracle cut at the true divergence point
"""
import argparse, json, math, os, random, re, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_core as C

MON_TRAIN = ["lis", "shortest_path"]
MON_TEST = ["lis", "shortest_path", "circuit_value"]
TRAIN_SEED, TEST_SEED = 101, 3030
K_AHEAD = 3


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def jload(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


# ---------------------------------------------------------------- statements and labels
_LIS = re.compile(r"dp\s*\[\s*(\d+)\s*\]\s*=")
_TAIL = re.compile(r"=\s*(-?\d+)\s*[.,;)]*\s*$")


def statements(p, cot):
    """Ordered value statements: list of dict(node, pos, end, value, correct).
    Every assignment whose text after its last '=' is a plain integer counts (first one per node).
    end = end of the line, the point at which the monitor reads the state."""
    fam, G = p["family"], p["G"]
    if fam in C.LABEL_FAMS:
        rx = C.N._label_regex(fam)
        conv = lambda s: s
    elif fam == "lis":
        rx = _LIS
        conv = lambda s: int(s)
    else:
        return []
    ms = list(rx.finditer(cot))
    out, seen = [], set()
    for k, m in enumerate(ms):
        lab = conv(m.group(1))
        stop = ms[k + 1].start() if k + 1 < len(ms) else len(cot)
        nl = cot.find("\n", m.end())
        eol = nl if nl != -1 else len(cot)
        t = _TAIL.search(cot[m.start():min(stop, eol)])
        if not t or lab in seen or lab not in G.nodes:
            continue
        seen.add(lab)
        v = int(t.group(1))
        out.append(dict(node=str(lab), pos=m.start(), end=eol, value=v, correct=int(str(v) == G.nodes[lab]["val"])))
    return out


def label_cot(p, cot):
    st = statements(p, cot)
    div = next((i for i, s in enumerate(st) if not s["correct"]), None)
    sc = C.score(p, cot)
    return dict(statements=st, divergence=div, n_wrong=sum(1 - s["correct"] for s in st), **sc)


def add_support(p, lab):
    """Second divergence type: a statement is *unsupported* when one of its parents in G* (a computed node)
    has not been stated before it, i.e. the model skipped a needed value.  dep_div = first unsupported statement."""
    G = p["G"]; seen = set(); dep = None
    key = {str(n): n for n in G.nodes}
    for i, s in enumerate(lab["statements"]):
        n = key.get(s["node"])
        par = [u for u in G.predecessors(n) if G.nodes[u].get("kind") != "lit"] if n is not None else []
        s["supported"] = int(all(str(u) in seen for u in par))
        if not s["supported"] and dep is None:
            dep = i
        seen.add(s["node"])
    lab["dep_divergence"] = dep
    return lab


_PROBS = {}


def prob(task_id):
    if not _PROBS:
        for fams, seed, n in ((MON_TRAIN, TRAIN_SEED, int(os.environ.get("FB_NTR", 40))), (MON_TEST, TEST_SEED, int(os.environ.get("FB_NTE", 20)))):
            for q in C.problems(fams, seed, n):
                _PROBS[q["task_id"]] = q
    return _PROBS[task_id]


# ---------------------------------------------------------------- gen
def token_stats(lp_list, token_ids):
    """Per token: log-prob of the chosen token, entropy over the returned top log-probs, decoded text."""
    toks = []
    for d, tid in zip(lp_list, token_ids):
        if not d:
            continue
        ch = d.get(tid) or next(iter(d.values()))
        ps = [math.exp(x.logprob) for x in d.values()]
        z = sum(ps)
        ent = -sum((q / z) * math.log(q / z) for q in ps if q > 0)
        toks.append((ch.logprob, ent, ch.decoded_token or ""))
    return toks


def stage_gen(a):
    from vllm import SamplingParams
    from fb_llm import Runner
    R = Runner(a.model)
    out = []
    for split, fams, seed, n in (("train", MON_TRAIN, TRAIN_SEED, a.n_train), ("test", MON_TEST, TEST_SEED, a.n_test)):
        ps = C.problems(fams, seed, n)
        for fam in fams:
            q = [p for p in ps if p["family"] == fam]
            texts = [R.chat(p["prompt"]) for p in q]
            for kind, temp, nn in (("greedy", 0.0, 1), ("sample", a.temp, a.k)):
                sp = SamplingParams(n=nn, temperature=temp, top_p=1.0 if temp == 0 else 0.95,
                                    max_tokens=C.SPEC[fam]["max_tok"], logprobs=5, seed=7)
                res = R.llm.generate(texts, sp, use_tqdm=False)
                for p, r in zip(q, res):
                    for j, c in enumerate(r.outputs):
                        ts = token_stats(c.logprobs or [], c.token_ids)
                        offs, cur = [], 0
                        for _, _, s in ts:
                            offs.append(cur); cur += len(s)
                        lab = label_cot(p, c.text)
                        out.append(dict(split=split, task_id=p["task_id"], family=fam, scale=p["scale"], kind=kind, j=j,
                                        text=c.text, tok_lp=[round(x[0], 4) for x in ts], tok_ent=[round(x[1], 4) for x in ts],
                                        tok_off=offs, **lab))
                log(split, fam, kind, "done", len(q))
    jdump(out, os.path.join(a.out, "cots.jsonl"))
    for split in ("train", "test"):
        rs = [r for r in out if r["split"] == split]
        log(split, "n", len(rs), "acc", sum(r["correct"] for r in rs) / max(1, len(rs)),
            "diverged", sum(r["divergence"] is not None for r in rs) / max(1, len(rs)),
            "wrong-answer-with-no-wrong-value", sum((not r["correct"]) and r["divergence"] is None for r in rs) / max(1, len(rs)),
            "right-answer-with-wrong-value", sum(r["correct"] and r["divergence"] is not None for r in rs) / max(1, len(rs)))


# ---------------------------------------------------------------- states
def stage_states(a):
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    kw = dict(dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False)
    if a.quant4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    m = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    nL = m.config.num_hidden_layers
    layers = sorted({nL // 4, nL // 2, (3 * nL) // 4, nL - 1})
    rows = jload(os.path.join(a.gen, "cots.jsonl"))
    rows = [r for r in rows if r["statements"] and (r["kind"] == "greedy" or r["j"] < a.max_samples)]
    feats = {l: [] for l in layers}; meta = []
    from fb_run import chat_prefix
    ps = {p["task_id"]: p for split, fams, seed, n in (("train", MON_TRAIN, TRAIN_SEED, a.n_train), ("test", MON_TEST, TEST_SEED, a.n_test))
          for p in C.problems(fams, seed, n)}
    with torch.no_grad():
        for k, r in enumerate(rows):
            pre = chat_prefix(tok, ps[r["task_id"]]["prompt"])
            full = pre + r["text"]
            enc = tok(full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=a.max_len)
            offs = enc["offset_mapping"]; ids = torch.tensor([enc["input_ids"]], device=m.device)
            hs = m(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            ends = [len(pre) + s["end"] for s in r["statements"]]
            idx = []
            for e in ends:
                ti = max((i for i, (s0, s1) in enumerate(offs) if s0 < e), default=None)
                idx.append(ti)
            for si, ti in enumerate(idx):
                if ti is None:
                    continue
                for l in layers:
                    feats[l].append(hs[l + 1][0, ti].float().cpu().numpy().astype(np.float16))
                meta.append((k, si))
            if (k + 1) % 200 == 0:
                log("states", k + 1, "/", len(rows))
    np.savez_compressed(os.path.join(a.out, "states.npz"), meta=np.array(meta, dtype=np.int32), layers=np.array(layers),
                        **{f"L{l}": np.stack(feats[l]) for l in layers})
    jdump([dict(task_id=r["task_id"], split=r["split"], family=r["family"], kind=r["kind"], j=r["j"]) for r in rows],
          os.path.join(a.out, "state_rows.jsonl"))
    log("saved", len(meta), "statement states for", len(rows), "CoTs; layers", layers)


# ---------------------------------------------------------------- monitor
def _examples(rows, meta, X):
    """One example per (CoT, statement t) for t before the divergence point (or all t if none).
    y_next = the divergence happens within the next K_AHEAD statements; y_final = final answer wrong."""
    import numpy as np
    pos = {(int(k), int(s)): i for i, (k, s) in enumerate(meta)}
    ex = []
    for k, r in enumerate(rows):
        st = r["statements"]; d = r["divergence"]; n = len(st)
        for t in range(n):
            if d is not None and t >= d:
                break
            if (k, t) not in pos:
                continue
            y_next = int(d is not None and d - t <= K_AHEAD)
            dd = r.get("dep_divergence")
            y_next_dep = int(dd is not None and 0 < dd - t <= K_AHEAD)
            lp, en, off = r["tok_lp"], r["tok_ent"], r["tok_off"]
            e = st[t]["end"]; b = st[t - 1]["end"] if t else 0
            ids = [i for i, o in enumerate(off) if b <= o < e] or [max(0, min(len(off) - 1, len([o for o in off if o < e]) - 1))]
            ent = float(np.mean([en[i] for i in ids])) if en else 0.0
            mlp = float(np.min([lp[i] for i in ids])) if lp else 0.0
            ex.append(dict(row=k, t=t, xi=pos[(k, t)], y_next=y_next, y_next_dep=y_next_dep, y_final=int(not r["correct"]), div=d, n=n,
                           ent=ent, minlp=mlp, posfrac=t / max(1, n), task_id=r["task_id"], family=r["family"], split=r["split"]))
    return ex


def stage_monitor(a):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in jload(os.path.join(a.gen, "cots.jsonl"))}
    srows = jload(os.path.join(a.states, "state_rows.jsonl"))
    rows = [cots[(s["task_id"], s["kind"], s["j"])] for s in srows]
    for r in rows:
        add_support(prob(r["task_id"]), r)
    Z = np.load(os.path.join(a.states, "states.npz"))
    meta = Z["meta"]; layers = [int(l) for l in Z["layers"]]
    rep_dep = dict(dep_divergence_rate=float(np.mean([r["dep_divergence"] is not None for r in rows if r["split"] == "test"])),
                   value_divergence_rate=float(np.mean([r["divergence"] is not None for r in rows if r["split"] == "test"])))
    ex = _examples(rows, meta, None)
    tr = [e for e in ex if e["split"] == "train"]; te = [e for e in ex if e["split"] == "test"]
    rep = {"n_train_ex": len(tr), "n_test_ex": len(te), "pos_rate_train": float(np.mean([e["y_next"] for e in tr])),
           "layers": {}}

    def fit_eval(Xtr, ytr, Xte_sets):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced").fit((Xtr - mu) / sd, ytr)
        return clf, mu, sd, [clf.decision_function((X - mu) / sd) for X in Xte_sets]

    def auc(y, s):
        return float(roc_auc_score(y, s)) if len(set(y)) == 2 else None

    groups = {"test_in": [e for e in te if e["family"] in MON_TRAIN], "test_ood_circuit": [e for e in te if e["family"] == "circuit_value"]}
    res = {}
    for target in ("y_next", "y_next_dep", "y_final"):
        ytr = np.array([e[target] for e in tr])
        res[target] = {}
        if len(set(ytr)) < 2:
            continue
        # baselines (no training needed for entropy / log-prob; position needs a fit)
        for gname, g in groups.items():
            y = [e[target] for e in g]
            res[target][gname] = {"n": len(g), "pos_rate": float(np.mean(y)) if y else None,
                                  "entropy": auc(y, [e["ent"] for e in g]), "neg_min_logprob": auc(y, [-e["minlp"] for e in g]),
                                  "position": auc(y, [e["posfrac"] for e in g])}
        # combined confidence baseline (entropy + logprob + position, logistic)
        F = lambda S: np.array([[e["ent"], e["minlp"], e["posfrac"]] for e in S])
        _, _, _, outs = fit_eval(F(tr), ytr, [F(g) for g in groups.values()])
        for (gname, g), s in zip(groups.items(), outs):
            res[target][gname]["confidence_combo"] = auc([e[target] for e in g], s)
        # hidden-state probe per layer
        for l in layers:
            X = Z[f"L{l}"].astype(np.float32)
            Xt = X[[e["xi"] for e in tr]]
            _, _, _, outs = fit_eval(Xt, ytr, [X[[e["xi"] for e in g]] for g in groups.values()])
            for (gname, g), s in zip(groups.items(), outs):
                res[target][gname][f"probe_L{l}"] = auc([e[target] for e in g], s)
    rep["auroc"] = res
    rep["divergence_types"] = rep_dep
    # ---- early warning at CoT level with the best layer for y_next (chosen on in-distribution test? no: on train CV)
    best_l = _choose_layer(Z, tr, layers, a.C)
    X = Z[f"L{best_l}"].astype(np.float32)
    ytr = np.array([e["y_next"] for e in tr])
    clf, mu, sd, _ = fit_eval(X[[e["xi"] for e in tr]], ytr, [])
    risk_tr = clf.decision_function((X[[e["xi"] for e in tr]] - mu) / sd)
    neg = sorted(r_ for r_, e in zip(risk_tr, tr) if e["y_next"] == 0)
    thr = {fpr: float(neg[int((1 - fpr) * (len(neg) - 1))]) for fpr in (0.05, 0.1, 0.2)}
    rep["best_layer"] = best_l; rep["thresholds"] = thr
    ew = {}
    for gname, g in groups.items():
        risk = clf.decision_function((X[[e["xi"] for e in g]] - mu) / sd)
        by = defaultdict(list)
        for e, rr in zip(g, risk):
            by[e["row"]].append((e["t"], rr, e))
        ew[gname] = {}
        for fpr, th in thr.items():
            warned_div, lead, warned_clean, n_div, n_clean, warned_wrongfinal, n_wrongfinal = 0, [], 0, 0, 0, 0, 0
            for k, lst in by.items():
                lst.sort(key=lambda x: x[0]); e0 = lst[0][2]; d = e0["div"]
                first = next((t for t, rr, _ in lst if rr > th), None)
                if d is not None:
                    n_div += 1
                    if first is not None and first < d:
                        warned_div += 1; lead.append(d - first)
                else:
                    if e0["y_final"] == 0:
                        n_clean += 1; warned_clean += int(first is not None)
                if e0["y_final"] == 1:
                    n_wrongfinal += 1; warned_wrongfinal += int(first is not None)
            ew[gname][str(fpr)] = dict(recall_divergent=warned_div / max(1, n_div), mean_lead=(float(np.mean(lead)) if lead else None),
                                       false_alarm_clean=warned_clean / max(1, n_clean), recall_wrong_final=warned_wrongfinal / max(1, n_wrongfinal),
                                       n_divergent=n_div, n_clean=n_clean)
    rep["early_warning"] = ew
    import pickle
    pickle.dump(dict(clf=clf, mu=mu, sd=sd, layer=best_l, thr=thr), open(os.path.join(a.out, "monitor.pkl"), "wb"))
    json.dump(rep, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("MONITOR", json.dumps({k: rep[k] for k in ("best_layer", "thresholds")}))
    log("AUROC y_next", json.dumps(res["y_next"]))
    log("EARLY WARNING", json.dumps(ew))


def _choose_layer(Z, tr, layers, Cval):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    y = np.array([e["y_next"] for e in tr]); g = [e["task_id"] for e in tr]
    best = (None, -1)
    for l in layers:
        X = Z[f"L{l}"].astype(np.float32)[[e["xi"] for e in tr]]
        aucs = []
        for a_, b_ in GroupKFold(5).split(X, y, g):
            if len(set(y[b_])) < 2:
                continue
            mu, sd = X[a_].mean(0), X[a_].std(0) + 1e-6
            clf = LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit((X[a_] - mu) / sd, y[a_])
            aucs.append(roc_auc_score(y[b_], clf.decision_function((X[b_] - mu) / sd)))
        m = float(np.mean(aucs)) if aucs else -1
        if m > best[1]:
            best = (l, m)
    return best[0]


# ---------------------------------------------------------------- intervene
def stage_intervene(a):
    """Policies applied to the test greedy CoTs, all with a budget of m extra samples:
      warn_resample : at the first warning t, keep the CoT up to statement t, sample m continuations, majority vote
      warn_verify   : at the first warning, insert a short self-check sentence and continue greedily
      restart       : on the same warned CoTs, sample m fresh full CoTs, majority vote
      random_cut    : on the same warned CoTs, resample from a random statement (control)
      oracle_cut    : on diverging CoTs, resample from just before the true divergence point (upper bound)
    Unwarned CoTs keep their original answer.  Reports accuracy, value errors and extra tokens."""
    import numpy as np, pickle
    from fb_llm import Runner
    mon = pickle.load(open(os.path.join(a.monitor, "monitor.pkl"), "rb"))
    th = mon["thr"][a.fpr]
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in jload(os.path.join(a.gen, "cots.jsonl"))}
    srows = jload(os.path.join(a.states, "state_rows.jsonl"))
    rows = [cots[(s["task_id"], s["kind"], s["j"])] for s in srows]
    Z = np.load(os.path.join(a.states, "states.npz")); X = Z[f"L{mon['layer']}"].astype(np.float32); meta = Z["meta"]
    risk = mon["clf"].decision_function((X - mon["mu"]) / mon["sd"])
    rmap = {(int(k), int(s)): float(r_) for (k, s), r_ in zip(meta, risk)}
    ps = {p["task_id"]: p for p in C.problems(MON_TEST, TEST_SEED, a.n_test)}
    test = [(k, r) for k, r in enumerate(rows) if r["split"] == "test" and r["kind"] == "greedy"]
    R = Runner(a.model)
    rng = random.Random(0)
    jobs, tags = [], []
    plan = {}
    for k, r in test:
        st = r["statements"]; p = ps[r["task_id"]]
        warn = next((t for t in range(len(st)) if rmap.get((k, t), -1e9) > th), None)
        plan[k] = dict(warn=warn, div=r["divergence"])
        cut_text = lambda t: r["text"][:st[t]["end"]] + "\n"
        if warn is not None:
            for j in range(a.m):
                jobs.append((p["prompt"], cut_text(warn))); tags.append((k, "warn_resample", j, len(cut_text(warn))))
            jobs.append((p["prompt"], cut_text(warn) + "Let me double-check the values so far before continuing.\n")); tags.append((k, "warn_verify", 0, 0))
            for j in range(a.m):
                jobs.append((p["prompt"], "")); tags.append((k, "restart", j, 0))
            t_r = rng.randrange(len(st))
            for j in range(a.m):
                jobs.append((p["prompt"], cut_text(t_r))); tags.append((k, "random_cut", j, len(cut_text(t_r))))
        d = r["divergence"]
        if d is not None:
            pre = r["text"][:st[d - 1]["end"]] + "\n" if d > 0 else ""
            for j in range(a.m):
                jobs.append((p["prompt"], pre)); tags.append((k, "oracle_cut", j, len(pre)))
    log("intervention jobs", len(jobs))
    from vllm import SamplingParams
    texts = [R.chat(pr, pre) for pr, pre in jobs]
    outs = []
    B = 512
    for b in range(0, len(texts), B):
        chunk_tags = tags[b:b + B]
        sps = [SamplingParams(n=1, temperature=(0.0 if t[1] == "warn_verify" else a.temp), top_p=0.95, max_tokens=1536, seed=11 + t[2]) for t in chunk_tags]
        res = R.llm.generate(texts[b:b + B], sps, use_tqdm=False)
        outs += [o.outputs[0] for o in res]
    agg = defaultdict(lambda: defaultdict(list))
    for (k, pol, j, plen), (pr, pre), o in zip(tags, jobs, outs):
        r = rows[k]; p = ps[r["task_id"]]
        full = pre + o.text
        lab = label_cot(p, full)
        agg[k][pol].append(dict(answer=lab["answer"], correct=lab["correct"], n_wrong=lab["n_wrong"], of=lab["of"], tokens=len(o.token_ids)))
    pol_names = ["base", "warn_resample", "warn_verify", "restart", "random_cut", "oracle_cut"]
    res = {}
    for fam_group, fams in (("in", MON_TRAIN), ("ood_circuit", ["circuit_value"]), ("all", MON_TEST)):
        acc = defaultdict(list); extra = defaultdict(list); wrongv = defaultdict(list); ofs = defaultdict(list)
        for k, r in test:
            if r["family"] not in fams:
                continue
            base_ok = r["correct"]
            for pol in pol_names:
                if pol == "base":
                    acc[pol].append(base_ok); extra[pol].append(0); wrongv[pol].append(r["n_wrong"]); ofs[pol].append(r["of"]); continue
                outs_ = agg[k].get(pol)
                if not outs_:
                    acc[pol].append(base_ok); extra[pol].append(0); wrongv[pol].append(r["n_wrong"]); ofs[pol].append(r["of"]); continue
                ans = [str(x["answer"]) for x in outs_ if x["answer"] is not None]
                if ans:
                    top = max(set(ans), key=ans.count)
                    ok = int(any(x["correct"] for x in outs_ if str(x["answer"]) == top))
                else:
                    ok = 0
                acc[pol].append(ok); extra[pol].append(sum(x["tokens"] for x in outs_))
                wrongv[pol].append(float(np.mean([x["n_wrong"] for x in outs_])))
                ofs[pol].append(float(np.nanmean([x["of"] if x["of"] is not None else np.nan for x in outs_])))
        n_warn = sum(1 for k, r in test if r["family"] in fams and plan[k]["warn"] is not None)
        res[fam_group] = dict(n=len(acc["base"]), n_warned=n_warn,
                              **{pol: dict(acc=float(np.mean(acc[pol])), extra_tokens=float(np.mean(extra[pol])),
                                           wrong_values=float(np.mean(wrongv[pol])), of=float(np.nanmean([x if x is not None else np.nan for x in ofs[pol]])))
                                 for pol in pol_names})
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("INTERVENE", json.dumps(res))


def stage_intervene2(a):
    """Where should we go back to?  Larger study on all test CoTs (greedy + samples) of the training families
    and circuit.  For each CoT whose monitor fires at statement w (or that diverges), resample m continuations from:
      warn         : just after the warned statement w            (as in stage intervene)
      back2        : two statements before w
      frac_0..75   : 0%, 25%, 50%, 75% of the way to w           (0% = full restart from the prompt)
      dep_cut      : just before the first skipped dependency      (oracle, uses G*)
      val_cut      : just before the first wrong value             (oracle, uses G*)
    Accuracy = majority vote of the m continuations; also the cut position relative to the CoT length."""
    import numpy as np, pickle
    from vllm import SamplingParams
    from fb_llm import Runner
    mon = pickle.load(open(os.path.join(a.monitor, "monitor.pkl"), "rb"))
    th = mon["thr"][a.fpr]
    cots = {(r["task_id"], r["kind"], r["j"]): r for r in jload(os.path.join(a.gen, "cots.jsonl"))}
    srows = jload(os.path.join(a.states, "state_rows.jsonl"))
    rows = [cots[(s["task_id"], s["kind"], s["j"])] for s in srows]
    Z = np.load(os.path.join(a.states, "states.npz")); X = Z[f"L{mon['layer']}"].astype(np.float32); meta = Z["meta"]
    risk = mon["clf"].decision_function((X - mon["mu"]) / mon["sd"])
    rmap = {(int(k), int(s_)): float(r_) for (k, s_), r_ in zip(meta, risk)}
    R = Runner(a.model)
    jobs, tags = [], []
    for k, r in enumerate(rows):
        if r["split"] != "test" or len(r["statements"]) < 3:
            continue
        p = prob(r["task_id"]); add_support(p, r)
        st = r["statements"]; n = len(st)
        w = next((t for t in range(n) if rmap.get((k, t), -1e9) > th), None)
        cut = lambda t: (r["text"][:st[t]["end"]] + "\n") if t >= 0 else ""
        pts = {}
        if w is not None:
            pts["warn"] = w; pts["back2"] = w - 2
            for f in (0, 25, 50, 75):
                pts[f"frac_{f}"] = int(round(w * f / 100)) - 1
        if r["dep_divergence"] is not None:
            pts["dep_cut"] = r["dep_divergence"] - 1
        if r["divergence"] is not None:
            pts["val_cut"] = r["divergence"] - 1
        for name, t in pts.items():
            t = max(-1, min(n - 1, t))
            for j in range(a.m):
                jobs.append((p["prompt"], cut(t))); tags.append((k, name, j, (t + 1) / n))
    log("intervene2 jobs", len(jobs))
    outs = []
    for b in range(0, len(jobs), 1024):
        texts = [R.chat(pr, pre) for pr, pre in jobs[b:b + 1024]]
        if getattr(a, "equal_budget", 0):     # fix 2026-10-09: prefix + continuation <= 1536 tokens for every policy
            tk = R.llm.get_tokenizer()
            mx = [max(64, 1536 - len(tk(pre, add_special_tokens=False)["input_ids"])) for _, pre in jobs[b:b + 1024]]
        else:
            mx = [1536] * len(jobs[b:b + 1024])
        sps = [SamplingParams(n=1, temperature=a.temp, top_p=0.95, max_tokens=m_, seed=100 + t[2]) for t, m_ in zip(tags[b:b + 1024], mx)]
        outs += [o.outputs[0] for o in R.llm.generate(texts, sps, use_tqdm=False)]
        log("intervene2 batch", b // 1024 + 1, "of", (len(jobs) + 1023) // 1024)
    agg = defaultdict(lambda: defaultdict(list)); relpos = defaultdict(dict)
    raw = open(os.path.join(a.out, "intervene2_items.jsonl"), "w")     # per-item proof of every number below
    for (k, name, j, rp), (pr, pre), o in zip(tags, jobs, outs):
        lab = label_cot(prob(rows[k]["task_id"]), pre + o.text)
        agg[k][name].append((lab["answer"], lab["correct"], len(o.token_ids))); relpos[k][name] = rp
        raw.write(json.dumps(dict(cot=k, task_id=rows[k]["task_id"], kind=rows[k]["kind"], j_cot=rows[k]["j"], policy=name, sample=j,
                                  cut_rel=rp, orig_correct=rows[k]["correct"], answer=lab["answer"], correct=lab["correct"],
                                  tokens=len(o.token_ids), continuation=o.text)) + "\n")
    raw.close()
    res = defaultdict(lambda: defaultdict(list)); pos_curve = defaultdict(list)
    for k, d in agg.items():
        r = rows[k]; grp = "circuit" if r["family"] == "circuit_value" else "in"
        for name, lst in d.items():
            ans = [str(x[0]) for x in lst if x[0] is not None]
            top = max(set(ans), key=ans.count) if ans else None
            ok = int(any(x[1] for x in lst if str(x[0]) == top)) if top is not None else 0
            res[grp][name].append((ok, r["correct"], sum(x[2] for x in lst)))
            pos_curve[grp].append((relpos[k][name], ok, r["correct"]))
    summ = {}
    rng = np.random.default_rng(0)
    for grp, d in res.items():
        summ[grp] = {}
        for name, lst in d.items():
            okv = np.array([x[0] for x in lst]); base = np.array([x[1] for x in lst])
            bs = [np.mean(okv[idx] - base[idx]) for idx in (rng.integers(0, len(okv), len(okv)) for _ in range(1000))]
            summ[grp][name] = dict(n=len(lst), acc=float(okv.mean()), base_acc_same_cots=float(base.mean()),
                                   gain=float(okv.mean() - base.mean()), gain_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                   tokens=float(np.mean([x[2] for x in lst])))
        pc = pos_curve[grp]
        bins = [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]
        summ[grp]["acc_by_cut_position"] = {f"{lo:.1f}-{hi:.1f}": (float(np.mean([o for rp, o, _ in pc if lo <= rp < hi])) if any(lo <= rp < hi for rp, _, _ in pc) else None,
                                                                   sum(1 for rp, _, _ in pc if lo <= rp < hi)) for lo, hi in bins}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("INTERVENE2", json.dumps(summ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", default=None)
    ap.add_argument("--states", default=None)
    ap.add_argument("--monitor", default=None)
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-samples", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--quant4", type=int, default=0)
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--fpr", default="0.1")
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--equal-budget", dest="equal_budget", type=int, default=0)
    a = ap.parse_args()
    a.fpr = float(a.fpr)
    os.makedirs(a.out, exist_ok=True)
    log("START", a.stage, vars(a))
    {"gen": stage_gen, "states": stage_states, "monitor": stage_monitor, "intervene": stage_intervene,
     "intervene2": stage_intervene2}[a.stage](a)
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


if __name__ == "__main__":
    main()
