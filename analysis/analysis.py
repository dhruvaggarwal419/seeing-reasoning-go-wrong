"""Why-results-differ analysis for sections/analysis.tex and sections/app_examples.tex.

Light CPU only: reads saved run files under ../dgx_runs/runs and regenerates the synthetic problems
(deterministic generators, no model).  No model inference.  Prints a report; set ANALYSIS_OUT=<file> to also save all numbers as JSON.

Run:  python3 analysis.py            (from the paper folder)
"""
import glob, json, math, os, random, re, sys, gzip
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "dgx_runs", "runs")
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "code", "src"))
import warnings; warnings.filterwarnings("ignore")
import fb_math as FM

MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B-Instruct", "Phi-3.5-mini-instruct", "Yi-1.5-9B-Chat", "Mistral-7B-Instruct-v0.3"]
OUT = {}


def J(p):
    p = os.path.join(RUNS, p)
    return json.load(open(p)) if os.path.exists(p) else None


def JL(p):
    p = os.path.join(RUNS, p)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def mean(v):
    v = [x for x in v if x is not None and x == x]
    return sum(v) / len(v) if v else None


def spearman(a, b):
    def rk(x):
        o = sorted(range(len(x)), key=lambda i: x[i]); r = [0] * len(x); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rk(a), rk(b); ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


# ------------------------------------------------------------- A. monitor strength vs repair benefit
A = {}
for m in MODELS:
    b = J(f"mboot__{m}/summary.json"); mm = J(f"mmon__{m}/summary.json"); it = J(f"mint__{m}/summary.json"); m2 = J(f"mint2__{m}/summary.json")
    A[m] = dict(probe=g(b, "y_next", "test_in", "probe", "auc"), combo=g(b, "y_next", "test_in", "combo", "auc"),
                gain=g(b, "y_next", "test_in", "probe_minus_combo", "mean"), gain_ci=g(b, "y_next", "test_in", "probe_minus_combo", "ci"),
                entropy_auc=g(b, "y_next", "test_in", "entropy", "auc"),
                minlp_auc=g(mm, "auroc", "y_next", "test_in", "neg_min_logprob"),
                recall=g(mm, "early_warning", "test_in", "0.1", "recall_divergent"), fa=g(mm, "early_warning", "test_in", "0.1", "false_alarm_clean"),
                n_clean=g(mm, "early_warning", "test_in", "0.1", "n_clean"), lead=g(mm, "early_warning", "test_in", "0.1", "mean_lead"),
                mint_n=g(it, "in", "n"), mint_warned=g(it, "in", "n_warned"),
                **{f"mint_{k}": g(it, "in", k, "acc") for k in ("base", "warn_resample", "warn_verify", "restart", "random_cut", "oracle_cut")},
                mint2=({k: dict(gain=v["gain"], ci=v["gain_ci"], n=v["n"], base=v["base_acc_same_cots"]) for k, v in m2["in"].items() if isinstance(v, dict) and "gain" in v} if m2 else None),
                mint2_pos=(g(m2, "in", "acc_by_cut_position") if m2 else None))
OUT["A_monitor_repair"] = A

# ------------------------------------------------------------- B/C. statement-level stats from mgen (test split)
import fb_core as C
import networkx as nx
PROBS = {}
for fams, seed, n in ((["lis", "shortest_path"], 101, 40), (["lis", "shortest_path", "circuit_value"], 3030, 20)):
    for p in C.problems(fams, seed, n):
        PROBS[p["task_id"]] = p

B = {}
for m in MODELS:
    rows = [r for r in JL(f"mgen__{m}/cots.jsonl") if r["split"] == "test"]
    an_ref = defaultdict(Counter); acc_f = defaultdict(list)
    an_f = defaultdict(Counter); an_s = defaultdict(Counter); n_f = Counter(); n_s = Counter()
    ent_wrong, ent_right, ent_pre, ent_clean, lp_wrong, lp_right = [], [], [], [], [], []
    unsup, tot_st = 0, 0
    gap_rows = []   # (d_val, d_dep, correct) for LIS and shortest-path test CoTs with >= 3 statements (the mint2 set)
    nw_vals_lis, tr_vals_lis = [], []
    for r in rows:
        p = PROBS[r["task_id"]]; G = p["G"]; key = {str(n): n for n in G.nodes}
        an = G.graph["answer_node"]; anc = nx.ancestors(G, an) | {an}
        stated = {s["node"] for s in r["statements"]}
        anc_s = {str(n) for n in anc if G.nodes[n].get("kind") != "lit"}
        has_wrong = r["divergence"] is not None
        fam, sc = r["family"], (r["family"], r["scale"])
        n_f[fam] += 1; n_s[sc] += 1; acc_f[fam].append(r["correct"]); acc_f["all"].append(r["correct"])
        if not r["correct"]:
            cat = "wrong_value" if has_wrong else ("omission" if not anc_s <= stated else "unfaithful_final")
            an_f[fam][cat] += 1; an_s[sc][cat] += 1
            # refined: an omission with no parsable statement at all means the named-value format was not used
            rc = ("omission_no_statements" if not r["statements"] else "omission_partial") if cat == "omission" else cat
            an_ref[fam][rc] += 1; an_ref["all"][rc] += 1
        # supported statements (dependency divergence) and statement-level confidence
        seen = set(); ddep = None
        off, ent, lp = r["tok_off"], r["tok_ent"], r["tok_lp"]
        d = r["divergence"]
        for k, st in enumerate(r["statements"]):
            nd = key.get(st["node"])
            par = [u for u in G.predecessors(nd) if G.nodes[u].get("kind") != "lit"] if nd is not None else []
            ok_sup = all(str(u) in seen for u in par)
            tot_st += 1; unsup += int(not ok_sup); seen.add(st["node"])
            if not ok_sup and ddep is None:
                ddep = k
            b0 = r["statements"][k - 1]["end"] if k else 0
            ids = [i for i, o in enumerate(off) if b0 <= o < st["end"]]
            if not ids:
                continue
            e = sum(ent[i] for i in ids) / len(ids); mlp = min(lp[i] for i in ids)
            if has_wrong:
                (ent_wrong if not st["correct"] else ent_right).append(e)
                (lp_wrong if not st["correct"] else lp_right).append(mlp)
            # monitor-style: statements 1..3 before the divergence vs statements of fully clean CoTs
            if d is not None and 0 < d - k <= 3:
                ent_pre.append(e)
            if d is None and r["correct"]:
                ent_clean.append(e)
        if fam != "circuit_value" and len(r["statements"]) >= 3:
            gap_rows.append((d, ddep, int(r["correct"])))
        if fam == "lis":
            for v in anc:
                if str(v) in stated or G.nodes[v].get("kind") == "lit":
                    continue
                if any(key.get(s["node"]) in G.successors(v) for s in r["statements"]):
                    nw_vals_lis.append(int(G.nodes[v]["val"]))
    for r in JL(f"mgen__{m}/cots.jsonl"):
        if r["split"] == "train" and r["family"] == "lis":
            p = PROBS[r["task_id"]]; key = {str(n): n for n in p["G"].nodes}
            tr_vals_lis += [int(p["G"].nodes[key[s["node"]]]["val"]) for s in r["statements"]]
    mode = Counter(tr_vals_lis).most_common(1)[0][0] if tr_vals_lis else None
    rmean = round(mean(tr_vals_lis)) if tr_vals_lis else None
    wrong_rows = [x for x in gap_rows if not x[2]]
    both = [x for x in gap_rows if x[0] is not None and x[1] is not None]
    B[m] = dict(n=len(rows),
                anatomy_refined={f: {k: v / sum(c.values()) for k, v in c.items()} | {"n_wrong": sum(c.values())} for f, c in an_ref.items()},
                acc_family={f: mean(v) for f, v in acc_f.items()},
                gap_n=len(gap_rows), gap_wrong_n=len(wrong_rows),
                wrong_with_dval=(sum(x[0] is not None for x in wrong_rows) / len(wrong_rows) if wrong_rows else None),
                wrong_with_ddep=(sum(x[1] is not None for x in wrong_rows) / len(wrong_rows) if wrong_rows else None),
                dep_before_val=(sum(x[1] < x[0] for x in both) / len(both) if both else None), n_both=len(both),
                scg=mean([x[0] - x[1] for x in both]),
                anatomy_family={f: {k: v / sum(c.values()) for k, v in c.items()} | {"n_wrong": sum(c.values()), "n": n_f[f]} for f, c in an_f.items()},
                anatomy_scale={f"{f}|{s}": {k: v / sum(c.values()) for k, v in c.items()} | {"n_wrong": sum(c.values()), "n": n_s[(f, s)]} for (f, s), c in sorted(an_s.items())},
                ent_wrong=mean(ent_wrong), ent_right=mean(ent_right), ent_pre=mean(ent_pre), ent_clean=mean(ent_clean),
                minlp_wrong=mean(lp_wrong), minlp_right=mean(lp_right), n_wrong_st=len(ent_wrong),
                share_wrong_st_lowent=(sum(e < 0.05 for e in ent_wrong) / len(ent_wrong) if ent_wrong else None),
                share_right_st_lowent=(sum(e < 0.05 for e in ent_right) / len(ent_right) if ent_right else None),
                sdr=unsup / max(1, tot_st),
                lis_never_written_n=len(nw_vals_lis), lis_train_mode=mode, lis_train_round_mean=rmean,
                lis_never_written_mode_rate=(sum(v == mode for v in nw_vals_lis) / len(nw_vals_lis) if nw_vals_lis else None),
                lis_never_written_roundmean_rate=(sum(v == rmean for v in nw_vals_lis) / len(nw_vals_lis) if nw_vals_lis else None),
                lis_never_written_values=dict(Counter(nw_vals_lis)))
OUT["B_statements"] = B
EX = json.load(open(os.path.join(RUNS, "_explain", "explain.json")))
OUT["explain_synth"] = {m: EX[m]["synthetic"] for m in MODELS if m in EX}
OUT["sci"] = {m: g(J(f"mmulti__{m}/summary.json"), "silent_computation") for m in MODELS}

# ------------------------------------------------------------- D/E. ledgers and the checker
def lenient(t):
    a = FM.parse_answer(t)
    if a is not None:
        return a
    b = re.findall(r"\\boxed\{\s*\$?(-?[\d,]*\.?\d+)", t)
    if b:
        return FM.num(b[-1])
    m = re.findall(r"answer:[^\n]*?(-?\d[\d,]*\.?\d*)", t, flags=re.I)
    return FM.num(m[-1]) if m else None


GW = [json.loads(l) for l in gzip.open(os.path.join(ROOT, "dgx_runs", "data", "graphword", "graphword_test.jsonl.gz"), "rt")]
random.Random(0).shuffle(GW)


def gw_node_of(desc, gw):
    """Ledger line description -> GraphWord node (longest label whose colour/shape word appears)."""
    best = None
    for nd in gw["nodes"]:
        lab = nd["label"].replace("the ", "").strip()
        if lab and lab in desc and (best is None or len(lab) > len(best["label"])):
            best = nd
    return best


D = {}
for d in sorted(glob.glob(os.path.join(RUNS, "math__*"))):
    tag = os.path.basename(d)[6:]
    if "checker" in tag or "Llama" in tag:
        continue
    rows = JL(f"math__{tag}/math.jsonl")
    if not rows:
        continue
    n = len(rows)
    by = defaultdict(lambda: dict(n=0, ledger_right=0, repair=0, restart=0, rep_only=0, rst_only=0, f_first=0))
    slips, selfref, bracket_lit, fwd = 0, 0, 0, 0
    order_n = 0
    for r in rows:
        L, f, why = FM.check_ledger(r["q"], r["ledger_text"])
        slips += any(x.get("format_slip") for x in L)
        if f is None:
            continue
        b = by[why]; b["n"] += 1; b["ledger_right"] += int(r["ledger"]); b["repair"] += int(r["repair"]); b["restart"] += int(r["restart"])
        b["rep_only"] += int(r["repair"] and not r["restart"]); b["rst_only"] += int(r["restart"] and not r["repair"]); b["f_first"] += int(f == 0)
        if why == "order":
            order_n += 1
            k = L[f]["k"]; raw = r["ledger_text"][L[f]["start"]:].split("\n")[0]
            refs = [int(x) for x in re.findall(r"\[(\d+)\]", raw.split(":", 1)[1] if ":" in raw else raw)]
            qn = FM.question_numbers(r["q"])
            if k in refs:
                selfref += 1
            elif any(float(j) in qn and j not in [x["k"] for x in L[:f]] for j in refs):
                bracket_lit += 1
            else:
                fwd += 1
    res = dict(n=n, plain=mean([float(r["plain"]) for r in rows]), plain_lenient=mean([float(FM.correct(lenient(r["plain_text"]), r["gold"])) for r in rows]),
               plain_no_answer_line=sum(FM.parse_answer(r["plain_text"]) is None for r in rows),
               ledger=mean([float(r["ledger"]) for r in rows]), repair=mean([float(r["repair"]) for r in rows]), restart=mean([float(r["restart"]) for r in rows]),
               by_type={k: dict(v) for k, v in by.items()}, format_slip_ledgers=slips,
               order_selfref=selfref, order_bracketed_question_number=bracket_lit, order_other=fwd)
    if tag.endswith("__graphword"):
        # line-level diagnosis against the true story graph
        st = Counter(); dist_use = 0; skip_start = 0
        for i, r in enumerate(rows):
            gw = GW[i]
            assert gw["question"] == r["q"]
            L, f, why = FM.check_ledger(r["q"], r["ledger_text"])
            dvals = {nd["value"] for nd in gw["nodes"] if nd["distractor"]}
            nvals = {nd["value"] for nd in gw["nodes"] if not nd["distractor"]}
            if any(x["value"] in dvals and x["value"] not in nvals for x in L if x["value"] is not None):
                dist_use += 1
            if f is None or f >= len(L):
                continue
            raw = r["ledger_text"][L[f]["start"]:].split("\n")[0]
            mm = FM._LINE2.match(raw); desc = mm.group(2) if mm else ""
            nd = gw_node_of(desc, gw)
            v = L[f]["value"]
            right_val = nd is not None and v is not None and abs(v - nd["value"]) < 1e-6
            st[(why, "value right for its node" if right_val else ("value wrong" if nd else "node not matched"))] += 1
            if why == "order" and nd is not None and not nd["parents"]:
                skip_start += 1
        res["gw_fail_line"] = {f"{a}|{b}": c for (a, b), c in st.items()}
        res["gw_distractor_use_rate"] = dist_use / n
        res["gw_order_on_start_node"] = skip_start
    D[tag] = res
OUT["D_math"] = D

# ------------------------------------------------------------- F. error injection
F = {}
for m in MODELS:
    s = J(f"mathdtmi__{m}/summary.json"); rows = JL(f"mathdtmi__{m}/mathdtmi.jsonl")
    if not s:
        continue
    nd = [r for r in rows if r["nondesc_written"]]
    F[m] = dict(s, n_with_nondesc=len(nd), n_with_desc=sum(1 for r in rows if r["desc_written"]),
                leak_lines=sum(r["leak"] for r in nd), nondesc_lines=sum(r["nondesc_written"] for r in nd))
plain = [D[m]["plain"] for m in MODELS]; plain_l = [D[m]["plain_lenient"] for m in MODELS]
rev = [F[m]["revert_rate"] for m in MODELS]; hit = [F[m]["hit_rate"] for m in MODELS]
OUT["F_dtmi"] = F
OUT["F_spearman"] = dict(gain_vs_oracle_minus_restart=spearman([A[m]["gain"] for m in MODELS], [A[m]["mint_oracle_cut"] - A[m]["mint_restart"] for m in MODELS]),
                         gain_vs_warn_minus_restart=spearman([A[m]["gain"] for m in MODELS], [A[m]["mint_warn_resample"] - A[m]["mint_restart"] for m in MODELS]),revert_vs_plain=spearman(rev, plain), revert_vs_plain_lenient=spearman(rev, plain_l),
                         hit_vs_plain=spearman(hit, plain), revert_vs_probe_gain=spearman(rev, [A[m]["gain"] for m in MODELS]))

# Yi: what happens in the continuations with a leak
yi_rows = JL("mathdtmi__Yi-1.5-9B-Chat/mathdtmi.jsonl")
yi_math = {r["id"]: r for r in JL("math__Yi-1.5-9B-Chat/math.jsonl")}
restarts = 0; leak_restart = 0; nd_rows = 0
for r in yi_rows:
    ks = [int(x) for x in re.findall(r"^\s*\[\s*(\d+)\s*\]", r["cont"], flags=re.M)]
    rewrote = bool(ks) and min(ks) <= 1   # continuation starts the ledger again from [1]
    restarts += rewrote
    if r["nondesc_written"]:
        nd_rows += 1; leak_restart += int(rewrote and r["leak"] > 0)
OUT["F_yi"] = dict(n=len(yi_rows), cont_restarts_from_line1=restarts, rows_with_nondesc=nd_rows, leak_and_restart=leak_restart)
cr = {}
for m in MODELS:
    rows = JL(f"mathdtmi__{m}/mathdtmi.jsonl"); c = 0
    for r in rows:
        ks = [int(x) for x in re.findall(r"^\s*\[\s*(\d+)\s*\]", r["cont"], flags=re.M)]
        c += bool(ks) and min(ks) <= 1
    cr[m] = dict(n=len(rows), cont_restarts_from_line1=c)
OUT["F_restart_share"] = cr

# ------------------------------------------------------------- print
P = lambda x, d=2: "--" if x is None else f"{x:.{d}f}"
print("A. monitor vs repair")
for m in MODELS:
    a = A[m]
    print(f"{m:26s} probe {P(a['probe'])} combo {P(a['combo'])} gain {P(a['gain'])} {[round(x, 2) for x in a['gain_ci']]} "
          f"mint n={a['mint_n']} base {P(a['mint_base'])} warn {P(a['mint_warn_resample'])} restart {P(a['mint_restart'])} rand {P(a['mint_random_cut'])} oracle {P(a['mint_oracle_cut'])}"
          + (f" | mint2 warn {P(a['mint2']['warn']['gain'])} restart {P(a['mint2']['frac_0']['gain'])} oracle {P(a['mint2']['val_cut']['gain'])}" if a["mint2"] else ""))
print("B. entropy / confidence")
for m in MODELS:
    b = B[m]
    print(f"{m:26s} ent wrong {P(b['ent_wrong'], 3)} right {P(b['ent_right'], 3)} pre {P(b['ent_pre'], 3)} clean {P(b['ent_clean'], 3)} minlp wrong {P(b['minlp_wrong'], 3)} right {P(b['minlp_right'], 3)} "
          f"lowent wrong {P(b['share_wrong_st_lowent'])} right {P(b['share_right_st_lowent'])} entAUC {P(A[m]['entropy_auc'])} minlpAUC {P(A[m]['minlp_auc'])} SDR {P(b['sdr'])}")
    print(f"{'':26s} set n {b['gap_n']} wrong {b['gap_wrong_n']} wrong-with-dval {P(b['wrong_with_dval'])} wrong-with-ddep {P(b['wrong_with_ddep'])} dep<val {P(b['dep_before_val'])} of {b['n_both']} SCG {P(b['scg'])}")
    a = A[m]; print(f"{'':26s} oracle-restart (mint in) {P(a['mint_oracle_cut'] - a['mint_restart'])} warn-restart {P(a['mint_warn_resample'] - a['mint_restart'])} restart-base {P(a['mint_restart'] - a['mint_base'])}")
print("C. anatomy by family / scale")
for m in MODELS:
    print(m, json.dumps({k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in B[m]["anatomy_family"].items()}))
    print("   ", json.dumps({k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in B[m]["anatomy_scale"].items()}))
# ------------------------------------------------------------- C3. LIS anatomy with a tolerant statement parser
_LISX = re.compile(r"dp\s*\[\s*(\d+)\s*\]\s*=")
def lis_statements_tolerant(p, cot, keep="last"):
    """Like fb_monitor.statements for LIS, but strips markdown (backticks, bold) and trailing remarks such as
    '(only the element 40)' before reading the last '= integer' of the line.  keep='first' copies the rule of the
    main parser (first value per node); keep='last' uses the value the CoT settles on (CoTs that update dp[i]
    several times write intermediate maxima first)."""
    G = p["G"]; out, seen = {}, set()
    for m_ in _LISX.finditer(cot):
        lab = int(m_.group(1))
        nl = cot.find("\n", m_.end()); eol = nl if nl != -1 else len(cot)
        seg = cot[m_.start():eol].replace("`", "").replace("*", "").replace("$", "").strip()
        nxt = _LISX.search(seg, 1)                      # several assignments on one line: keep the first
        if nxt:
            seg = seg[:nxt.start()]
        prev = None
        while prev != seg:                              # drop trailing remarks: '(only the element 40)', '→ ...'
            prev = seg
            seg = re.sub(r"\s*\([^()]*\)\s*[.,;]?\s*$", "", seg)
            seg = re.sub(r"\s*(→|->|—|because|since|as)\s.*$", "", seg)
        t = re.search(r"=\s*(-?\d+)\s*[.,;]?\s*$", seg.strip())
        if not t or lab not in G.nodes or (keep == "first" and lab in seen):
            continue
        seen.add(lab); v = int(t.group(1))
        out[lab] = dict(node=str(lab), value=v, correct=int(str(v) == G.nodes[lab]["val"]))
    return list(out.values())


C3 = {}
for m, keep in [(m, k) for m in MODELS for k in ("first", "last")]:
    c = Counter(); zero_before = zero_after = 0; nwr = 0
    for r in JL(f"mgen__{m}/cots.jsonl"):
        if r["split"] != "test" or r["family"] != "lis":
            continue
        p = PROBS[r["task_id"]]; G = p["G"]
        st = lis_statements_tolerant(p, r["text"], keep)
        zero_before += not r["statements"]; zero_after += not st
        if r["correct"]:
            continue
        nwr += 1
        an = G.graph["answer_node"]; anc = {str(n) for n in (nx.ancestors(G, an) | {an}) if G.nodes[n].get("kind") != "lit"}
        stated = {x["node"] for x in st}
        cat = "wrong_value" if any(not x["correct"] for x in st) else ("omission_no_statements" if not st else ("omission_partial" if not anc <= stated else "unfaithful_final"))
        c[cat] += 1
    C3[f"{m}|{keep}"] = dict(n_wrong=nwr, zero_statement_cots_strict=zero_before, zero_statement_cots_tolerant=zero_after, **{k: v / max(1, nwr) for k, v in c.items()})
OUT["C3_lis_tolerant"] = C3
print("C3. LIS wrong answers with a tolerant parser")
for m in C3:
    print(m, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in C3[m].items()})
# ------------------------------------------------------------- C4. truncation at the generation budget
CAP = {f: C.SPEC[f]["max_tok"] for f in ("lis", "shortest_path", "circuit_value")}
C4 = {}
for m in MODELS:
    t = defaultdict(lambda: [0, 0, 0, 0])   # family -> [n, truncated, n_wrong, truncated among wrong]
    for r in JL(f"mgen__{m}/cots.jsonl"):
        if r["split"] != "test":
            continue
        tr = len(r["tok_lp"]) >= CAP[r["family"]] - 2
        for f in (r["family"], "lis+sp" if r["family"] != "circuit_value" else None):
            if f is None:
                continue
            x = t[f]; x[0] += 1; x[1] += tr; x[2] += (not r["correct"]); x[3] += tr and not r["correct"]
    C4[m] = {f: dict(n=x[0], truncated=x[1] / x[0], n_wrong=x[2], truncated_among_wrong=(x[3] / x[2] if x[2] else None)) for f, x in t.items()}
OUT["C4_truncation"] = C4
OUT["F_spearman"]["trunc_vs_warn_minus_restart"] = spearman([C4[m]["lis+sp"]["truncated_among_wrong"] for m in MODELS],
                                                            [A[m]["mint_warn_resample"] - A[m]["mint_restart"] for m in MODELS])
OUT["F_spearman"]["trunc_vs_probe_gain"] = spearman([C4[m]["lis+sp"]["truncated_among_wrong"] for m in MODELS], [A[m]["gain"] for m in MODELS])
print("C4. truncated at the token budget (LIS 1024, shortest path and circuit 1536 tokens)")
for m in MODELS:
    print(m, {f: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()} for f, d in C4[m].items()})
print(json.dumps(OUT["F_spearman"]))
print("C2. refined anatomy (omission split by whether any value statement exists)")
for m in MODELS:
    print(m, {f: {k: round(v, 2) for k, v in d.items()} for f, d in B[m]["anatomy_refined"].items()}, {f: round(v, 2) for f, v in B[m]["acc_family"].items()})
print("SCI baselines")
for m in MODELS:
    b = B[m]; s = OUT["sci"][m]
    print(f"{m:26s} SCI-lis {s['lis']} | never-written n {b['lis_never_written_n']} mode {b['lis_train_mode']} mode-rate {P(b['lis_never_written_mode_rate'])} roundmean {b['lis_train_round_mean']} rate {P(b['lis_never_written_roundmean_rate'])}")
print("D/E. maths")
for k, v in D.items():
    print(k, json.dumps(v))
print("F. dtmi")
for m in MODELS:
    print(m, json.dumps(F[m]))
print(json.dumps(OUT["F_spearman"]), json.dumps(OUT["F_yi"]), json.dumps(cr))


# ------------------------------------------------------------- F2. re-score injections with a bracket-tolerant parser
def dtmi_plans(math_rows, per_problem=2):
    """Exact copy of the planning step of fb_mathdtmi.main (no model): same rng, same order."""
    import fb_mathdtmi as DT
    rng = random.Random(0); plans = []
    for r in math_rows:
        if r["flagged"]:
            continue
        L = DT.parse(r["ledger_text"])
        if len(L) < 3 or [x["k"] for x in L] != list(range(1, len(L) + 1)):
            continue
        refs = {x["k"]: {int(z) for z in DT._REF.findall(x["expr"])} for x in L}
        cands = []
        for x in L[:-1]:
            k = x["k"]; desc, frontier = set(), {k}
            for y in L:
                if refs[y["k"]] & (frontier | desc):
                    desc.add(y["k"])
            if desc:
                cands.append((k, desc))
        rng.shuffle(cands)
        for k, desc in cands[:per_problem]:
            v = L[k - 1]["value"]; v2 = v + max(1.0, round(abs(v) * 0.5))
            vals = {x["k"]: x["value"] for x in L}; vals[k] = v2; exp = {}; ok = True
            for y in L[k:]:
                if y["k"] in desc:
                    nv = DT.evalx(y["expr"], vals)
                    if nv is None:
                        ok = False; break
                    vals[y["k"]] = nv; exp[y["k"]] = nv
                else:
                    exp[y["k"]] = y["value"]
            if not ok:
                continue
            fmt = (lambda z: str(int(z)) if float(z).is_integer() else f"{z:.4g}")
            changed = re.sub(r"=\s*\$?(-?[\d,]*\.?\d+)\s*\$?\s*$", f"= {fmt(v2)}", L[k - 1]["raw"])
            prefix = "\n".join([x["raw"] for x in L[:k - 1]] + [changed]) + "\n"
            plans.append(dict(id=r["id"], k=k, desc=sorted(desc), orig={x["k"]: x["value"] for x in L}, exp=exp, prefix=prefix,
                              noop=(changed == L[k - 1]["raw"]),
                              given=bool(re.fullmatch(r"\$?[\d,]*\.?\d+\s*\$?", L[k - 1]["expr"].strip()))))
    return plans


def dtmi_rescore(tag, tolerant, effective_only=False, given=None):
    import fb_mathdtmi as DT
    plans = dtmi_plans(JL(f"math__{tag}/math.jsonl")); rows = JL(f"mathdtmi__{tag}/mathdtmi.jsonl")
    if len(plans) != len(rows) or any(p["id"] != r["id"] or p["k"] != r["k"] for p, r in zip(plans, rows)):
        return None
    H, R_, L_ = [], [], []; nd = nn = 0
    n_noop = sum(p["noop"] for p in plans)
    noop_changed = mean([float(r["ans_changed"]) for p, r in zip(plans, rows) if p["noop"]])
    ans_ch, ans_fo = [], []
    for p, r in zip(plans, rows):
        if effective_only and p["noop"]:
            continue
        if given is not None and p["given"] != given:
            continue
        ans_ch.append(float(r["ans_changed"]))
        if r["ans_follows"] is not None:
            ans_fo.append(float(r["ans_follows"]))
        cont = re.sub(r"\[\s*(\d+)\s*\]", r"[\1]", r["cont"]) if tolerant else r["cont"]
        got = {x["k"]: x["value"] for x in DT.parse(p["prefix"] + cont)}
        hit = rev = dt = lk = nt = 0
        for j, e in p["exp"].items():
            if j not in got:
                continue
            if j in p["desc"]:
                dt += 1; hit += DT.close(got[j], e); rev += (DT.close(got[j], p["orig"][j]) and not DT.close(e, p["orig"][j]))
            else:
                nt += 1; lk += (not DT.close(got[j], p["orig"][j]))
        if dt:
            H.append(hit / dt); R_.append(rev / dt); nd += 1
        if nt:
            L_.append(lk / nt); nn += 1
    return dict(n=len(plans), n_noop=n_noop, hit_rate=mean(H), revert_rate=mean(R_), leak_rate=mean(L_), n_with_desc=nd, n_with_nondesc=nn,
                answer_changed=mean(ans_ch), answer_follows=mean(ans_fo), noop_answer_changed=noop_changed)


F2 = {m: dict(strict=dtmi_rescore(m, False), tolerant=dtmi_rescore(m, True), tolerant_effective=dtmi_rescore(m, True, True),
              eff_given=dtmi_rescore(m, True, True, True), eff_computed=dtmi_rescore(m, True, True, False)) for m in MODELS}
OUT["F2_dtmi_rescore"] = F2
print("F2. injection re-score (strict parser reproduces the saved summary; tolerant accepts '[2 ]')")
for m in MODELS:
    for k in ("strict", "tolerant_effective", "eff_given", "eff_computed"):
        print(m, k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in F2[m][k].items()})
rev_t = [F2[m]["tolerant_effective"]["revert_rate"] for m in MODELS]
hit_t = [F2[m]["tolerant_effective"]["hit_rate"] for m in MODELS]
OUT["F2_spearman"] = dict(revert_eff_vs_plain=spearman(rev_t, plain), revert_eff_vs_plain_lenient=spearman(rev_t, plain_l),
                          hit_eff_vs_plain=spearman(hit_t, plain), hit_eff_vs_plain_lenient=spearman(hit_t, plain_l),
                          revert_computed_vs_plain=spearman([F2[m]["eff_computed"]["revert_rate"] for m in MODELS], plain),
                          revert_computed_vs_plain_lenient=spearman([F2[m]["eff_computed"]["revert_rate"] for m in MODELS], plain_l),
                          hit_computed_vs_plain=spearman([F2[m]["eff_computed"]["hit_rate"] for m in MODELS], plain),
                          noop_share_vs_plain=spearman([F2[m]["strict"]["n_noop"] / F2[m]["strict"]["n"] for m in MODELS], plain))
print(json.dumps(OUT["F2_spearman"]))
if os.environ.get("ANALYSIS_OUT"):
    json.dump(OUT, open(os.environ["ANALYSIS_OUT"], "w"), indent=1, default=str)
