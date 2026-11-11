"""Evidence for the section 'Why the Results Differ: Mechanisms and Evidence' (sections/why.tex).

Light CPU only.  Reads saved run files (JSON / JSONL) under ../dgx_runs/runs (and ../iitr_runs as a fallback),
runs no model, and uses the project's own parser and checker read-only (code/fb_math.py, code/fb_mathdtmi.py).

Writes
  derived/why.json   every number, grouped by question E1..E9
  why_macros.tex     \\res{why-...} macros used in sections/why.tex
Run:  python3 why_evidence.py      (called by tools/refresh_paper.sh)

E1  why the probe beats the PRM at early warning, and why the PRM wins on finished ledgers
E2  why the synthetic-task monitor is strong for Qwen3 / Phi and weak for Mistral / Qwen2.5
E3  why Mistral-7B is low everywhere
E4  why self-training helps Qwen2.5-7B a lot and Qwen3-8B little
E5  why the step checker beats answer-only (STaR-style) filtering
E6  why going back to the warning point does not beat a restart at equal budget
E7  why check-hint-restart loses to self-consistency
E8  why written steps looked unused before the injection fix
E9  why the hint effect is not significant at the problem level
"""
import json, os, random, re, sys
from collections import Counter, defaultdict
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = [os.path.join(ROOT, "dgx_runs", "runs"), os.path.join(ROOT, "iitr_runs")]
sys.path.insert(0, os.path.join(ROOT, "code"))
import fb_math as FM  # noqa: E402

MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B-Instruct", "Phi-3.5-mini-instruct", "Yi-1.5-9B-Chat", "Mistral-7B-Instruct-v0.3"]
SHORT = {"Qwen3-4B": "q34", "Qwen3-8B": "q38", "Qwen2.5-7B-Instruct": "q25", "Phi-3.5-mini-instruct": "phi",
         "Yi-1.5-9B-Chat": "yi", "Mistral-7B-Instruct-v0.3": "mis"}
TYPES = ["arithmetic", "grounding", "order", "unparsable", "no_answer"]
FORMAT_TYPES = ["grounding", "order", "unparsable", "no_answer"]
NB = 2000
OUT, MAC = {}, {}


# ----------------------------------------------------------------------------------------------- helpers
def path(run, fn):
    for r in RUNS:
        p = os.path.join(r, run, fn)
        if os.path.exists(p):
            return p
    return None


def J(run, fn="summary.json"):
    p = path(run, fn)
    return json.load(open(p)) if p else None


def JL(run, fn):
    p = path(run, fn)
    return [json.loads(l) for l in open(p) if l.strip()] if p else []


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def auc(y, s):
    y = list(y)
    return float(roc_auc_score(y, list(s))) if len(set(y)) == 2 else None


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    from scipy.stats import spearmanr
    return float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).correlation)


def f2(v, d=2):
    return None if v is None else f"{v:.{d}f}"


def pc(v):  # share as a percentage, no decimals
    return None if v is None else f"{100 * v:.0f}\\%"


def put(key, val):
    MAC[f"why-{key}"] = val


def rows_math(run):
    return {r["id"]: r for r in JL(run, "math.jsonl")}


def check(q, text):
    lines, f, why = FM.check_ledger(q, text)
    return lines, f, why


# ----------------------------------------------------------------------------------------------- E1
def e1():
    out = {}
    for m in MODELS:
        P = JL(f"prm__{m}", "prm_items.jsonl"); E = JL(f"mathmon__{m}", "examples.jsonl")
        if not P or not E:
            out[m] = None
            continue
        div = {(e["id"], e["kind"], e["j"], e["t"]): e for e in E}
        te = []
        for p in P:
            e = div.get((p["id"], p["kind"], p["j"], p["t"]))
            if e is None or p["prm_risk"] is None or p["id"] % 2 == 0:
                continue
            te.append((p, e))
        y = [p["y_next"] for p, _ in te]; s = [p["prm_risk"] for p, _ in te]
        neg = [p["prm_risk"] for p, e in te if p["y_next"] == 0]
        clean = [p["prm_risk"] for p, e in te if e["div"] is None and p["y_final"] == 0]
        res = dict(n=len(te), auc_all=auc(y, s), mean_risk_neg=mean(neg), mean_risk_clean=mean(clean))
        for d in (1, 2, 3):
            pos = [p["prm_risk"] for p, e in te if p["y_next"] == 1 and e["div"] is not None and e["div"] - p["t"] == d]
            res[f"d{d}"] = dict(n=len(pos), mean_risk=mean(pos),
                                auc_vs_neg=auc([1] * len(pos) + [0] * len(neg), pos + neg) if pos else None)
        # entropy of the line itself (a free confidence signal) at the same distances, for comparison
        negE = [e["ent"] for p, e in te if p["y_next"] == 0]
        posE = [e["ent"] for p, e in te if p["y_next"] == 1 and e["div"] is not None and e["div"] - p["t"] == 1]
        res["entropy_d1_auc"] = auc([1] * len(posE) + [0] * len(negE), posE + negE) if posE else None
        S = J(f"prm__{m}")
        res["step_y_final"] = g(S, "y_final", "prm_step"); res["cot_prm_min"] = g(S, "cot_level_wrong_answer", "prm_min")
        res["cot_checker"] = g(S, "cot_level_wrong_answer", "checker_flag"); res["step_y_next"] = g(S, "y_next", "prm_step")
        out[m] = res
    OUT["E1"] = out
    ok = [m for m in MODELS if out.get(m)]
    d1 = [out[m]["d1"]["auc_vs_neg"] for m in ok]
    put("e1-n", str(len(ok)))
    put("e1-d1-range", f"{min(d1):.2f}--{max(d1):.2f}")
    d3 = [out[m]["d3"]["auc_vs_neg"] for m in ok]
    put("e1-d3-range", f"{min(d3):.2f}--{max(d3):.2f}")
    put("e1-yfinal-range", f"{min(out[m]['step_y_final'] for m in ok):.2f}--{max(out[m]['step_y_final'] for m in ok):.2f}")
    put("e1-cot-range", f"{min(out[m]['cot_prm_min'] for m in ok):.2f}--{max(out[m]['cot_prm_min'] for m in ok):.2f}")
    for m in ok:
        t = SHORT[m]; r = out[m]
        for d in (1, 2, 3):
            put(f"e1-{t}-d{d}", f2(r[f"d{d}"]["auc_vs_neg"])); put(f"e1-{t}-n{d}", str(r[f"d{d}"]["n"]))
            put(f"e1-{t}-r{d}", f2(r[f"d{d}"]["mean_risk"], 3))
        put(f"e1-{t}-rneg", f2(r["mean_risk_neg"], 3)); put(f"e1-{t}-rclean", f2(r["mean_risk_clean"], 3))
        put(f"e1-{t}-yfinal", f2(r["step_y_final"])); put(f"e1-{t}-cot", f2(r["cot_prm_min"])); put(f"e1-{t}-ent1", f2(r["entropy_d1_auc"]))
        put(f"e1-{t}-all", f2(r["auc_all"]))


# ----------------------------------------------------------------------------------------------- E2
def e2():
    X = J("_explain", "explain.json") or {}
    out = {}
    for m in MODELS:
        x = X.get(m, {}); syn = x.get("synthetic", {}); mon = x.get("monitor", {})
        B = J(f"mboot__{m}"); bt = g(B, "y_next", "test_in")
        ew = g(mon, "early_warning", "test_in", "0.1") or {}
        sweep = g(bt, "sweep") or {}
        lay = {k.split("|")[0]: v for k, v in sweep.items() if k.endswith("|C0.01") and not k.startswith("combo")}
        S = J(f"msilent__{m}")
        k0 = [g(S, "lis", L, "k0", "probe_exact") for L in (g(S, "lis") or {})]
        k0 = [v for v in k0 if v is not None]
        out[m] = dict(acc=syn.get("acc"), ent_wrong=syn.get("entropy_at_wrong"), ent_right=syn.get("entropy_at_right"),
                      n_train_ex=mon.get("n_train_ex"), pos_rate_train=mon.get("pos_rate_train"),
                      n_clean=ew.get("n_clean"), n_div=ew.get("n_divergent"), fa=ew.get("false_alarm_clean"),
                      gain=g(bt, "probe_minus_combo", "mean"), gain_ci=g(bt, "probe_minus_combo", "ci"),
                      probe=g(bt, "probe", "auc"), combo=g(bt, "combo", "auc"),
                      layer_spread=(max(lay.values()) - min(lay.values())) if lay else None,
                      layer_aucs=lay, written_decode=max(k0) if k0 else None)
    OUT["E2"] = out
    gains = [out[m]["gain"] for m in MODELS]
    rho = dict(gain_vs_acc=spearman(gains, [out[m]["acc"] for m in MODELS]),
               gain_vs_nclean=spearman(gains, [out[m]["n_clean"] for m in MODELS]),
               gain_vs_written_decode=spearman(gains, [out[m]["written_decode"] for m in MODELS]),
               gain_vs_layer_spread=spearman(gains, [out[m]["layer_spread"] for m in MODELS]),
               gain_vs_entropy_gap=spearman(gains, [out[m]["ent_right"] - out[m]["ent_wrong"] for m in MODELS]))
    OUT["E2_spearman"] = rho
    for k, v in rho.items():
        put(f"e2-rho-{k.replace('_', '')}", f2(v))
    for m in MODELS:
        t = SHORT[m]; r = out[m]
        put(f"e2-{t}-acc", f2(r["acc"])); put(f"e2-{t}-nclean", str(r["n_clean"])); put(f"e2-{t}-ndiv", str(r["n_div"]))
        put(f"e2-{t}-gain", None if r["gain"] is None else f"{r['gain']:+.2f}")
        put(f"e2-{t}-gainci", None if r["gain_ci"] is None else f"[{r['gain_ci'][0]:.2f}, {r['gain_ci'][1]:.2f}]")
        put(f"e2-{t}-spread", f2(r["layer_spread"])); put(f"e2-{t}-dec", f2(r["written_decode"]))
        put(f"e2-{t}-entw", f2(r["ent_wrong"], 3)); put(f"e2-{t}-entr", f2(r["ent_right"], 3)); put(f"e2-{t}-fa", f2(r["fa"]))
        put(f"e2-{t}-ntr", str(r["n_train_ex"])); put(f"e2-{t}-pos", f2(r["pos_rate_train"])); put(f"e2-{t}-combo", f2(r["combo"]))
        put(f"e2-{t}-probe", f2(r["probe"]))


# ----------------------------------------------------------------------------------------------- E3
def strict_answer(text):  # the first answer parser (only 'Answer: N')
    m = re.findall(r"answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text or "", flags=re.IGNORECASE)
    return FM.num(m[-1]) if m else None


def ledger_profile(R):
    """first-fail types, all-line failure counts and other per-model facts of a set of greedy ledgers"""
    first = Counter(); allfail = Counter(); nl = 0; n_led = 0; selfcite = 0; fl_ok = Counter(); vc = 0
    for r in R.values():
        lines, f, why = check(r["q"], r["ledger_text"])
        n_led += 1; nl += len(lines)
        ans_ok = bool(FM.correct(FM.parse_answer(r["ledger_text"]), r["gold"]))
        if why:
            first[why] += 1
            fl_ok[why] += int(ans_ok)
        vc += int(ans_ok and why is None)
        for L in lines:
            if L["why"]:
                allfail[L["why"]] += 1
        for raw in r["ledger_text"].split("\n"):
            mm = re.match(r"^\s*\[(\d+)\][^:\n]*:(.*)$", raw)
            if mm and re.search(r"\[%s\]" % mm.group(1), mm.group(2)):
                selfcite += 1
                break
    nf = sum(first.values())
    return dict(n=n_led, lines=nl, lines_per_ledger=nl / max(1, n_led), first=dict(first), first_ok=dict(fl_ok),
                flagged=nf, flag_rate=nf / max(1, n_led), vcn=vc, format_share=sum(first[t] for t in FORMAT_TYPES) / max(1, nf),
                arith_per_line=allfail["arithmetic"] / max(1, nl), allfail=dict(allfail), selfcite=selfcite, vcr=vc / max(1, n_led))


def e3():
    X = J("_explain", "explain.json") or {}
    out = {}
    for m in MODELS:
        R = rows_math(f"math__{m}")
        if not R:
            continue
        prof = ledger_profile(R)
        plain_strict = mean([float(FM.correct(strict_answer(r.get("plain_text")), r["gold"])) for r in R.values()])
        plain_len = mean([float(FM.correct(FM.parse_answer(r.get("plain_text") or ""), r["gold"])) for r in R.values()])
        no_ans_line = sum(1 for r in R.values() if strict_answer(r.get("plain_text")) is None)
        led = mean([float(FM.correct(FM.parse_answer(r["ledger_text"]), r["gold"])) for r in R.values()])
        unfl = [r for r in R.values() if check(r["q"], r["ledger_text"])[2] is None]
        acc_unfl = mean([float(FM.correct(FM.parse_answer(r["ledger_text"]), r["gold"])) for r in unfl])
        out[m] = dict(prof, plain_strict=plain_strict, plain_lenient=plain_len, plain_no_answer_line=no_ans_line,
                      ledger=led, acc_unflagged=acc_unfl, synthetic_acc=g(X, m, "synthetic", "acc"))
    OUT["E3"] = out
    for m, r in out.items():
        t = SHORT[m]
        put(f"e3-{t}-pstrict", f2(r["plain_strict"], 3)); put(f"e3-{t}-plen", f2(r["plain_lenient"], 3))
        put(f"e3-{t}-noans", str(r["plain_no_answer_line"])); put(f"e3-{t}-ledger", f2(r["ledger"], 3))
        put(f"e3-{t}-flag", f2(r["flag_rate"])); put(f"e3-{t}-fmt", pc(r["format_share"]))
        put(f"e3-{t}-arl", f"{100 * r['arith_per_line']:.1f}\\%"); put(f"e3-{t}-lpl", f"{r['lines_per_ledger']:.1f}")
        put(f"e3-{t}-arith", str(r["first"].get("arithmetic", 0))); put(f"e3-{t}-unp", str(r["first"].get("unparsable", 0)))
        put(f"e3-{t}-arithok", str(r["first_ok"].get("arithmetic", 0)))
        put(f"e3-{t}-accunfl", f2(r["acc_unflagged"])); put(f"e3-{t}-syn", f2(r["synthetic_acc"]))
        put(f"e3-{t}-gap", f"{r['plain_lenient'] - r['ledger']:.2f}")
        put(f"e3-{t}-vcr", f2(r["vcr"], 3))
    others = [m for m in out if m != "Mistral-7B-Instruct-v0.3"]
    put("e3-oth-arl-max", f"{100 * max(out[m]['arith_per_line'] for m in others):.1f}\\%")
    put("e3-oth-arith-max", str(max(out[m]["first"].get("arithmetic", 0) for m in others)))
    put("e3-oth-gap-range", f"{min(out[m]['plain_lenient'] - out[m]['ledger'] for m in others):.2f}--"
                            f"{max(out[m]['plain_lenient'] - out[m]['ledger'] for m in others):.2f}")


# ----------------------------------------------------------------------------------------------- E4 / E5
def transitions(A, B):
    ids = sorted(set(A) & set(B)); T = Counter()
    for i in ids:
        fa = check(A[i]["q"], A[i]["ledger_text"])[2]; fb = check(B[i]["q"], B[i]["ledger_text"])[2]
        T[("flag" if fa else "pass") + "->" + ("flag" if fb else "pass")] += 1
    return dict(T)


def e4_e5():
    runs = {"q25_base": "math__Qwen2.5-7B-Instruct", "q25_st": "math__Qwen2.5-7B-Instruct__st_gsm8k",
            "q25_ctl": "math__Qwen2.5-7B-Instruct__stctl_gsm8k", "q25_ans": "math__Qwen2.5-7B-Instruct__stans_gsm8k",
            "q38_base": "math__Qwen3-8B", "q38_st": "math__Qwen3-8B__st_gsm8k",
            "q25h_base": "math__Qwen2.5-7B-Instruct__gsm_hard", "q25h_st": "math__Qwen2.5-7B-Instruct__st_gsm_hard",
            "q25h_ans": "math__Qwen2.5-7B-Instruct__stans_gsm_hard"}
    R = {k: rows_math(v) for k, v in runs.items()}
    common = sorted(set.intersection(*[set(R[k]) for k in ("q25_base", "q25_st", "q25_ctl", "q25_ans")])) if all(R[k] for k in ("q25_base", "q25_st", "q25_ctl", "q25_ans")) else []
    P = {}
    for k, v in R.items():
        if v:
            sub = {i: v[i] for i in (common if k.startswith("q25_") and common else v)}
            P[k] = ledger_profile(sub)
    out = dict(profiles=P)
    out["trans_q25_st"] = transitions(R["q25_base"], R["q25_st"]) if R["q25_st"] else None
    out["trans_q25_ans"] = transitions(R["q25_base"], R["q25_ans"]) if R["q25_ans"] else None
    out["trans_q38_st"] = transitions(R["q38_base"], R["q38_st"]) if R["q38_st"] else None
    # training data
    tr = {}
    for run in ("stc__Qwen2.5-7B-Instruct", "stc__Qwen3-8B", "stcans__Qwen2.5-7B-Instruct", "stcctl__Qwen2.5-7B-Instruct"):
        S = J(run); X = JL(run, "sft.jsonl")
        if not X:
            continue
        first = Counter(); nfail = 0; nself = 0
        for x in X:
            q = x["prompt"].split("Problem:")[-1].strip()
            _, f, why = check(q, x["completion"])
            if why:
                nfail += 1; first[why] += 1
        tr[run] = dict(summary=S, n=len(X), fail_checker=nfail, first=dict(first))
    out["train"] = tr
    OUT["E4E5"] = out
    for k, p in P.items():
        for t in TYPES:
            put(f"e4-{k.replace('_', '')}-{t.replace('_', '')}", str(p["first"].get(t, 0)))
        put(f"e4-{k.replace('_', '')}-flagged", str(p["flagged"])); put(f"e4-{k.replace('_', '')}-fmt", str(sum(p["first"].get(t, 0) for t in FORMAT_TYPES)))
        put(f"e4-{k.replace('_', '')}-vcn", str(p["vcn"])); put(f"e4-{k.replace('_', '')}-n", str(p["n"]))
        put(f"e4-{k.replace('_', '')}-self", str(p["selfcite"])); put(f"e4-{k.replace('_', '')}-vcr", f2(p["vcr"], 3))
        put(f"e4-{k.replace('_', '')}-arl", f"{100 * p['arith_per_line']:.1f}\\%")
    for k in ("trans_q25_st", "trans_q25_ans", "trans_q38_st"):
        T = out[k] or {}
        for a in ("flag->pass", "pass->flag", "flag->flag", "pass->pass"):
            put(f"e4-{k.replace('trans_', '').replace('_', '')}-{a.replace('->', 'to')}", str(T.get(a, 0)))
    for run, v in tr.items():
        t = {"stc__Qwen2.5-7B-Instruct": "q25chk", "stc__Qwen3-8B": "q38chk", "stcans__Qwen2.5-7B-Instruct": "q25ans",
             "stcctl__Qwen2.5-7B-Instruct": "q25ctl"}[run]
        put(f"e5-{t}-n", f"{v['n']:,}"); put(f"e5-{t}-fail", f"{v['fail_checker']:,}")
        for ty in TYPES:
            put(f"e5-{t}-{ty.replace('_', '')}", str(v["first"].get(ty, 0)))
        put(f"e5-{t}-fmt", str(sum(v["first"].get(ty, 0) for ty in FORMAT_TYPES)))
    s25 = g(tr, "stc__Qwen2.5-7B-Instruct", "summary"); s38 = g(tr, "stc__Qwen3-8B", "summary")
    if s25 and s38:
        put("e4-q25-direct", pc(s25["direct_ok"] / s25["problems"])); put("e4-q38-direct", pc(s38["direct_ok"] / s38["problems"]))
        put("e4-q25-hinted", str(s25["hinted_ok"])); put("e4-q38-hinted", str(s38["hinted_ok"]))


# ----------------------------------------------------------------------------------------------- E6
def e6():
    out = {}
    for m in MODELS:
        m2 = J(f"mint2__{m}"); m3 = J(f"mint3__{m}")
        r = {}
        for pol in ("warn", "back2", "frac_0", "val_cut"):
            r[pol] = dict(gain_unequal=g(m2, "in", pol, "gain"), tok_unequal=g(m2, "in", pol, "tokens"),
                          gain_equal=g(m3, "in", pol, "gain"), ci_equal=g(m3, "in", pol, "gain_ci"), tok_equal=g(m3, "in", pol, "tokens"))
        # rollback: fix rate by offset, restart fix rate, and how often a local rewrite repeats the old wrong answer
        S = J(f"rollback__{m}"); F = J(f"rollback__{m}", "failures.json"); X = JL(f"rollback__{m}", "explore.jsonl")
        rb = None
        if S and F and X:
            orig = [FM.parse_answer(f["text"]) for f in F]
            gold = [float(f["gold"]) for f in F]
            fix = defaultdict(list); rep = defaultdict(list)
            for e in X:
                if e["mode"] != "plain":
                    continue
                fi = e["fi"]; f = int(F[fi]["f"]); c = e["c"]
                keys = (["restart"] if c == 0 else []) + ([f"f-{f - c}"] if f - c <= 3 else [])
                o = orig[fi]
                for key in keys:  # a cut at c = 0 = f counts both as a restart and as the failing line
                    fix[key].append(float(e["passed"] and e["correct"]))
                    if o is not None and not FM.correct(o, gold[fi]) and e["ans"] is not None:
                        rep[key].append(float(abs(e["ans"] - o) < 1e-6 * max(1, abs(o))))
            rb = dict(fix={k: (mean(v), len(v)) for k, v in fix.items()}, repeat={k: (mean(v), len(v)) for k, v in rep.items()},
                      saved_offset=S.get("fix_rate_by_offset"))
        r["rollback"] = rb
        out[m] = r
    OUT["E6"] = out
    for m, r in out.items():
        t = SHORT[m]
        for pol in ("warn", "frac_0", "val_cut"):
            x = r[pol]
            put(f"e6-{t}-{pol.replace('_', '')}-u", None if x["gain_unequal"] is None else f"{x['gain_unequal']:+.3f}")
            put(f"e6-{t}-{pol.replace('_', '')}-e", None if x["gain_equal"] is None else f"{x['gain_equal']:+.3f}")
            put(f"e6-{t}-{pol.replace('_', '')}-tu", None if x["tok_unequal"] is None else f"{x['tok_unequal']:,.0f}")
            put(f"e6-{t}-{pol.replace('_', '')}-te", None if x["tok_equal"] is None else f"{x['tok_equal']:,.0f}")
        rb = r["rollback"]
        if rb:
            for k in ("f-0", "f-1", "f-2", "f-3", "restart"):
                v = rb["fix"].get(k); put(f"e6-{t}-fix-{k.replace('-', '')}", f2(v[0]) if v else None)
                v = rb["repeat"].get(k); put(f"e6-{t}-rep-{k.replace('-', '')}", f2(v[0]) if v else None)
                put(f"e6-{t}-repn-{k.replace('-', '')}", str(v[1]) if v else None)
    ok = [m for m in MODELS if out[m]["rollback"] and out[m]["rollback"]["repeat"].get("f-0") and out[m]["rollback"]["repeat"].get("restart")]
    put("e6-rep-higher", str(sum(out[m]["rollback"]["repeat"]["f-0"][0] > out[m]["rollback"]["repeat"]["restart"][0] for m in ok)))
    put("e6-rep-n", str(len(ok)))
    put("e6-repf0-range", f"{min(out[m]['rollback']['repeat']['f-0'][0] for m in ok):.2f}--{max(out[m]['rollback']['repeat']['f-0'][0] for m in ok):.2f}")
    put("e6-reprs-range", f"{min(out[m]['rollback']['repeat']['restart'][0] for m in ok):.2f}--{max(out[m]['rollback']['repeat']['restart'][0] for m in ok):.2f}")


# ----------------------------------------------------------------------------------------------- E7
def e7():
    out = {}
    for m in MODELS:
        X = [x for x in JL(f"chr__{m}", "chr_items.jsonl") if x["id"] % 2 == 1]  # the held-out half, as in Table chr
        if not X:
            continue
        paths = Counter(x["path"] for x in X)
        nb = [x for x in X if x["path"] != "accepted"]
        r = dict(n=len(X), paths=dict(paths), n_not_backed=len(nb),
                 plain_right_not_backed=sum(bool(x["plain"]) for x in nb),
                 right_to_wrong=sum(bool(x["plain"]) and not bool(x["chr"]) for x in X),
                 wrong_to_right=sum((not bool(x["plain"])) and bool(x["chr"]) for x in X),
                 sc_right_chr_wrong=sum(bool(x["sc"]) and not bool(x["chr"]) for x in X),
                 chr_right_sc_wrong=sum(bool(x["chr"]) and not bool(x["sc"]) for x in X))
        r["plain_acc_not_backed"] = r["plain_right_not_backed"] / max(1, len(nb))
        r["chr_acc_not_backed"] = mean([float(bool(x["chr"])) for x in nb])
        out[m] = r
    OUT["E7"] = out
    for m, r in out.items():
        t = SHORT[m]
        for k in ("n", "n_not_backed", "plain_right_not_backed", "right_to_wrong", "wrong_to_right", "sc_right_chr_wrong", "chr_right_sc_wrong"):
            put(f"e7-{t}-{k.replace('_', '')}", str(r[k]))
        put(f"e7-{t}-pnb", f2(r["plain_acc_not_backed"])); put(f"e7-{t}-cnb", f2(r["chr_acc_not_backed"]))
    put("e7-r2w-total", str(sum(r["right_to_wrong"] for r in out.values())))
    put("e7-w2r-total", str(sum(r["wrong_to_right"] for r in out.values())))
    put("e7-n-models", str(len(out)))


# ----------------------------------------------------------------------------------------------- E8
def dtmi_plans(math_rows, per_problem=2):
    """Copy of the planning step of code/fb_mathdtmi.main (same rng, same order; no model) - as in analysis.py."""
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
            vals = {x["k"]: x["value"] for x in L}; vals[k] = v2; ok = True
            for y in L[k:]:
                if y["k"] in desc:
                    nv = DT.evalx(y["expr"], vals)
                    if nv is None:
                        ok = False; break
                    vals[y["k"]] = nv
            if not ok:
                continue
            fmt = (lambda z: str(int(z)) if float(z).is_integer() else f"{z:.4g}")
            changed = re.sub(r"=\s*\$?(-?[\d,]*\.?\d+)\s*\$?\s*$", f"= {fmt(v2)}", L[k - 1]["raw"])
            plans.append(dict(id=r["id"], k=k, noop=(changed == L[k - 1]["raw"])))
    return plans


def e8():
    out = {}
    for m in MODELS:
        rows = JL(f"mathdtmi__{m}", "mathdtmi.jsonl"); mr = JL(f"math__{m}", "math.jsonl")
        if not rows or not mr:
            continue
        plans = dtmi_plans(mr)
        if len(plans) != len(rows) or any(p["id"] != r["id"] or p["k"] != r["k"] for p, r in zip(plans, rows)):
            out[m] = None
            continue
        noop = [r for p, r in zip(plans, rows) if p["noop"]]; eff = [r for p, r in zip(plans, rows) if not p["noop"]]
        rv = lambda S: mean([r["revert"] / r["desc_written"] for r in S if r.get("desc_written")])  # per-injection share of rewritten descendants
        S = J(f"mathdtmi__{m}"); S2 = J(f"mathdtmi2__{m}")
        out[m] = dict(n=len(rows), n_noop=len(noop), noop_share=len(noop) / len(rows), revert_noop=rv(noop), revert_eff=rv(eff),
                      ans_changed_noop=mean([float(r["ans_changed"]) for r in noop]),
                      ans_changed_eff=mean([float(r["ans_changed"]) for r in eff]),
                      saved_revert=g(S, "revert_rate"), new_revert=g(S2, "revert_rate"), new_hit=g(S2, "hit_rate"))
    OUT["E8"] = out
    ok = [m for m in MODELS if out.get(m)]
    OUT["E8_spearman"] = dict(noop_vs_saved_revert=spearman([out[m]["noop_share"] for m in ok], [out[m]["saved_revert"] for m in ok]))
    put("e8-rho", f2(OUT["E8_spearman"]["noop_vs_saved_revert"]))
    for m in ok:
        t = SHORT[m]; r = out[m]
        put(f"e8-{t}-noop", pc(r["noop_share"])); put(f"e8-{t}-n", str(r["n"])); put(f"e8-{t}-nnoop", str(r["n_noop"]))
        put(f"e8-{t}-rvnoop", f2(r["revert_noop"])); put(f"e8-{t}-rveff", f2(r["revert_eff"]))
        put(f"e8-{t}-acnoop", f2(r["ans_changed_noop"])); put(f"e8-{t}-aceff", f2(r["ans_changed_eff"]))
        put(f"e8-{t}-saved", f2(r["saved_revert"])); put(f"e8-{t}-new", f2(r["new_revert"]))


# ----------------------------------------------------------------------------------------------- E9
def e9():
    D = json.load(open(os.path.join(HERE, "derived", "derived.json"))) if os.path.exists(os.path.join(HERE, "derived", "derived.json")) else {}
    out = {}
    for m in MODELS:
        p1 = f"rollback__{m}"; F = J(p1, "failures.json"); X1 = JL(p1, "explore.jsonl"); X2 = JL(f"rollback2__{m}", "explore2.jsonl")
        if not F or not X2:
            continue
        T = defaultdict(lambda: defaultdict(list))
        for e in X1:
            if e["mode"] == "plain" and e["c"] == 0:
                T[e["fi"]]["restart"].append(e["correct"])
        for e in X2:
            if e["mode"] == "restart_hint":
                T[e["fi"]]["hint"].append(e["correct"])
        te = [fi for fi in range(len(F)) if int(F[fi]["id"]) % 2 == 1 and T[fi]["restart"] and T[fi]["hint"]]
        d = np.array([np.mean(T[fi]["hint"]) - np.mean(T[fi]["restart"]) for fi in te])
        pid = np.array([int(F[fi]["id"]) for fi in te]); U = np.unique(pid)
        sizes = np.array([np.sum(pid == u) for u in U])
        # one-way ANOVA estimate of the intra-problem correlation of the per-failure difference
        grand = d.mean(); k = len(U); N = len(d)
        ssb = sum(sizes[i] * (d[pid == u].mean() - grand) ** 2 for i, u in enumerate(U))
        ssw = sum(((d[pid == u] - d[pid == u].mean()) ** 2).sum() for u in U)
        msb = ssb / max(1, k - 1); msw = ssw / max(1, N - k)
        n0 = (N - (sizes ** 2).sum() / N) / max(1, k - 1)
        icc = (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) > 0 else None
        deff = 1 + (sizes.mean() - 1) * icc if icc is not None else None
        rh = g(D, "rollback_hint", m, "restart_hint")
        out[m] = dict(n_failures=int(N), n_problems=int(k), mean_per_problem=float(sizes.mean()), max_per_problem=int(sizes.max()),
                      share_from_top10=float(np.sort(sizes)[::-1][:10].sum() / N), diff=float(grand), icc=icc, design_effect=deff,
                      n_effective=(N / deff) if deff else None,
                      ci_failure=g(rh, "ci_by_failure"), ci_problem=g(rh, "ci_by_problem"))
    OUT["E9"] = out
    for m, r in out.items():
        t = SHORT[m]
        put(f"e9-{t}-nf", str(r["n_failures"])); put(f"e9-{t}-np", str(r["n_problems"]))
        put(f"e9-{t}-mean", f"{r['mean_per_problem']:.1f}"); put(f"e9-{t}-max", str(r["max_per_problem"]))
        put(f"e9-{t}-top10", pc(r["share_from_top10"])); put(f"e9-{t}-icc", f2(r["icc"])); put(f"e9-{t}-deff", f2(r["design_effect"], 1))
        put(f"e9-{t}-neff", None if r["n_effective"] is None else f"{r['n_effective']:.0f}")
        cf, cp = r["ci_failure"], r["ci_problem"]
        put(f"e9-{t}-wf", None if not cf else f"{cf[1] - cf[0]:.3f}"); put(f"e9-{t}-wp", None if not cp else f"{cp[1] - cp[0]:.3f}")



# ----------------------------------------------------------------------------------------------- tables
NAME = {"Qwen3-4B": "Qwen3-4B", "Qwen3-8B": "Qwen3-8B", "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Phi-3.5-mini-instruct": "Phi-3.5-mini",
        "Yi-1.5-9B-Chat": "Yi-1.5-9B", "Mistral-7B-Instruct-v0.3": "Mistral-7B"}


def table(caption, label, header, rows, wide=False, colspec=None, size="\\scriptsize", resize=False):
    env = "table*" if wide else "table"
    colspec = colspec or "|l|" + "c|" * (len(header) - 1)
    out = ["% generated by why_evidence.py; do not edit by hand", f"\\begin{{{env}}}[t]", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\centering", size, "\\setlength{\\tabcolsep}{3pt}"]
    if resize:
        out.append("\\resizebox{\\columnwidth}{!}{%")
    out += [f"\\begin{{tabular}}{{{colspec}}}", "\\hline", " & ".join(header) + " \\\\", "\\hline"]
    for r in rows:
        out += [" & ".join("--" if c is None else str(c) for c in r) + " \\\\", "\\hline"]
    out += ["\\end{tabular}" + ("}" if resize else ""), f"\\end{{{env}}}", ""]
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    open(os.path.join(HERE, "tables", f"tab_{label.split(':')[1]}.tex"), "w").write("\n".join(out))


def tables():
    E1 = OUT.get("E1", {})
    rows = []
    for m in MODELS:
        r = E1.get(m)
        if not r:
            continue
        rows.append([NAME[m], r["n"], f2(r["auc_all"]), f"{f2(r['d1']['auc_vs_neg'])} ({r['d1']['n']})", f"{f2(r['d2']['auc_vs_neg'])} ({r['d2']['n']})",
                     f"{f2(r['d3']['auc_vs_neg'])} ({r['d3']['n']})", f2(r["mean_risk_clean"], 3), f2(r["d1"]["mean_risk"], 3),
                     f2(r["step_y_final"]), f2(r["cot_prm_min"])])
    table("Why the process reward model (PRM) cannot warn early. PRM step risk $1-P(\\text{good}\\mid\\text{step }t)$ on the GSM8K test lines "
          "before the first failing line (odd problem ids). $d$: number of lines from the scored line to the first failing line $f$, so $d=1$ is the "
          "line just before the error. Each $d$ column gives the AUROC of the lines at that distance against all lines with $y^{\\mathrm{next}}=0$, "
          "with the number of positive lines in brackets. Risk (clean): mean risk on lines of ledgers with no failing line and a right answer. "
          "Risk ($d=1$): mean risk on the line just before the error. Step, final: AUROC of the same step score for a wrong final answer. "
          "CoT min: AUROC of the lowest step score of the whole finished ledger for a wrong answer, where the failing line is included. "
          "Qwen2.5-7B has no saved per-line PRM file. Source: \\texttt{prm\\_\\_*/prm\\_items.jsonl} joined with \\texttt{mathmon\\_\\_*/examples.jsonl}.",
          "tab:why-prm", ["Model", "Lines", "All", "$d=1$", "$d=2$", "$d=3$", "Risk (clean)", "Risk ($d=1$)", "Step, final", "CoT min"], rows, wide=True)

    E2 = OUT.get("E2", {})
    rows = []
    for m in MODELS:
        r = E2[m]
        rows.append([NAME[m], f2(r["acc"]), r["n_train_ex"], f2(r["pos_rate_train"]), r["n_clean"], f2(r["ent_wrong"], 3), f2(r["ent_right"], 3),
                     f2(r["written_decode"]), f2(r["layer_spread"]), f2(r["combo"]), f2(r["probe"]),
                     f"{r['gain']:+.2f} [{r['gain_ci'][0]:.2f}, {r['gain_ci'][1]:.2f}]"])
    table("Why the monitor is strong for some models (synthetic tasks, seen families). Acc.: accuracy on the 900 synthetic problems. "
          "Train stmts.: training statements of the probe. Pos.: share of them with $y^{\\mathrm{next}}=1$. Clean: test CoTs with no wrong value and a right "
          "answer (the only CoTs on which a false alarm can be measured). Ent.\\ W / R: mean token entropy at wrong and at right value statements of diverging CoTs. "
          "Decode: exact-decode rate of the value written at the current statement from the hidden state (best layer, LIS). Spread: best minus worst layer "
          "AUROC at $C=0.01$. Gain: probe minus confidence combination with a 95\\% CI. Sources: \\texttt{\\_explain/explain.json}, \\texttt{mboot\\_\\_*}, "
          "\\texttt{msilent\\_\\_*}.",
          "tab:why-mon2", ["Model", "Acc.", "Train stmts.", "Pos.", "Clean", "Ent.\\ W", "Ent.\\ R", "Decode", "Spread", "Combo", "Probe", "Gain [CI]"],
          rows, wide=True)

    E3 = OUT.get("E3", {})
    rows = []
    for m in MODELS:
        r = E3.get(m)
        if not r:
            continue
        rows.append([NAME[m], f2(r["synthetic_acc"]), f2(r["plain_strict"], 3), f2(r["plain_lenient"], 3), r["plain_no_answer_line"], f2(r["ledger"], 3),
                     f2(r["flag_rate"], 3), f"{r['lines_per_ledger']:.1f}", f"{100 * r['arith_per_line']:.1f}\\%",
                     f"{r['first'].get('arithmetic', 0)} ({r['first_ok'].get('arithmetic', 0)})", pc(r["format_share"]), f2(r["acc_unflagged"]), f2(r["vcr"], 3)])
    table("Why Mistral-7B is low (GSM8K, 500 test problems, recomputed with the current parser and checker). Syn.: synthetic accuracy. "
          "Plain (strict): accuracy when only a line \\texttt{Answer: N} is read. Plain (lenient): the current parser, which also reads a boxed number or an answer "
          "sentence. No line: plain CoTs with no \\texttt{Answer: N} line. Flag: share of flagged ledgers. Lines: mean ledger lines. "
          "Arith./line: share of all ledger lines that fail the arithmetic rule. Arith.\\ first: ledgers whose first failing line is an arithmetic failure "
          "(right answer in brackets). Format: share of flagged ledgers whose first failure is a format rule (grounding, order, unparsable, no answer). "
          "Acc.\\ unflagged: accuracy of ledgers that pass every check. VCR: verified-correct rate. Source: \\texttt{math\\_\\_*/math.jsonl}.",
          "tab:why-mistral", ["Model", "Syn.", "Plain (strict)", "Plain (lenient)", "No line", "Ledger", "Flag", "Lines", "Arith./line", "Arith.\\ first",
                              "Format", "Acc.\\ unflagged", "VCR"], rows, wide=True)

    E = OUT.get("E4E5", {}); P = E.get("profiles", {}); tr = E.get("train", {})
    lab = [("q25_base", "Qwen2.5-7B base"), ("q25_ctl", "Qwen2.5-7B unfiltered SFT"), ("q25_ans", "Qwen2.5-7B answer-only SFT"),
           ("q25_st", "Qwen2.5-7B checker SFT"), ("q38_base", "Qwen3-8B base"), ("q38_st", "Qwen3-8B checker SFT")]
    rows = []
    for k, nm in lab:
        p = P.get(k)
        if not p:
            continue
        rows.append([nm, "test", p["flagged"]] + [p["first"].get(t, 0) for t in TYPES] + [p["selfcite"], f"{100 * p['arith_per_line']:.1f}\\%", f2(p["vcr"], 3)])
    for run, nm in (("stcctl__Qwen2.5-7B-Instruct", "Qwen2.5-7B unfiltered data"), ("stcans__Qwen2.5-7B-Instruct", "Qwen2.5-7B answer-only data"),
                    ("stc__Qwen2.5-7B-Instruct", "Qwen2.5-7B checker data"), ("stc__Qwen3-8B", "Qwen3-8B checker data")):
        v = tr.get(run)
        if not v:
            continue
        rows.append([nm, f"train ({v['n']:,})", v["fail_checker"]] + [v["first"].get(t, 0) for t in TYPES] + ["--", "--", "--"])
    table("Which checker failures training removes. Test rows: the 500 GSM8K test ledgers of each model (same problem ids), with the number of flagged "
          "ledgers split by the rule of the first failing line. Train rows: the fine-tuning examples of each arm, checked with the same checker. "
          "Self-cite: test ledgers with a line that cites its own number, as in \\texttt{[1] stamps: [1] * 3 = 93}. Arith./line: share of all test lines "
          "that fail the arithmetic rule. Sources: \\texttt{math\\_\\_*\\_\\_st*\\_gsm8k/math.jsonl} and \\texttt{stc*\\_\\_*/sft.jsonl}.",
          "tab:why-st", ["Model and arm", "Data", "Flagged", "Arith.", "Ground.", "Order", "Unpars.", "No ans.", "Self-cite", "Arith./line", "VCR"],
          rows, wide=True)

    E6 = OUT.get("E6", {})
    rows = []
    for m in MODELS:
        rb = g(E6, m, "rollback")
        if not rb:
            continue
        fx = lambda k: f2(rb["fix"][k][0]) if k in rb["fix"] else None
        rp = lambda k: f2(rb["repeat"][k][0]) if k in rb["repeat"] else None
        w = E6[m]["warn"]; z = E6[m]["frac_0"]
        rows.append([NAME[m], fx("f-0"), fx("f-1"), fx("f-2"), fx("f-3"), fx("restart"), rp("f-0"), rp("f-3"), rp("restart"),
                     None if w["gain_unequal"] is None else f"{w['gain_unequal']:+.3f}", None if w["gain_equal"] is None else f"{w['gain_equal']:+.3f}",
                     None if z["gain_equal"] is None else f"{z['gain_equal']:+.3f}"])
    table("Why going back is not better than a restart. Columns 2--6: fix rate $F$ (the new ledger passes the checker and is right) when the model writes "
          "again from the failing line $f$, from 1 to 3 lines before it, or from the start (all plain samples of \\texttt{rollback\\_\\_*/explore.jsonl}). "
          "Columns 7--9: among failures with a wrong original answer, the share of new answers that repeat the old wrong answer. "
          "Last three columns (synthetic tasks, second repair study): gain of the warned cut with the unequal budget of the first run and with the equal "
          "budget of the rerun, and the gain of a full restart with the equal budget. -- : not run.",
          "tab:why-back", ["Model", "$F(f)$", "$F(f{-}1)$", "$F(f{-}2)$", "$F(f{-}3)$", "$F$(restart)", "Repeat at $f$", "Repeat at $f{-}3$",
                           "Repeat (restart)", "Warned, unequal", "Warned, equal", "Restart, equal"], rows, wide=True)

    E7 = OUT.get("E7", {})
    rows = []
    for m in MODELS:
        r = E7.get(m)
        if not r:
            continue
        rows.append([NAME[m], r["n"], r["n_not_backed"], f2(r["plain_acc_not_backed"]), f2(r["chr_acc_not_backed"]), r["right_to_wrong"], r["wrong_to_right"],
                     r["sc_right_chr_wrong"], r["chr_right_sc_wrong"]])
    table("Why check, hint and restart (CHR) loses to self-consistency (SC) on GSM8K. Not backed: problems where no checker-passing ledger agrees with the "
          "plain answer, so CHR replaces it. Plain / CHR acc.: accuracy of the plain answer and of the CHR answer on these problems. "
          "R$\\to$W: the plain answer is right and CHR is wrong. W$\\to$R: the reverse. Last two columns: the same against SC. "
          "Source: \\texttt{chr\\_\\_*/chr\\_items.jsonl}.",
          "tab:why-chr", ["Model", "$n$", "Not backed", "Plain acc.", "CHR acc.", "R$\\to$W", "W$\\to$R", "SC right, CHR wrong", "CHR right, SC wrong"],
          rows, resize=True)

    E8 = OUT.get("E8", {})
    rows = []
    for m in MODELS:
        r = E8.get(m)
        if not r:
            continue
        rows.append([NAME[m], r["n"], f"{r['n_noop']} ({pc(r['noop_share'])})", f2(r["revert_noop"]), f2(r["revert_eff"]), f2(r["ans_changed_noop"]),
                     f2(r["ans_changed_eff"]), f2(r["saved_revert"]), f2(r["new_revert"])])
    table("Why written steps looked unused before the injection fix (GSM8K, first injection run). No-op: injections that left the prefix unchanged, "
          "because the chosen line had no equals sign before its value. Revert: share of rewritten dependent lines that return to the original value, "
          "on no-op and on real injections (strict line reader, as in the saved run). Ans.\\ changed: share of injections whose final answer changed. "
          "Saved: revert rate in the first summary. Fixed: revert rate of the fixed rerun. Sources: \\texttt{mathdtmi\\_\\_*}, \\texttt{mathdtmi2\\_\\_*}.",
          "tab:why-inj", ["Model", "Injections", "No-op", "Revert (no-op)", "Revert (real)", "Ans.\\ changed (no-op)", "Ans.\\ changed (real)",
                          "Saved", "Fixed"], rows, resize=True)

    E9 = OUT.get("E9", {})
    rows = []
    for m in MODELS:
        r = E9.get(m)
        if not r:
            continue
        rows.append([NAME[m], r["n_failures"], r["n_problems"], f"{r['mean_per_problem']:.1f}", r["max_per_problem"], f"{r['diff']:+.3f}", f2(r["icc"]),
                     f2(r["design_effect"], 1), f"{r['n_effective']:.0f}", None if not r["ci_failure"] else f"[{r['ci_failure'][0]:.3f}, {r['ci_failure'][1]:.3f}]",
                     None if not r["ci_problem"] else f"[{r['ci_problem'][0]:.3f}, {r['ci_problem'][1]:.3f}]"])
    table("Why the hinted restart is not significant once problems are kept together (held-out failures, odd problem ids). Per problem: mean and maximum "
          "number of failing ledgers of one problem. $\\Delta$: restart with hint minus restart, expected one-try accuracy. ICC: intra-problem correlation "
          "of the per-failure difference (one-way analysis of variance). Design effect $1+(\\bar m-1)\\,\\mathrm{ICC}$. $n_{\\mathrm{eff}}$: failures divided by "
          "the design effect. Sources: \\texttt{rollback\\_\\_*}, \\texttt{rollback2\\_\\_*}.",
          "tab:why-hint", ["Model", "Failures", "Problems", "Per problem", "Max", "$\\Delta$", "ICC", "Design eff.", "$n_{\\mathrm{eff}}$",
                           "CI (failures)", "CI (problems)"], rows, wide=True)

# ----------------------------------------------------------------------------------------------- main
def main():
    for f in (e1, e2, e3, e4_e5, e6, e7, e8, e9, tables):
        try:
            f()
        except Exception as ex:  # one broken input must not stop the rest; its macros print as "pending"
            import traceback
            traceback.print_exc()
            OUT[f.__name__ + "_error"] = str(ex)
    os.makedirs(os.path.join(HERE, "derived"), exist_ok=True)
    json.dump(OUT, open(os.path.join(HERE, "derived", "why.json"), "w"), indent=1, default=str)
    with open(os.path.join(HERE, "why_macros.tex"), "w") as fo:
        fo.write("% generated by why_evidence.py; do not edit by hand\n\\makeatletter\n")
        for k, v in sorted(MAC.items()):
            v = "\\textbf{pending}" if v is None else v
            fo.write(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}\n")
        fo.write("\\makeatother\n")
    print(f"why_evidence: {len(MAC)} macros, {sum(v is None for v in MAC.values())} pending")


if __name__ == "__main__":
    main()
