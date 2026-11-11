"""Reads every summary.json under ../dgx_runs/runs and writes
  results_snapshot.json   all summaries in one file (key = run folder name)
  results_tables.tex      grid tables used by sections/results.tex
  results_macros.tex      \\res{key} values used in the text (missing values print as "pending")
Only reads small JSON files.  Every number in the paper comes from here.
Refresh:  python3 collect_results.py && pdflatex main.tex
"""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "dgx_runs", "runs")
DATA = os.path.join(HERE, "..", "dgx_runs", "data")
P = "pending"

MODELS = [  # (folder tag, short name in tables)
    ("Qwen3-4B", "Qwen3-4B"),
    ("Qwen3-8B", "Qwen3-8B"),
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("Phi-3.5-mini-instruct", "Phi-3.5-mini"),
    ("Yi-1.5-9B-Chat", "Yi-1.5-9B"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B"),
    # Llama-3.1-8B-Instruct needs gated access and was never run; it is left out of the main tables (kept in the appendix)
]
DATASETS = [("svamp", "SVAMP"), ("asdiv", "ASDiv"), ("gsm_hard", "GSM-Hard"), ("graphword", "GraphWord")]


def load(name):
    f = os.path.join(RUNS, name, "summary.json")
    try:
        return json.load(open(f))
    except Exception:
        return None


def g(x, *keys):
    for k in keys:
        if x is None:
            return None
        try:
            x = x[k]
        except (KeyError, IndexError, TypeError):
            return None
    return x


def f2(v, d=2):
    return P if v is None else f"{v:.{d}f}"


def ci(c, d=2):
    return P if not c else f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def sgn(v, d=2):
    return P if v is None else f"{v:+.{d}f}"


def rescored(m, name):
    """Plain, ledger and ledger-SC accuracy with the fixed answer parser (summary_rescored.json), when it exists.
    Plain SC, repair and restart could not be re-scored (texts not saved); they keep the old parser and are marked."""
    r = None
    try:
        r = json.load(open(os.path.join(RUNS, name, "summary_rescored.json")))
    except Exception:
        return m
    if m is None:
        return m
    m = json.loads(json.dumps(m))
    for k in ("plain", "ledger", "ledger_sc"):
        if r.get(k) is not None:
            m[k]["acc"] = r[k]
    m["_rescored"] = True
    return m


def best_probe(dct, prefix="probe"):
    if not dct:
        return None
    vals = [v for k, v in dct.items() if k.startswith(prefix) and v is not None]
    return max(vals) if vals else None


def table(caption, label, header, rows, wide=False, colspec=None, size="\\footnotesize"):
    env = "table*" if wide else "table"
    n = len(header)
    colspec = colspec or "|l|" + "c|" * (n - 1)
    out = [f"\\begin{{{env}}}[t]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering", size,
           "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{colspec}}}", "\\hline",
           " & ".join(header) + " \\\\", "\\hline"]
    for r in rows:
        out += [" & ".join(str(c) for c in r) + " \\\\", "\\hline"]
    out += ["\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(out)


def main():
    snap = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*", "summary.json"))):
        name = os.path.basename(os.path.dirname(f))
        if name.startswith("_"):
            continue
        try:
            snap[name] = json.load(open(f))
        except Exception:
            pass
    expl = None
    try:
        expl = json.load(open(os.path.join(RUNS, "_explain", "explain.json")))
    except Exception:
        pass
    snap["_explain"] = expl
    for nm in ("real", "graphword"):
        try:
            snap[f"_data_{nm}"] = {k: v for k, v in json.load(open(os.path.join(DATA, nm, "CARD.json"))).items() if k != "example"}
        except Exception:
            snap[f"_data_{nm}"] = None
    json.dump(snap, open(os.path.join(HERE, "results_snapshot.json"), "w"), indent=1)

    M = {}          # macros
    T = []          # tables

    # ---------------- Table: monitor on exact-graph tasks (bootstrap file has fixed probe + CIs)
    rows = []
    for tag, nm in MODELS:
        b = load(f"mboot__{tag}"); mo = load(f"mmon__{tag}"); dm = load(f"mdomain__{tag}")
        ti = g(b, "y_next", "test_in"); tc = g(b, "y_next", "test_ood_circuit")
        bl = g(mo, "best_layer")
        ptr = g(mo, "auroc", "y_next", "test_in", f"probe_L{bl}") if bl is not None else None
        M[f"mon-probetr-{tag}"] = f2(ptr)
        rows.append([nm, f2(g(ti, "entropy", "auc")), f2(g(ti, "combo", "auc")), f2(ptr),
                     f"{f2(g(ti, 'probe', 'auc'))} {ci(g(ti, 'probe', 'ci'))}" if ti else P,
                     f"{sgn(g(ti, 'probe_minus_combo', 'mean'))} {ci(g(ti, 'probe_minus_combo', 'ci'))}" if ti else P,
                     f2(g(tc, "probe", "auc")), f2(g(tc, "combo", "auc")), f2(g(dm, "circuit_inhouse"))])
        M[f"mon-probe-{tag}"] = f2(g(ti, "probe", "auc")); M[f"mon-combo-{tag}"] = f2(g(ti, "combo", "auc"))
        M[f"mon-ent-{tag}"] = f2(g(ti, "entropy", "auc")); M[f"mon-gain-{tag}"] = sgn(g(ti, "probe_minus_combo", "mean"))
        M[f"mon-gainci-{tag}"] = ci(g(ti, "probe_minus_combo", "ci")); M[f"mon-probeci-{tag}"] = ci(g(ti, "probe", "ci"))
        M[f"mon-circ-{tag}"] = f2(g(tc, "probe", "auc")); M[f"mon-circin-{tag}"] = f2(g(dm, "circuit_inhouse"))
        M[f"mon-dep-{tag}"] = f2(best_probe(g(mo, "auroc", "y_next_dep", "test_in")))
        M[f"mon-depcombo-{tag}"] = f2(g(mo, "auroc", "y_next_dep", "test_in", "confidence_combo"))
        M[f"mon-final-{tag}"] = f2(best_probe(g(mo, "auroc", "y_final", "test_in")))
    T.append(table("Early warning on exact-graph tasks: area under the ROC curve (AUROC) for ``a wrong value within the next 3 statements'' (EW-AUROC@3). "
                   "Probe (train layer): logistic probe on hidden states at the layer chosen by cross-validation on training data. "
                   "Probe [CI]: the best of four layers on the test set at a fixed strength $C=0.01$, with a 95\\% bootstrap confidence interval; this choice is slightly optimistic, and the circuit probe column uses the same rule. "
                   "Combo: logistic model on entropy, lowest token log-probability and position. "
                   "In-distribution test: new LIS and shortest path problems. Circuit: a family never seen in training. "
                   "In-house: a probe trained on circuit CoTs themselves.",
                   "tab:monitor", ["Model", "Entropy", "Combo", "Probe (train layer)", "Probe [CI]", "Probe$-$Combo [CI]", "Circuit probe", "Circuit combo", "Circuit in-house"],
                   rows, wide=True))

    # ---------------- Table: early warning operating point (10% false positive rate on training negatives)
    rows = []
    for tag, nm in MODELS:
        ew = g(load(f"mmon__{tag}"), "early_warning", "test_in", "0.1")
        rows.append([nm, f2(g(ew, "recall_divergent")), f2(g(ew, "mean_lead"), 1), f2(g(ew, "false_alarm_clean")),
                     f2(g(ew, "recall_wrong_final")), g(ew, "n_divergent") if ew else P, g(ew, "n_clean") if ew else P])
        M[f"ew-recall-{tag}"] = f2(g(ew, "recall_divergent")); M[f"ew-lead-{tag}"] = f2(g(ew, "mean_lead"), 1)
        M[f"ew-fa-{tag}"] = f2(g(ew, "false_alarm_clean"))
    T.append(table("Early warning at one threshold (10\\% false positives on training statements). Recall: share of diverging CoTs warned before the first wrong value. "
                   "Lead: mean number of statements between the warning and the first wrong value (Divergence Lead Time, DLT). "
                   "False al.: share of fully correct CoTs that get a warning. Rec. wrong: share of CoTs with a wrong answer that get a warning.",
                   "tab:ew", ["Model", "Recall", "Lead", "False al.", "Rec. wrong", "$n$ div.", "$n$ clean"], rows, size="\\scriptsize"))

    # ---------------- Table: anatomy of failure
    rows = []
    for tag, nm in MODELS:
        s = g(expl, tag, "synthetic"); mo = g(load(f"mmon__{tag}"), "divergence_types")
        an = g(s, "wrong_answer_anatomy")
        rows.append([nm, f2(g(s, "acc")), f2(g(mo, "value_divergence_rate")), f2(g(mo, "dep_divergence_rate")),
                     f2(g(an, "omission")), f2(g(an, "wrong_value")), f2(g(an, "unfaithful_final")), f2(g(s, "lucky_rate"))])
        M[f"anat-omit-{tag}"] = f2(g(an, "omission")); M[f"anat-wrong-{tag}"] = f2(g(an, "wrong_value"))
        M[f"acc-syn-{tag}"] = f2(g(s, "acc"))
    T.append(table("How reasoning fails on the exact-graph test set (greedy and sampled CoTs). Value div.: share of CoTs with a wrong stated value. "
                   "Dep. div.: share with a statement written before one of its parents (a skipped step). "
                   "The last four columns split the wrong answers: omission (no wrong value but a needed value is never written), wrong value, "
                   "unfaithful final (all needed values right but the answer wrong), and lucky (right answer with a wrong value, share of all CoTs).",
                   "tab:anatomy", ["Model", "Accuracy", "Value div.", "Dep. div.", "Omission", "Wrong value", "Unfaithful final", "Lucky"], rows, wide=True))

    # ---------------- Table: intervention (equal budget of 4 samples)
    rows = []
    for tag, nm in MODELS:
        it = g(load(f"mint__{tag}"), "in")
        cell = lambda k: (f"{f2(g(it, k, 'acc'))} ({g(it, k, 'extra_tokens'):.0f})" if g(it, k, "extra_tokens") is not None else P)
        rows.append([nm, f"{g(it, 'n')}/{g(it, 'n_warned')}" if it else P, f2(g(it, "base", "acc")), cell("warn_resample"),
                     cell("warn_verify"), cell("restart"), cell("random_cut"), cell("oracle_cut")])
        for k in ("base", "warn_resample", "warn_verify", "restart", "random_cut", "oracle_cut"):
            M[f"int-{k}-{tag}"] = f2(g(it, k, "acc"))
    T.append(table("Repair after a warning on greedy test CoTs of the training families (accuracy, mean extra tokens in brackets). All policies use 4 extra samples "
                   "and a majority vote. Warned resample: go back to the warned statement. Verify: add a self-check sentence. Restart: 4 new CoTs. "
                   "Random cut: go back to a random statement. Oracle: go back to just before the true first wrong value. $n$: CoTs / warned CoTs. "
                   "Sample sizes are small, so differences below about 0.1 are not reliable.",
                   "tab:int", ["Model", "$n$/warned", "Base", "Warned resample", "Warned verify", "Restart", "Random cut", "Oracle cut"], rows, wide=True))

    # ---------------- Table: where to go back (intervene2)
    rows = []
    for tag, nm in MODELS:
        s = g(load(f"mint2__{tag}"), "in")
        cell = lambda k: (f"{sgn(g(s, k, 'gain'))} {ci(g(s, k, 'gain_ci'))}" if g(s, k) else P)
        rows.append([nm, g(s, "warn", "n") if s else P, f2(g(s, "warn", "base_acc_same_cots")), cell("warn"), cell("back2"),
                     cell("frac_0"), cell("frac_50"), cell("frac_75"), cell("val_cut"), cell("dep_cut")])
        for k in ("warn", "back2", "frac_0", "frac_25", "frac_50", "frac_75", "val_cut", "dep_cut"):
            M[f"cut-{k}-{tag}"] = sgn(g(s, k, "gain")); M[f"cutci-{k}-{tag}"] = ci(g(s, k, "gain_ci"))
        M[f"cut-base-{tag}"] = f2(g(s, "warn", "base_acc_same_cots")); M[f"cut-n-{tag}"] = str(g(s, "warn", "n")) if s else P
    T.append(table("Where to go back. Gain in accuracy over the original CoTs (95\\% bootstrap CI) when 4 continuations are sampled from a cut point and voted. "
                   "Warn: just after the warned statement $w$. Back 2: two statements before $w$. Frac $x$: $x$\\% of the way to $w$ (0\\% is a full restart). "
                   "Val cut and dep cut use $G^\\star$: just before the first wrong value or the first skipped parent (oracles). In-distribution families, all test CoTs.",
                   "tab:cut", ["Model", "$n$", "Base", "Warn", "Back 2", "Frac 0", "Frac 50", "Frac 75", "Val cut (oracle)", "Dep cut (oracle)"],
                   rows, wide=True, size="\\scriptsize"))

    # ---------------- Table: GSM8K ledger
    rows = []
    for tag, nm in MODELS:
        m = load(f"math__{tag}")
        m = rescored(m, f"math__{tag}")
        a = lambda k: f2(g(m, k, "acc"))
        rows.append([nm, a("plain"), f"{a('plain_sc')} ({g(m, 'plain_sc', 'tokens'):.0f})" if m else P, a("ledger"),
                     f"{a('repair')} ({g(m, 'repair', 'tokens'):.0f})" if m else P, a("restart"),
                     f"{f2(g(m, 'verified_correct'))} $\\to$ {f2(g(m, 'repair_verified'))}" if m else P,
                     f2(g(m, "flag_rate")), f"{f2(g(m, 'acc_when_flagged'))} / {f2(g(m, 'acc_when_not_flagged'))}" if m else P,
                     f2(g(expl, tag, "math_verified_vote", "verified_vote"))])
        for k in ("plain", "plain_sc", "ledger", "ledger_sc", "repair", "restart"):
            M[f"gsm-{k}-{tag}"] = a(k)
        for k in ("verified_correct", "repair_verified", "restart_verified", "flag_rate", "acc_when_flagged", "acc_when_not_flagged"):
            M[f"gsm-{k}-{tag}"] = f2(g(m, k))
        M[f"gsm-vvote-{tag}"] = f2(g(expl, tag, "math_verified_vote", "verified_vote"))
    T.append(table("GSM8K (500 test problems). Plain, ledger and ledger SC use the fixed answer parser (\\texttt{summary\\_rescored.json}); SC, repair and restart keep the first parser, because their texts were not saved, so they may be slightly low. Plain: free CoT, greedy. SC: self-consistency over 5 plain samples (tokens in brackets). "
                   "Ledger: numbered computation lines, greedy. Repair: back to the first failing line, 4 samples, the candidate with fewest failed checks wins. "
                   "Restart: 4 new ledgers with the same rule. VCR: verified-correct rate (right answer and every line passes), ledger $\\to$ repair. "
                   "Flag: share of ledgers with a failing line. Acc flagged / not: ledger accuracy in each group. V-vote: vote among ledgers that pass the checker.",
                   "tab:gsm", ["Model", "Plain", "SC (tok)", "Ledger", "Repair (tok)", "Restart", "VCR", "Flag", "Acc flagged / not", "V-vote"],
                   rows, wide=True, size="\\scriptsize"))

    # ---------------- Table: other datasets
    rows = []
    for tag, nm in MODELS:
        for ds, dn in DATASETS:
            m = rescored(load(f"math__{tag}__{ds}"), f"math__{tag}__{ds}")
            a = lambda k: f2(g(m, k, "acc"))
            rows.append([nm, dn, a("plain"), a("plain_sc"), a("ledger"), a("repair"), a("restart"),
                         f"{f2(g(m, 'verified_correct'))} $\\to$ {f2(g(m, 'repair_verified'))}" if m else P,
                         f"{f2(g(m, 'acc_when_flagged'))} / {f2(g(m, 'acc_when_not_flagged'))}" if m else P])
            for k in ("plain", "plain_sc", "ledger", "repair", "restart"):
                M[f"ds-{ds}-{k}-{tag}"] = a(k)
            for k in ("verified_correct", "repair_verified", "acc_when_flagged", "acc_when_not_flagged", "flag_rate"):
                M[f"ds-{ds}-{k}-{tag}"] = f2(g(m, k))
    T.append(table("Other maths sets (up to 500 problems each). Plain and ledger use the fixed answer parser. Same columns as Table~\\ref{tab:gsm}. GraphWord is the new set built for this study.",
                   "tab:ds", ["Model", "Set", "Plain", "SC", "Ledger", "Repair", "Restart", "VCR", "Acc flagged / not"], rows, wide=True, size="\\scriptsize"))

    # ---------------- Table: GSM8K monitor and transfer
    rows = []
    for tag, nm in MODELS:
        mm = g(load(f"mathmon__{tag}"), "auroc")
        yn, yf = g(mm, "y_next"), g(mm, "y_final")
        bp = best_probe(yn, "probe_gsm8k")
        rows.append([nm, f2(g(yn, "entropy")), f2(g(yn, "confidence_combo")), f2(bp), f2(g(yn, "transfer_graph_monitor")),
                     f2(g(yn, "transfer_graph_monitor_restd")), f2(g(yf, "confidence_combo")), f2(best_probe(yf, "probe_gsm8k"))])
        M[f"gmon-probe-{tag}"] = f2(bp); M[f"gmon-combo-{tag}"] = f2(g(yn, "confidence_combo")); M[f"gmon-ent-{tag}"] = f2(g(yn, "entropy"))
        M[f"gmon-tr-{tag}"] = f2(g(yn, "transfer_graph_monitor_restd")); M[f"gmon-trraw-{tag}"] = f2(g(yn, "transfer_graph_monitor"))
    T.append(table("Early warning on GSM8K ledgers, with labels from the checker (no human labels). AUROC for a failing line within the next 3 lines, "
                   "and for a wrong final answer. GSM8K probe: best of four layers on the test half (slightly optimistic; a training-side layer choice is still to be added). Transfer: the monitor trained only on exact-graph tasks, used as is or with features re-standardised on GSM8K.",
                   "tab:gmon", ["Model", "Entropy", "Combo", "GSM8K probe", "Transfer", "Transfer (re-std.)", "Combo (answer)", "Probe (answer)"], rows, wide=True))

    # ---------------- Table: error injection (PSL)
    rows = []
    for tag, nm in MODELS:
        for sfx, dn in (("", "GSM8K"), ("__graphword", "GraphWord")):
            d = load(f"mathdtmi__{tag}{sfx}")
            rows.append([nm, dn, g(d, "n") if d else P, f2(g(d, "hit_rate")), f2(g(d, "revert_rate")), f2(g(d, "leak_rate")),
                         f2(g(d, "answer_changed")), f2(g(d, "answer_follows_corruption")), f2(g(d, "answer_returns_to_original"))])
            key = "gsm" if not sfx else "gw"
            for k in ("hit_rate", "revert_rate", "leak_rate", "answer_changed", "answer_follows_corruption", "answer_returns_to_original"):
                M[f"psl-{key}-{k}-{tag}"] = f2(g(d, k))
    T.append(table("Error injection into the model's own correct ledger (PSL triple). Propagate: later dependent lines take the value implied by the wrong line. "
                   "Silent correction: they keep the original value. Leak: lines that do not depend on it change. The last three columns concern the final answer.",
                   "tab:psl", ["Model", "Set", "$n$", "Propagate", "Silent corr.", "Leak", "Ans. changed", "Ans. follows", "Ans. original"], rows, wide=True, size="\\scriptsize"))

    # ---------------- Table: transfer across families (TG) and SCI
    rows = []
    for tag, nm in MODELS:
        dm = load(f"mdomain__{tag}"); mf = load(f"mmulti__{tag}")
        lo = g(mf, "lofo")
        inh, raw = g(dm, "circuit_inhouse"), g(dm, "raw", "circuit")
        tg = (inh - raw) if (inh is not None and raw is not None) else None
        sci = g(mf, "silent_computation")
        rows.append([nm, f2(g(dm, "raw", "test_in")), f2(raw), f2(g(dm, "fam_center", "circuit")), f2(inh), sgn(tg),
                     f2(g(lo, "lis", "raw")), f2(g(lo, "shortest_path", "raw")), f2(g(lo, "circuit_value", "raw")),
                     f"{f2(g(sci, 'lis', 'never_written_exact'))} / {f2(g(sci, 'lis', 'written_exact'))}" if sci else P,
                     f2(g(sci, "lis", "SCI")), f2(g(sci, "circuit_value", "SCI"))])
        M[f"tg-{tag}"] = sgn(tg)
        M[f"sci-lis-{tag}"] = f2(g(sci, "lis", "SCI")); M[f"sci-circ-{tag}"] = f2(g(sci, "circuit_value", "SCI"))
        M[f"sci-lisnw-{tag}"] = f2(g(sci, "lis", "never_written_exact")); M[f"sci-lisw-{tag}"] = f2(g(sci, "lis", "written_exact"))
        for fam in ("lis", "shortest_path", "circuit_value"):
            M[f"lofo-{fam}-{tag}"] = f2(g(lo, fam, "raw"))
    T.append(table("Does the monitor travel, and are skipped values computed silently? In-dist. and Circuit: the monitor of Table~\\ref{tab:monitor} (best layer). "
                   "Fam.-centred: features centred per family. In-house: probe trained on circuit. TG (Transfer Gap) = in-house $-$ circuit. "
                   "LOFO: leave one family out (train on the other two). SCI: Silent Computation Index on LIS and circuit; "
                   "``never / written'' is the exact-decode rate of never-written versus written needed values.",
                   "tab:tg", ["Model", "In-dist.", "Circuit", "Fam.-centred", "In-house", "TG", "LOFO LIS", "LOFO SP", "LOFO circ.",
                              "LIS never / written", "SCI LIS", "SCI circ."], rows, wide=True, size="\\scriptsize"))

    # ---------------- Table: lookahead (msilent) at the monitor layer, LIS
    rows = []
    for tag, nm in MODELS:
        s = load(f"msilent__{tag}"); L = g(load(f"mmon__{tag}"), "best_layer")
        r = [nm, f"L{L}" if L is not None else P]
        for fam in ("lis", "shortest_path"):
            for k in ("k1", "k2"):
                c = g(s, fam, f"L{L}", k)
                r.append(f"{f2(g(c, 'probe_exact'))} / {f2(g(c, 'baseline_exact'))}" if c else P)
        rows.append(r)
    T.append(table("Lookahead: exact-decode rate of the value written $k$ statements later, from the state at the current statement (probe / baseline that "
                   "uses only the current value). A probe that clearly beats the baseline would show planning ahead.",
                   "tab:look", ["Model", "Layer", "LIS $k{=}1$", "LIS $k{=}2$", "SP $k{=}1$", "SP $k{=}2$"], rows, size="\\scriptsize"))

    # ---------------- Table: disagreement signal
    rows = []
    for tag, nm in MODELS:
        d = g(load(f"mdis__{tag}"), "y_next", "test_in")
        rows.append([nm, f2(g(d, "disagreement")), f2(g(d, "entropy")), f2(g(d, "probe")), f2(g(d, "probe_plus_disagreement"))])
        M[f"dis-{tag}"] = f2(g(d, "disagreement"))
    T.append(table("A label-free backup signal: disagreement among 4 short continuations at each statement (AUROC for EW@3, in-distribution test).",
                   "tab:dis", ["Model", "Disagreement", "Entropy", "Probe", "Probe + dis."], rows))

    # ---------------- Table: PRM baseline
    rows = []
    for tag, nm in MODELS:
        pr = load(f"prm__{tag}"); mm = g(load(f"mathmon__{tag}"), "auroc", "y_next")
        rows.append([nm, f2(best_probe(mm, "probe_gsm8k")), f2(g(pr, "y_next", "prm_step")), f2(g(pr, "y_next", "prm_min_so_far")),
                     f2(g(pr, "y_final", "prm_min_so_far")), f2(g(pr, "cot_level_wrong_answer", "prm_min")), f2(g(pr, "cot_level_wrong_answer", "checker_flag"))])
        M[f"prm-step-{tag}"] = f2(g(pr, "y_next", "prm_step")); M[f"prm-cot-{tag}"] = f2(g(pr, "cot_level_wrong_answer", "prm_min"))
        M[f"prm-checker-{tag}"] = f2(g(pr, "cot_level_wrong_answer", "checker_flag"))
    T.append(table("Against a trained process reward model (Qwen2.5-Math-PRM-7B) on the same GSM8K lines. Columns 2--4: AUROC for a failing line within 3 lines. "
                   "Columns 5--7: detection of a wrong final answer. Checker: the free deterministic checker flag.",
                   "tab:prm", ["Model", "Probe (this study)", "PRM step", "PRM min so far", "PRM (answer)", "PRM min (CoT)", "Checker (CoT)"], rows, wide=True))

    # ---------------- data facts
    gw = snap.get("_data_graphword") or {}; rl = snap.get("_data_real") or {}
    M["gw-test"] = f"{gw['test']:,}" if "test" in gw else P
    M["gw-train"] = f"{gw['train']:,}" if "train" in gw else P
    M["gw-total"] = f"{gw['test'] + gw['train']:,}" if "test" in gw and "train" in gw else P
    for k, v in rl.items():
        M[f"real-{k}"] = f"{v:,}" if isinstance(v, int) else P
    nb = len(glob.glob(os.path.join(HERE, "..", "dgx_runs", "bench", "*.jsonl.gz")))
    M["bench-files"] = str(nb)

    # ranges over the models that have a value (used in the text)
    for pre in ("anat-omit", "anat-wrong", "gmon-probe", "gmon-combo", "gmon-tr", "psl-gsm-revert_rate", "psl-gsm-hit_rate",
                "ew-fa", "ew-recall", "ew-lead", "dis", "mon-probetr", "mon-combo", "sci-circ", "gsm-flag_rate"):
        vals = [float(M[f"{pre}-{t}"]) for t, _ in MODELS if M.get(f"{pre}-{t}") not in (None, P)]
        dd = 1 if pre == "ew-lead" else 2
        M[f"{pre}-range"] = f"{min(vals):.{dd}f}--{max(vals):.{dd}f}" if vals else P
        M[f"{pre}-n"] = str(len(vals))
    import collect_new
    collect_new.extend(M, T, table)
    # superseded main-text tables (their numbers stay in the appendix and in the macros):
    # tab:cut (unequal token budget), tab:psl (faulty injection), tab:prm (one model) -> tab:mint3, tab:psl2, tab:prm4
    T = [t for t in T if not any(f"\\label{{{l}}}" in t for l in ("tab:cut", "tab:psl", "tab:prm"))]
    # one file per table as well, so that sections/results.tex can place each table next to its text
    import re as _re
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    for t in T:
        mm = _re.search(r"\\label\{tab:([^}]*)\}", t)
        if mm:
            with open(os.path.join(HERE, "tables", f"tab_{mm.group(1)}.tex"), "w") as f:
                f.write("% generated by collect_results.py; do not edit by hand\n" + t)
    with open(os.path.join(HERE, "results_tables.tex"), "w") as f:
        f.write("% generated by collect_results.py; do not edit by hand\n" + "\n".join(T))
    with open(os.path.join(HERE, "results_macros.tex"), "w") as f:
        f.write("% generated by collect_results.py; do not edit by hand\n")
        f.write("\\makeatletter\n")
        for k, v in sorted(M.items()):
            v = v if v is not None else P
            v = "\\textbf{pending}" if v == P else v
            f.write(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}\n")
        f.write("\\makeatother\n")
    missing = sorted(k for k, v in M.items() if v in (None, P))
    print(f"runs read: {len(snap)}; macros: {len(M)}; pending macros: {len(missing)}")


if __name__ == "__main__":
    main()
