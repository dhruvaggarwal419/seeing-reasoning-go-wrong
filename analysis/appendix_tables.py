"""Writes app_tables_auto.tex: complete per-model tables of every number in every summary.json under
../dgx_runs/runs (plus the per-model block of runs/_explain/explain.json and two checker-version counts).
Included by sections/app_tables.tex.  Missing files or values print as "pending".
Only small JSON files and two small math.jsonl files are read.  Safe to re-run at any time:
    python3 appendix_tables.py && pdflatex main.tex
"""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RUNS = os.path.join(ROOT, "dgx_runs", "runs")
CODE = os.path.join(ROOT, "code")
OUT = os.path.join(HERE, "app_tables_auto.tex")
P = "pending"

MODELS = [  # (folder tag, short name in tables) -- same list as collect_results.py
    ("Qwen3-4B", "Qwen3-4B"),
    ("Qwen3-8B", "Qwen3-8B"),
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("Phi-3.5-mini-instruct", "Phi-3.5-mini"),
    ("Yi-1.5-9B-Chat", "Yi-1.5-9B"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B"),
    ("Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
]
DATASETS = [("", "GSM8K"), ("__svamp", "SVAMP"), ("__asdiv", "ASDiv"), ("__gsm_hard", "GSM-Hard"), ("__graphword", "GraphWord")]
OLD = [("Qwen3-4B", "_checkerv1", "Qwen3-4B (v1)"), ("Qwen2.5-7B-Instruct", "_checkerv2", "Qwen2.5-7B (v2)")]
TARGETS = [("y_next", "a wrong value within the next 3 statements ($y^{\\mathrm{next}}$)"),
           ("y_next_dep", "a skipped parent within the next 3 statements ($y^{\\mathrm{dep}}$)"),
           ("y_final", "a wrong final answer ($y^{\\mathrm{final}}$)")]
SETS = [("test_in", "In-dist."), ("test_ood_circuit", "Circuit")]


# ------------------------------------------------------------------ helpers
def load(name, fn="summary.json"):
    try:
        return json.load(open(os.path.join(RUNS, name, fn)))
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


def f(v, d=3):
    if v is None or isinstance(v, str):
        return P
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return P


def i0(v):
    return P if v is None else f"{float(v):,.0f}"


def ci(c, d=3):
    return P if not c or c[0] is None else f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def sg(v, d=3):
    return P if v is None else f"{v:+.{d}f}"


def layers_of(dct, prefix):
    """Sorted layer numbers of the keys '<prefix><L>' in dct."""
    if not dct:
        return []
    out = []
    for k in dct:
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", k)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def tex(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def pend_row(name, ncols):
    """One row for a model whose file is missing: the name and 'pending' across all other columns."""
    return [name, "__PEND__"]


def table(caption, label, header, rows, wide=True, colspec=None, size="\\scriptsize", sep="2.5pt"):
    env = "table*" if wide else "table"
    n = len(header)
    colspec = colspec or "|l|" + "c|" * (n - 1)
    out = [f"\\begin{{{env}}}[{'!tp' if wide else '!htbp'}]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering", size,
           f"\\setlength{{\\tabcolsep}}{{{sep}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\hline",
           " & ".join(header) + " \\\\", "\\hline"]
    for r in rows:
        r = list(r)
        for j, c in enumerate(r):
            if isinstance(c, str) and c.startswith("__PEND__"):
                txt = c[len("__PEND__"):].strip() or P
                r[j] = f"\\multicolumn{{{n - len(r) + 1}}}{{c|}}{{{txt}}}"
        out += [" & ".join(str(c) for c in r) + " \\\\", "\\hline"]
    out += ["\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(out)


T = []
def add(s):
    T.append(s)


def sub(title):
    """Tables float freely (headings would be left behind on their own), so a group only writes a comment."""
    add("% ---- " + title + "\n")


# ------------------------------------------------------------------ A. synthetic generation and monitor
def sec_monitor():
    sub("Exact-Graph Monitor")
    rows = []
    for tag, nm in MODELS:
        mo = load(f"mmon__{tag}")
        if mo is None:
            rows.append(pend_row(nm, 11)); continue
        L = layers_of(g(mo, "auroc", "y_next", "test_in"), "probe_L")
        th = g(mo, "thresholds") or {}
        dv = g(mo, "divergence_types") or {}
        rows.append([nm, ", ".join(map(str, L)) or P, g(mo, "best_layer") if g(mo, "best_layer") is not None else P,
                     i0(g(mo, "n_train_ex")), i0(g(mo, "n_test_ex")), f(g(mo, "pos_rate_train")),
                     f(th.get("0.05")), f(th.get("0.1")), f(th.get("0.2")),
                     f(dv.get("value_divergence_rate")), f(dv.get("dep_divergence_rate"))])
    add(table("Monitor set-up per model (\\texttt{mmon}). Layers: the four layers read ($\\ell_1$ to $\\ell_4$). Chosen: the layer picked by five-fold cross-validation on training problems. "
              "$n$ train and $n$ test: statements used (before the first wrong value). Pos. train: share of training statements with $y^{\\mathrm{next}}=1$. "
              "Thresholds: probe scores at 5\\%, 10\\% and 20\\% false positives on training statements. "
              "Value div. and dep. div.: share of test CoTs with a wrong value and with a skipped parent.",
              "tab:app-layers", ["Model", "Layers", "Chosen", "$n$ train", "$n$ test", "Pos. train", "Thr. 0.05", "Thr. 0.10", "Thr. 0.20", "Value div.", "Dep. div."], rows))

    for target, tname in TARGETS:
        rows = []
        for tag, nm in MODELS:
            mo = load(f"mmon__{tag}")
            if mo is None:
                rows.append(pend_row(nm, 12)); continue
            for sk, sn in SETS:
                c = g(mo, "auroc", target, sk)
                L = layers_of(c, "probe_L")
                pr = [f(g(c, f"probe_L{l}")) for l in L] + [P] * (4 - len(L))
                rows.append([nm, sn, i0(g(c, "n")), f(g(c, "pos_rate")), f(g(c, "entropy")), f(g(c, "neg_min_logprob")),
                             f(g(c, "position")), f(g(c, "confidence_combo"))] + pr[:4])
        add(table(f"Monitor (\\texttt{{mmon}}) area under the receiver operating characteristic curve (AUROC) for {tname}. In-dist.: new LIS and shortest path problems. Circuit: the circuit value family, never used to train the monitor. "
                  "Entropy: mean token entropy of the statement. $-$Min LP: negative lowest token log-probability. Position: relative position $i/n$. "
                  "Combo: logistic model on the three. $\\ell_1$ to $\\ell_4$: logistic probe on hidden states at each layer, $C=0.01$. "
                  "A value printed as pending means the target has only one class in that test set (no AUROC exists) or the run is missing.",
                  f"tab:app-mon-{target.replace('_', '')}",
                  ["Model", "Set", "$n$", "Pos.", "Entropy", "$-$Min LP", "Position", "Combo", "$\\ell_1$", "$\\ell_2$", "$\\ell_3$", "$\\ell_4$"], rows))

    for sk, sn in SETS:
        rows = []
        for tag, nm in MODELS:
            mo = load(f"mmon__{tag}")
            if mo is None:
                rows.append(pend_row(nm, 8)); continue
            for fpr in ("0.05", "0.1", "0.2"):
                e = g(mo, "early_warning", sk, fpr)
                rows.append([nm, fpr, f(g(e, "recall_divergent")), f(g(e, "mean_lead"), 2), f(g(e, "false_alarm_clean")),
                             f(g(e, "recall_wrong_final")), i0(g(e, "n_divergent")), i0(g(e, "n_clean"))])
        add(table(f"Early warning (\\texttt{{mmon}}) at the three thresholds, {sn.lower()} test set. FPR: false positive rate on training statements that sets the threshold. "
                  "Recall: share of diverging CoTs warned before the first wrong value. Lead: mean statements between the warning and the first wrong value. "
                  "False al.: share of fully correct CoTs with a warning. Rec. wrong: share of CoTs with a wrong final answer that get a warning.",
                  f"tab:app-ew-{sk.replace('_', '')}",
                  ["Model", "FPR", "Recall", "Lead", "False al.", "Rec. wrong", "$n$ div.", "$n$ clean"], rows, wide=False))


def sec_boot():
    sub("Bootstrap Intervals and the Layer by Strength Sweep")
    for target, tname in TARGETS:
        rows = []
        for tag, nm in MODELS:
            b = load(f"mboot__{tag}")
            if b is None:
                rows.append(pend_row(nm, 9)); continue
            for sk, sn in SETS:
                c = g(b, target, sk)
                if c is None:
                    rows.append([nm, sn, "__PEND__ one class only, or pending"]); continue
                fp = g(c, "fixed_probe")
                rows.append([nm, sn, i0(g(c, "n")), f(g(c, "pos_rate")), f"L{fp[0]}" if fp else P,
                             f"{f(g(c, 'probe', 'auc'))} {ci(g(c, 'probe', 'ci'))}", f"{f(g(c, 'combo', 'auc'))} {ci(g(c, 'combo', 'ci'))}",
                             f"{f(g(c, 'entropy', 'auc'))} {ci(g(c, 'entropy', 'ci'))}",
                             f"{sg(g(c, 'probe_minus_combo', 'mean'))} {ci(g(c, 'probe_minus_combo', 'ci'))}"])
        add(table(f"Bootstrap 95\\% confidence intervals (\\texttt{{mboot}}) for {tname}, from 1,000 resamples of test problems. Layer: the fixed probe, the layer with the best test AUROC at $C=0.01$ (slightly optimistic). Combo here uses $C=1$. Probe $-$ combo: mean paired difference over resamples.",
                  f"tab:app-boot-{target.replace('_', '')}",
                  ["Model", "Set", "$n$", "Pos.", "Layer", "Probe [CI]", "Combo [CI]", "Entropy [CI]", "Probe $-$ combo [CI]"], rows))

    Cs = ("0.001", "0.01", "0.1", "1.0")
    for target, tname in TARGETS:
        for sk, sn in SETS:
            rows = []
            any_model = False
            for tag, nm in MODELS:
                b = load(f"mboot__{tag}")
                sw = g(b, target, sk, "sweep")
                if sw is None:
                    rows.append(pend_row(nm, 6)); continue
                any_model = True
                Ls = sorted({int(k.split("|")[0]) for k in sw if not k.startswith("combo")})
                for j, l in enumerate(Ls):
                    rows.append([nm if j == 0 else "", f"L{l}"] + [f(sw.get(f"{l}|C{c}")) for c in Cs])
                rows.append(["", "combo", "", "", "", f(sw.get("combo|C1.0"))])
            if not any_model and target == "y_final" and sk == "test_ood_circuit":
                continue
            add(table(f"Probe AUROC (\\texttt{{mboot}}) for every layer and strength $C$, {tname}, {sn.lower()} test set. Combo row: confidence combination with $C=1$.",
                      f"tab:app-sweep-{target.replace('_', '')}-{sk.replace('_', '')}",
                      ["Model", "Layer", "$C$=0.001", "$C$=0.01", "$C$=0.1", "$C$=1"], rows, wide=False))


def sec_transfer():
    sub("Transfer Across Families, Disagreement and Silent Computation")
    rows = []
    views = ("raw", "fam_center", "fam_std", "cot_center", "delta")
    for tag, nm in MODELS:
        d = load(f"mdomain__{tag}")
        if d is None:
            rows.append(pend_row(nm, 14)); continue
        r = [nm, f"L{d.get('layer')}"]
        for v in views:
            r += [f(g(d, v, "test_in")), f(g(d, v, "circuit"))]
        r += [f(g(d, "circuit_inhouse")), f(g(d, "circuit_pos_rate"))]
        rows.append(r)
    add(table("Feature views for transfer to the circuit family (\\texttt{mdomain}), target $y^{\\mathrm{next}}$. Raw: states as they are. "
              "Fam. centre: each family's mean state removed. Fam. std.: family-wise standardisation. CoT centre: mean state of the same CoT removed. "
              "Delta: change of state since the previous statement. In: in-distribution test. Circ.: circuit. In-house: probe trained on half of the circuit problems "
              "and tested on the other half. Pos.: share of positive circuit statements.",
              "tab:app-domain",
              ["Model", "Layer", "Raw in", "Raw circ.", "Fam. centre in", "Fam. centre circ.", "Fam. std. in", "Fam. std. circ.",
               "CoT centre in", "CoT centre circ.", "Delta in", "Delta circ.", "In-house", "Pos."], rows, sep="2pt"))

    rows = []
    fams = (("lis", "LIS"), ("shortest_path", "SP"), ("circuit_value", "Circuit"))
    for tag, nm in MODELS:
        d = load(f"mmulti__{tag}")
        if d is None:
            rows.append(pend_row(nm, 11)); continue
        r = [nm, f"L{d.get('layer')}"]
        for fk, _ in fams:
            r += [f(g(d, "lofo", fk, "raw")), f(g(d, "lofo", fk, "family_centered")), f(g(d, "lofo", fk, "entropy"))]
        rows.append(r)
    add(table("Leave one family out (\\texttt{mmulti}), target $y^{\\mathrm{next}}$: train on two families and test on the third. "
              "For circuit, training uses half of its problems and testing the other half. Raw and centred: probe on raw or family-centred states. "
              "Entropy: the entropy baseline on the same held-out statements.",
              "tab:app-lofo",
              ["Model", "Layer", "LIS raw", "LIS centred", "LIS entropy", "SP raw", "SP centred", "SP entropy",
               "Circ. raw", "Circ. centred", "Circ. entropy"], rows))

    rows = []
    for tag, nm in MODELS:
        d = load(f"mmulti__{tag}")
        if d is None:
            rows.append(pend_row(nm, 9)); continue
        r = [nm]
        for fk in ("lis", "circuit_value"):
            s = g(d, "silent_computation", fk)
            r += [f(g(s, "written_exact")), f(g(s, "never_written_exact")), i0(g(s, "n_never_written")), f(g(s, "SCI"))]
        rows.append(r)
    add(table("Silent Computation Index (SCI) from \\texttt{mmulti}. Written: exact-decode rate of written values. Never: exact-decode rate of needed values the CoT never writes. "
              "$n$ never: number of such values. Circuit values are bits, so 0.5 is chance.",
              "tab:app-sci", ["Model", "LIS written", "LIS never", "LIS $n$ never", "LIS SCI", "Circ. written", "Circ. never", "Circ. $n$ never", "Circ. SCI"], rows))

    rows = []
    for tag, nm in MODELS:
        d = load(f"mdis__{tag}")
        if d is None:
            rows.append(pend_row(nm, 12)); continue
        for target, _ in TARGETS:
            r = [nm, target.replace("_", "\\_")]
            for sk, _ in SETS:
                c = g(d, target, sk)
                r += [i0(g(c, "n")), f(g(c, "disagreement")), f(g(c, "probe")), f(g(c, "entropy")), f(g(c, "probe_plus_disagreement"))]
            rows.append(r)
    add(table("Disagreement among 4 short continuations (\\texttt{mdis}), AUROC on both test sets for the three targets. Probe: the monitor of Table~\\ref{tab:app-layers} at its chosen layer, "
              "trained for $y^{\\mathrm{next}}$ only. Probe + dis.: logistic model on probe score, disagreement and entropy fitted on training statements.",
              "tab:app-dis",
              ["Model", "Target", "$n$ in", "Dis. in", "Probe in", "Entropy in", "Probe + dis. in", "$n$ circ.", "Dis. circ.", "Probe circ.", "Entropy circ.", "Probe + dis. circ."],
              rows, sep="2pt"))

    for fk, fn in (("lis", "LIS"), ("shortest_path", "shortest path"), ("circuit_value", "circuit value")):
        rows = []
        for tag, nm in MODELS:
            d = g(load(f"msilent__{tag}"), fk)
            if d is None:
                rows.append(pend_row(nm, 10)); continue
            Ls = sorted(d, key=lambda s: int(s[1:]))
            for j, L in enumerate(Ls):
                r = [nm if j == 0 else "", L]
                for k in ("k0", "k1", "k2", "k3"):
                    c = g(d, L, k)
                    r.append(f"{f(g(c, 'probe_exact'))} / {f(g(c, 'baseline_exact'))}" if c else P)
                r += [i0(g(d, L, k, "n_test")) for k in ("k0", "k1", "k2", "k3")]
                rows.append(r)
        add(table(f"Value probes on {fn} (\\texttt{{msilent}}): exact-decode rate of the value written $k$ statements later, read at the current statement "
                  "(probe / baseline that uses only the current value). $k=0$ is the value just written. $n$: test statements.",
                  f"tab:app-silent-{fk.replace('_', '')}",
                  ["Model", "Layer", "$k{=}0$", "$k{=}1$", "$k{=}2$", "$k{=}3$", "$n_0$", "$n_1$", "$n_2$", "$n_3$"], rows))


def sec_repair():
    sub("Repair After a Warning")
    pols = ("base", "warn_resample", "warn_verify", "restart", "random_cut", "oracle_cut")
    pnames = ("Base", "Warned resample", "Warned verify", "Restart", "Random cut", "Oracle cut")
    for grp, gname in (("in", "in-distribution families (LIS and shortest path)"), ("ood_circuit", "circuit value family"), ("all", "all three families")):
        rows = []
        for tag, nm in MODELS:
            d = g(load(f"mint__{tag}"), grp)
            if d is None:
                rows.append(pend_row(nm, 9)); continue
            for j, (mk, mn, fmt) in enumerate((("acc", "Accuracy", f), ("extra_tokens", "Extra tokens", i0),
                                               ("wrong_values", "Wrong values", lambda v: f(v, 2)), ("of", "OF", f))):
                rows.append([f"{nm} ($n$={d.get('n')}, warned {d.get('n_warned')})" if j == 0 else "", mn] + [fmt(g(d, p, mk)) for p in pols])
        add(table(f"First repair study (\\texttt{{mint}}) on greedy test CoTs, {gname}. Each policy uses 4 extra samples and a majority vote; verify uses one greedy continuation. "
                  "Extra tokens: mean generated tokens per CoT. Wrong values: mean number of wrong stated values. OF: order fidelity (Kendall's $\\tau_b$ between graph rank "
                  "and first position of each node). Unwarned CoTs keep their original answer.",
                  f"tab:app-mint-{grp.replace('_', '')}", ["Model", "Measure"] + list(pnames), rows))

    cuts = ("warn", "back2", "frac_0", "frac_25", "frac_50", "frac_75", "val_cut", "dep_cut")
    cnames = ("Warn", "Back 2", "Frac 0", "Frac 25", "Frac 50", "Frac 75", "Val cut", "Dep cut")
    for grp, gname in (("in", "in-distribution families"), ("circuit", "circuit value family")):
        rows = []
        for tag, nm in MODELS:
            d = g(load(f"mint2__{tag}"), grp)
            if d is None:
                rows.append(pend_row(nm, 10)); continue
            for j, (mk, mn) in enumerate((("n", "$n$"), ("acc", "Accuracy"), ("base_acc_same_cots", "Base"), ("gain", "Gain"),
                                          ("gain_ci", "Gain CI"), ("tokens", "Tokens"))):
                cells = []
                for c in cuts:
                    v = g(d, c, mk)
                    cells.append(i0(v) if mk in ("n", "tokens") else (ci(v) if mk == "gain_ci" else (sg(v) if mk == "gain" else f(v))))
                rows.append([nm if j == 0 else "", mn] + cells)
        add(table(f"Where to go back (\\texttt{{mint2}}), all test CoTs of the {gname}. Four continuations per cut point, majority vote. "
                  "Base: accuracy of the original CoTs in the same set. Gain: accuracy minus base, with a 95\\% bootstrap interval over CoTs. "
                  "Tokens: mean generated tokens per CoT over the 4 continuations. Warn: just after the warned statement $w$. Back 2: $w-2$. "
                  "Frac $x$: $x$\\% of the way to $w$ (0 is a full restart). Val cut and dep cut: oracles at the first wrong value and the first skipped parent.",
                  f"tab:app-mint2-{grp}", ["Model", "Measure"] + list(cnames), rows, sep="2pt"))

    bins = ("0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0")
    rows = []
    for tag, nm in MODELS:
        d = load(f"mint2__{tag}")
        if d is None:
            rows.append(pend_row(nm, 7)); continue
        for grp, gn in (("in", "In-dist."), ("circuit", "Circuit")):
            a = g(d, grp, "acc_by_cut_position") or {}
            rows.append([nm, gn] + [(f"{f(a[b][0])} ({a[b][1]})" if b in a and a[b][0] is not None else (f"none ({a[b][1]})" if b in a else P)) for b in bins])
    add(table("Accuracy of the voted continuation by relative cut position (cut statement divided by CoT length), pooled over all cut policies of \\texttt{mint2}. "
              "Brackets: number of (CoT, policy) pairs in the bin.",
              "tab:app-mint2-pos", ["Model", "Set", "0 to 0.2", "0.2 to 0.4", "0.4 to 0.6", "0.6 to 0.8", "0.8 to 1"], rows))


def sec_explain():
    sub("Anatomy of Failure")
    try:
        ex = json.load(open(os.path.join(RUNS, "_explain", "explain.json")))
    except Exception:
        ex = {}
    rows = []
    for tag, nm in MODELS:
        s = g(ex, tag, "synthetic")
        if s is None:
            rows.append(pend_row(nm, 12)); continue
        an = s.get("wrong_answer_anatomy") or {}
        rows.append([nm, i0(s.get("n")), f(s.get("acc")), f(s.get("divergence_rate")), f(an.get("omission")), f(an.get("wrong_value")),
                     f(an.get("unfaithful_final")), f(s.get("lucky_rate")), f(s.get("first_error_rel_rank")), f(s.get("first_error_indegree_ratio")),
                     f(s.get("entropy_at_wrong")), f(s.get("entropy_at_right"))])
    add(table("Failure anatomy on the exact-graph test CoTs (greedy and sampled), from \\texttt{\\_explain/explain.json}. Div.: share of CoTs with a wrong value. "
              "Omission, wrong value and unfaithful final split the wrong answers. Lucky: right answer with a wrong value (share of all CoTs). "
              "Rel. rank: rank of the first wrong node divided by the largest rank in its graph (mean). In-degree: in-degree of the first wrong node divided by the mean in-degree of its graph. "
              "Entropy wrong / right: mean token entropy at wrong and at right statements, over CoTs that contain a wrong value.",
              "tab:app-anatomy", ["Model", "$n$", "Accuracy", "Div.", "Omission", "Wrong value", "Unfaithful final", "Lucky", "Rel. rank", "In-degree",
                                  "Entropy wrong", "Entropy right"], rows))
    rows = []
    for tag, nm in MODELS:
        v = g(ex, tag, "math_verified_vote")
        rows.append([nm, i0(g(v, "n")), f(g(v, "self_consistency")), f(g(v, "verified_vote")), f(g(v, "share_with_a_verified_ledger"))] if v else pend_row(nm, 5))
    add(table("Vote among GSM8K ledgers that pass the checker (from \\texttt{explain.json}). SC: ledger self-consistency. V-vote: majority among the greedy and sampled ledgers "
              "that pass every check. Share: problems with at least one passing ledger.",
              "tab:app-vvote", ["Model", "$n$", "SC", "V-vote", "Share"], rows, wide=False))


def math_rows(fn_row, ncols, with_old=True):
    rows = []
    for sfx, dn in DATASETS:
        for tag, nm in MODELS:
            m = load(f"math__{tag}{sfx}")
            rows.append([nm, dn] + fn_row(m) if m else [nm, dn, "__PEND__"])
    if with_old:
        for tag, sfx, nm in OLD:
            m = load(f"math__{tag}{sfx}")
            rows.append([nm, "GSM8K"] + fn_row(m) if m else [nm, "GSM8K", "__PEND__"])
    return rows


def sec_math():
    sub("Ledgers on Real Maths")
    conds = ("plain", "plain_sc", "ledger", "ledger_sc", "repair", "restart")
    cn = ("Plain", "Plain SC", "Ledger", "Ledger SC", "Repair", "Restart")

    def r1(m):
        return [x for c in conds for x in (f(g(m, c, "acc")), i0(g(m, c, "tokens")))]
    hdr = ["Model", "Set"] + [x for c in cn for x in (f"{c} acc.", "tok.")]
    rows = math_rows(r1, len(hdr))
    add(table("Ledgers on real maths (\\texttt{math}), accuracy and mean generated tokens per problem of every condition, as stored by each run. Runs made before the parser fix use the first answer parser here; Table~\\ref{tab:gsm} and Table~\\ref{tab:corr} give the fixed values. Up to 500 problems per set (300 for SVAMP). Rows marked v1 or v2 use old checker versions (Appendix~\\ref{app:checker-history}); all other rows use v3. Plain: free CoT, greedy. Plain SC: vote over 5 plain samples. Ledger: greedy ledger. Ledger SC: vote over 5 ledger samples. "
              "Repair: back to the first failing line, 4 samples, fewest failed checks then majority. Restart: 4 new ledgers with the same rule. "
              "Repair and restart tokens include the greedy ledger.",
              "tab:app-math-acc", hdr, rows, sep="2pt"))

    whys = ("arithmetic", "grounding", "order", "unparsable", "no_answer")

    def r2(m):
        w = g(m, "why") or {}
        return [f(g(m, "verified_correct")), f(g(m, "repair_verified")), f(g(m, "restart_verified")), f(g(m, "flag_rate")),
                f(g(m, "acc_when_flagged")), f(g(m, "acc_when_not_flagged"))] + [str(w.get(k, 0)) for k in whys]
    hdr = ["Model", "Set", "VCR ledger", "VCR repair", "VCR restart", "Flag rate", "Acc. flagged", "Acc. not flagged",
           "Arith.", "Ground.", "Order", "Unpars.", "No ans."]
    rows = math_rows(r2, len(hdr))
    add(table("Checker results on real maths (\\texttt{math}). VCR: verified-correct rate (right answer and every line passes) of the greedy ledger, after repair and after restart. "
              "Flag rate: share of greedy ledgers with a failing line. Acc. flagged / not flagged: ledger accuracy in each group. "
              "The last five columns count flagged ledgers by the reason of their first failure.",
              "tab:app-math-check", hdr, rows))


def sec_mathmon():
    sub("Monitor on GSM8K Ledgers and the Process Reward Model")
    runs = [(tag, "", nm) for tag, nm in MODELS] + [(t, s, n) for t, s, n in OLD]
    rows, rows2 = [], []
    for tag, sfx, nm in runs:
        d = load(f"mathmon__{tag}{sfx}")
        if d is None:
            rows.append(pend_row(nm, 13)); rows2.append(pend_row(nm, 6)); continue
        for j, (target, tn) in enumerate((("y_next", "next"), ("y_final", "final"))):
            c = g(d, "auroc", target)
            rows.append([nm if j == 0 else "", tn, (f"{i0(d.get('n_examples'))} / {i0(d.get('n_train'))} / {i0(d.get('n_test'))}" if j == 0 else ""),
                         (f"L{d.get('monitor_layer')}" if j == 0 else ""), f(g(c, "pos_rate_test")), f(g(c, "entropy")), f(g(c, "neg_min_logprob")),
                         f(g(c, "position")), f(g(c, "confidence_combo")), f(g(c, "transfer_graph_monitor")), f(g(c, "transfer_graph_monitor_restd")),
                         f(max([v for k, v in (c or {}).items() if k.startswith("probe_gsm8k") and v is not None], default=None)),
                         str(max(((v, k) for k, v in (c or {}).items() if k.startswith("probe_gsm8k") and v is not None), default=(None, "L?"))[1]).replace("probe_gsm8k_", "")])
            Ls = layers_of(c, "probe_gsm8k_L")
            cells = [f"L{l}: {f(g(c, f'probe_gsm8k_L{l}'))}" for l in Ls] + [P] * (5 - len(Ls))
            rows2.append([nm if j == 0 else "", tn] + cells[:5])
    add(table("Early warning on GSM8K ledgers (\\texttt{mathmon}), labels from the checker. Next: a failing line within the next 3 lines. Final: a wrong final answer. "
              "$n$: statements in all / train (even problem index) / test (odd index). Mon. layer: layer of the exact-graph monitor. "
              "Transfer: the exact-graph monitor used as is; re-std.: with features re-standardised on GSM8K training lines. "
              "Best probe: best of the GSM8K probes on the test half (optimistic) and its layer (Table~\\ref{tab:app-mathmon-layers}).",
              "tab:app-mathmon",
              ["Model", "Target", "$n$ all / train / test", "Mon. layer", "Pos.", "Entropy", "$-$Min LP", "Position", "Combo", "Transfer", "Re-std.", "Best probe", "Layer"],
              rows, sep="2pt"))
    add(table("GSM8K probe AUROC at every layer read (\\texttt{mathmon}), $C=0.01$, trained on even and tested on odd problems.",
              "tab:app-mathmon-layers", ["Model", "Target", "Probe 1", "Probe 2", "Probe 3", "Probe 4", "Probe 5"], rows2))

    rows = []
    for tag, nm in MODELS:
        d = load(f"prm__{tag}")
        if d is None:
            rows.append(pend_row(nm, 9)); continue
        rows.append([nm, i0(d.get("n_test")), f(g(d, "y_next", "prm_step")), f(g(d, "y_next", "prm_min_so_far")), f(g(d, "y_final", "prm_step")),
                     f(g(d, "y_final", "prm_min_so_far")), i0(g(d, "cot_level_wrong_answer", "n")), f(g(d, "cot_level_wrong_answer", "prm_min")),
                     f(g(d, "cot_level_wrong_answer", "checker_flag"))])
    add(table("Process reward model Qwen2.5-Math-PRM-7B on the same GSM8K lines (\\texttt{prm}). Step: risk $1-P(\\text{good})$ of the current line. "
              "Min so far: risk of the worst line up to now. CoT level: greedy ledgers of the test half; PRM min is the lowest step score and checker is the flag.",
              "tab:app-prm", ["Model", "$n$ lines", "Next: step", "Next: min so far", "Final: step", "Final: min so far", "$n$ CoTs", "CoT: PRM min", "CoT: checker"], rows))

    rows = []
    for tag, nm in MODELS:
        for sfx, dn in (("", "GSM8K"), ("__graphword", "GraphWord")):
            d = load(f"mathdtmi__{tag}{sfx}")
            rows.append([nm, dn, i0(g(d, "n")), f(g(d, "hit_rate")), f(g(d, "revert_rate")), f(g(d, "leak_rate")), f(g(d, "answer_changed")),
                         f(g(d, "answer_follows_corruption")), f(g(d, "answer_returns_to_original"))] if d else [nm, dn, "__PEND__"])
    for tag, sfx, nm in OLD:
        d = load(f"mathdtmi__{tag}{sfx}")
        rows.append([nm, "GSM8K", i0(g(d, "n")), f(g(d, "hit_rate")), f(g(d, "revert_rate")), f(g(d, "leak_rate")), f(g(d, "answer_changed")),
                     f(g(d, "answer_follows_corruption")), f(g(d, "answer_returns_to_original"))] if d else [nm, "GSM8K", "__PEND__"])
    add(table("Error injection into the model's own passing ledger (\\texttt{mathdtmi}). $n$: injections. Propagate: dependent later lines take the value implied by the changed line. "
              "Silent corr.: they keep the original value. Leak: lines that do not depend on it change. Changed, follows, original: share of final answers that change, "
              "that equal the propagated answer, and that equal the original answer.",
              "tab:app-psl", ["Model", "Set", "$n$", "Propagate", "Silent corr.", "Leak", "Changed", "Follows", "Original"], rows))


def sec_rollback():
    sub("Probabilistic Rollback")
    pols = ("restart", "fail_line", "random", "ancestors_risk", "learned_text_only", "learned", "learned_hint", "fail_line_hint", "oracle")
    rows = []
    found = False
    for tag, nm in MODELS:
        d = load(f"rollback__{tag}")
        if d is None:
            rows.append(pend_row(nm, 7)); continue
        found = True
        for j, p in enumerate(pols):
            r = [f"{nm} ({d.get('n_test')} test)" if j == 0 else "", tex(p)]
            for B in ("B1", "B2", "B3", "B4"):
                c = g(d, "policies", p, B)
                r.append(f"{f(g(c, 'acc'))} {ci(g(c, 'ci'))} {i0(g(c, 'tokens'))}" if c else P)
            r.append(f(g(d, "policies", p, "B2", "verified")))
            rows.append(r)
    add(table("Probabilistic rollback (\\texttt{rollback}), accuracy [95\\% CI] and mean tokens per failing ledger at budgets of 1 to 4 tries; "
              "Ver. B2: verified-correct share at 2 tries. Hint policies have at most 2 tries."
              + ("" if found else " No rollback run had finished when this file was generated."),
              "tab:app-rollback", ["Model", "Policy", "$B=1$", "$B=2$", "$B=3$", "$B=4$", "Ver. B2"], rows, sep="2pt"))
    rows = []
    for tag, nm in MODELS:
        d = load(f"rollback__{tag}")
        if d is None:
            rows.append(pend_row(nm, 8)); continue
        hp = g(d, "fix_rate_hint_vs_plain_same_line") or {}
        rows.append([nm, i0(d.get("n_failures")), f(d.get("H1_best_line_is_failing_line")), f(d.get("H1_best_line_relative_position_mean")),
                     i0(d.get("H1_n_fixable")), f(d.get("H4_fix_rate_ancestor_lines")), f(d.get("H4_fix_rate_other_earlier_lines")),
                     f"{f(hp.get('plain'))} / {f(hp.get('hint'))}"])
    add(table("Rollback hypotheses. Best is fail: share of fixable failures whose best line is the failing line (H1). Rel. pos.: mean relative position of the best line. "
              "Ancestor and other: fix rates of written ancestors and of other earlier lines (H4). Plain / hint: fix rates without and with the hint (H6).",
              "tab:app-rollback-h", ["Model", "Failures", "Best is fail", "Rel. pos.", "$n$ fixable", "Ancestor", "Other", "Plain / hint"], rows))


def sec_new():
    """Tables for the runs of 2026-10-09 afternoon and evening (mint3, mathdtmi2, rollback2, xmon, self-training runs)."""
    sub("Runs of 2026-10-09")
    cuts = ("warn", "back2", "frac_0", "frac_25", "frac_50", "frac_75", "val_cut", "dep_cut")
    cnames = ("Warn", "Back 2", "Frac 0", "Frac 25", "Frac 50", "Frac 75", "Val cut", "Dep cut")
    rows = []
    for tag, nm in MODELS:
        d = g(load(f"mint3__{tag}"), "in")
        if d is None:
            continue
        for j, (mk, mn) in enumerate((("n", "$n$"), ("acc", "Accuracy"), ("gain", "Gain"), ("gain_ci", "Gain CI"), ("tokens", "Tokens"))):
            cells = []
            for c in cuts:
                v = g(d, c, mk)
                cells.append(i0(v) if mk in ("n", "tokens") else (ci(v) if mk == "gain_ci" else (sg(v) if mk == "gain" else f(v))))
            rows.append([nm if j == 0 else "", mn] + cells)
    add(table("Where to go back with an equal total token budget (\\texttt{mint3}), in-distribution families, all test CoTs. Same layout as Table~\\ref{tab:app-mint2-in}. "
              "Phi-3.5-mini was stopped before it finished.", "tab:app-mint3", ["Model", "Measure"] + list(cnames), rows, sep="2pt"))

    rows = []
    for tag, nm in MODELS:
        for sfx, dn in (("", "GSM8K"), ("__graphword", "GraphWord")):
            d = load(f"mathdtmi2__{tag}{sfx}")
            if d is None:
                continue
            rows.append([nm, dn, i0(g(d, "n")), f(g(d, "hit_rate")), f(g(d, "revert_rate")), f(g(d, "leak_rate")), f(g(d, "answer_changed")),
                         f(g(d, "answer_follows_corruption")), f(g(d, "answer_returns_to_original"))])
    add(table("Error injection after the fix (\\texttt{mathdtmi2}): computed lines only, and line numbers with a space are read. Columns as in Table~\\ref{tab:app-psl}.",
              "tab:app-psl2", ["Model", "Set", "$n$", "Follow", "Revert", "Leak", "Changed", "Follows", "Original"], rows))

    pols = ("only_restart", "only_restart_hint", "only_reason_hint", "only_fail_hint", "only_fail_line", "only_back1", "only_back2", "only_back3",
            "best_train_arm", "dynamic_portfolio")
    rows = []
    for tag, nm in MODELS:
        d = load(f"rollback2__{tag}", "summary2.json")
        if d is None:
            continue
        for j, p in enumerate(pols):
            r = [f"{nm} ({d.get('n_test')} test)" if j == 0 else "", tex(p.replace("only_", ""))]
            for B in ("B1", "B2", "B3", "B4"):
                c = g(d, "policies", p, B)
                r.append(f"{f(g(c, 'acc'))} {ci(g(c, 'ci'))} {i0(g(c, 'tokens'))}" if c else P)
            r.append(f(g(d, "single_arm_rate_test", p.replace("only_", ""))) if p.startswith("only_") else "--")
            rows.append(r)
    add(table("Second rollback round (\\texttt{rollback2}): accuracy [95\\% CI over failures] and mean tokens on held-out failures (odd problem ids) at 1 to 4 tries, for single arms, "
              "for the arm best on the even ids, and for the dynamic portfolio. Accuracy at one try uses the first sample of each arm. Rate: share of all samples of the arm that pass and are correct.",
              "tab:app-rollback2", ["Model", "Policy", "$B=1$", "$B=2$", "$B=3$", "$B=4$", "Rate"], rows, sep="2pt"))

    rows = []
    for tag, nm in MODELS:
        x = load(f"xmon__{tag}")
        if x is None or g(x, "b1") is None:
            continue
        for tgt in ("y_next", "y_final"):
            cv = g(x, "b1", tgt, "curve") or {}
            for k in ("25", "50", "100", "200", "all"):
                c = cv.get(k)
                if not c:
                    continue
                rows.append([nm if (tgt == "y_next" and k == "25") else "", tex(tgt) if k == "25" else "", k if k != "all" else f"all ({c.get('n_problems')})",
                             f(g(c, "scratch", "mean")), f(g(c, "prior_l2", "mean")), f(g(c, "prior_stack_conf", "mean")), f(g(c, "conf_combo", "mean") if isinstance(g(c, "conf_combo"), dict) else g(c, "conf_combo")),
                             f"{sg(g(c, 'paired', 'prior_l2-scratch', 'mean'))} {ci(g(c, 'paired', 'prior_l2-scratch', 'ci'))}"])
    add(table("Few-label monitors on GSM8K (\\texttt{xmon}, part B1). $k$: labelled training problems (mean over 5 random draws, 1 draw for all). Scratch: probe trained only on the $k$ problems. "
              "Prior L2: probe pulled towards the synthetic monitor. Prior + conf.: synthetic score stacked with confidence. Combo: confidence combination. Last column: prior L2 minus scratch [95\\% CI].",
              "tab:app-xmon-b1", ["Model", "Target", "$k$", "Scratch", "Prior L2", "Prior + conf.", "Combo", "Prior$-$scratch [CI]"], rows, sep="2pt"))

    rows = []
    for tag, nm in MODELS:
        x = load(f"xmon__{tag}")
        if x is None:
            continue
        for dom, key in (("Synthetic", "b7_synthetic"), ("GSM8K", "b7_gsm8k")):
            R = g(x, "b4_b7", key, "rules") or {}
            for rule in ("old_insample_exampleFPR|r1", "oof_cleanCoT|r1|fa0.1", "oof_cleanCoT|r2|fa0.1", "oof_cleanCoT|r3|fa0.1", "oof_cleanCoT|r1|fa0.2"):
                t = g(R, rule, "test_in")
                if t is None:
                    continue
                rows.append([nm, dom, tex(rule), f(g(R, rule, "train_false_alarm_clean")), f"{f(g(t, 'recall_divergent'))} {ci(g(t, 'recall_divergent_ci'))}",
                             f(g(t, "mean_lead"), 2), f"{f(g(t, 'false_alarm_clean'))} {ci(g(t, 'false_alarm_clean_ci'))}", i0(g(t, "n_clean"))])
    add(table("Warning thresholds (\\texttt{xmon}, part B7). Old: threshold from training statements of the same examples the probe was fitted on. "
              "OOF: threshold set out of fold on clean training CoTs at a 10\\% or 20\\% false-alarm target; $r$: warn after $r$ risky statements in a row. "
              "Recall of diverging CoTs, mean lead in statements and false alarms on clean test CoTs, with 95\\% CIs.",
              "tab:app-xmon-b7", ["Model", "Data", "Rule", "Train FA", "Recall [CI]", "Lead", "False alarm [CI]", "$n$ clean"], rows, sep="2pt"))


def sec_checker_versions():
    sub("Old Checker Versions")
    label = "app:checker-history-tab"
    sys.path.insert(0, CODE)
    rows = []
    try:
        import fb_math as FM
        for tag, sfx, nm in OLD:
            old = os.path.join(RUNS, f"math__{tag}{sfx}", "math.jsonl")
            new = os.path.join(RUNS, f"math__{tag}", "math.jsonl")
            if not (os.path.exists(old) and os.path.exists(new)):
                rows.append(pend_row(nm, 8)); continue
            O = [json.loads(l) for l in open(old)]
            N = {r["id"]: r for r in (json.loads(l) for l in open(new))}
            same = sum(1 for r in O if r["id"] in N and N[r["id"]]["ledger_text"] == r["ledger_text"])
            ch = cleared = added = 0
            by = {}
            for r in O:
                _, fl, _ = FM.check_ledger(r["q"], r["ledger_text"])
                if (fl is not None) != bool(r["flagged"]):
                    ch += 1
                    if r["flagged"]:
                        cleared += 1; by[r["why"]] = by.get(r["why"], 0) + 1
                    else:
                        added += 1
            rows.append([nm, str(len(O)), str(same), str(sum(bool(r["flagged"]) for r in O)), str(ch), str(cleared), str(added),
                         ", ".join(f"{tex(k)} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])) or "none"])
    except Exception as e:
        rows.append(["error", "__PEND__ " + tex(type(e).__name__)])
    add(table("Verdict changes when the current checker (v3) re-checks the greedy GSM8K ledgers saved by the older runs. Same text: ledgers identical to the v3 run. "
              "Old flags: ledgers flagged by the old checker. Changed: verdicts that differ under v3. Cleared: flagged before, pass now (by old failure reason). "
              "New flags: passed before, flagged now.",
              "tab:app-checker-changes", ["Run", "Ledgers", "Same text", "Old flags", "Changed", "Cleared", "New flags", "Cleared by reason"], rows))


def run_list():
    """\\appRunTable: every run folder with its state and run time (from the queue logs).  Used in app_reproducibility.tex."""
    times = {}
    for lg in ("_mon_pipeline.log", "_phase2_pipeline.log", "_post_pipeline.log"):
        try:
            for line in open(os.path.join(RUNS, lg)):
                m = re.search(r"END (\S+) (done|FAILED[^(]*)\(([\d.]+) min\)", line)
                if m:
                    times.setdefault(m.group(1), []).append((m.group(2).strip(), float(m.group(3))))
        except Exception:
            pass
    names = sorted(d for d in os.listdir(RUNS) if os.path.isdir(os.path.join(RUNS, d)) and not d.startswith("_")
                   and not d.startswith("setup_env") and d != "bench")
    cells = []
    for n in names:
        s = os.path.exists(os.path.join(RUNS, n, "summary.json")); dn = os.path.exists(os.path.join(RUNS, n, "DONE"))
        st = "done" if dn else "not done"
        t = times.get(n)
        tt = f"{[x for x in t if x[0] == 'done'][-1][1]:.1f}" if t and any(x[0] == "done" for x in t) else "not logged"
        nf = sum(1 for x in (t or []) if x[0] != "done")
        cells.append((tex(n), st + (" (summary)" if s else ""), tt, str(nf)))
    half = (len(cells) + 1) // 2
    left, right = cells[:half], cells[half:]
    rows = []
    for k in range(half):
        a = left[k]; b = right[k] if k < len(right) else ("", "", "", "")
        rows.append(list(a) + list(b))
    t = table("Every run folder in \\texttt{dgx\\_runs/runs}. State: DONE marker present, and whether a \\texttt{summary.json} exists. "
              "Min: wall time of the last successful attempt in minutes, from the queue logs (``not logged'' when the stage ran outside these logs, "
              "or ran on the CPU queue). Fail: failed attempts recorded in the logs.",
              "tab:app-runs", ["Folder", "State", "Min", "Fail", "Folder", "State", "Min", "Fail"], rows, sep="2pt",
              colspec="|l|l|c|c||l|l|c|c|")
    return "\\newcommand{\\appRunTable}{%\n" + t + "}\n"


def main():
    sec_explain()
    sec_monitor()
    sec_boot()
    sec_transfer()
    sec_repair()
    sec_math()
    sec_mathmon()
    sec_rollback()
    sec_new()
    sec_checker_versions()
    head = ("% generated by appendix_tables.py; do not edit by hand\n"
            "% re-run:  python3 appendix_tables.py\n")
    with open(OUT, "w") as fo:
        fo.write(head + run_list() + "\n".join(T) + "\n\\clearpage\n")
    print("wrote", OUT, "tables:", sum(s.count("\\begin{table") for s in T))


if __name__ == "__main__":
    main()
