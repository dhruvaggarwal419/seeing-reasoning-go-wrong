"""New result tables and \\res{} macros for the experiments of 2026-10-09 (called from collect_results.py).

Reads only saved files:
  ../dgx_runs/runs/{rollback,rollback2,chr,cds2,mathdtmi2,mint2,mint3,xmon,reverse2,prm,math*,stc*,reverse}__*/summary*.json
  ../dgx_runs/bench/CARD.json, ../notes/hybrid_results.json, derived/derived.json (from derived_results.py)
A missing file prints as "pending".
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "dgx_runs", "runs")
IITR = os.path.join(HERE, "..", "iitr_runs")
P = "pending"
M6 = [("Qwen3-4B", "Qwen3-4B"), ("Qwen3-8B", "Qwen3-8B"), ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
      ("Phi-3.5-mini-instruct", "Phi-3.5-mini"), ("Yi-1.5-9B-Chat", "Yi-1.5-9B"), ("Mistral-7B-Instruct-v0.3", "Mistral-7B")]
NM = dict(M6)
DSN = {"": "GSM8K", "gsm8k": "GSM8K", "svamp": "SVAMP", "asdiv": "ASDiv", "gsm_hard": "GSM-Hard", "graphword": "GraphWord"}


def jl(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def S(run, fn="summary.json"):
    return jl(os.path.join(RUNS, run, fn))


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


def f3(v):
    return f2(v, 3)


def sg(v, d=3):
    return P if v is None else f"{v:+.{d}f}"


def ci(c, d=3):
    return P if not c or c[0] is None else f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def dci(x, d=3):
    """'+0.092 [0.060, 0.122]' from dict(mean, ci) or dict(mean, lo, hi)."""
    if not x:
        return P
    c = x.get("ci") or ([x["lo"], x["hi"]] if "lo" in x else None)
    return f"{sg(x['mean'], d)} {ci(c, d)}"


def rng_(vals, d=2):
    v = [x for x in vals if x is not None]
    return f"{min(v):.{d}f}--{max(v):.{d}f}" if v else P


def sig(x):
    c = x and (x.get("ci") or ([x.get("lo"), x.get("hi")] if "lo" in x else None))
    if not c or c[0] is None:
        return False
    return c[0] > 0 or c[1] < 0


def extend(M, T, table):
    D = jl(os.path.join(HERE, "derived", "derived.json")) or {}

    # ------------------------------------------------------------------ benchmark card
    card = jl(os.path.join(HERE, "..", "dgx_runs", "bench", "CARD.json")) or {}
    M["bench-total"] = f"{card['total']:,}" if "total" in card else P
    M["bench-unique"] = f"{card['unique_prompts']:,}" if "unique_prompts" in card else P
    M["bench-dup"] = f"{card['duplicate_prompts']:,}" if "duplicate_prompts" in card else P
    M["bench-shards"] = str(card.get("shards", P))
    M["bench-percell"] = f"{list(card['per_family_scale'].values())[0]:,}" if card.get("per_family_scale") else P

    # ------------------------------------------------------------------ parser fix (rescored)
    for run, key in (("math__Qwen3-4B", "q34-gsm"), ("math__Qwen3-4B__graphword", "q34-gw"), ("math__Mistral-7B-Instruct-v0.3", "mis-gsm"),
                     ("math__Qwen3-4B__gsm_hard", "q34-gh"), ("math__Qwen3-4B__svamp", "q34-sv"), ("math__Yi-1.5-9B-Chat", "yi-gsm"),
                     ("math__Phi-3.5-mini-instruct", "phi-gsm"), ("math__Qwen3-8B", "q38-gsm"), ("math__Qwen2.5-7B-Instruct", "q25-gsm")):
        r = S(run, "summary_rescored.json")
        M[f"rs-{key}-old"] = f3(g(r, "old_plain")); M[f"rs-{key}-new"] = f3(g(r, "plain"))
        M[f"rs-{key}-ledold"] = f3(g(r, "old_ledger")); M[f"rs-{key}-led"] = f3(g(r, "ledger"))
    gw = S("math__Qwen3-4B__graphword", "summary_rescored.json")
    M["rs-q34-gw-ledger"] = f3(g(gw, "ledger"))

    # ------------------------------------------------------------------ fixed error injection
    rows = []
    hits, revs, fol = [], [], []
    for tag, nm in M6:
        for sfx, dn in (("", "GSM8K"), ("__graphword", "GraphWord")):
            new = S(f"mathdtmi2__{tag}{sfx}"); old = S(f"mathdtmi__{tag}{sfx}")
            if new is None and sfx:
                continue
            rows.append([nm, dn, g(new, "n") if new else P, f3(g(new, "hit_rate")), f3(g(new, "revert_rate")), f3(g(new, "leak_rate")),
                         f3(g(new, "answer_follows_corruption")), f3(g(new, "answer_returns_to_original")),
                         f"{f2(g(old, 'hit_rate'))} / {f2(g(old, 'revert_rate'))}" if old else P])
            if not sfx and new:
                hits.append(g(new, "hit_rate")); revs.append(g(new, "revert_rate")); fol.append(g(new, "answer_follows_corruption"))
            k = "gsm" if not sfx else "gw"
            M[f"psl2-{k}-hit-{tag}"] = f2(g(new, "hit_rate")); M[f"psl2-{k}-rev-{tag}"] = f2(g(new, "revert_rate"))
            M[f"psl2-{k}-fol-{tag}"] = f2(g(new, "answer_follows_corruption"))
    M["psl2-hit-range"] = rng_(hits); M["psl2-rev-range"] = rng_(revs); M["psl2-fol-range"] = rng_(fol)
    oh = [g(S(f"mathdtmi__{t}"), "hit_rate") for t, _ in M6]; orv = [g(S(f"mathdtmi__{t}"), "revert_rate") for t, _ in M6]
    M["psl1-hit-range"] = rng_(oh); M["psl1-rev-range"] = rng_(orv)
    T.append(table("Error injection after the fix: one computed line of a checker-passing ledger is changed and the model continues (folders \\texttt{mathdtmi2\\_\\_*}). "
                   "Follow: dependent later lines take the value implied by the change. Revert: they return to the original value. "
                   "Leak: lines that do not depend on the change move. The two answer columns give the share of final answers that follow the corrupted value or return to the original one. "
                   "Old: follow / revert of the first, faulty version, which also changed given-number lines (withdrawn).",
                   "tab:psl2", ["Model", "Set", "$n$", "Follow", "Revert", "Leak", "Ans. follows", "Ans. original", "Old follow / revert"],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ equal-budget repair (mint3 vs mint2)
    rows = []
    for tag, nm in M6:
        m2 = g(S(f"mint2__{tag}"), "in"); m3 = g(S(f"mint3__{tag}"), "in")
        if m2 is None and m3 is None:
            continue
        cell = lambda s, k: (f"{sg(g(s, k, 'gain'))} {ci(g(s, k, 'gain_ci'))}" if g(s, k) else P)
        rows.append([nm, g(m3, "warn", "n") or g(m2, "warn", "n") or P, f2(g(m3 or m2, "warn", "base_acc_same_cots")),
                     cell(m2, "warn"), cell(m3, "warn"), cell(m2, "frac_0"), cell(m3, "frac_0"), cell(m3, "val_cut"), cell(m3, "frac_25")])
        for k in ("warn", "frac_0", "val_cut", "frac_25", "back2"):
            M[f"m3-{k}-{tag}"] = sg(g(m3, k, "gain")); M[f"m3ci-{k}-{tag}"] = ci(g(m3, k, "gain_ci"))
            M[f"m2-{k}-{tag}"] = sg(g(m2, k, "gain")); M[f"m2ci-{k}-{tag}"] = ci(g(m2, k, "gain_ci"))
    T.append(table("Where to go back after a warning, before and after the token-budget fix. Gain in accuracy over the original CoTs (95\\% bootstrap CI over CoTs) when 4 continuations "
                   "are sampled from the cut and voted. Old: every continuation could use up to 1,536 new tokens, so a late cut had more room in total. "
                   "Equal: every policy has the same total token budget (folders \\texttt{mint3\\_\\_*}). Warn: cut after the warned statement. Restart: full restart. "
                   "Oracle: cut before the true first wrong value. 25\\%: cut a quarter of the way to the warning. Phi-3.5-mini has only the old run; its equal-budget rerun was stopped.",
                   "tab:mint3", ["Model", "$n$", "Base", "Warn (old)", "Warn (equal)", "Restart (old)", "Restart (equal)", "Oracle (equal)", "25\\% (equal)"],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ probabilistic rollback (H1, H4, H6, H2)
    rows = []
    h1 = []
    for tag, nm in M6:
        s = S(f"rollback__{tag}")
        if s is None:
            rows.append([nm] + [P] * 10); continue
        pol = s["policies"]
        b1 = lambda p: f2(g(pol, p, "B1", "acc"))
        hv = g(s, "fix_rate_hint_vs_plain_same_line")
        h1v = g(s, "H1_best_line_is_failing_line"); h1.append(h1v)
        rows.append([nm, g(s, "n_failures"), f"{f2(h1v)} ({g(s, 'H1_n_fixable')})", f2(g(s, "H1_best_line_relative_position_mean")),
                     f"{f2(g(s, 'H4_fix_rate_ancestor_lines'))} / {f2(g(s, 'H4_fix_rate_other_earlier_lines'))}",
                     f"{f2(g(hv, 'hint'))} / {f2(g(hv, 'plain'))}", b1("restart"), b1("fail_line"), b1("learned"), b1("learned_hint"), b1("oracle"),
                     dci(g(s, "paired", "learned_minus_restart_B1"), 2)])
        M[f"rb-h1-{tag}"] = f2(h1v); M[f"rb-pos-{tag}"] = f2(g(s, "H1_best_line_relative_position_mean"))
        M[f"rb-anc-{tag}"] = f2(g(s, "H4_fix_rate_ancestor_lines")); M[f"rb-oth-{tag}"] = f2(g(s, "H4_fix_rate_other_earlier_lines"))
        M[f"rb-hint-{tag}"] = f2(g(hv, "hint")); M[f"rb-plain-{tag}"] = f2(g(hv, "plain"))
        M[f"rb-n-{tag}"] = str(g(s, "n_failures")); M[f"rb-ntest-{tag}"] = str(g(s, "n_test"))
        for p in ("restart", "fail_line", "learned", "learned_hint", "oracle", "fail_line_hint"):
            M[f"rb-b1-{p}-{tag}"] = b1(p)
        M[f"rb-l-r-{tag}"] = dci(g(s, "paired", "learned_minus_restart_B1"), 2)
        for off in ("f-0", "f-3"):
            M[f"rb-off-{off}-{tag}"] = f2(g(s, "fix_rate_by_offset", off, 0))
    M["rb-h1-range"] = rng_(h1)
    M["rb-h1-true"] = str(sum(1 for v in h1 if v is not None and v < 0.5))
    ip = jl(os.path.join(IITR, "rollback__Phi-3.5-mini-instruct", "summary.json"))
    M["rb-iitr-phi-h1"] = f2(g(ip, "H1_best_line_is_failing_line")); M["rb-iitr-phi-hint"] = f2(g(ip, "fix_rate_hint_vs_plain_same_line", "hint"))
    M["rb-iitr-phi-plain"] = f2(g(ip, "fix_rate_hint_vs_plain_same_line", "plain"))
    T.append(table("Probabilistic rollback on failing GSM8K ledgers (greedy and sampled), exhaustive ground truth: the model writes again from every earlier line 4 times (and twice with a hint). "
                   "Best = fail: share of fixable failures whose best line is the failing line (H1 says this share is low; number of fixable failures in brackets). "
                   "Pos.: mean position of the best line as a share of the way to the failing line. Anc. / other: mean fix rate of written ancestors of the failing line against other earlier lines (H4). "
                   "Hint / plain: mean fix rate of the same lines with and without a hint (H6). The next five columns give accuracy with one try (B1) on held-out failures (odd problem ids). "
                   "Learned$-$restart: paired difference at one try with a 95\\% CI over failures (H2). Folders \\texttt{rollback\\_\\_*}.",
                   "tab:rb", ["Model", "Fail.", "Best = fail", "Pos.", "Anc. / other", "Hint / plain", "Restart", "Fail line", "Learned", "Learned + hint", "Oracle", "Learned$-$restart"],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ hinted restart and portfolio (rollback2 + all-sample estimate)
    rows = []
    RH = D.get("rollback_hint") or {}
    for tag, nm in M6:
        s2 = S(f"rollback2__{tag}", "summary2.json"); r = RH.get(tag)
        if s2 is None:
            continue
        rh = g(r, "restart_hint")
        rows.append([nm, f"{g(r, 'n_failures')} / {g(r, 'n_problems')}", f2(g(rh, "restart_all_samples")), f2(g(rh, "acc_all_samples")),
                     f"{sg(g(rh, 'diff_all_samples'))}", ci(g(rh, "ci_by_failure")), ci(g(rh, "ci_by_problem")),
                     dci(g(s2, "paired", "restart_hint_minus_restart_B1")),
                     dci(g(s2, "paired", "dynamic_minus_only_restart_B1")), str(g(s2, "best_train_arm")).replace("_", " ")])
        M[f"rh-d-{tag}"] = sg(g(rh, "diff_all_samples")); M[f"rh-cif-{tag}"] = ci(g(rh, "ci_by_failure")); M[f"rh-cip-{tag}"] = ci(g(rh, "ci_by_problem"))
        M[f"rh-first-{tag}"] = dci(g(s2, "paired", "restart_hint_minus_restart_B1"))
        M[f"rh-dyn-{tag}"] = dci(g(s2, "paired", "dynamic_minus_only_restart_B1"))
        M[f"rh-nf-{tag}"] = str(g(r, "n_failures")); M[f"rh-np-{tag}"] = str(g(r, "n_problems"))
        M[f"rh-rs-{tag}"] = f2(g(rh, "restart_all_samples")); M[f"rh-rh-{tag}"] = f2(g(rh, "acc_all_samples"))
    T.append(table("Restart with a hint against a plain restart on held-out failing ledgers (odd problem ids). "
                   "All-sample estimate: every one of the 4 samples of each arm is used, which gives the expected one-try accuracy; the difference is paired by failure. "
                   "CI (failure): bootstrap over failures. CI (problem): bootstrap over problems, which keeps the failures of one problem together. "
                   "First sample: the earlier estimate from the first sample only (folders \\texttt{rollback2\\_\\_*}, CI over failures). "
                   "Portfolio: per-failure order of arms chosen by a classifier fitted on even ids, minus restart, one try. Best train arm: the single arm best on the even ids.",
                   "tab:rbhint", ["Model", "Failures / problems", "Restart", "Restart + hint", "Diff.", "CI (failure)", "CI (problem)", "First sample [CI]", "Portfolio$-$restart [CI]", "Best train arm"],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ PRM against the monitor (4 models)
    rows = []
    pn, pp, ck, pm = [], [], [], []
    for tag, nm in M6:
        pr = S(f"prm__{tag}"); xm = g(S(f"xmon__{tag}"), "b4_b7", "gsm8k", "y_next")
        if pr is None:
            continue
        sel = g(xm, "test", "selected")
        rows.append([nm, g(pr, "n_test"), f3(g(pr, "y_next", "prm_step")), f3(g(pr, "y_next", "prm_min_so_far")),
                     f"{f3(g(sel, 'auc'))} {ci(g(sel, 'ci'))}", f3(g(xm, "test", "saved_best_probe", "auc")), f3(g(xm, "test", "combo", "auc")),
                     f3(g(pr, "cot_level_wrong_answer", "prm_min")), f3(g(pr, "cot_level_wrong_answer", "checker_flag"))])
        pn.append(g(pr, "y_next", "prm_step")); pp.append(g(sel, "auc")); pm.append(g(pr, "cot_level_wrong_answer", "prm_min"))
        ck.append(g(pr, "cot_level_wrong_answer", "checker_flag"))
        M[f"prm4-step-{tag}"] = f2(g(pr, "y_next", "prm_step")); M[f"prm4-probe-{tag}"] = f2(g(sel, "auc"))
    M["prm4-n"] = str(len(rows)); M["prm4-step-range"] = rng_(pn); M["prm4-probe-range"] = rng_(pp)
    M["prm4-cot-range"] = rng_(pm); M["prm4-chk-range"] = rng_(ck)
    T.append(table("Early warning against a trained process reward model (Qwen2.5-Math-PRM-7B) on the same GSM8K test lines (odd problem ids). "
                   "Columns 3--7: AUROC for a failing line within the next 3 lines. Probe (train-chosen): method and layer chosen on the even ids only, with a 95\\% CI. "
                   "Probe (test-chosen): the earlier best of four layers on the test half (optimistic). Combo: confidence combination. "
                   "Last two columns: AUROC for a wrong final answer from a finished ledger. Qwen3-8B has no saved GSM8K hidden states, so it has a PRM score but no probe.",
                   "tab:prm4", ["Model", "Lines", "PRM step", "PRM min so far", "Probe (train-chosen) [CI]", "Probe (test-chosen)", "Combo", "PRM min (CoT)", "Checker (CoT)"],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ stronger monitor (xmon)
    rows = []
    nsig = 0; ncell = 0
    for tag, nm in M6:
        x = S(f"xmon__{tag}")
        if x is None:
            continue
        cells = [nm]
        for dom, tgt in (("synthetic", "y_next"), ("gsm8k", "y_next"), ("gsm8k", "y_final")):
            t = g(x, "b4_b7", dom, tgt)
            sel = g(t, "test", "selected"); mc = g(sel, "minus_combo")
            if sel is None:
                cells.append(P); continue
            cells.append(f"{f2(g(sel, 'auc'))} / {f2(g(t, 'test', 'combo', 'auc'))}: {dci(mc, 2)}")
            if dom == "gsm8k":
                ncell += 1; nsig += int(bool(mc and mc["ci"][0] > 0))
            M[f"xm-{dom}-{tgt}-{tag}"] = f2(g(sel, "auc")); M[f"xm-{dom}-{tgt}-gain-{tag}"] = dci(mc, 3)
        r = g(x, "b4_b7", "b7_synthetic", "rules", "oof_cleanCoT|r1|fa0.1", "test_in")
        cells.append(f"{f2(g(r, 'false_alarm_clean'))} / {f2(g(r, 'recall_divergent'))}" if r else P)
        M[f"xm-fa-{tag}"] = f2(g(r, "false_alarm_clean")); M[f"xm-rec-{tag}"] = f2(g(r, "recall_divergent"))
        cv = g(x, "b1", "y_next", "curve")
        cells.append(f"{f2(g(cv, '50', 'scratch', 'mean'))} / {f2(g(cv, '100', 'scratch', 'mean'))} / {f2(g(cv, 'all', 'scratch', 'mean'))}" if cv else P)
        M[f"xm-k100-{tag}"] = f2(g(cv, "100", "scratch", "mean")); M[f"xm-kall-{tag}"] = f2(g(cv, "all", "scratch", "mean"))
        M[f"xm-k50-{tag}"] = f2(g(cv, "50", "scratch", "mean"))
        M[f"xm-k0-{tag}"] = f2(g(x, "b1", "y_next", "k0_synthetic_restd"))
        rows.append(cells)
    M["xm-gsm-sig"] = f"{nsig}/{ncell}"
    fa = [float(M[f"xm-fa-{t}"]) for t, _ in M6 if M.get(f"xm-fa-{t}") not in (None, P)]
    rc = [float(M[f"xm-rec-{t}"]) for t, _ in M6 if M.get(f"xm-rec-{t}") not in (None, P)]
    M["xm-fa-range"] = rng_(fa); M["xm-rec-range"] = rng_(rc)
    T.append(table("Stronger monitors with every setting chosen on training data only (folders \\texttt{xmon\\_\\_*}). Each cell: selected method AUROC / confidence combination AUROC: "
                   "difference [95\\% CI]. The method (layer by cross-validation, concatenated layers, a small multilayer perceptron, or probe plus confidence) is chosen by cross-validation on training problems. "
                   "FA / recall: false alarms on clean test CoTs and recall of diverging CoTs on the exact-graph test set at a threshold set out of fold on clean training CoTs (10\\% target). "
                   "Labels $k$: AUROC on GSM8K of a probe trained from scratch on $k=50$, $k=100$ or all training problems. Qwen3-8B has no GSM8K hidden states.",
                   "tab:xmon", ["Model", "Synthetic $y^{\\mathrm{next}}$", "GSM8K $y^{\\mathrm{next}}$", "GSM8K $y^{\\mathrm{final}}$", "FA / recall", "Labels 50 / 100 / all"],
                   rows, wide=True, size="\\scriptsize", colspec="|l|p{3.2cm}|p{3.2cm}|p{3.2cm}|c|c|"))

    # ------------------------------------------------------------------ hybrid answer selection and verification tag
    H = jl(os.path.join(HERE, "..", "notes", "hybrid_results.json")) or {}
    rows = []
    for run in ("Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B-Instruct", "Phi-3.5-mini-instruct", "Yi-1.5-9B-Chat", "Mistral-7B-Instruct-v0.3",
                "Qwen3-4B__svamp", "Qwen3-4B__asdiv", "Qwen3-4B__gsm_hard", "Qwen3-4B__graphword",
                "Qwen2.5-7B-Instruct__svamp", "Qwen2.5-7B-Instruct__asdiv", "Qwen2.5-7B-Instruct__gsm_hard", "Qwen2.5-7B-Instruct__graphword"):
        h = g(H, run, "rules")
        if h is None:
            continue
        tag, _, ds = run.partition("__")
        rows.append([NM[tag], DSN[ds], f3(g(h, "plain", "test_acc")), f3(g(h, "ledger_majority", "test_acc")), f3(g(h, "verified_vote", "test_acc")),
                     f3(g(h, "hyb_switch", "test_acc")), dci(g(h, "hyb_switch", "diff_vs_plain"), 3),
                     f"{f2(g(h, 'plain', 'test_verified_share'))} / {f2(g(h, 'plain', 'acc_when_verified'))}"])
    gl = g(H, "_GLOBAL", "switch")
    M["hyb-vs-plain"] = dci(g(gl, "vs_plain"), 3); M["hyb-vs-maj"] = dci(g(gl, "vs_majority"), 3)
    M["hyb-verified"] = f2(g(gl, "verified_share")); M["hyb-ntest"] = f"{g(H, '_GLOBAL', 'n_test'):,}" if g(H, "_GLOBAL", "n_test") else P
    T.append(table("Ledgers as a verifier for plain chain-of-thought answers (held-out odd ids; rules and settings chosen on even ids; \\texttt{notes/hybrid\\_results.json}). "
                   "Ledger maj.: majority over 5 sampled ledgers. Verified vote: majority among checker-passing ledgers. "
                   "Hybrid: keep the plain answer unless enough checker-passing ledgers agree on another one. Tag: share of plain answers backed by at least one checker-passing ledger / accuracy of those answers.",
                   "tab:hyb", ["Model", "Set", "Plain", "Ledger maj.", "Verified vote", "Hybrid", "Hybrid$-$plain [CI]", "Tag share / acc."],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ strict reverse search: null control
    rows = []
    for ds in ("gsm8k", "gsm_hard", "svamp", "asdiv", "graphword"):
        r = S(f"reverse2__{ds}")
        v1 = S("reverse__Qwen3-4B" + ("" if ds == "gsm8k" else f"__{ds}"))
        if r is None:
            continue
        rows.append([DSN[ds], r.get("n"), f"{f2(g(v1, 'E1_gold_derivable'))} / {f2(g(v1, 'E1_null_decoy_derivable'))}",
                     f"{f2(g(r, 'loose_gold', 'rate'))} / {f2(g(r, 'loose_decoy', 'rate'))}",
                     f"{f2(g(r, 'noconst_gold', 'rate'))} / {f2(g(r, 'noconst_decoy', 'rate'))}"])
        M[f"rev-{ds}-gold"] = f2(g(r, "noconst_gold", "rate")); M[f"rev-{ds}-decoy"] = f2(g(r, "noconst_decoy", "rate"))
        M[f"rev1-{ds}-gold"] = f2(g(v1, "E1_gold_derivable")); M[f"rev1-{ds}-decoy"] = f2(g(v1, "E1_null_decoy_derivable"))
    T.append(table("Null control for reverse search: share of gold answers and of decoy wrong answers (gold $\\pm1$, $+10$, $\\times1.5$, $\\times2$) that can be built from the numbers of the question. "
                   "Loose (v1): the first search. Strict, unit constant: at most one unit constant (7, 12, 24, 52, 60 or 100). Strict, none: no constant. "
                   "A useful test passes gold answers and rejects decoys (folders \\texttt{reverse\\_\\_*} and \\texttt{reverse2\\_\\_*}).",
                   "tab:rev", ["Set", "Problems", "Loose v1: gold / decoy", "Strict, unit constant: gold / decoy", "Strict, none: gold / decoy"],
                   rows, size="\\scriptsize", colspec="|l|c|p{1.5cm}|p{1.7cm}|p{1.5cm}|"))

    # ------------------------------------------------------------------ CDS and re-execution vote
    C = S("cds2") or {}
    rows = []
    order = ["math__Qwen3-4B", "math__Qwen3-8B", "math__Qwen2.5-7B-Instruct", "math__Phi-3.5-mini-instruct", "math__Yi-1.5-9B-Chat",
             "math__Mistral-7B-Instruct-v0.3", "math__Qwen3-4B__svamp", "math__Qwen3-4B__asdiv", "math__Qwen3-4B__gsm_hard",
             "math__Qwen3-4B__graphword", "math__Qwen2.5-7B-Instruct__svamp", "math__Qwen2.5-7B-Instruct__asdiv",
             "math__Qwen2.5-7B-Instruct__gsm_hard", "math__Qwen2.5-7B-Instruct__graphword"]
    cds_d, rex_d = [], []
    for run in order:
        c = C.get(run)
        if c is None:
            continue
        tag, _, ds = run[6:].partition("__")
        rows.append([NM[tag], DSN[ds], c.get("n_test"), f3(c.get("plain")), f3(c.get("majority")), f3(c.get("cds")), f3(c.get("reexec_vote")),
                     dci(c.get("cds_minus_majority")), dci(c.get("reexec_vote_minus_majority")), c.get("cds_right_when_no_sample_right")])
        key = f"{tag}-{ds or 'gsm8k'}"
        M[f"cds-{key}"] = dci(c.get("cds_minus_majority")); M[f"rex-{key}"] = dci(c.get("reexec_vote_minus_majority"))
        cds_d.append(c["cds_minus_majority"]); rex_d.append(c["reexec_vote_minus_majority"])
    M["cds-nsig-pos"] = str(sum(1 for x in cds_d if x["ci"][0] > 0)); M["cds-nsig-neg"] = str(sum(1 for x in cds_d if x["ci"][1] < 0))
    M["rex-nsig-pos"] = str(sum(1 for x in rex_d if x["ci"][0] > 0)); M["rex-nsig-neg"] = str(sum(1 for x in rex_d if x["ci"][1] < 0))
    M["cds-nfiles"] = str(len(cds_d))
    T.append(table("Step-level voting on held-out problems (odd ids; search width $K$ and weight $\\lambda$ chosen on even ids; \\texttt{cds2/summary.json}). "
                   "Majority: vote over the greedy ledger and 5 sampled ledgers. CDS: Consensus Derivation Search. Re-exec: vote after every ledger line is recomputed from the lines it cites. "
                   "Differences are paired, with 95\\% bootstrap CIs. New: problems that CDS answers correctly although no sample did.",
                   "tab:cds", ["Model", "Set", "$n$", "Plain", "Majority", "CDS", "Re-exec", "CDS$-$maj. [CI]", "Re-exec$-$maj. [CI]", "New"],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ Check -> Hint -> Restart
    G = D.get("chr_gate") or {}
    rows = []
    ok_lo, acc_v, sh_v = [], [], []
    for run in ("Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B-Instruct", "Phi-3.5-mini-instruct", "Yi-1.5-9B-Chat", "Mistral-7B-Instruct-v0.3", "Qwen2.5-7B-Instruct__gsm_hard"):
        c = S(f"chr__{run}")
        if c is None:
            continue
        tag, _, ds = run.partition("__"); gt = G.get(run) or {}
        rows.append([NM[tag], DSN[ds], f3(c["plain"]), f"{f3(c['sc'])} ({c['sc_tok']:.0f})", f"{f3(c['chr'])} ({c['chr_tok']:.0f})",
                     dci(c["chr_minus_sc"]), f"{f2(c['share_accepted'])} / {f2(c['chr_acc_when_accepted'])}",
                     f2(c["chr_acc_when_hinted"]), f3(gt.get("gated")), dci(gt.get("gated_minus_sc_full"))])
        key = f"{tag}-{ds or 'gsm8k'}"
        M[f"chr-{key}"] = f3(c["chr"]); M[f"chr-sc-{key}"] = f3(c["sc"]); M[f"chr-d-{key}"] = dci(c["chr_minus_sc"])
        M[f"chr-gate-{key}"] = dci(gt.get("gated_minus_sc_full"))
        if not ds:
            ok_lo.append(c["chr_minus_sc"]["ci"][1] < 0); acc_v.append(c["chr_acc_when_accepted"]); sh_v.append(c["share_accepted"])
    M["chr-nbelow"] = f"{sum(ok_lo)}/{len(ok_lo)}"; M["chr-accv-range"] = rng_(acc_v); M["chr-share-range"] = rng_(sh_v)
    T.append(table("Check $\\to$ Hint $\\to$ Restart (CHR) against plain self-consistency (SC: plain greedy answer plus 4 plain samples) on held-out problems (odd ids, $n=250$). "
                   "Tokens per problem in brackets. Tag share / acc.: share of plain answers backed by a checker-passing ledger, and their accuracy. Hinted acc.: accuracy of CHR on the problems sent to a hinted restart. "
                   "Gate: the decision rule for unbacked problems chosen on even ids (replay of saved texts, \\texttt{derived/derived.json}); its difference to SC is paired.",
                   "tab:chr", ["Model", "Set", "Plain", "SC (tok)", "CHR (tok)", "CHR$-$SC [CI]", "Tag share / acc.", "Hinted acc.", "Gate", "Gate$-$SC [CI]"],
                   rows, wide=True, size="\\scriptsize"))

    # ------------------------------------------------------------------ checker-in-the-loop self-training
    ST = D.get("selftrain") or {}
    rows = []
    for run, nm in (("stc__Qwen2.5-7B-Instruct", "Qwen2.5-7B checker"), ("stcctl__Qwen2.5-7B-Instruct", "Qwen2.5-7B control (unfiltered)"), ("stcans__Qwen2.5-7B-Instruct", "Qwen2.5-7B control (answer only)"), ("stc__Qwen3-8B", "Qwen3-8B checker")):
        s = ST.get(run) or {}
        k = s.get("kinds", {})
        rows.append([nm, s.get("problems", P), s.get("direct_ok", "--"), s.get("hinted_ok", "--"), s.get("examples", P),
                     ", ".join(f"{a.replace('hinted_as_direct', 'as direct').replace('_', ' ')} {b}" for a, b in k.items()) or P])
    for run, key in (("stc__Qwen2.5-7B-Instruct", "q25"), ("stc__Qwen3-8B", "q38"), ("stcans__Qwen2.5-7B-Instruct", "q25ans")):
        s = ST.get(run) or {}
        for f in ("problems", "direct_ok", "hinted_ok", "examples"):
            M[f"st-{key}-{f}"] = f"{s[f]:,}" if f in s else P
        if "examples_failing_checker" in s:
            M[f"st-{key}-failchk"] = f"{s['examples_failing_checker']:,}"

        if "direct_ok" in s:
            M[f"st-{key}-direct-share"] = f2(s["direct_ok"] / s["problems"])
            M[f"st-{key}-hint-share"] = f2(s["hinted_ok"] / (s["problems"] - s["direct_ok"]))
            M[f"st-{key}-fail"] = f"{s['problems'] - s['direct_ok']:,}"
    T.append(table("Training data for checker-in-the-loop self-training (4,000 GSM8K training problems, 2 sampled ledgers each). Direct: problems with a sampled ledger that passes the checker and has the gold answer. "
                   "Hinted: failed problems recovered by a restart with the checker hint; each such ledger is kept twice, once under the hinted prompt and once under the plain ledger prompt. "
                   "Control: the first sampled ledger of each problem with no checker or gold filter, cut to the same number of examples (folders \\texttt{stc\\_\\_*}, \\texttt{stcctl\\_\\_*}).",
                   "tab:stdata", ["Run", "Problems", "Direct", "Hinted", "Examples", "Kinds"], rows, size="\\scriptsize", colspec="|p{1.5cm}|c|c|c|c|p{1.9cm}|", ))
    rows = []
    for key, nm, ds in (("q25_gsm8k_st", "Qwen2.5-7B checker-trained", "GSM8K"), ("q25_gsm8k_ctl", "Qwen2.5-7B control", "GSM8K"),
                        ("q25_gsm8k_st_vs_ctl", "Qwen2.5-7B checker vs control", "GSM8K"),
                        ("q25_gsm8k_ans", "Qwen2.5-7B answer-only control", "GSM8K"), ("q25_gsm8k_st_vs_ans", "Qwen2.5-7B checker vs answer-only", "GSM8K"),
                        ("q25_gsmhard_st", "Qwen2.5-7B checker-trained", "GSM-Hard"),
                        ("q25_gsmhard_ans", "Qwen2.5-7B answer-only control", "GSM-Hard"), ("q25_gsmhard_st_vs_ans", "Qwen2.5-7B checker vs answer-only", "GSM-Hard"),
                        ("q3_8b_gsm8k_st", "Qwen3-8B checker-trained", "GSM8K"), ("q3_8b_gsmhard_st", "Qwen3-8B checker-trained", "GSM-Hard")):
        s = ST.get(key)
        if not s:
            rows.append([nm, ds] + [P] * 6); continue
        c = lambda k: f"{f3(s[k]['base'])} $\\to$ {f3(s[k]['new'])}"
        rows.append([nm, ds, s["n"], f"{c('verified_correct')}\\newline {dci(s['verified_correct']['diff'])}", f"{c('ledger')}\\newline {dci(s['ledger']['diff'])}",
                     f"{c('plain')}\\newline {dci(s['plain']['diff'])}", f"{c('flag')}", f"{dci(s['repair_verified']['diff'])}", s["ledger_text_changed"]])
        for k in ("verified_correct", "ledger", "plain", "flag", "repair_verified", "restart_verified"):
            M[f"st-{key}-{k}-base"] = f3(s[k]["base"]); M[f"st-{key}-{k}-new"] = f3(s[k]["new"]); M[f"st-{key}-{k}-d"] = dci(s[k]["diff"])
            M[f"st-{key}-{k}-dm"] = sg(s[k]["diff"]["mean"])
            M[f"st-{key}-{k}-ci"] = ci(s[k]["diff"]["ci"])
        M[f"st-{key}-changed"] = str(s["ledger_text_changed"]); M[f"st-{key}-n"] = str(s["n"])
        M[f"st-{key}-mismatch"] = str(s["stored_vs_recomputed_verified_mismatch"])
    T.append(table("Checker-in-the-loop self-training on unseen test problems, paired by problem (same ids in both runs; 95\\% bootstrap CIs, 2,000 resamples). "
                   "Each cell: before $\\to$ after, then the difference [CI]. VCR: verified-correct rate (right answer and every ledger line passes). Ledger and plain: accuracy. Flag: share of greedy ledgers with a failing line. "
                   "Repair VCR: VCR after going back to the first failing line (stored values). Changed: test problems whose greedy ledger text differs. "
                   "All numbers are recomputed from \\texttt{math.jsonl} with the current parser and checker (\\texttt{derived\\_results.py}).",
                   "tab:st", ["Comparison", "Set", "$n$", "VCR", "Ledger acc.", "Plain acc.", "Flag rate", "Repair VCR diff. [CI]", "Changed"],
                   rows, wide=True, size="\\scriptsize", colspec="|p{2.3cm}|c|c|p{2.6cm}|p{2.6cm}|p{2.6cm}|c|p{1.9cm}|c|"))

    # ------------------------------------------------------------------ corrections table
    xm_sel = []
    for t, _ in M6:
        for dom, tgt in (("synthetic", "y_next"), ("synthetic", "y_final"), ("gsm8k", "y_next"), ("gsm8k", "y_final")):
            v = g(S(f"xmon__{t}"), "b4_b7", dom, tgt, "test", "selected", "minus_saved_best_probe")
            if v:
                xm_sel.append(v)
    M["xm-selsaved-n"] = str(len(xm_sel)); M["xm-selsaved-incl0"] = str(sum(1 for v in xm_sel if v["ci"][0] <= 0 <= v["ci"][1]))
    M["xm-selsaved-range"] = rng_([v["mean"] for v in xm_sel], 3)
    rh8 = g(RH, "Qwen3-8B", "restart_hint"); rhp = g(RH, "Phi-3.5-mini-instruct", "restart_hint")
    rows = [
        ["Answer parser missed \\texttt{\\textbackslash boxed\\{N\\}} and ``Answer: words N''", "Qwen3-4B GSM8K plain", M["rs-q34-gsm-old"], M["rs-q34-gsm-new"], "\\texttt{summary\\_rescored.json} of each run"],
        ["", "Qwen3-4B GraphWord plain", M["rs-q34-gw-old"], M["rs-q34-gw-new"], ""],
        ["", "Mistral-7B GSM8K plain", M["rs-mis-gsm-old"], M["rs-mis-gsm-new"], ""],
        ["Error injection also changed given numbers (no-op) and missed ``[2 ]''", "Follow (6 models, GSM8K)", M["psl1-hit-range"], M["psl2-hit-range"], "\\texttt{mathdtmi\\_\\_*}, \\texttt{mathdtmi2\\_\\_*}"],
        ["", "Revert (6 models, GSM8K)", M["psl1-rev-range"], M["psl2-rev-range"], ""],
        ["Late cuts had more token budget than a restart", "Qwen3-4B warned gain", M.get("m2-warn-Qwen3-4B", P), M.get("m3-warn-Qwen3-4B", P), "\\texttt{mint2}, \\texttt{mint3}"],
        ["", "Qwen2.5-7B warned gain", M.get("m2-warn-Qwen2.5-7B-Instruct", P), M.get("m3-warn-Qwen2.5-7B-Instruct", P), ""],
        ["Hinted restart scored on the first sample only", "Qwen3-8B hint$-$restart", sg(g(rh8, "diff_first_sample")), sg(g(rh8, "diff_all_samples")), "\\texttt{rollback2}, \\texttt{derived.json}"],
        ["", "Phi-3.5-mini hint$-$restart", sg(g(rhp, "diff_first_sample")), sg(g(rhp, "diff_all_samples")), ""],
        ["Bootstrap over failures ignores that one problem gives several failures", "Qwen3-8B hint CI", M.get("rh-cif-Qwen3-8B", P), M.get("rh-cip-Qwen3-8B", P), "\\texttt{derived.json}"],
        ["Probe layer chosen on the test half", "Train-chosen minus saved (range)", "--", M["xm-selsaved-range"], "\\texttt{xmon\\_\\_*}"],
    ]
    T.append(table("Corrections found by the audit of this study. Each row gives the measure before and after the fix, and the files that hold both. "
                   "Every later table uses the fixed version.", "tab:corr", ["Problem", "Measure", "Before", "After", "Source"],
                   rows, wide=True, size="\\scriptsize", colspec="|p{4.6cm}|p{3.4cm}|c|c|p{4.4cm}|"))
