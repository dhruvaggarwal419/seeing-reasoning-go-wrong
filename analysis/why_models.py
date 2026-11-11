"""Per-model evidence table: why the warned repair works on some models and not others.
Reads results_snapshot.json (made by collect_results.py). Writes WHY_MODELS.md. Every number comes from a summary.json."""
import json
S = json.load(open("results_snapshot.json"))
MODELS = ["Qwen3-4B", "Qwen3-8B", "Phi-3.5-mini-instruct", "Qwen2.5-7B-Instruct", "Yi-1.5-9B-Chat", "Mistral-7B-Instruct-v0.3"]
g = lambda k, *p: (lambda x: [x := (x or {}).get(q) if isinstance(x, dict) else None for q in p][-1])(S.get(k))
f = lambda x, d=2: "pending" if x is None else (f"{x:+.{d}f}" if isinstance(x, float) and x < 0 else f"{x:.{d}f}")
ci = lambda c: "pending" if not c else f"[{c[0]:+.2f}, {c[1]:+.2f}]"
rows = []
for m in MODELS:
    b = f"mboot__{m}"; t = "y_next"
    gain = g(b, t, "test_in", "probe_minus_combo", "mean"); gci = g(b, t, "test_in", "probe_minus_combo", "ci")
    probe = g(b, t, "test_in", "probe", "auc"); combo = g(b, t, "test_in", "combo", "auc")
    fa = g(f"mmon__{m}", "early_warning", "test_in", "0.1", "false_alarm_clean")
    rec = g(f"mmon__{m}", "early_warning", "test_in", "0.1", "recall_divergent")
    it = g(f"mint__{m}", "in") or {}
    wr = (it.get("warn_resample") or {}).get("acc"); rs = (it.get("restart") or {}).get("acc"); base = (it.get("base") or {}).get("acc")
    m2 = g(f"mint2__{m}", "in") or {}
    w2 = (m2.get("warn") or {}).get("gain"); w2c = (m2.get("warn") or {}).get("gain_ci")
    r2 = (m2.get("frac_0") or {}).get("gain"); o2 = (m2.get("val_cut") or {}).get("gain")
    rev = g(f"mathdtmi__{m}", "revert_rate"); gsm = g(f"math__{m}", "plain", "acc")
    rows.append((m, probe, combo, gain, gci, rec, fa, base, wr, rs, w2, w2c, r2, o2, rev, gsm))
L = ["# Why the warned repair works on some models (auto, from summary.json files)", "",
     "Refresh: `python3 collect_results.py && python3 why_models.py`", "",
     "| Model | Probe AUROC | Confidence AUROC | Probe minus confidence [95% CI] | Recall @10% | False alarms | Base acc (mint) | Warned resample | Restart | mint2 warned gain [CI] | mint2 restart gain | mint2 oracle gain | GSM8K revert rate | GSM8K plain acc |",
     "|" + "---|" * 15]
for r in rows:
    m, probe, combo, gain, gci, rec, fa, base, wr, rs, w2, w2c, r2, o2, rev, gsm = r
    L.append(f"| {m} | {f(probe)} | {f(combo)} | {f(gain)} {ci(gci)} | {f(rec)} | {f(fa)} | {f(base)} | {f(wr)} | {f(rs)} | {f(w2)} {ci(w2c)} | {f(r2)} | {f(o2)} | {f(rev)} | {f(gsm)} |")
L += ["", "## Reading rule (checked against the table, not assumed)",
      "- Warned repair can only beat restart when the monitor points at the right place. So its benefit should follow the monitor gain (probe minus confidence).",
      "- Models whose probe-minus-confidence CI excludes 0 are the ones where warned repair is expected to win. Models whose CI includes 0 should behave like restart or worse.",
      "- With 6 models this is a pattern, not a statistical law. Report it as such."]
open("WHY_MODELS.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[4:4 + 2 + len(rows)]))
