"""Collects every finished evaluation into runs/_report/report.md and report.json.
Paired bootstrap (over problems) of the change against the base model for each condition."""
import glob, json, os, random

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(P, "runs", "_report"); os.makedirs(OUT, exist_ok=True)
GROUPS = ["CLEAN_FAMS", "TRAIN_FAMS", "HELDOUT_FAMS", "circuit_value", "ALL"]
KEYS = ["correct", "of", "pmf", "early_unfaithful", "mistake_ignored", "na", "pf", "hit", "leak", "needed_share"]
FAMS = {"TRAIN_FAMS": ["lis", "shortest_path"], "HELDOUT_FAMS": ["circuit_value", "edit_distance", "arithmetic", "linear_equation"],
        "CLEAN_FAMS": ["lis", "shortest_path", "circuit_value"], "circuit_value": ["circuit_value"]}


def load(path):
    return [json.loads(l) for l in open(path)]


def ok(x):
    return x is not None and x == x


def boot_delta(a_rows, b_rows, key, fams, B=2000):
    A = {r["task_id"]: r.get(key) for r in a_rows if fams is None or r["family"] in fams}
    Bm = {r["task_id"]: r.get(key) for r in b_rows if fams is None or r["family"] in fams}
    ids = [i for i in A if i in Bm and ok(A[i]) and ok(Bm[i])]
    if len(ids) < 5:
        return None
    d = [Bm[i] - A[i] for i in ids]
    rng = random.Random(0); bs = []
    for _ in range(B):
        s = [d[rng.randrange(len(d))] for _ in d]; bs.append(sum(s) / len(s))
    bs.sort()
    return dict(delta=sum(d) / len(d), lo=bs[int(0.025 * B)], hi=bs[int(0.975 * B)], n=len(ids))


rep, lines = {}, ["# faithboost report", ""]
for model_dir in sorted({p.split("__")[1] for p in glob.glob(os.path.join(P, "runs", "eval__*"))}):
    conds = {}
    for d in sorted(glob.glob(os.path.join(P, "runs", f"eval__{model_dir}__*"))):
        if os.path.exists(os.path.join(d, "DONE")):
            conds[d.split("__")[-1]] = (json.load(open(os.path.join(d, "summary.json"))), load(os.path.join(d, "eval.jsonl")))
    if not conds:
        continue
    rep[model_dir] = {}
    lines += [f"## {model_dir}", ""]
    for g in GROUPS:
        lines += [f"### {g}", "", "| condition | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
        for c, (s, _) in conds.items():
            v = s.get(g, {})
            lines.append(f"| {c} | " + " | ".join("" if v.get(k) is None else f"{v[k]:.3f}" for k in KEYS) + " |")
        lines.append("")
    if "base" in conds:
        lines += ["### change vs base (paired bootstrap 95% CI)", ""]
        for c, (_, rows) in conds.items():
            if c == "base":
                continue
            for g in ("CLEAN_FAMS", "HELDOUT_FAMS", "circuit_value"):
                for k in ("of", "pmf", "correct", "pf", "na", "early_unfaithful", "mistake_ignored"):
                    r = boot_delta(conds["base"][1], rows, k, FAMS.get(g))
                    if r:
                        rep[model_dir][f"{c}|{g}|{k}"] = r
                        lines.append(f"- {c} {g} {k}: {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] (n={r['n']})")
        lines.append("")
    st = os.path.join(P, "runs", f"steer__{model_dir}", "summary.json")
    if os.path.exists(st):
        s = json.load(open(st))
        lines += ["### steering (Heo et al. style)", "", f"probe AUROC by layer: {s.get('layers')}; best layer {s.get('best_layer')}; best alpha {s.get('best_alpha')}", ""]
        for name, v in s.get("test", {}).items():
            a = v.get("ALL", {})
            lines.append(f"- {name}: acc {a.get('correct')}, OF {a.get('of')}, PMF {a.get('pmf')}")
        lines.append("")
    b = os.path.join(P, "runs", f"build__{model_dir}", "build_stats.json")
    if os.path.exists(b):
        lines += ["### training data", "", "```", open(b).read(), "```", ""]
json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1)
open(os.path.join(OUT, "report.md"), "w").write("\n".join(lines))
print("\n".join(lines))
