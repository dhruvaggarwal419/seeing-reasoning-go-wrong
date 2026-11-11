"""Why-analysis across all finished models (CPU).  Writes runs/_explain/explain.md and explain.json.

A. Anatomy of wrong answers on the exact-graph tasks (test split, greedy and samples):
   wrong value      : at least one stated value is wrong
   omission         : no stated value is wrong, but some needed value (in Anc*(y)) is never stated
   unfaithful final : every needed value is stated and right, yet the final answer is wrong
                      (the answer does not follow from the model's own correct steps)
   lucky            : right final answer although a stated value is wrong
B. Where the first error happens: relative rank of the node, its number of parents (in-degree) compared with
   the average node, and the token entropy at the wrong statement compared with right statements.
C. Graph shape: divergence rate by depth and by width tercile.
D. Monitor, intervention and maths summaries side by side, with model size and family.
"""
import glob, json, math, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_core as C
import networkx as nx

P = os.path.dirname(HERE)
OUT = os.path.join(P, "runs", "_explain"); os.makedirs(OUT, exist_ok=True)
SIZE = {"Qwen3-4B": 4, "Qwen2.5-7B-Instruct": 7, "Phi-3.5-mini-instruct": 3.8, "Qwen3-8B": 8, "Yi-1.5-9B-Chat": 9,
        "Llama-3.1-8B-Instruct": 8, "Mistral-7B-Instruct-v0.3": 7, "Qwen3-32B": 32}


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def mean(v):
    v = [x for x in v if x is not None and x == x]
    return sum(v) / len(v) if v else None


PROBS = {}
for fams, seed, n in ((["lis", "shortest_path"], 101, 40), (["lis", "shortest_path", "circuit_value"], 3030, 20)):
    for p in C.problems(fams, seed, n):
        PROBS[p["task_id"]] = p

res, md = {}, ["# Why-analysis", ""]
for gdir in sorted(glob.glob(os.path.join(P, "runs", "mgen__*"))):
    t = gdir.split("__")[1]
    if not os.path.exists(os.path.join(gdir, "DONE")):
        continue
    rows = [r for r in jl(os.path.join(gdir, "cots.jsonl")) if r["split"] == "test"]
    R = {"size_b": SIZE.get(t)}
    cats = defaultdict(int); wrong = 0
    rel_rank, indeg_ratio, ent_wrong, ent_right = [], [], [], []
    by_depth, by_width = defaultdict(list), defaultdict(list)
    for r in rows:
        p = PROBS[r["task_id"]]; G = p["G"]
        an = G.graph["answer_node"]; anc = nx.ancestors(G, an) | {an}
        stated = {s["node"] for s in r["statements"]}
        anc_s = {str(n) for n in anc if not (G.nodes[n].get("kind") == "lit")}
        has_wrong = r["divergence"] is not None
        if not r["correct"]:
            wrong += 1
            if has_wrong:
                cats["wrong_value"] += 1
            elif not anc_s <= stated:
                cats["omission"] += 1
            else:
                cats["unfaithful_final"] += 1
        elif has_wrong:
            cats["lucky"] += 1
        if has_wrong:
            s = r["statements"][r["divergence"]]
            node = next((n for n in G.nodes if str(n) == s["node"]), None)
            if node is not None:
                rmax = max(d["rank"] for _, d in G.nodes(data=True)) or 1
                rel_rank.append(G.nodes[node]["rank"] / rmax)
                avg_in = sum(d for _, d in G.in_degree()) / max(1, G.number_of_nodes())
                indeg_ratio.append(G.in_degree(node) / max(1e-9, avg_in))
            # entropy around statements
            off, ent = r["tok_off"], r["tok_ent"]
            for k, st in enumerate(r["statements"]):
                b = r["statements"][k - 1]["end"] if k else 0
                ids = [i for i, o in enumerate(off) if b <= o < st["end"]]
                if ids:
                    e = sum(ent[i] for i in ids) / len(ids)
                    (ent_wrong if not st["correct"] else ent_right).append(e)
        inv = D_inv = None
        from dag_lib import invariants
        inv = invariants(G)
        by_depth[(p["family"], inv["depth"])].append(int(has_wrong))
        by_width[(p["family"], inv["width"])].append(int(has_wrong))
    n = len(rows)
    R["synthetic"] = dict(n=n, acc=mean([r["correct"] for r in rows]), divergence_rate=mean([int(r["divergence"] is not None) for r in rows]),
                          wrong_answer_anatomy={k: v / max(1, wrong) for k, v in cats.items() if k != "lucky"},
                          lucky_rate=cats["lucky"] / max(1, n),
                          first_error_rel_rank=mean(rel_rank), first_error_indegree_ratio=mean(indeg_ratio),
                          entropy_at_wrong=mean(ent_wrong), entropy_at_right=mean(ent_right))
    R["shape"] = {f"{f}|depth{dep}": mean(v) for (f, dep), v in sorted(by_depth.items(), key=lambda x: (x[0][0], x[0][1])) if len(v) >= 5}
    mfile = os.path.join(P, "runs", f"math__{t}", "math.jsonl")
    if os.path.exists(mfile):
        import fb_math as FM
        from collections import Counter
        acc_sc, acc_v, n_any = [], [], 0
        for r in jl(mfile):
            if "q" not in r:
                continue
            cands = [r["ledger_text"]] + r.get("ledger_samples", [])
            ans = [FM.parse_answer(c) for c in cands]
            ok = [FM.check_ledger(r["q"], c)[1] is None for c in cands]
            vv = [x for x, o in zip(ans, ok) if o]
            n_any += bool(vv)
            acc_sc.append(FM.correct(FM.vote(ans), r["gold"]))
            acc_v.append(FM.correct(FM.vote(vv if vv else ans), r["gold"]))
        if acc_sc:
            R["math_verified_vote"] = dict(n=len(acc_sc), self_consistency=mean(acc_sc), verified_vote=mean(acc_v),
                                           share_with_a_verified_ledger=n_any / len(acc_sc))
    for name, sub in (("monitor", f"mmon__{t}"), ("intervention", f"mint__{t}"), ("math", f"math__{t}"), ("mathmon", f"mathmon__{t}"),
                      ("mathdtmi", f"mathdtmi__{t}"), ("disagree", f"mdis__{t}"), ("boot", f"mboot__{t}")):
        f = os.path.join(P, "runs", sub, "summary.json")
        if os.path.exists(f):
            R[name] = json.load(open(f))
    res[t] = R
    s = R["synthetic"]
    md += [f"## {t} ({R['size_b']}B)", "",
           f"- accuracy {s['acc']:.3f}; CoTs with a wrong value {s['divergence_rate']:.3f}; lucky (right answer, wrong value) {s['lucky_rate']:.3f}",
           f"- anatomy of wrong answers: {json.dumps({k: round(v, 3) for k, v in s['wrong_answer_anatomy'].items()})}",
           f"- first error: relative rank {s['first_error_rel_rank']}, in-degree vs average {s['first_error_indegree_ratio']}",
           f"- entropy at wrong statements {s['entropy_at_wrong']} vs right {s['entropy_at_right']}", ""]
    if "monitor" in R:
        au = R["monitor"]["auroc"]["y_next"]
        for g in ("test_in", "test_ood_circuit"):
            v = au.get(g, {})
            probes = {k: v[k] for k in v if k.startswith("probe")}
            md.append(f"- monitor {g}: entropy {v.get('entropy')}, combo {v.get('confidence_combo')}, best probe {max((x for x in probes.values() if x), default=None)} (layers {probes})")
        md.append(f"- early warning: {json.dumps(R['monitor'].get('early_warning', {}).get('test_in', {}).get('0.1'))}")
    if "intervention" in R:
        md.append(f"- intervention (all): {json.dumps({k: v for k, v in R['intervention'].get('all', {}).items()})}")
    if "math" in R:
        md.append(f"- GSM8K: {json.dumps(R['math'])}")
    for k in ("math_verified_vote", "mathdtmi", "disagree"):
        if k in R:
            md.append(f"- {k}: {json.dumps(R[k])}")
    if "mathmon" in R:
        md.append(f"- GSM8K monitor y_next: {json.dumps(R['mathmon']['auroc']['y_next'])}")
    md.append("")
json.dump(res, open(os.path.join(OUT, "explain.json"), "w"), indent=1, default=str)
open(os.path.join(OUT, "explain.md"), "w").write("\n".join(md))
print("\n".join(md))
