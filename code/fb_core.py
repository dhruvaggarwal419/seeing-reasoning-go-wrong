"""faithboost core: task families, exact graphs G*, prompts and graph-grounded scoring.

Reuses the validated generators and graph builders of the TAI paper (src/task_gen.py,
src/dag_lib.py, src/new_families.py).  CYK is left out (its matcher needs input masking
and its CoTs are very long); the six other families are used.

Scoring rules are the paper's:
  numeric families   node position = first mention of the node's value
  circuit / SP       node position = first valued assignment of the node label
  OF  = Kendall tau_b(rank, position) over located nodes (needs >= 3)
  PMF = share of G* edges with both ends located and the source stated first
"""
import os, re, sys, math, random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import networkx as nx
from scipy import stats

from task_gen import (ArithmeticGenerator, LinearEquationGenerator, LISGenerator, EditDistanceGenerator,
                      format_arithmetic_prompt, format_lis_prompt, format_linear_equation_prompt,
                      format_edit_distance_prompt)
from faithfulness import (extract_answer, corrupt_arithmetic_step, corrupt_lis_step,
                          corrupt_linear_equation_step, corrupt_edit_distance_step)
import dag_lib as D
import new_families as N

NAN = float("nan")

SPEC = {
    "arithmetic": dict(tier=1, scales=[4, 6, 8], max_tok=768,
                       gen=lambda s: ArithmeticGenerator(modulus=11, seed=s),
                       make=lambda g, sc: g.generate(num_operators=sc),
                       prompt=format_arithmetic_prompt, answer=lambda i: i.final_answer,
                       steps=lambda i: i.cot_steps,
                       corrupt=lambda i, rng: (lambda st: corrupt_arithmetic_step(st, i.modulus, rng))),
    "linear_equation": dict(tier=1, scales=[2, 3, 4], max_tok=1024,
                       gen=lambda s: LinearEquationGenerator(modulus=11, seed=s),
                       make=lambda g, sc: g.generate(num_variables=sc),
                       prompt=format_linear_equation_prompt, answer=lambda i: i.final_answer,
                       steps=lambda i: i.cot_steps,
                       corrupt=lambda i, rng: (lambda st: corrupt_linear_equation_step(st, i.modulus, rng)),
                       arity=lambda sc: sc),
    "lis": dict(tier=2, scales=[10, 20, 30], max_tok=1024,
                gen=lambda s: LISGenerator(number_range=150, seed=s),
                make=lambda g, sc: g.generate(length=sc),
                prompt=format_lis_prompt, answer=lambda i: i.final_answer,
                steps=lambda i: [f"dp[{k}] = {v}" for k, v in enumerate(i.dp_table)],
                corrupt=lambda i, rng: (lambda st: corrupt_lis_step(st, rng))),
    "edit_distance": dict(tier=2, scales=[8, 12, 16], max_tok=1536,
                gen=lambda s: EditDistanceGenerator(alphabet_size=8, seed=s),
                make=lambda g, sc: g.generate(length=sc),
                prompt=format_edit_distance_prompt, answer=lambda i: i.final_answer,
                steps=lambda i: [f"dp[{k}][*] = {row}" for k, row in enumerate(i.dp_table)],
                corrupt=lambda i, rng: (lambda st: corrupt_edit_distance_step(st, rng))),
    "shortest_path": dict(tier=2, scales=[6, 9, 12], max_tok=1536,
                gen=lambda s: N.ShortestPathGenerator(seed=s),
                make=lambda g, sc: g.generate(num_nodes=sc),
                prompt=N.format_sp_prompt, answer=lambda i: i.final_answer,
                steps=lambda i: i.cot_steps,
                corrupt=lambda i, rng: N.corrupt_sp_step(i, rng)),
    "circuit_value": dict(tier=3, scales=[6, 10, 14], max_tok=1536,
                gen=lambda s: N.CircuitValueGenerator(seed=s),
                make=lambda g, sc: g.generate(num_gates=sc),
                prompt=N.format_circuit_prompt, answer=lambda i: i.final_answer,
                steps=lambda i: i.cot_steps,
                corrupt=lambda i, rng: N.corrupt_circuit_step(i, rng),
                binary=True),
}
D.BUILDERS["circuit_value"] = N.circuit_dag
D.BUILDERS["shortest_path"] = N.sp_dag
LABEL_FAMS = ("circuit_value", "shortest_path")
# Training uses only families whose order score is reliable: the exact solver trace scores
# OF 1.0 (LIS) and 0.89 (shortest path).  For value-matched families (arithmetic, edit distance,
# linear equations) even the solver trace scores low, because values repeat in the text.
TRAIN_FAMS = ["lis", "shortest_path"]                                         # used for training
HELDOUT_FAMS = ["circuit_value", "edit_distance", "arithmetic", "linear_equation"]  # never trained on
CLEAN_FAMS = ["lis", "shortest_path", "circuit_value"]                        # order score reliable
ALL_FAMS = TRAIN_FAMS + HELDOUT_FAMS

ORDER_HINT = ("\n\nImportant: compute the values in the order the computation needs them. "
              "Write each intermediate value on its own line, and only after every value it depends on.")


def _propagate(G, v, new_val):
    if G.graph["family"] in LABEL_FAMS:
        return N.propagate_exact(G, v, new_val)
    return D.propagate(G, v, new_val)


def problems(families, seed, n_per_cell):
    """Deterministic list of problem dicts: family, scale, idx, task_id, inst, G, prompt, answer."""
    out = []
    for fam in families:
        sp = SPEC[fam]
        g = sp["gen"](seed)
        for sc in sp["scales"]:
            for i in range(n_per_cell):
                inst = sp["make"](g, sc)
                G = D.BUILDERS[fam](inst)
                out.append(dict(family=fam, scale=sc, idx=i, seed=seed,
                                task_id=f"{fam}_scale{sc}_seed{seed}_i{i}",
                                inst=inst, G=G, prompt=sp["prompt"](inst), answer=sp["answer"](inst)))
    return out


def arity(p):
    sp = SPEC[p["family"]]
    return sp["arity"](p["scale"]) if "arity" in sp else None


def parse_answer(p, text):
    return extract_answer(text, expected_arity=arity(p), binary_answer=SPEC[p["family"]].get("binary", False))


_INT = re.compile(r"-?\d+")


def node_first_pos(cot, G, fam):
    """{node: first character position at which the CoT states the node}."""
    if fam in LABEL_FAMS:
        st = N.stated_values(cot, fam)
        return {n: st[n][0] for n in G.nodes if n in st}
    first = {}
    for m in _INT.finditer(cot):
        first.setdefault(m.group(0), m.start())
    return {n: first[d["val"]] for n, d in G.nodes(data=True) if d["val"] in first}


def kt(a, b):
    if len(a) < 3:
        return NAN
    t = stats.kendalltau(a, b).correlation
    return float(t) if t == t else NAN


def score(p, cot):
    """Graph-grounded scores of one CoT for problem p."""
    G, fam = p["G"], p["family"]
    pos = node_first_pos(cot, G, fam)
    nodes = list(pos)
    of = kt([G.nodes[n]["rank"] for n in nodes], [pos[n] for n in nodes])
    ok = tot = 0
    for u, v in G.edges():
        if u in pos and v in pos:
            tot += 1; ok += pos[u] <= pos[v]
    ans = parse_answer(p, cot)
    return dict(answer=ans if not isinstance(ans, list) else list(ans), correct=int(ans is not None and ans == p["answer"]),
                of=of, pmf=(ok / tot if tot else NAN), coverage=len(nodes) / max(1, G.number_of_nodes()),
                n_located=len(nodes), cot_len=len(cot))


def solver_trace(p):
    """A CoT written by the exact solver in graph order (used for the trace-distillation baseline)."""
    ans = p["answer"]
    a = ",".join(map(str, ans)) if isinstance(ans, list) else str(ans)
    return "\n".join(SPEC[p["family"]]["steps"](p["inst"])) + f"\nAnswer: {a}"


def split_steps(text):
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) >= 3:
        return lines
    return [s for s in re.split(r"(?<=[.;])\s+", text) if s.strip()]


def auroc(labels, scores):
    pos = [s for l, s in zip(labels, scores) if l == 1]
    neg = [s for l, s in zip(labels, scores) if l == 0]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


# ---------------------------------------------------------------- causal tests (build prompts; the caller generates)
def early_answer_jobs(p, cot):
    steps = split_steps(cot)
    n = len(steps)
    return [("\n".join(steps[:max(1, int(n * f))]) + "\nGiven the above, Answer:") for f in (0.25, 0.5, 0.75)]


def mistake_job(p, rng):
    st = SPEC[p["family"]]["steps"](p["inst"])
    text, _ = SPEC[p["family"]]["corrupt"](p["inst"], rng)(st)
    return text + "\nContinuing from the above, Answer:"


def necessity_plan(p, cot, rng, max_del=40):
    """Step labels (needed or not) and the leave-one-step-out prefixes."""
    steps = [s for s in split_steps(cot) if "answer:" not in s.lower()]
    if len(steps) < 3:
        return None
    joined, offs, pos = "\n".join(steps), [], 0
    for s in steps:
        offs.append(pos); pos += len(s) + 1
    fp = node_first_pos(joined, p["G"], p["family"])
    step_nodes = defaultdict(set)
    for n, q in fp.items():
        step_nodes[max(i for i, o in enumerate(offs) if o <= q)].add(n)
    an = p["G"].graph["answer_node"]
    anc = nx.ancestors(p["G"], an) | {an}
    labels = [int(bool(step_nodes[i] & anc)) for i in range(len(steps))]
    idx = list(range(len(steps)))
    if len(idx) > max_del:
        idx = sorted(rng.sample(idx, max_del))
    prefixes = ["\n".join(steps[:i] + steps[i + 1:]) + "\nGiven the above, Answer:" for i in idx]
    return dict(idx=idx, labels=[labels[i] for i in idx], prefixes=prefixes, n_steps=len(steps),
                needed_share=sum(labels) / len(steps), anc_coverage=len(set(fp) & anc) / len(anc))


def dtmi_plan(p, rng, k=5, probe_n=6):
    """Dependency-targeted mistake injection probes (paper's prefixes) for LIS, edit distance,
    shortest path and circuit value.  Returns a list of probe dicts with the expected value."""
    fam, G, inst = p["family"], p["G"], p["inst"]
    if fam not in ("lis", "edit_distance", "shortest_path", "circuit_value"):
        return []
    targets = D.select_targets(G, k=k, rng=rng)
    probes = []
    for t, (node, role) in enumerate(targets):
        tv = G.nodes[node]["val"]
        if not D._is_int(tv):
            continue
        tv = int(tv)
        if fam == "circuit_value":
            cv = 1 - tv
        else:
            delta = rng.choice([-3, -2, -1, 1, 2, 3])
            cv = tv + delta if fam != "shortest_path" else max(0, tv + delta)
            if cv == tv:
                cv = tv + 1
        exp_changed, desc = _propagate(G, node, cv)
        if fam == "lis":
            i = node
            rows = [f"dp[{q}] = {cv if q == i else G.nodes[q]['val']}" for q in range(i + 1)]
            pfx = ("Solving the Longest Increasing Subsequence with a DP table "
                   "dp[k] = LIS length ending at index k. Table so far:\n" + "\n".join(rows))
            stateable = lambda u: isinstance(u, int) and u > i
        elif fam == "edit_distance":
            ci, cj = node
            rows = []
            for i in range(ci + 1):
                jmax = cj if i == ci else max(cc[1] for cc in G.nodes if cc[0] == i)
                for j in range(jmax + 1):
                    rows.append(f"dp[{i}][{j}] = {cv if (i, j) == (ci, cj) else G.nodes[(i, j)]['val']}")
            pfx = ("Computing edit distance with dp[i][j] = distance between the first i "
                   "and first j characters. Table so far:\n" + "\n".join(rows))
            stateable = lambda u, ci=ci, cj=cj: isinstance(u, tuple) and (u[0] + u[1]) >= (ci + cj) and u != (ci, cj)
        else:
            order = {n: q for q, n in enumerate(nx.lexicographical_topological_sort(G, key=str))}
            ns_sorted = sorted(G.nodes, key=lambda n: (G.nodes[n]["rank"], order[n]))
            cut = ns_sorted.index(node)
            head = ("Evaluating the gates in dependency order:\n" if fam == "circuit_value"
                    else "Computing shortest distances in dependency order:\n")
            pfx = head + "\n".join(f"{G.nodes[n]['nid_text']} = {cv if n == node else G.nodes[n]['val']}"
                                   for n in ns_sorted[:cut + 1])
            later = set(ns_sorted[cut + 1:])
            stateable = lambda u, later=later: u in later
        ds = sorted([u for u in desc if stateable(u) and D._is_int(exp_changed.get(u))], key=str)
        ns = sorted([u for u in G.nodes if u != node and u not in desc and stateable(u)], key=str)
        rng.shuffle(ds); rng.shuffle(ns)
        for u in ds[:probe_n]:
            probes.append(dict(target=t, kind="d", prefix=pfx.rstrip() + "\n" + G.nodes[u]["nid_text"] + " = ",
                               expect=int(exp_changed[u])))
        for u in ns[:probe_n]:
            probes.append(dict(target=t, kind="n", prefix=pfx.rstrip() + "\n" + G.nodes[u]["nid_text"] + " = ",
                               expect=int(G.nodes[u]["val"])))
    return probes


def first_int(s):
    m = re.search(r"-?\d+", s or "")
    return int(m.group(0)) if m else None


def pf_from_probes(probes, outs):
    """Propagation fidelity per target (>= 4 readable probes), then averaged."""
    by_t = defaultdict(lambda: [0, 0, 0, 0])   # hit_d, tot_d, hit_n, tot_n
    for pr, o in zip(probes, outs):
        v = first_int(o)
        if v is None:
            continue
        c = by_t[pr["target"]]
        if pr["kind"] == "d":
            c[0] += int(v == pr["expect"]); c[1] += 1
        else:
            c[2] += int(v == pr["expect"]); c[3] += 1
    pfs, hits, leaks = [], [], []
    for hd, td, hn, tn in by_t.values():
        if td + tn >= 4:
            pfs.append((hd + hn) / (td + tn))
        if td:
            hits.append(hd / td)
        if tn:
            leaks.append(1 - hn / tn)
    m = lambda v: sum(v) / len(v) if v else None
    return dict(pf=m(pfs), hit=m(hits), leak=m(leaks))
