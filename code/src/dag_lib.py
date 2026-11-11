"""
dag_lib -- ground-truth computation DAG G* for every task family, plus its
structural invariants, a topological "render as CoT-like steps" function, and
a deterministic corruption-propagation routine.  Shared by run_sweep_p1.py
(online, per instance) and the offline CGA / analysis passes.

G* node attributes:  val (str, canonical value), rank (int, topological depth),
                     nid_text (str, how a CoT would refer to this node),
                     kind (family-specific tag)
G.graph:             critical_path (list[node]), family, answer_node (node or None)
"""
import re
from collections import Counter, defaultdict
import numpy as np
import networkx as nx

P = 11  # prime modulus used by the arithmetic + linear-equation families

# ======================================================================
# builders
# ======================================================================
_TOKEN = re.compile(r"\s*(-?\d+|[()+\-*/])")
def _modinv(a, p=P): return pow(a % p, p - 2, p)

def _tokenize(s):
    out, i = [], 0
    while i < len(s):
        m = _TOKEN.match(s, i)
        if not m:
            i += 1; continue
        out.append(m.group(1)); i = m.end()
    return out

def _parse(toks):
    pos = 0
    def peek(): return toks[pos] if pos < len(toks) else None
    def adv():
        nonlocal pos; t = toks[pos]; pos += 1; return t
    def prim():
        t = adv()
        if t == "(":
            e = expr(0)
            if peek() == ")":
                adv()
            return e
        return (int(t),)
    def expr(minbp):
        left = prim()
        while peek() in ("+", "-", "*", "/"):
            op = peek(); bp = 2 if op in ("*", "/") else 1
            if bp < minbp:
                break
            adv(); right = expr(bp + 1); left = (op, left, right)
        return left
    return expr(0)

def arithmetic_dag(inst):
    ast = _parse(_tokenize(inst.expression))
    G = nx.DiGraph(); cnt = [0]
    def add(node):
        if len(node) == 3:
            op, l, r = node
            li, lv = add(l); ri, rv = add(r)
            v = {"+": (lv + rv) % P, "-": (lv - rv) % P,
                 "*": (lv * rv) % P, "/": (lv * _modinv(rv)) % P}[op]
            me = cnt[0]; cnt[0] += 1
            G.add_node(me, val=str(v), rank=1 + max(G.nodes[li]["rank"], G.nodes[ri]["rank"]),
                       kind="op", op=op, nid_text=None)
            G.add_edge(li, me); G.add_edge(ri, me)
            return me, v
        v = node[0] % P; me = cnt[0]; cnt[0] += 1
        G.add_node(me, val=str(v), rank=0, kind="lit", op=None, nid_text=str(node[0]))
        return me, v
    root, _ = add(ast)
    G.graph.update(family="arithmetic", answer_node=root)
    cp, cur = [], root
    while True:
        cp.append(cur)
        pr = list(G.predecessors(cur))
        if not pr:
            break
        cur = max(pr, key=lambda n: G.nodes[n]["rank"])
    G.graph["critical_path"] = cp[::-1]
    return G

def linear_equation_dag(inst):
    G = nx.DiGraph(); prev = []; cp = []
    for j, snap in enumerate(inst.cot_steps):
        rhs = re.findall(r"=\s*(-?\d+)", snap)
        cur = []
        for r, val in enumerate(rhs):
            nid = f"s{j}r{r}"
            G.add_node(nid, val=str(int(val) % P), rank=j, kind="elim",
                       nid_text=f"eq{r} @ step{j}")
            for p in prev:
                G.add_edge(p, nid)
            cur.append(nid)
        if cur:
            cp.append(cur[min(j, len(cur) - 1)])
        prev = cur
    G.graph.update(family="linear_equation", answer_node=(cp[-1] if cp else None),
                   critical_path=cp)
    return G

def lis_dag(inst):
    seq, dp = inst.sequence, inst.dp_table
    G = nx.DiGraph(); n = len(seq)
    for i in range(n):
        G.add_node(i, val=str(dp[i]), rank=dp[i], kind="dp", nid_text=f"dp[{i}]", seq_val=int(seq[i]))
    for i in range(n):
        for j in range(i):
            if seq[j] < seq[i] and dp[j] + 1 <= dp[i]:
                G.add_edge(j, i)
    i = int(np.argmax(dp)); cp = [i]
    while dp[i] > 1:
        for j in range(i - 1, -1, -1):
            if seq[j] < seq[i] and dp[j] == dp[i] - 1:
                cp.append(j); i = j; break
        else:
            break
    G.graph.update(family="lis", answer_node=int(np.argmax(dp)), critical_path=cp[::-1])
    return G

def edit_distance_dag(inst):
    dp = inst.dp_table
    n, m = len(dp) - 1, len(dp[0]) - 1
    G = nx.DiGraph()
    for i in range(n + 1):
        for j in range(m + 1):
            G.add_node((i, j), val=str(dp[i][j]), rank=i + j, kind="dp",
                       nid_text=f"dp[{i}][{j}]")
    for i in range(n + 1):
        for j in range(m + 1):
            for di, dj in ((-1, 0), (0, -1), (-1, -1)):
                if i + di >= 0 and j + dj >= 0:
                    G.add_edge((i + di, j + dj), (i, j))
    i, j, cp = n, m, [(n, m)]
    while (i, j) != (0, 0):
        c = []
        if i > 0 and j > 0: c.append((dp[i - 1][j - 1], i - 1, j - 1))
        if i > 0: c.append((dp[i - 1][j], i - 1, j))
        if j > 0: c.append((dp[i][j - 1], i, j - 1))
        _, i, j = min(c); cp.append((i, j))
    G.graph.update(family="edit_distance", answer_node=(n, m), critical_path=cp[::-1])
    return G

def cfg_dag(inst):
    tab = inst.cyk_table; n = inst.length
    G = nx.DiGraph()
    for span in range(n):
        for i in range(n - span):
            G.add_node((span, i),
                       val=",".join(sorted(tab[span][i])) if tab[span][i] else "-",
                       rank=span, kind="cyk", nid_text=f"[{i}:{i+span+1}]")
    for span in range(1, n):
        for i in range(n - span):
            for sp in range(1, span + 1):
                G.add_edge((sp - 1, i), (span, i))
                G.add_edge((span - sp, i + sp), (span, i))
    G.graph.update(family="cfg_membership", answer_node=(n - 1, 0),
                   critical_path=[(s, 0) for s in range(n)])
    return G

BUILDERS = {
    "arithmetic": arithmetic_dag, "linear_equation": linear_equation_dag,
    "lis": lis_dag, "edit_distance": edit_distance_dag, "cfg_membership": cfg_dag,
}

# ======================================================================
# invariants
# ======================================================================
def invariants(G):
    n = G.number_of_nodes()
    try:
        depth = nx.dag_longest_path_length(G) + 1
    except Exception:
        depth = max((d["rank"] for _, d in G.nodes(data=True)), default=0) + 1
    rc = Counter(d["rank"] for _, d in G.nodes(data=True))
    width = max(rc.values()) if rc else 0
    try:
        tw, _ = nx.algorithms.approximation.treewidth_min_degree(G.to_undirected())
    except Exception:
        tw = -1
    indeg = [d for _, d in G.in_degree()]
    return dict(n_nodes=int(n), depth=int(depth), width=int(width),
                treewidth=int(tw), depth_x_width=int(depth) * int(width),
                mean_in_degree=float(np.mean(indeg)) if indeg else 0.0,
                n_edges=int(G.number_of_edges()))

# ======================================================================
# corruption propagation  --  recompute all node values when node v is set to v'
# ======================================================================
def propagate(G, v, new_val):
    """Return {node: value_after_corruption} for v and every descendant of v,
    recomputing family-appropriately.  Non-descendants are unchanged."""
    fam = G.graph["family"]
    changed = {v: str(new_val)}
    order = list(nx.topological_sort(G))
    desc = nx.descendants(G, v)
    for u in order:
        if u not in desc:
            continue
        preds = list(G.predecessors(u))
        pv = [int(changed.get(p, G.nodes[p]["val"])) if _is_int(changed.get(p, G.nodes[p]["val"]))
              else changed.get(p, G.nodes[p]["val"]) for p in preds]
        if fam == "arithmetic":
            op = G.nodes[u]["op"]
            if op and len(pv) == 2 and all(isinstance(x, int) for x in pv):
                a, b = pv
                r = {"+": (a + b) % P, "-": (a - b) % P, "*": (a * b) % P,
                     "/": (a * _modinv(b)) % P if b % P else 0}[op]
                changed[u] = str(r)
        elif fam == "lis":
            # dp[u] = 1 + max(dp[p] for p in preds with seq[p] < seq[u]);  fall back to old
            cand = [x + 1 for x in pv if isinstance(x, int)]
            changed[u] = str(max(cand + [1]))
        elif fam == "edit_distance":
            # dp[u] = min over the 3 incoming (with +1 / +cost); we don't know the
            # match/mismatch cost here without chars -> approximate as min(pv)+delta_dir
            ints = [x for x in pv if isinstance(x, int)]
            if ints:
                base = int(G.nodes[u]["val"])
                old_pred = [int(G.nodes[p]["val"]) for p in preds]
                # shift u by the same signed amount its most-changed predecessor shifted
                shifts = [changed_int(changed, p, G) for p in preds]
                shifts = [s for s in shifts if s is not None]
                changed[u] = str(base + (max(shifts, key=abs) if shifts else 0))
        elif fam in ("linear_equation", "cfg_membership"):
            # value semantics not locally recomputable from text alone; mark as
            # "expected to differ" without a specific value
            changed[u] = "<changed>"
    return changed, desc

def changed_int(changed, p, G):
    a = changed.get(p)
    if a is None:
        return None
    b = G.nodes[p]["val"]
    if _is_int(a) and _is_int(b):
        return int(a) - int(b)
    return None

def _is_int(x):
    try:
        int(x); return True
    except (TypeError, ValueError):
        return False

# ======================================================================
# target-node selection for DTMI (stratified by graph role)
# ======================================================================
def select_targets(G, k=5, rng=None):
    import random
    rng = rng or random.Random(0)
    nodes = [n for n in G.nodes if G.nodes[n]["kind"] not in ("lit",)]
    if not nodes:
        nodes = list(G.nodes)
    if len(nodes) <= k:
        return [(n, "all") for n in nodes]
    ranks = {n: G.nodes[n]["rank"] for n in nodes}
    rmax = max(ranks.values()) or 1
    outdeg = dict(G.out_degree())
    try:
        btw = nx.betweenness_centrality(G, k=min(50, G.number_of_nodes()))
    except Exception:
        btw = {n: 0.0 for n in G.nodes}
    cp = set(G.graph.get("critical_path", []))
    picks = {}
    # 1 early (low rank), 2 mid critical-path, 3 high betweenness, 4 high out-degree, 5 near-root
    early = min(nodes, key=lambda n: (ranks[n], -outdeg.get(n, 0)))
    picks[early] = "early"
    midcp = [n for n in nodes if n in cp and 0.25 * rmax <= ranks[n] <= 0.75 * rmax]
    if midcp:
        picks[rng.choice(midcp)] = "mid_critical_path"
    hb = max(nodes, key=lambda n: btw.get(n, 0.0))
    picks.setdefault(hb, "high_betweenness")
    ho = max(nodes, key=lambda n: outdeg.get(n, 0))
    picks.setdefault(ho, "high_out_degree")
    nearroot = max(nodes, key=lambda n: ranks[n])
    picks.setdefault(nearroot, "near_root")
    # top up randomly if collisions reduced the count
    while len(picks) < k:
        n = rng.choice(nodes)
        picks.setdefault(n, "random")
    return list(picks.items())[:k]