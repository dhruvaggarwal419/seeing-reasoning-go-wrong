"""Step-checked reasoning on real maths word problems (GSM8K), without any reference graph.

Ledger prompting: the model writes its reasoning as a numbered ledger of computations
    [k] what the value is: expression = value
where an expression may use only numbers from the problem and earlier lines [j].  The ledger is the model's
own computation graph.  A deterministic checker tests every line for
    arithmetic   the expression really gives the stated value
    grounding    every number comes from the problem, an earlier line, or a small unit constant
    order        a line cites only earlier lines
The first failing line is an observable divergence point.  Local repair backtracks to it and resamples
only the rest of the ledger.

Conditions: plain CoT (greedy), plain self-consistency (m+1 samples), ledger (greedy), ledger + check-and-repair,
ledger + restart on failure (same budget), ledger self-consistency.
"""
import argparse, json, math, os, re, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


EXAMPLE_Q = ("A shop sells pens in boxes of 12. Mia buys 3 boxes and gives 7 pens to her brother. "
             "She then shares the rest equally with her 2 friends and herself. How many pens does each person get?")
EXAMPLE_A = ("[1] pens bought: 3 * 12 = 36\n"
             "[2] pens left after giving to brother: [1] - 7 = 29\n"
             "[3] people sharing: 2 + 1 = 3\n"
             "[4] pens per person: [2] / [3] = 9.666666666666666\n"
             "Answer: 9.67")

LEDGER = ("Solve the problem. Write your reasoning as a numbered ledger, one computation per line, in the form\n"
          "[k] what this value is: arithmetic expression = value\n"
          "In an expression use only numbers that appear in the problem or earlier lines written as [j]. "
          "Use only + - * / and parentheses. End with a line 'Answer: <number>'.\n\n"
          f"Example problem: {EXAMPLE_Q}\nExample ledger:\n{EXAMPLE_A}\n\nProblem: {{q}}")
PLAIN = "Solve the problem step by step. End with a line 'Answer: <number>'.\n\nProblem: {q}"

_LINE = re.compile(r"^\s*\[(\d+)\]\s*([^:\n]*):\s*(.+?)\s*=\s*\$?(-?[\d,]*\.?\d+)\s*\$?\s*$")
_NUM = re.compile(r"(?<![\[\d.])(\d[\d,]*\.?\d*|\.\d+)(?![\]\d])")
_SAFE = re.compile(r"^[\d\.\+\-\*/\(\)\s]+$")
UNIT_CONSTS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 24, 30, 31, 52, 60, 100, 365, 1000, 0.5, 0.25, 0.1, 0.01}


def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def question_numbers(q):
    return {num(m) for m in re.findall(r"\d[\d,]*\.?\d*", q) if num(m) is not None}


def parse_answer(text):
    """'Answer: N' (the format the prompts ask for).  Fix 2026-10-09: many models write \\boxed{N} or 'the answer is N'
    instead; these were scored wrong before.  Fallbacks are used only when no 'Answer:' line exists."""
    m = re.findall(r"answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text, flags=re.IGNORECASE)
    if m:
        return num(m[-1])
    m = re.findall(r"answer:([^\n]*)", text, flags=re.IGNORECASE)          # 'Answer: Billy sold 7 DVDs' -> 7
    if m:
        mm = re.findall(r"-?\d[\d,]*\.?\d*", m[-1])
        if mm:
            return num(mm[0].rstrip("."))
    m = re.findall(r"\\boxed\{\s*\\?\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return num(m[-1])
    m = re.findall(r"answer is\s*:?\s*\\?\$?\s*\**\s*(-?[\d,]*\.?\d+)", text, flags=re.IGNORECASE)
    return num(m[-1]) if m else None


_LINE2 = re.compile(r"^\s*\[(\d+)\]\s*([^:\n]*):\s*(.+?)\s*$")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_SAFE2 = re.compile(r"^[\d\.\+\-\*/\(\)\s]*(round\([\d\.\+\-\*/\(\)\s]*\)[\d\.\+\-\*/\(\)\s]*)*$")
CHECKER_VERSION = 3


def _norm(seg, vals):
    e = re.sub(r"\[(\d+)\]", lambda mm: f"({vals.get(int(mm.group(1)), 'nan')})", seg)
    e = _PCT.sub(lambda mm: f"({mm.group(1)}/100)", e)
    e = re.sub(r"\bof\b", "*", e)
    e = e.replace("×", "*").replace("÷", "/").replace("x", "*").replace("$", "").replace(",", "")
    return e.strip()


def check_ledger(q, text):
    """Checker v2.  Returns (lines, first_fail_index, fail_reason); lines: list of dict(start, k, value, ok, why).
    A line is  [k] description: rhs  where rhs is either a plain number (a given quantity) or a chain
    'expr = expr = ... = value'.  The line passes when
      order      : every [j] it cites is an earlier line
      grounding  : every literal number comes from the problem (also p% -> p/100), a small unit constant, or an
                   earlier line's value (re-typing a computed value counts as citing it)
      arithmetic : at least one expression in the chain evaluates to the stated value
    Lines with algebra (unknown variables) are 'unparsable'."""
    qn = question_numbers(q)
    qn_ext = set(qn) | {x / 100 for x in qn} | {1 + x / 100 for x in qn} | {1 - x / 100 for x in qn}
    vals, lines, pos = {}, [], 0
    first, why0 = None, None
    # 2026-10-11 fix: accept "[1 ]" / "[ 1]" (a fine-tuned Yi writes this); before, such lines were not parsed at all and a
    # ledger with no parsed line passed vacuously.  Positions ("start") still refer to the original text.
    _nb = lambda r: re.sub(r"\[\s*(\d+)\s*\]", r"[\1]", r)
    n_total = sum(1 for raw in text.split("\n") if _LINE2.match(_nb(raw)))
    for raw0 in text.split("\n"):
        start = pos; pos += len(raw0) + 1
        raw = _nb(raw0)
        m = _LINE2.match(raw)
        if not m:
            continue
        k, rhs = int(m.group(1)), m.group(3)
        # format slip: a problem number written in brackets ([12]) that is not an earlier line -> read it as the number
        slip = False

        def _lit(mm):
            nonlocal slip
            j = int(mm.group(1))
            if j not in vals and j > n_total and float(j) in qn:
                slip = True
                return mm.group(1)
            return mm.group(0)
        rhs = re.sub(r"\[(\d+)\]", _lit, rhs)
        segs = [x.strip() for x in rhs.split("=") if x.strip()]
        v = num(re.sub(r"[^\d\.\-,]", "", segs[-1])) if segs else None
        if v is None and segs:
            mm = re.findall(r"-?[\d,]*\.?\d+", segs[-1]); v = num(mm[-1]) if mm else None
        why = None
        exprs = segs[:-1]
        refs = [int(r) for sg in segs for r in re.findall(r"\[(\d+)\]", sg)]
        if v is None:
            why = "unparsable"
        elif any(r >= k or r not in vals for r in refs):
            why = "order"
        else:
            allowed = qn_ext | UNIT_CONSTS | set(vals.values())
            lit_src = " ".join(re.sub(r"\[\d+\]", " ", _PCT.sub(lambda mm: " ", sg)) for sg in (exprs if exprs else segs))
            lits = [num(x) for x in _NUM.findall(lit_src)]
            pct = [num(x) for x in _PCT.findall(" ".join(segs))]
            bad = [l for l in lits + pct if l is not None and not any(abs(l - a) < 1e-9 for a in allowed)]
            if bad:
                why = "grounding"
            elif exprs:
                ok_any = False; parsable = False
                for sg in exprs:
                    e2 = _norm(sg, vals)
                    if not e2 or not _SAFE2.match(e2):
                        continue
                    parsable = True
                    try:
                        r = eval(e2, {"__builtins__": {}, "round": round}, {})
                        if abs(r - v) <= max(1e-2, 1e-4 * abs(r)):
                            ok_any = True; break
                    except Exception:
                        pass
                if not parsable:
                    why = "unparsable"
                elif not ok_any:
                    why = "arithmetic"
        vals[k] = v if v is not None else float("nan")
        lines.append(dict(start=start, k=k, value=v, ok=why is None, why=why, format_slip=slip))
        if why and first is None:
            first, why0 = len(lines) - 1, why
    if not lines and first is None:          # no checkable line at all -> not verified (2026-10-11 fix)
        first, why0 = 0, "no_lines"
    if parse_answer(text) is None and first is None:
        first, why0 = len(lines), "no_answer"
    return lines, first, why0


def correct(ans, gold):
    return ans is not None and abs(ans - gold) < 1e-4 * max(1, abs(gold)) + 1e-6


def vote(answers):
    a = [round(x, 4) for x in answers if x is not None]
    return Counter(a).most_common(1)[0][0] if a else None


def load_any(name, n):
    """gsm8k (default) | any file in data/real/<name>.jsonl | graphword (data/graphword test file).  Numeric answers only."""
    if name == "gsm8k":
        return load_gsm8k(n)
    base = os.path.dirname(HERE)
    if name == "graphword":
        import gzip
        rows = [json.loads(l) for l in gzip.open(os.path.join(base, "data", "graphword", "graphword_test.jsonl.gz"), "rt")]
        rng = __import__("random").Random(0); rng.shuffle(rows)
        return [dict(id=i, q=r["question"], gold=float(r["answer"]), gw=r) for i, r in enumerate(rows[:n])]
    out = []
    for l in open(os.path.join(base, "data", "real", f"{name}.jsonl")):
        r = json.loads(l); g = num(str(r["answer"]).replace("$", "").strip())
        if g is None:
            continue
        out.append(dict(id=len(out), q=r["question"], gold=g))
        if len(out) >= n:
            break
    return out


def load_gsm8k(n):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for i, r in enumerate(ds):
        if i >= n:
            break
        out.append(dict(id=i, q=r["question"], gold=num(r["answer"].split("####")[-1].strip())))
    return out


def stage_run(a):
    from fb_llm import Runner
    from vllm import SamplingParams
    R = Runner(a.model, lora=bool(getattr(a, "lora", None)))
    LR = R.lora_req(a.lora) if getattr(a, "lora", None) else None
    data = load_any(a.data, a.n)
    M = a.m
    def gen(prompts, prefixes, temp, n, maxt=768, seed=0):
        texts = [R.chat(p, pre) for p, pre in zip(prompts, prefixes)]
        sp = SamplingParams(n=n, temperature=temp, top_p=1.0 if temp == 0 else 0.95, max_tokens=maxt, seed=seed)
        res = R.llm.generate(texts, sp, use_tqdm=False, lora_request=LR)
        return [[(c.text, len(c.token_ids)) for c in r.outputs] for r in res]
    LP = [LEDGER.format(q=d["q"]) for d in data]; PP = [PLAIN.format(q=d["q"]) for d in data]
    plain_g = gen(PP, [""] * len(data), 0.0, 1)
    plain_s = gen(PP, [""] * len(data), a.temp, M + 1, seed=1)
    led_g = gen(LP, [""] * len(data), 0.0, 1)
    led_s = gen(LP, [""] * len(data), a.temp, M + 1, seed=2)
    log("base generations done")
    rows = []
    fail_idx, fail_pref = [], []
    checks = []
    for i, d in enumerate(data):
        t, _ = led_g[i][0]
        lines, f, why = check_ledger(d["q"], t)
        checks.append((lines, f, why))
        if f is not None:
            cut = lines[f]["start"] if f < len(lines) else len(t)
            fail_idx.append(i); fail_pref.append(t[:cut])
    rep = gen([LP[i] for i in fail_idx], fail_pref, a.temp, M, seed=3) if fail_idx else []
    rst = gen([LP[i] for i in fail_idx], [""] * len(fail_idx), a.temp, M, seed=4) if fail_idx else []
    log("repairs done", len(fail_idx), "flagged of", len(data))

    def pick(q, cands):
        """Best candidate: fewest failed checks, then the majority answer among those."""
        scored = []
        for text, ntok in cands:
            lines, f, why = check_ledger(q, text)
            nfail = sum(1 for l in lines if not l["ok"]) + (1 if why == "no_answer" else 0)
            scored.append((nfail, parse_answer(text)))
        best = min(s[0] for s in scored)
        return vote([ans for nf, ans in scored if nf == best]), best

    fmap = {i: j for j, i in enumerate(fail_idx)}
    for i, d in enumerate(data):
        t, ntok = led_g[i][0]; lines, f, why = checks[i]
        row = dict(id=d["id"], gold=d["gold"], q=d["q"],
                   plain=correct(parse_answer(plain_g[i][0][0]), d["gold"]), plain_tok=plain_g[i][0][1],
                   plain_sc=correct(vote([parse_answer(x) for x, _ in plain_s[i]]), d["gold"]), plain_sc_tok=sum(n for _, n in plain_s[i]),
                   ledger=correct(parse_answer(t), d["gold"]), ledger_tok=ntok,
                   ledger_sc=correct(vote([parse_answer(x) for x, _ in led_s[i]]), d["gold"]), ledger_sc_tok=sum(n for _, n in led_s[i]),
                   n_lines=len(lines), n_fail=sum(1 for l in lines if not l["ok"]), flagged=f is not None, why=why,
                   ledger_text=t, ledger_samples=[x for x, _ in led_s[i]], plain_text=plain_g[i][0][0],
                   verified_correct=bool(correct(parse_answer(t), d["gold"]) and f is None))
        if f is not None:
            j = fmap[i]
            pre = fail_pref[j]
            ans_r, nf_r = pick(d["q"], [(pre + x, n) for x, n in rep[j]])
            ans_s, nf_s = pick(d["q"], rst[j])
            row.update(repair=correct(ans_r, d["gold"]), repair_tok=ntok + sum(n for _, n in rep[j]), repair_fail_after=nf_r,
                       repair_verified=bool(correct(ans_r, d["gold"]) and nf_r == 0), restart_verified=bool(correct(ans_s, d["gold"]) and nf_s == 0),
                       restart=correct(ans_s, d["gold"]), restart_tok=ntok + sum(n for _, n in rst[j]), restart_fail_after=nf_s)
        else:
            row.update(repair=row["ledger"], repair_tok=ntok, restart=row["ledger"], restart_tok=ntok,
                       repair_verified=row["verified_correct"], restart_verified=row["verified_correct"])
        rows.append(row)
    with open(os.path.join(a.out, "math.jsonl"), "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    n = len(rows)
    mean = lambda k: sum(float(r[k]) for r in rows) / n
    flagged = [r for r in rows if r["flagged"]]
    summ = {c: dict(acc=mean(c), tokens=mean(c + "_tok")) for c in ("plain", "plain_sc", "ledger", "ledger_sc", "repair", "restart")}
    for c in ("verified_correct", "repair_verified", "restart_verified"):
        summ[c] = mean(c)
    summ["flag_rate"] = len(flagged) / n
    summ["acc_when_flagged"] = sum(r["ledger"] for r in flagged) / max(1, len(flagged))
    summ["acc_when_not_flagged"] = sum(r["ledger"] for r in rows if not r["flagged"]) / max(1, n - len(flagged))
    summ["why"] = dict(Counter(r["why"] for r in flagged))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("SUMMARY", json.dumps(summ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--data", default="gsm8k")
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--lora", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", vars(a))
    {"run": stage_run}[a.stage](a)
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


if __name__ == "__main__":
    main()
