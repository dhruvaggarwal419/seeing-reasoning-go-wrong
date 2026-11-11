"""Re-score saved maths runs with the fixed answer parser (2026-10-09: \\boxed{N} and 'the answer is N' accepted when
no 'Answer:' line exists).  Only conditions whose texts are saved can be re-scored: plain (greedy), ledger (greedy),
ledger_sc (vote over the 5 saved ledger samples).  plain_sc, repair and restart texts were not saved; they are marked.
Writes summary_rescored.json next to each summary.json (the original stays as proof).  Light CPU."""
import glob, json, os, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fb_math as FM


def main(runs):
    out = {}
    for d in sorted(glob.glob(os.path.join(runs, "math__*"))):
        f = os.path.join(d, "math.jsonl")
        if "checker" in d or not os.path.exists(f):
            continue
        rows = [json.loads(l) for l in open(f)]
        n = len(rows); ok = lambda t, g: bool(FM.correct(FM.parse_answer(t or ""), g))
        plain = sum(ok(r.get("plain_text"), r["gold"]) for r in rows) / n
        ledger = sum(ok(r["ledger_text"], r["gold"]) for r in rows) / n
        lsc = sum(bool(FM.correct(FM.vote([FM.parse_answer(t) for t in r["ledger_samples"]]), r["gold"])) for r in rows) / n
        old = json.load(open(os.path.join(d, "summary.json")))
        res = dict(n=n, plain=plain, ledger=ledger, ledger_sc=lsc,
                   old_plain=old["plain"]["acc"], old_ledger=old["ledger"]["acc"], old_ledger_sc=old["ledger_sc"]["acc"],
                   plain_boxed_or_sentence_only=sum(1 for r in rows if FM.parse_answer(r.get("plain_text") or "") is not None
                                                    and not __import__("re").search(r"(?i)answer:", r.get("plain_text") or "")) / n,
                   not_rescored=["plain_sc", "repair", "restart (texts not saved; rerun needed)"])
        json.dump(res, open(os.path.join(d, "summary_rescored.json"), "w"), indent=1)
        out[os.path.basename(d)] = res
    return out


if __name__ == "__main__":
    o = main(sys.argv[1])
    for k, v in o.items():
        print(f"{k:45s} plain {v['old_plain']:.3f}->{v['plain']:.3f}  ledger {v['old_ledger']:.3f}->{v['ledger']:.3f}  ledger_sc {v['old_ledger_sc']:.3f}->{v['ledger_sc']:.3f}")
