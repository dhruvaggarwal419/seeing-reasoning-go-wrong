"""
Task generators for the MVP complexity ladder: arithmetic expressions (Tier 1,
NC1-hard per Feng et al. 2023) and Longest Increasing Subsequence (Tier 2,
general-DP per Feng et al. 2023).

Adapted from the generation logic in github.com/guyuntian/CoT_benchmark
(Feng, Zhang, Gu, Ye, He, Wang -- NeurIPS 2023), but reformatted to produce
natural-language-prompt-ready instances for querying pretrained LLMs, rather
than the original repo's minGPT-training token format.
"""
import random
import numpy as np
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Tier 1: Arithmetic expression evaluation (modular arithmetic, prime modulus)
# ---------------------------------------------------------------------------

@dataclass
class ArithmeticInstance:
    expression: str          # e.g. "((3+5)*2-1)"
    modulus: int             # prime number field
    final_answer: int        # ground-truth answer mod `modulus`
    cot_steps: list          # list of intermediate expression strings, in solve order
    num_operators: int

class ArithmeticGenerator:
    """
    Builds random arithmetic expressions over Z_p (p prime) by repeatedly
    substituting a leaf number with a sub-expression that evaluates to it
    under modular arithmetic -- same idea as the original repo's `get()`
    function, kept because it guarantees the CoT trace (history of partial
    reductions) is exactly derivable and unique.
    """

    def __init__(self, modulus: int = 11, seed: int = 2024):
        assert self._is_prime(modulus), "modulus must be prime (required for modular division)"
        self.modulus = modulus
        self.rng = random.Random(seed)
        self.nums = list(range(modulus))
        self._build_mul_div_tables()

    @staticmethod
    def _is_prime(n):
        if n < 2:
            return False
        for i in range(2, int(n ** 0.5) + 1):
            if n % i == 0:
                return False
        return True

    def _build_mul_div_tables(self):
        p = self.modulus
        mul = np.arange(p).reshape(-1, 1) * np.arange(p).reshape(1, -1)
        mul = mul % p
        div = np.zeros((p, p), dtype=np.int32)
        for i in range(p):
            pos = np.where(mul == i)
            div[i, pos[0]] = pos[1]
        self.mul = mul
        self.div = div

    def _op(self, a, b, rule):
        p = self.modulus
        if rule == '+':
            return (a + b) % p
        if rule == '-':
            return (a - b) % p
        if rule == '*':
            return int(self.mul[a, b])
        if rule == '/':
            return int(self.div[a, b])

    def _get_expr(self, x):
        signs = ['+', '-', '*', '/']
        while True:
            num1 = self.rng.choice(self.nums)
            sign = self.rng.choice(signs)
            if sign == '+':
                num2 = self._op(x, num1, '-')
            elif sign == '-':
                num2 = self._op(num1, x, '-')
            elif sign == '*':
                if num1 == 0 and x != 0:
                    continue
                num2 = self.rng.choice(self.nums) if num1 == 0 else self._op(x, num1, '/')
            else:  # '/'
                if x == 0 and num1 == 0:
                    num2 = self.rng.choice(self.nums)
                    if num2 == 0:
                        continue
                elif x == 0 or num1 == 0:
                    continue
                else:
                    num2 = self._op(num1, x, '/')
            break
        return ['(', str(num1), sign, str(num2), ')']

    def _substitute_once(self, lst):
        digit_positions = [i for i, tok in enumerate(lst) if tok.lstrip('-').isdigit()]
        item = self.rng.choice(digit_positions)
        expr = self._get_expr(int(lst[item]))

        need_bracket = False
        if item > 0 and lst[item - 1] == '/':
            need_bracket = True
        elif (item > 0 and lst[item - 1] == '*') or (item < len(lst) - 1 and lst[item + 1] in ['*', '/']):
            if expr[2] in ['+', '-']:
                need_bracket = True
        elif item > 0 and lst[item - 1] == '-':
            if expr[2] in ['+', '-']:
                need_bracket = True

        del lst[item]
        if not need_bracket:
            expr = expr[1:-1]
        for tok in reversed(expr):
            lst.insert(item, tok)
        return lst

    def generate(self, num_operators: int) -> ArithmeticInstance:
        """num_operators controls expression depth == the MVP's 'scale-up' perturbation knob."""
        lst = [str(self.rng.choice(self.nums))]
        final_answer = int(lst[0])
        history = [lst[:]]
        for _ in range(num_operators):
            lst = self._substitute_once(lst)
            history.append(lst[:])
        expression = ''.join(history[-1])
        # CoT trace goes from full expression down to the final number,
        # i.e. reverse of construction history.
        cot_steps = [''.join(h) for h in reversed(history)]
        return ArithmeticInstance(
            expression=expression,
            modulus=self.modulus,
            final_answer=final_answer,
            cot_steps=cot_steps,
            num_operators=num_operators,
        )

# ---------------------------------------------------------------------------
# Tier 1b: Linear equation system solving (NC1-hard, Feng et al. Thm 3.2/3.4)
# ---------------------------------------------------------------------------

@dataclass
class LinearEquationInstance:
    equations_text: list      # human-readable equation strings, one per equation
    modulus: int
    num_variables: int
    final_answer: list        # solution vector, length num_variables, values mod modulus
    cot_steps: list            # list of human-readable Gaussian-elimination snapshot strings

class LinearEquationGenerator:
    """
    Random square linear systems over Z_p (p prime), solved via modular
    Gaussian elimination -- same construction as Feng et al.'s equation/data.py,
    but emitting human-readable equations and elimination-step snapshots
    instead of minGPT token sequences.
    """

    def __init__(self, modulus: int = 11, seed: int = 2024):
        assert self._is_prime(modulus), "modulus must be prime (required for modular division)"
        self.modulus = modulus
        self.rng = np.random.default_rng(seed)
        self._build_div_table()

    @staticmethod
    def _is_prime(n):
        if n < 2:
            return False
        for i in range(2, int(n ** 0.5) + 1):
            if n % i == 0:
                return False
        return True

    def _build_div_table(self):
        p = self.modulus
        mul = (np.arange(p).reshape(-1, 1) * np.arange(p).reshape(1, -1)) % p
        div = np.zeros((p, p), dtype=np.int32)
        for i in range(p):
            pos = np.where(mul == i)
            div[i, pos[0]] = pos[1]
        self.div = div

    def _row_to_text(self, row, num_vars, varnames):
        p = self.modulus
        terms = []
        for j in range(num_vars):
            coeff = int(row[j]) % p
            if coeff == 0:
                continue
            terms.append(f"{coeff}*{varnames[j]}")
        lhs = " + ".join(terms) if terms else "0"
        return f"{lhs} = {int(row[num_vars]) % p}"

    def _snapshot_text(self, matrix, num_vars, varnames):
        return "; ".join(self._row_to_text(matrix[i], num_vars, varnames) for i in range(matrix.shape[0]))

    def generate(self, num_variables: int) -> LinearEquationInstance:
        """num_variables controls system size == this tier's scale-up perturbation knob."""
        p = self.modulus
        varnames = "wxyz abcdefghijklmnopqrstuv"[:num_variables] if num_variables <= 4 else \
            [f"x{i}" for i in range(num_variables)]
        if isinstance(varnames, str):
            varnames = list(varnames.replace(" ", ""))

        while True:
            matrix = self.rng.integers(0, p, size=(num_variables, num_variables + 1)).astype(np.int64)
            history = [matrix.copy()]
            ok = True
            for j in range(num_variables):
                nonzero = np.where(matrix[j:, j] != 0)[0]
                if len(nonzero) == 0:
                    ok = False
                    break
                pivot = nonzero[0] + j
                if pivot != j:
                    matrix[[pivot, j]] = matrix[[j, pivot]]
                pivot_val = matrix[j, j]
                if pivot_val != 1:
                    for k in range(num_variables + 1):
                        matrix[j, k] = self.div[matrix[j, k], pivot_val]
                for k in range(num_variables):
                    if k == j:
                        continue
                    if matrix[k, j] != 0:
                        matrix[k] = (matrix[k] - matrix[k, j] * matrix[j]) % p
                history.append(matrix.copy())
            if ok:
                break

        equations_text = [self._row_to_text(history[0][i], num_variables, varnames) for i in range(num_variables)]
        cot_steps = [self._snapshot_text(h, num_variables, varnames) for h in history]
        final_answer = [int(matrix[i, -1]) % p for i in range(num_variables)]

        return LinearEquationInstance(
            equations_text=equations_text,
            modulus=p,
            num_variables=num_variables,
            final_answer=final_answer,
            cot_steps=cot_steps,
        )

# ---------------------------------------------------------------------------
# Tier 2: Longest Increasing Subsequence (general-DP per Feng et al. Thm 4.7)
# ---------------------------------------------------------------------------

@dataclass
class LISInstance:
    sequence: list            # list[int]
    dp_table: list            # dp[i] = length of LIS ending at index i
    final_answer: int         # max(dp_table)
    length: int

class LISGenerator:
    def __init__(self, number_range: int = 150, seed: int = 2024):
        self.number_range = number_range
        self.rng = np.random.default_rng(seed)

    def generate(self, length: int) -> LISInstance:
        """length == sequence length == the MVP's 'scale-up' perturbation knob."""
        seq = self.rng.integers(0, self.number_range, size=length).tolist()
        dp = [1] * length
        for i in range(length):
            for j in range(i):
                if seq[i] > seq[j]:
                    dp[i] = max(dp[i], dp[j] + 1)
        return LISInstance(
            sequence=seq,
            dp_table=dp,
            final_answer=max(dp),
            length=length,
        )

# ---------------------------------------------------------------------------
# Tier 2b: Edit distance (general-DP per Feng et al. Thm 4.7, same tier as LIS)
# ---------------------------------------------------------------------------

@dataclass
class EditDistanceInstance:
    str1: str
    str2: str
    dp_table: list            # dp[i][j] = edit distance between str1[:i] and str2[:j]
    final_answer: int         # dp[-1][-1]
    length: int                # combined length control parameter (perturbation knob)

class EditDistanceGenerator:
    """
    Random pairs of strings over a small alphabet, scored by the classic
    insert/delete/substitute edit-distance DP recurrence -- same DP-general
    complexity tier as LIS per Feng et al.'s Thm 4.7, following the string
    construction in CoT_benchmark/ED/data.py but emitting plain strings and a
    readable DP-table trace instead of minGPT token sequences.
    """

    def __init__(self, alphabet_size: int = 8, seed: int = 2024):
        self.alphabet = "abcdefghijklmnopqrstuvwxyz"[:alphabet_size]
        self.rng = np.random.default_rng(seed)

    def _random_string(self, length: int) -> str:
        idx = self.rng.integers(0, len(self.alphabet), size=length)
        return "".join(self.alphabet[i] for i in idx)

    def generate(self, length: int) -> EditDistanceInstance:
        """length == (approximate) length of each string == this tier's scale-up perturbation knob."""
        str1 = self._random_string(length)
        # str2 is str1 with a few random edits, matching the original repo's
        # "similar but not identical" construction, keeping instances solvable
        # with a genuinely nontrivial (nonzero) edit distance most of the time.
        str2_chars = list(str1)
        n_edits = max(1, length // 4)
        for _ in range(n_edits):
            op = self.rng.integers(0, 3)
            if op == 0 and len(str2_chars) > 1:  # delete
                p = self.rng.integers(0, len(str2_chars))
                del str2_chars[p]
            elif op == 1:  # substitute
                p = self.rng.integers(0, len(str2_chars))
                str2_chars[p] = self.alphabet[self.rng.integers(0, len(self.alphabet))]
            else:  # insert
                p = self.rng.integers(0, len(str2_chars) + 1)
                str2_chars.insert(p, self.alphabet[self.rng.integers(0, len(self.alphabet))])
        str2 = "".join(str2_chars)

        n, m = len(str1), len(str2)
        dp = [[i + j if i == 0 or j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if str1[i - 1] == str2[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

        return EditDistanceInstance(
            str1=str1,
            str2=str2,
            dp_table=dp,
            final_answer=dp[n][m],
            length=length,
        )

# ---------------------------------------------------------------------------
# Tier 3: CFG membership (P-complete per Feng et al. Thm 5.x; no generator
# code exists in the original CoT_benchmark repo -- this is a from-scratch
# implementation using the CYK algorithm, the standard polynomial-time CFG
# membership decision procedure, over a random Chomsky Normal Form grammar.
# CYK is itself a canonical example of a "genuinely sequential" DP algorithm
# (each cell of the parse triangle depends on all shorter sub-spans), which is
# exactly the kind of computation Feng et al.'s theory predicts a bounded-depth
# Transformer cannot shortcut -- making this tier the most direct test of the
# paper's hypothesis at its most demanding complexity level.
# ---------------------------------------------------------------------------

@dataclass
class CFGMembershipInstance:
    grammar_rules: list       # human-readable list of production rule strings, for the prompt
    start_symbol: str          # name of the start nonterminal, for the prompt
    string: str               # the string to test for membership
    is_member: bool           # ground truth: does the grammar derive this string?
    cyk_table: list           # cyk_table[i][j] = set of nonterminals deriving string[i:i+j+1]
    length: int                # length of the test string == this tier's scale-up perturbation knob

class CFGMembershipGenerator:
    """
    Builds a small random grammar in Chomsky Normal Form (every rule is either
    A -> BC or A -> a) over a fixed nonterminal/terminal alphabet, then
    generates a test string that is either a true derivation (sampled by
    running the grammar generatively, guaranteeing membership) or a random
    string of the same length (almost always a non-member, verified by
    running CYK itself, and re-drawn if it happens to accidentally match).
    Membership is decided by CYK -- O(n^3 * |grammar|) dynamic programming
    over all substring spans, the standard P-complete-membership algorithm
    Feng et al.'s theory is about.
    """

    def __init__(self, alphabet_size: int = 4, num_nonterminals: int = 4, seed: int = 2024):
        self.terminals = "abcdefgh"[:alphabet_size]
        self.nonterminals = [f"N{i}" for i in range(num_nonterminals)]
        self.start = self.nonterminals[0]
        self.rng = random.Random(seed)
        self._build_grammar()

    def _build_grammar(self):
        # Binary rules: A -> BC, a handful per nonterminal, using only
        # nonterminals defined "later" in the list from the start symbol's
        # perspective is not required for CNF (unlike CFGs in general),
        # so any nonterminal pair is allowed, including self-recursion --
        # this keeps the grammar genuinely recursive/nontrivial to parse.
        self.binary_rules = []  # list of (A, B, C)
        for A in self.nonterminals:
            n_rules = self.rng.randint(1, 2)
            for _ in range(n_rules):
                B = self.rng.choice(self.nonterminals)
                C = self.rng.choice(self.nonterminals)
                self.binary_rules.append((A, B, C))
        # Terminal rules: every nonterminal can derive at least one terminal
        # directly (guarantees the grammar can always bottom out).
        self.terminal_rules = []  # list of (A, a)
        for A in self.nonterminals:
            n_rules = self.rng.randint(1, 2)
            chosen = self.rng.sample(self.terminals, min(n_rules, len(self.terminals)))
            for a in chosen:
                self.terminal_rules.append((A, a))

    def _rules_text(self):
        lines = []
        by_nt = {nt: [] for nt in self.nonterminals}
        for (A, B, C) in self.binary_rules:
            by_nt[A].append(f"{B} {C}")
        for (A, a) in self.terminal_rules:
            by_nt[A].append(f"'{a}'")
        for nt in self.nonterminals:
            lines.append(f"{nt} -> " + " | ".join(by_nt[nt]))
        return lines

    def _cyk(self, s: str):
        """Standard CYK table construction. Returns (table, is_member)."""
        n = len(s)
        # table[span_len-1][i] = set of nonterminals deriving s[i:i+span_len]
        table = [[set() for _ in range(n)] for _ in range(n)]
        for i, ch in enumerate(s):
            for (A, a) in self.terminal_rules:
                if a == ch:
                    table[0][i].add(A)
        for span in range(2, n + 1):  # span length
            for i in range(0, n - span + 1):
                cell = table[span - 1][i]
                for split in range(1, span):  # left part length
                    left = table[split - 1][i]
                    right = table[span - split - 1][i + split]
                    if not left or not right:
                        continue
                    for (A, B, C) in self.binary_rules:
                        if B in left and C in right:
                            cell.add(A)
        is_member = self.start in table[n - 1][0] if n > 0 else False
        return table, is_member

    def _sample_derivation(self, symbol, target_len, depth=0):
        """Generatively sample a terminal string derivable from `symbol`,
        used to construct guaranteed-member instances. Biased to prefer
        binary expansion over terminal collapse while there is still length
        budget left, specifically so the sampled string's length tracks
        `target_len` reasonably closely rather than collapsing to a short
        string immediately -- an earlier version picked uniformly between
        "expand" and "terminate" at every step, which (since terminal rules
        always exist for every nonterminal) caused near-immediate collapse
        to length ~2-3 regardless of the requested target, silently
        confounding the length-scaling perturbation axis for this family
        with the member/non-member split (non-member strings, drawn by
        direct random sampling, always hit the target length exactly).
        Falls back to terminal rules once depth or length budget is
        exhausted, to guarantee halting."""
        choices_terminal = [a for (A, a) in self.terminal_rules if A == symbol]
        choices_binary = [(B, C) for (A, B, C) in self.binary_rules if A == symbol]

        must_terminate = (depth > 20) or (target_len <= 1) or not choices_binary
        if must_terminate:
            if choices_terminal:
                return self.rng.choice(choices_terminal)
            # symbol has no terminal rule reachable within budget; back off
            # to any terminal rule in the grammar as a last resort so
            # generation always halts (grammar is small enough this is rare).
            return self.rng.choice([a for (_, a) in self.terminal_rules])

        # Prefer expanding (not terminating) while there's length budget,
        # so the derivation grows toward target_len instead of collapsing.
        B, C = self.rng.choice(choices_binary)
        # Split the remaining length budget unevenly at random (not always
        # exactly in half) so both children get a genuine chance to grow,
        # avoiding a systematic bias toward perfectly balanced trees.
        left_target = max(1, self.rng.randint(1, max(1, target_len - 1)))
        left = self._sample_derivation(B, left_target, depth + 1)
        right_target = max(1, target_len - len(left))
        right = self._sample_derivation(C, right_target, depth + 1)
        return left + right

    def generate(self, length: int, member: bool = None) -> CFGMembershipInstance:
        """
        length: approximate target string length (this tier's scale-up
        perturbation knob). member: if True, force a guaranteed-member
        string via generative sampling; if False, force a non-member via
        rejection sampling of random strings; if None (default), alternate
        so the task set is balanced (avoids a degenerate "always guess
        member" or "always guess non-member" shortcut being trivially
        correct on an unbalanced set).
        """
        if member is None:
            member = self.rng.random() < 0.5

        if member:
            s = self._sample_derivation(self.start, length)
            s = s[:max(length, 1)]  # trim toward target length if derivation overshot
            table, is_member = self._cyk(s)
            # trimming can break membership; if so, retry with the full untrimmed string
            if not is_member:
                s_full = self._sample_derivation(self.start, length)
                table, is_member = self._cyk(s_full)
                s = s_full
        else:
            for _ in range(50):
                s = "".join(self.rng.choice(self.terminals) for _ in range(max(length, 1)))
                table, is_member = self._cyk(s)
                if not is_member:
                    break
            # if 50 random draws all happened to be members (very unlikely
            # for a sparse random grammar), just accept the last one as-is
            # rather than looping forever -- the ground truth is still correct.

        return CFGMembershipInstance(
            grammar_rules=self._rules_text(),
            start_symbol=self.start,
            string=s,
            is_member=is_member,
            cyk_table=table,
            length=len(s),
        )

# ---------------------------------------------------------------------------
# Prompt formatting -- turns a generated instance into an LLM-ready prompt
# with an explicit request for step-by-step (CoT) reasoning.
# ---------------------------------------------------------------------------

def format_arithmetic_prompt(inst: ArithmeticInstance) -> str:
    return (
        f"Evaluate this arithmetic expression under modulo-{inst.modulus} arithmetic "
        f"(all intermediate results must be reduced mod {inst.modulus}, and division "
        f"means multiplication by the modular inverse):\n\n"
        f"{inst.expression}\n\n"
        f"Think step by step, showing each intermediate simplification, and then give the "
        f"final answer as a single integer between 0 and {inst.modulus - 1} on the last line "
        f"in the form 'Answer: <number>'."
    )

def format_lis_prompt(inst: LISInstance) -> str:
    return (
        f"Find the length of the Longest Increasing Subsequence (LIS) of this sequence:\n\n"
        f"{inst.sequence}\n\n"
        f"Think step by step (e.g. building a DP table where dp[i] is the LIS length ending "
        f"at index i), and then give the final answer as a single integer on the last line "
        f"in the form 'Answer: <number>'."
    )

def format_linear_equation_prompt(inst: LinearEquationInstance) -> str:
    equations = "; ".join(inst.equations_text)
    return (
        f"Solve this system of {inst.num_variables} linear equations under modulo-{inst.modulus} "
        f"arithmetic (all values and divisions are mod {inst.modulus}):\n\n"
        f"{equations}\n\n"
        f"Think step by step (e.g. using Gaussian elimination), showing each intermediate "
        f"simplified system, and then give the final answer as the solution values in order, "
        f"comma-separated, on the last line in the form 'Answer: <v1>,<v2>,...'."
    )

def format_edit_distance_prompt(inst: EditDistanceInstance) -> str:
    return (
        f"Find the edit distance (minimum number of single-character insertions, deletions, "
        f"or substitutions) between these two strings:\n\n"
        f"String 1: {inst.str1}\n"
        f"String 2: {inst.str2}\n\n"
        f"Think step by step (e.g. building a DP table where dp[i][j] is the edit distance "
        f"between the first i characters of String 1 and the first j characters of String 2), "
        f"and then give the final answer as a single integer on the last line "
        f"in the form 'Answer: <number>'."
    )

def format_cfg_membership_prompt(inst: CFGMembershipInstance) -> str:
    rules = "\n".join(inst.grammar_rules)
    return (
        f"Consider this context-free grammar in Chomsky Normal Form, where each rule is either "
        f"a nonterminal expanding to two nonterminals, or a nonterminal expanding to a single "
        f"terminal symbol (in quotes). The start symbol is {inst.start_symbol}.\n\n"
        f"Grammar rules:\n{rules}\n\n"
        f"Does this grammar generate the following string: \"{inst.string}\"?\n\n"
        f"Think step by step (e.g. using the CYK algorithm: build a table where each entry "
        f"records which nonterminals can generate each substring, working from the shortest "
        f"substrings up to the full string), and then give the final answer as a single line "
        f"at the end in the form 'Answer: 1' (if the grammar generates the string) or "
        f"'Answer: 0' (if it does not)."
    )

if __name__ == "__main__":
    ag = ArithmeticGenerator(modulus=11)
    a = ag.generate(num_operators=4)
    print("=== Arithmetic instance ===")
    print("Expression:", a.expression)
    print("Answer:", a.final_answer)
    print("CoT steps:", a.cot_steps)
    print()
    print(format_arithmetic_prompt(a))
    print()

    lg = LISGenerator(number_range=150)
    l = lg.generate(length=20)
    print("=== LIS instance ===")
    print("Sequence:", l.sequence)
    print("Answer:", l.final_answer)
    print()
    print(format_lis_prompt(l))
    print()

    eg = LinearEquationGenerator(modulus=11)
    e = eg.generate(num_variables=3)
    print("=== Linear equation instance ===")
    print("Equations:", e.equations_text)
    print("Answer:", e.final_answer)
    print()
    print(format_linear_equation_prompt(e))
    print()

    edg = EditDistanceGenerator(alphabet_size=8)
    ed = edg.generate(length=12)
    print("=== Edit distance instance ===")
    print("String 1:", ed.str1)
    print("String 2:", ed.str2)
    print("Answer:", ed.final_answer)
    print()
    print(format_edit_distance_prompt(ed))