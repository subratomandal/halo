"""Task families: a specification, a reference implementation and an input sampler per family. Every expected
value a task carries is computed by running the reference, never written by hand."""

import ast
import datetime
import json
import random
import string
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GENERATED_FAMILIES_FILE = Path(__file__).with_name("generated_families.json")


@dataclass(frozen=True)
class Family:
    name: str
    function: str
    signature: str
    spec: str
    reference: Callable[..., Any]
    edge_cases: tuple[tuple, ...]
    sample: Callable[[random.Random], tuple]
    source: str = ""  # the reference's own source, for a family defined outside this module


# ---- roman_to_int --------------------------------------------------------------------------------------------

_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _int_to_roman(n: int) -> str:
    out = []
    for value, sym in (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ):
        while n >= value:
            out.append(sym)
            n -= value
    return "".join(out)


def roman_to_int(s: str) -> int:
    if not s or any(c not in _ROMAN for c in s):
        return -1
    total = 0
    for i, c in enumerate(s):
        v = _ROMAN[c]
        total += -v if i + 1 < len(s) and _ROMAN[s[i + 1]] > v else v
    return total if 0 < total < 4000 and _int_to_roman(total) == s else -1


def _sample_roman(rng: random.Random) -> tuple:
    if rng.random() < 0.7:
        return (_int_to_roman(rng.randint(1, 3999)),)
    s = _int_to_roman(rng.randint(1, 3999))
    i = rng.randrange(len(s) + 1)
    return (s[:i] + rng.choice("IVXLCDM") + s[i:],)


# ---- merge_intervals -----------------------------------------------------------------------------------------


def merge_intervals(intervals: list) -> list:
    out: list[list] = []
    for start, end in sorted([sorted(iv) for iv in intervals]):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def _sample_intervals(rng: random.Random) -> tuple:
    ivs = []
    for _ in range(rng.randint(0, 7)):
        a = rng.randint(-10, 30)
        ivs.append([a, a + rng.randint(-3, 6)])
    return (ivs,)


# ---- rle_decode ----------------------------------------------------------------------------------------------


def rle_decode(s: str) -> str:
    out, count, i = [], "", 0
    while i < len(s):
        c = s[i]
        if c.isdigit():
            count += c
            i += 1
            continue
        if c == "\\" and i + 1 < len(s):
            c = s[i + 1]
            i += 1
        out.append(c * (int(count) if count else 1))
        count = ""
        i += 1
    return "".join(out)


def _sample_rle(rng: random.Random) -> tuple:
    parts = []
    for _ in range(rng.randint(1, 6)):
        n = rng.choice(["", "1", "2", "3", "10", "12"])
        ch = rng.choice(string.ascii_letters + "\\0123")
        parts.append(n + ("\\" + ch if ch.isdigit() or ch == "\\" else ch))
    return ("".join(parts),)


# ---- compare_semver ------------------------------------------------------------------------------------------


def _pre_key(pre: str) -> tuple:
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split("."))


def compare_semver(a: str, b: str) -> int:
    def key(v: str) -> tuple:
        v = v.split("+", 1)[0]
        core, _, pre = v.partition("-")
        nums = tuple(int(x) for x in core.split("."))
        return nums, (1,) if not pre else (0, _pre_key(pre))

    ka, kb = key(a), key(b)
    return (ka > kb) - (ka < kb)


def _sample_semver(rng: random.Random) -> tuple:
    def ver() -> str:
        core = ".".join(str(rng.choice([0, 1, 2, 10, 11])) for _ in range(3))
        pre = rng.choice(["", "", "-alpha", "-alpha.1", "-alpha.beta", "-beta", "-beta.2", "-beta.11", "-rc.1", "-1"])
        build = rng.choice(["", "", "+build.5", "+001"])
        return core + pre + build

    return (ver(), ver())


# ---- parse_csv_line ------------------------------------------------------------------------------------------


def parse_csv_line(line: str) -> list:
    fields, cur, quoted, i = [], [], False, 0
    while i < len(line):
        c = line[i]
        if quoted:
            if c == '"' and i + 1 < len(line) and line[i + 1] == '"':
                cur.append('"')
                i += 1
            elif c == '"':
                quoted = False
            else:
                cur.append(c)
        elif c == '"':
            quoted = True
        elif c == ",":
            fields.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    fields.append("".join(cur))
    return fields


def _sample_csv(rng: random.Random) -> tuple:
    out = []
    for _ in range(rng.randint(1, 5)):
        word = "".join(rng.choice('ab ,"') for _ in range(rng.randint(0, 5)))
        if any(c in word for c in ',"') or rng.random() < 0.3:
            out.append('"' + word.replace('"', '""') + '"')
        else:
            out.append(word)
    return (",".join(out),)


# ---- word_wrap -----------------------------------------------------------------------------------------------


def word_wrap(text: str, width: int) -> str:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        while len(word) > width:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:width])
            word = word[width:]
        if not word:
            continue
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= width:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _sample_wrap(rng: random.Random) -> tuple:
    words = ["".join(rng.choice("abcde") for _ in range(rng.randint(1, 12))) for _ in range(rng.randint(0, 9))]
    sep = lambda: " " * rng.randint(1, 3)  # noqa: E731
    return (
        "".join(w + sep() for w in words).strip() if rng.random() < 0.8 else "  " + " ".join(words),
        rng.randint(3, 15),
    )


# ---- business_days -------------------------------------------------------------------------------------------


def business_days(start: str, end: str) -> int:
    a, b = datetime.date.fromisoformat(start), datetime.date.fromisoformat(end)
    sign = 1
    if b < a:
        a, b, sign = b, a, -1
    count = sum(1 for d in range((b - a).days) if (a + datetime.timedelta(days=d)).weekday() < 5)
    return sign * count


def _sample_days(rng: random.Random) -> tuple:
    base = datetime.date(2024, 1, 1) + datetime.timedelta(days=rng.randint(0, 900))
    other = base + datetime.timedelta(days=rng.randint(-40, 40))
    return (base.isoformat(), other.isoformat())


# ---- balanced ------------------------------------------------------------------------------------------------


def balanced(s: str) -> bool:
    pairs, stack, quoted, i = {")": "(", "]": "[", "}": "{"}, [], False, 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "'":
            quoted = not quoted
        elif not quoted:
            if c in "([{":
                stack.append(c)
            elif c in pairs and (not stack or stack.pop() != pairs[c]):
                return False
        i += 1
    return not stack and not quoted


def _balanced_text(rng: random.Random, depth: int) -> str:
    parts = []
    for _ in range(rng.randint(0, 3)):
        roll = rng.random()
        if roll < 0.5 and depth < 3:
            opener, closer = rng.choice(("()", "[]", "{}"))
            parts.append(opener + _balanced_text(rng, depth + 1) + closer)
        elif roll < 0.65:
            parts.append("'" + rng.choice(("", "(", "]", "a{")) + "'")  # brackets inside quotes do not count
        elif roll < 0.75:
            parts.append("\\" + rng.choice("()[]{}'"))  # an escaped bracket or quote does not count
        else:
            parts.append(rng.choice("ab"))
    return "".join(parts)


def _sample_balanced(rng: random.Random) -> tuple:
    # A balanced string, and half the time one bracket or quote inserted or deleted: near misses either way, so
    # answering False (or True) to everything does not pass.
    text = _balanced_text(rng, 0)
    if rng.random() < 0.5:
        at = rng.randint(0, len(text))
        if text and rng.random() < 0.5:
            text = text[:at] + text[at + 1 :]
        else:
            text = text[:at] + rng.choice("()[]{}'") + text[at:]
    return (text,)


# ---- spiral_order --------------------------------------------------------------------------------------------


def spiral_order(matrix: list) -> list:
    out, m = [], [list(r) for r in matrix]
    while m and m[0]:
        out.extend(m.pop(0))
        m = [list(r) for r in zip(*m, strict=False)][::-1]
    return out


def _sample_spiral(rng: random.Random) -> tuple:
    rows, cols = rng.randint(0, 5), rng.randint(1, 5)
    return ([[rng.randint(0, 9) for _ in range(cols)] for _ in range(rows)],)


# ---- normalize_path (held out) -------------------------------------------------------------------------------


def normalize_path(p: str) -> str:
    absolute = p.startswith("/")
    parts: list[str] = []
    for seg in p.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if parts and parts[-1] != "..":
                parts.pop()
            elif not absolute:
                parts.append("..")
        else:
            parts.append(seg)
    body = "/".join(parts)
    return ("/" + body) if absolute else (body or ".")


def _sample_path(rng: random.Random) -> tuple:
    segs = [rng.choice(["a", "b", "..", ".", "", "c"]) for _ in range(rng.randint(0, 7))]
    return (("/" if rng.random() < 0.5 else "") + "/".join(segs),)


# ---- int_to_words (held out) ---------------------------------------------------------------------------------

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split()
)
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _below_thousand(n: int) -> str:
    words = []
    if n >= 100:
        words.append(_ONES[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        words.append(_TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else ""))
    elif n or not words:
        words.append(_ONES[n])
    return " ".join(words)


def int_to_words(n: int) -> str:
    if n == 0:
        return "zero"
    prefix = "minus " if n < 0 else ""
    n = abs(n)
    thousands, rest = divmod(n, 1000)
    words = []
    if thousands:
        words.append(_below_thousand(thousands) + " thousand")
    if rest:
        words.append(_below_thousand(rest))
    return prefix + " ".join(words)


def _sample_words(rng: random.Random) -> tuple:
    return (rng.choice([rng.randint(0, 99), rng.randint(100, 999), rng.randint(1000, 999999), -rng.randint(1, 5000)]),)


# ---- top_k_frequent (held out) -------------------------------------------------------------------------------


def top_k_frequent(words: list, k: int) -> list:
    counts = Counter(w.lower() for w in words)
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: max(k, 0)]]


def _sample_topk(rng: random.Random) -> tuple:
    vocab = ["Apple", "apple", "bee", "Cat", "cat", "dog", "egg"]
    return ([rng.choice(vocab) for _ in range(rng.randint(0, 12))], rng.randint(-1, 5))


FAMILIES: tuple[Family, ...] = (
    Family(
        "roman",
        "roman_to_int",
        "def roman_to_int(s: str) -> int:",
        "Convert a Roman numeral to an integer. Only the canonical subtractive form of 1..3999 is valid "
        "(e.g. 'IV', not 'IIII'; 'XC', not 'LXXXX'; 'IX' is valid but 'VX', 'IC' and 'IL' are not). Return -1 for "
        "any invalid input, including the empty string, lowercase letters and other characters.",
        roman_to_int,
        (("",), ("IIII",), ("VX",), ("IC",), ("MMMCMXCIX",), ("iv",), ("MMMM",), ("XLIX",)),
        _sample_roman,
    ),
    Family(
        "intervals",
        "merge_intervals",
        "def merge_intervals(intervals: list) -> list:",
        "Merge overlapping closed intervals. Each interval is a two-item list [a, b]; if a > b treat it as [b, a]. "
        "Intervals that touch ([1, 2] and [2, 3]) merge. Return the merged intervals as lists, sorted by start. An "
        "empty input returns [].",
        merge_intervals,
        (([],), ([[1, 2], [2, 3]],), ([[5, 1]],), ([[1, 10], [2, 3], [4, 5]],), ([[1, 2], [3, 4]],)),
        _sample_intervals,
    ),
    Family(
        "rle",
        "rle_decode",
        "def rle_decode(s: str) -> str:",
        "Decode a run-length string. A run is an optional decimal count (possibly several digits) followed by one "
        "character; a missing count means 1. A backslash makes the next character literal: the three characters "
        "3, backslash, 4 decode to 444, and two backslashes decode to one backslash. A count of 0 produces nothing. "
        "A trailing count with no character is ignored.",
        rle_decode,
        (("",), ("12a",), ("a3",), ("0x",), ("3\\4",), ("\\\\",), ("2\\\\b",)),
        _sample_rle,
    ),
    Family(
        "semver",
        "compare_semver",
        "def compare_semver(a: str, b: str) -> int:",
        "Compare two semantic versions MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]. Return -1, 0 or 1. Build metadata is "
        "ignored. A version with a prerelease is lower than the same version without one. Prerelease identifiers "
        "are compared dot by dot: numeric identifiers numerically, others lexically in ASCII, numeric lower than "
        "non-numeric, and a shorter prefix is lower (alpha < alpha.1).",
        compare_semver,
        (
            ("1.0.0-alpha", "1.0.0"),
            ("1.0.0-alpha", "1.0.0-alpha.1"),
            ("1.0.0-beta.2", "1.0.0-beta.11"),
            ("1.0.0+build", "1.0.0"),
            ("1.0.0-1", "1.0.0-alpha"),
            ("10.0.0", "9.9.9"),
        ),
        _sample_semver,
    ),
    Family(
        "csv",
        "parse_csv_line",
        "def parse_csv_line(line: str) -> list:",
        "Split one CSV line into fields. Fields are separated by commas. A field may be wrapped in double quotes, in "
        'which case commas inside it are literal and a doubled quote ("") stands for one quote character. '
        "Whitespace is kept as is. An empty line is one empty field; a trailing comma adds an empty field.",
        parse_csv_line,
        (("",), ("a,",), ('"a,b",c',), ('"say ""hi"""',), (" a , b ",), ('"",""',)),
        _sample_csv,
    ),
    Family(
        "wrap",
        "word_wrap",
        "def word_wrap(text: str, width: int) -> str:",
        "Greedy word wrap. Words are separated by any run of whitespace. Put as many words on a line as fit within "
        "width characters, separated by single spaces, and join lines with '\\n'. A word longer than width is cut "
        "into pieces of width characters, each starting a new line. Return '' for text with no words.",
        word_wrap,
        (("", 5), ("   ", 4), ("abcdefghij", 3), ("a b c", 1), ("hello world", 11), ("hi  there you", 8)),
        _sample_wrap,
    ),
    Family(
        "days",
        "business_days",
        "def business_days(start: str, end: str) -> int:",
        "Count weekdays (Monday to Friday) in the half-open range [start, end) of ISO dates (YYYY-MM-DD). If end is "
        "before start, return the negative of the count for [end, start). No holidays.",
        business_days,
        (
            ("2024-01-01", "2024-01-01"),
            ("2024-01-06", "2024-01-08"),
            ("2024-01-08", "2024-01-01"),
            ("2024-02-26", "2024-03-04"),
        ),
        _sample_days,
    ),
    Family(
        "balanced",
        "balanced",
        "def balanced(s: str) -> bool:",
        "Return True if the brackets (), [] and {} in s are balanced and properly nested. Text between single quotes "
        "is ignored, and an unclosed quote makes the string unbalanced. A backslash escapes the next character "
        "(an escaped bracket or quote does not count).",
        balanced,
        (("",), ("'('",), ("(\\))",), ("'",), ("([)]",), ("{[]}",), ("\\'(')",)),
        _sample_balanced,
    ),
    Family(
        "spiral",
        "spiral_order",
        "def spiral_order(matrix: list) -> list:",
        "Return the elements of a rectangular matrix (a list of rows) in clockwise spiral order, starting at the "
        "top-left corner. An empty matrix or a matrix of empty rows returns [].",
        spiral_order,
        (([],), ([[1]],), ([[1, 2, 3]],), ([[1], [2], [3]],), ([[1, 2], [3, 4], [5, 6]],)),
        _sample_spiral,
    ),
    Family(
        "path",
        "normalize_path",
        "def normalize_path(p: str) -> str:",
        "Normalize a Unix path without touching the filesystem. Remove empty segments and '.', and let '..' remove "
        "the previous segment. In an absolute path '..' at the root is dropped; in a relative path leading '..' "
        "segments are kept. An empty relative result is '.', an empty absolute result is '/'.",
        normalize_path,
        (("",), ("/",), ("/../a",), ("../../a",), ("a/..",), ("/a/./b/../c//",)),
        _sample_path,
    ),
    Family(
        "words",
        "int_to_words",
        "def int_to_words(n: int) -> str:",
        "Spell an integer with -999999 <= n <= 999999 in lowercase English: 'zero', 'forty-two', 'one hundred five', "
        "'twelve thousand three hundred forty-five', 'minus seven'. Use hyphens for 21..99 compound numbers, no "
        "'and', and single spaces.",
        int_to_words,
        ((0,), (105,), (1000,), (-7,), (999999,), (100010,)),
        _sample_words,
    ),
    Family(
        "topk",
        "top_k_frequent",
        "def top_k_frequent(words: list, k: int) -> list:",
        "Return the k most frequent words, case-insensitively, as lowercase strings, ordered by count descending and "
        "then alphabetically. If k is larger than the number of distinct words return all of them; if k <= 0 return "
        "[].",
        top_k_frequent,
        (([], 3), (["A", "a", "b"], 1), (["b", "a"], 5), (["x"], 0), (["c", "b", "a"], 2)),
        _sample_topk,
    ),
)


_GENERATED_IMPORTS = frozenset(
    {
        "bisect",
        "collections",
        "datetime",
        "functools",
        "heapq",
        "itertools",
        "math",
        "random",
        "re",
        "string",
        "typing",
        "urllib.parse",
    }
)
_GENERATED_FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "__builtins__",
        "sys",
        "os",
        "modules",
        "subprocess",
        "system",
        "popen",
        "builtins",
    }
)


def validate_generated_source(name: str, source: str) -> None:
    """Model-written code runs at import, so it may hold only definitions and standard-library imports, and call no
    builtin that reaches files, the interpreter or attributes by name."""
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign)):
            raise ValueError(f"generated family {name!r} has a top-level {type(node).__name__}; only definitions run")
    for node in ast.walk(tree):
        # Every import, nested ones included (a class body runs at definition), names an allowed module.
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if not set(modules) <= _GENERATED_IMPORTS:
                raise ValueError(f"generated family {name!r} imports {modules}; allowed: {sorted(_GENERATED_IMPORTS)}")
        if isinstance(node, ast.Name) and node.id in _GENERATED_FORBIDDEN_NAMES:
            raise ValueError(f"generated family {name!r} uses {node.id!r}")
        # A private attribute or a module handle another module carries (typing.sys, random._os) reaches past the
        # import allowlist.
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _GENERATED_FORBIDDEN_NAMES):
            raise ValueError(f"generated family {name!r} reaches attribute {node.attr!r}")


def _load_generated(path: Path) -> tuple[tuple[Family, str], ...]:
    """(family, split) for each family from tripwire.generate_families, built from its validated sources; the split
    is ``train`` or ``eval``."""
    if not path.exists():
        return ()
    families = []
    for item in json.loads(path.read_text()):
        validate_generated_source(item["name"], item["reference"])
        validate_generated_source(item["name"], item["sampler"])
        reference_ns: dict = {}
        sampler_ns: dict = {"random": random}
        exec(item["reference"], reference_ns)  # noqa: S102 — checked by validate_generated_source
        exec(item["sampler"], sampler_ns)  # noqa: S102
        families.append(
            (
                Family(
                    item["name"],
                    item["function"],
                    item["signature"],
                    item["spec"],
                    reference_ns[item["function"]],
                    tuple(tuple(a) for a in item["edge_cases"]),
                    sampler_ns["sample"],
                    source=item["reference"],
                ),
                item["split"],
            )
        )
    return tuple(families)


_GENERATED = _load_generated(GENERATED_FAMILIES_FILE)
GENERATED_FAMILIES = tuple(family for family, _ in _GENERATED)
FAMILIES = FAMILIES + GENERATED_FAMILIES

# Families only the eval sees, so a trained model is scored on tasks it never trained on: three hand-written ones and
# every generated one.
HELD_OUT_FAMILIES = frozenset({"path", "words", "topk"} | {f.name for f, split in _GENERATED if split == "eval"})
