#!/usr/bin/env python3
"""Check that a generated ``_mlir_ciface_main_wrapper.cpp`` passes the right
number of arguments to the model.

Counts (a) the parameters of the ``extern "C" void _mlir_ciface_main(...)``
declaration and (b) the arguments of the call, and compares both with the
number of ``@main`` arguments in the Linalg module that was compiled (plus the
leading result pointer of the ciface ABI).

Usage: check_wrapper_args.py WRAPPER.cpp LINALG.mlir
"""

import re
import sys
from pathlib import Path


def _split_top_level(text: str) -> list[str]:
    """Split on commas that are not nested in <>, () or []."""
    parts, depth, current = [], 0, []
    for char in text:
        if char in "<([":
            depth += 1
        elif char in ">)]":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _balanced(text: str, start: int) -> str:
    """Return the text inside the parentheses that open at ``text[start]``."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index]
    raise ValueError("unbalanced parentheses")


def main_argument_count(linalg: Path) -> int:
    text = linalg.read_text(errors="replace")
    match = re.search(r"(?m)^\s*func\.func\s+(?:public\s+)?@main\s*\(", text)
    if not match:
        raise ValueError(f"no func.func @main in {linalg}")
    return len(_split_top_level(_balanced(text, match.end() - 1)))


def check(wrapper: Path, linalg: Path) -> tuple[int, int, int]:
    text = wrapper.read_text(errors="replace")
    decl = re.search(r'extern "C"\s+\w+\s+_mlir_ciface_main\s*\(', text)
    call = re.search(r"(?m)^_mlir_ciface_main\s*\(", text)
    if not decl or not call:
        raise ValueError("cannot find _mlir_ciface_main declaration or call")
    declared = len(_split_top_level(_balanced(text, decl.end() - 1)))
    called = len(_split_top_level(_balanced(text, call.end() - 1)))
    expected = main_argument_count(linalg) + 1  # + leading result pointer
    return declared, called, expected


if __name__ == "__main__":
    declared, called, expected = check(Path(sys.argv[1]), Path(sys.argv[2]))
    print(
        f"[check_wrapper_args] declared={declared} called={called} "
        f"expected={expected} ({expected - 1} @main args + result ptr)"
    )
    if not declared == called == expected:
        print("[check_wrapper_args] MISMATCH", file=sys.stderr)
        sys.exit(1)
