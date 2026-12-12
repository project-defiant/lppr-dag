#!/usr/bin/env python3
"""Static checks for the LaTeX sources, for machines without TeX Live.

TeX Live is the only real compiler, but a compile-free checkout can still
catch the errors that matter in a scaffold: unbalanced braces, mismatched
environments, missing ``\\input`` and ``\\includegraphics`` files, citation
keys absent from ``references.bib`` and undefined ``\\ref`` targets.

The parser understands comments (``%`` to end of line), escaped characters
(``\\%``, ``\\{``, ...) and verbatim environments, so it does not trip over
code samples.

Usage::

    python3 manuscript/scripts/check_latex.py [--root manuscript]

Exit status 1 when an error is found, 0 otherwise.  Unused bibliography
entries are warnings, not errors.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOTS = ("manuscript.tex", "supplementary.tex")
VERBATIM_ENVIRONMENTS = ("verbatim", "verbatim*", "lstlisting")
GRAPHICS_EXTENSIONS = ("", ".pdf", ".png", ".jpg", ".jpeg")

ENVIRONMENT_RE = re.compile(r"\\(begin|end)\{([^}]+)\}")
INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
CITATION_RE = re.compile(r"\\(?:no)?cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
REFERENCE_RE = re.compile(r"\\(?:ref|eqref|autoref|pageref|nameref)\{([^}]+)\}")
HYPERREF_RE = re.compile(r"\\hyperref\[([^\]]+)\]")
BIB_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")


class Source:
    """One .tex file with line-aware diagnostics."""

    def __init__(self, path: Path, root: Path):
        self.path = path
        self.root = root
        self.lines = path.read_text(encoding="utf-8").splitlines()

    def report(self, errors: list[str], warnings: list[str], line: int,
               message: str, warning: bool = False) -> None:
        text = f"{self.path.relative_to(self.root)}:{line}: {message}"
        (warnings if warning else errors).append(text)


def strip_comment(line: str) -> str:
    """Remove an unescaped ``%`` comment from one line."""
    position = 0
    while True:
        index = line.find("%", position)
        if index == -1:
            return line
        backslashes = 0
        cursor = index - 1
        while cursor >= 0 and line[cursor] == "\\":
            backslashes += 1
            cursor -= 1
        if backslashes % 2 == 0:
            return line[:index]
        position = index + 1


def check_file(path: Path, root: Path, errors: list[str], warnings: list[str],
               labels: dict[str, str], references: list[tuple[str, str, int]],
               citations: list[tuple[str, str, int]],
               visited: set[Path]) -> None:
    if path in visited or not path.is_file():
        return
    visited.add(path)
    source = Source(path, root)

    brace_depth = 0
    environments: list[tuple[str, int]] = []
    in_verbatim: str | None = None

    for number, raw in enumerate(source.lines, start=1):
        line = strip_comment(raw)

        if in_verbatim:
            if f"\\end{{{in_verbatim}}}" in line:
                in_verbatim = None
                # The matching \begin was pushed before verbatim mode was
                # entered; pop it so it is not reported as never closed.
                if environments and environments[-1][0] in VERBATIM_ENVIRONMENTS:
                    environments.pop()
            continue

        for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            kind, name = match.group(1), match.group(2)
            if kind == "begin":
                environments.append((name, number))
                if name in VERBATIM_ENVIRONMENTS:
                    in_verbatim = name
            else:
                if not environments or environments[-1][0] != name:
                    opened = environments[-1][0] if environments else "nothing"
                    source.report(errors, warnings, number,
                                  f"\\end{{{name}}} does not match the open "
                                  f"environment ({opened})")
                    if environments:
                        environments.pop()
                else:
                    environments.pop()

        for match in INPUT_RE.finditer(line):
            target = match.group(1)
            candidate = root / target
            if candidate.suffix != ".tex":
                candidate = candidate.with_suffix(".tex")
            if not candidate.is_file():
                source.report(errors, warnings, number,
                              f"\\input{{{target}}} does not resolve to a file")
            else:
                check_file(candidate, root, errors, warnings, labels,
                           references, citations, visited)

        for match in GRAPHICS_RE.finditer(line):
            target = match.group(1)
            if not any((root / (target + extension)).is_file()
                       for extension in GRAPHICS_EXTENSIONS):
                source.report(errors, warnings, number,
                              f"\\includegraphics{{{target}}} does not resolve to a file")

        for match in CITATION_RE.finditer(line):
            for key in match.group(1).split(","):
                key = key.strip()
                if key and key != "*":
                    citations.append((key, str(source.path), number))

        for match in LABEL_RE.finditer(line):
            name = match.group(1)
            if name in labels:
                source.report(errors, warnings, number,
                              f"duplicate label {name!r} "
                              f"(first at {labels[name]})", warning=True)
            labels[name] = f"{source.path}:{number}"

        for match in REFERENCE_RE.finditer(line):
            references.append((match.group(1), str(source.path), number))
        for match in HYPERREF_RE.finditer(line):
            references.append((match.group(1), str(source.path), number))

        # Brace balance after removing escaped braces.
        index = 0
        while index < len(line):
            char = line[index]
            if char == "\\":
                index += 2
                continue
            if char == "{":
                brace_depth += 1
            elif char == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    source.report(errors, warnings, number,
                                  "unbalanced closing brace")
                    brace_depth = 0
            index += 1

    if in_verbatim:
        source.report(errors, warnings, len(source.lines),
                      f"unclosed {in_verbatim} environment")
    if brace_depth:
        source.report(errors, warnings, len(source.lines),
                      f"{brace_depth} unclosed opening brace(s)")
    for name, number in environments:
        source.report(errors, warnings, number,
                      f"\\begin{{{name}}} is never closed")


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=default_root,
                        help="manuscript directory (default: %(default)s)")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    errors: list[str] = []
    warnings: list[str] = []
    labels: dict[str, str] = {}
    references: list[tuple[str, str, int]] = []
    citations: list[tuple[str, str, int]] = []
    visited: set[Path] = set()

    for name in ROOTS:
        path = root / name
        if not path.is_file():
            errors.append(f"{name}: missing root document")
            continue
        check_file(path, root, errors, warnings, labels, references,
                   citations, visited)

    for name, source, line in references:
        if name not in labels:
            errors.append(f"{source}:{line}: reference {name!r} has no \\label")

    bibliography = root / "references.bib"
    bibliography_keys: set[str] = set()
    if bibliography.is_file():
        for match in BIB_ENTRY_RE.finditer(bibliography.read_text(encoding="utf-8")):
            if match.group(1).lower() not in ("comment", "string", "preamble"):
                bibliography_keys.add(match.group(2))
    else:
        errors.append("references.bib: missing")

    cited: set[str] = set()
    for key, source, line in citations:
        cited.add(key)
        if key not in bibliography_keys:
            errors.append(f"{source}:{line}: citation {key!r} is not in references.bib")
    for key in sorted(bibliography_keys - cited):
        warnings.append(f"references.bib: entry {key!r} is never cited")

    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"error: {error}")
    print(f"checked {len(visited)} file(s): {len(errors)} error(s), "
          f"{len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
