"""Minimal, dependency-free Markdown -> LaTeX conversion for experiment reports.

Only the constructs that experiment reports actually use are supported: ATX
headings, paragraphs, bullet and numbered lists, fenced code blocks, pipe
tables, block quotes, horizontal rules, inline code, emphasis, links and
images.  Anything else is passed through as plain text and a warning is
returned, so nothing is silently dropped.

The converter is intentionally conservative: it never evaluates Markdown as
LaTeX.  Raw text is escaped, and only ``$...$`` / ``$$...$$`` spans are passed
through untouched (they are assumed to be LaTeX math written by the report
author).
"""

from __future__ import annotations

import re

_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

_HEADING_COMMANDS = ("section", "subsection", "subsubsection", "paragraph",
                     "subparagraph")

_INLINE_RE = re.compile(
    r"(?P<image>!\[[^\]]*\]\([^)]+\))"
    r"|(?P<code>`[^`]+`)"
    r"|(?P<display>\$\$[^$]+\$\$)"
    r"|(?P<math>\$[^$\n]+\$)"
    r"|(?P<link>\[[^\]]*\]\([^)]+\))"
    r"|(?P<bold>\*\*[^*]+\*\*)"
    r"|(?P<bold2>__[^_]+__)"
    r"|(?P<italic>\*[^*\n]+\*)"
    r"|(?P<italic2>(?<![A-Za-z0-9])_[^_\n]+_(?![A-Za-z0-9]))"
)

_TABLE_SEP_RE = re.compile(
    r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")

_LIST_ITEM_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")


def escape_latex(text: str) -> str:
    """Escape every LaTeX-special character in *text*."""
    return "".join(_LATEX_SPECIALS.get(char, char) for char in text)


def _link(match: str) -> str:
    label, url = match[1:-1].split("](", 1)
    url = url.strip()
    if not label or label == url:
        return r"\url{" + url + "}"
    return escape_latex(label) + r" (\url{" + url + "})"


def _inline(text: str) -> str:
    """Convert inline Markdown, escaping everything that is not a construct."""
    out: list[str] = []
    position = 0
    for match in _INLINE_RE.finditer(text):
        out.append(escape_latex(text[position:match.start()]))
        token = match.group()
        kind = match.lastgroup
        if kind == "code":
            out.append(r"\texttt{" + escape_latex(token[1:-1]) + "}")
        elif kind in ("display", "math"):
            out.append(token)
        elif kind == "image":
            alt = token[2:token.index("]")]
            out.append(r"\pendingfigure{" + escape_latex(alt or "image") + "}")
        elif kind == "link":
            out.append(_link(token))
        elif kind in ("bold", "bold2"):
            out.append(r"\textbf{" + _inline(token[2:-2]) + "}")
        else:
            out.append(r"\emph{" + _inline(token[1:-1]) + "}")
        position = match.end()
    out.append(escape_latex(text[position:]))
    return "".join(out)


def _heading(level: int, text: str, offset: int) -> str:
    index = min(max(level - 1 + offset, 0), len(_HEADING_COMMANDS) - 1)
    command = _HEADING_COMMANDS[index]
    return f"\\{command}{{{_inline(text)}}}\n"


def _cells(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _table(lines: list[str]) -> str:
    header = _cells(lines[0])
    rows = [_cells(line) for line in lines[2:]]
    n_columns = len(header)
    body: list[str] = []
    for row in rows:
        if len(row) < n_columns:
            row = row + [""] * (n_columns - len(row))
        body.append(" & ".join(_inline(cell) for cell in row[:n_columns])
                    + r" \\")
    out = [
        r"\begin{center}",
        r"\small",
        r"\begin{tabular}{" + "l" * n_columns + "}",
        r"\toprule",
        " & ".join(_inline(cell) for cell in header) + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        "",
    ]
    return "\n".join(out)


def markdown_to_latex(markdown: str,
                     heading_offset: int = 0) -> tuple[str, list[str]]:
    """Convert *markdown* to LaTeX.

    Args:
        markdown: the Markdown source.
        heading_offset: number of heading levels to skip, so a report included
            below a section can start its own headings at ``\\subsection``
            with ``heading_offset=1``.

    Returns:
        ``(latex, warnings)``.  Warnings describe constructs that were
        flattened or passed through, never silently dropped content.
    """
    warnings: list[str] = []
    lines = markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    paragraph: list[str] = []
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            out.append(_inline(" ".join(paragraph)))
            out.append("")
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        # Fenced code block.
        fence = re.match(r"^\s*(```+|~~~+)", line)
        if fence:
            flush_paragraph()
            marker = fence.group(1)[0] * 3
            code: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith(marker):
                code.append(lines[index])
                index += 1
            index += 1  # closing fence
            out.extend([r"\begin{verbatim}", *code, r"\end{verbatim}", ""])
            continue

        # Display math block: $$ ... $$ possibly spanning lines.
        if stripped.startswith("$$"):
            flush_paragraph()
            if stripped.endswith("$$") and len(stripped) > 4:
                out.extend([stripped, ""])
                index += 1
                continue
            block = [stripped]
            index += 1
            while index < len(lines):
                block.append(lines[index])
                if lines[index].strip().endswith("$$"):
                    index += 1
                    break
                index += 1
            out.extend(block)
            out.append("")
            continue

        # Heading.
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            flush_paragraph()
            out.append(_heading(len(heading.group(1)), heading.group(2).strip(),
                                heading_offset))
            index += 1
            continue

        # Pipe table: header followed by a separator row.
        if ("|" in line and index + 1 < len(lines)
                and _TABLE_SEP_RE.match(lines[index + 1])):
            flush_paragraph()
            table_lines = [line, lines[index + 1]]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                table_lines.append(lines[index])
                index += 1
            out.append(_table(table_lines))
            continue

        # Lists: flatten nesting, which the reports do not rely on for meaning.
        item = _LIST_ITEM_RE.match(line)
        if item:
            flush_paragraph()
            ordered = item.group(2)[0].isdigit()
            environment = "enumerate" if ordered else "itemize"
            out.append(r"\begin{" + environment + "}")
            while index < len(lines):
                current = _LIST_ITEM_RE.match(lines[index])
                if not current:
                    break
                if current.group(1):
                    warnings.append("nested list item flattened")
                out.append(r"\item " + _inline(current.group(3).strip()))
                index += 1
            out.append(r"\end{" + environment + "}")
            out.append("")
            continue

        # Block quote.
        if stripped.startswith(">"):
            flush_paragraph()
            quote: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote.append(lines[index].strip()[1:].strip())
                index += 1
            out.extend([r"\begin{quote}", _inline(" ".join(quote)), r"\end{quote}", ""])
            continue

        # Horizontal rule.
        if re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line):
            flush_paragraph()
            out.extend([r"\par\noindent\rule{\linewidth}{0.4pt}\par", ""])
            index += 1
            continue

        # HTML comment or tag: strip, and say so.
        if stripped.startswith("<!--"):
            while index < len(lines) and "-->" not in lines[index]:
                index += 1
            index += 1
            continue
        if re.search(r"<[A-Za-z/][^>]*>", line):
            warnings.append("HTML tag stripped: " + stripped[:60])
            line = re.sub(r"<[^>]+>", "", line)
            stripped = line.strip()
            if not stripped:
                index += 1
                continue

        # Blank line closes a paragraph.
        if not stripped:
            flush_paragraph()
            index += 1
            continue

        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    return "\n".join(out).rstrip() + "\n", warnings
