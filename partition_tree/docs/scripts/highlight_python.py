"""Apply Pygments to Python blocks while keeping Quarto's HTML scaffolding."""

import os
import re
from html.parser import HTMLParser
from pathlib import Path

from pygments import format as format_tokens
from pygments import lex
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pygments.token import Name


class CodeText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def highlight_block(match):
    parser = CodeText()
    parser.feed(match[2])
    source = "".join(parser.parts)
    tokens = list(lex(source, PythonLexer(ensurenl=False)))
    following = ""
    for index in range(len(tokens) - 1, -1, -1):
        kind, value = tokens[index]
        if kind == Name and following == "(":
            tokens[index] = (Name.Function, value)
        if value.strip():
            following = value
    highlighted = format_tokens(tokens, HtmlFormatter(nowrap=True, classprefix="pt-"))
    line_ids = re.findall(r'<span id="([^"]+)">', match[2])
    lines = highlighted.rstrip("\n").split("\n")
    if line_ids:
        if len(line_ids) != len(lines):
            raise ValueError("Highlighted Python line count differs from Quarto's source")
        lines = [
            f'<span id="{line_id}"><a href="#{line_id}" aria-hidden="true" '
            f'tabindex="-1"></a>{line}</span>'
            for line_id, line in zip(line_ids, lines)
        ]
    return match[1] + "\n".join(lines) + match[3]


def highlight_page(html):
    return re.sub(
        r'(<code class="sourceCode python">)(.*?)(</code>)',
        highlight_block,
        html,
        flags=re.DOTALL,
    )


if __name__ == "__main__":
    for output in os.environ["QUARTO_PROJECT_OUTPUT_FILES"].splitlines():
        path = Path(output)
        if path.suffix == ".html":
            html = path.read_text(encoding="utf-8")
            highlighted = highlight_page(html)
            if highlighted != html:
                path.write_text(highlighted, encoding="utf-8")
