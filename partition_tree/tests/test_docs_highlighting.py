from html import escape
from pathlib import Path
from runpy import run_path

import pytest

pytest.importorskip("pygments")
highlighter = run_path(
    str(Path(__file__).parents[1] / "docs/scripts/highlight_python.py")
)


@pytest.mark.parametrize("call", ["tree.predict(X)", "pd.DataFrame(data)", "predict (X)"])
def test_python_calls_are_highlighted(call):
    html = f'<code class="sourceCode python">{call}</code>'
    result = highlighter["highlight_page"](html)
    name = "DataFrame" if "DataFrame" in call else "predict"
    assert f'<span class="pt-nf">{name}</span>' in result


def test_python_highlighting_preserves_source_and_quarto_controls():
    source = '# tree.predict(X)\ntext = "<script>& tree.predict(X)"\ntree.predict(X)'
    lines = "\n".join(
        f'<span id="cb1-{index}">{escape(line)}</span>'
        for index, line in enumerate(source.splitlines(), 1)
    )
    prefix = '<details><summary>Example</summary><pre><code class="sourceCode python">'
    suffix = '</code></pre><button>Copy</button></details><img src="plot.svg">'
    result = highlighter["highlight_page"](prefix + lines + suffix)
    assert result.startswith(prefix)
    assert result.endswith(suffix)
    assert result.count('<span class="pt-nf">predict</span>') == 1
    assert 'id="cb1-3"' in result
    assert 'href="#cb1-3"' in result
    parser = highlighter["CodeText"]()
    parser.feed(result[len(prefix):-len(suffix)])
    assert "".join(parser.parts) == source
    assert highlighter["highlight_page"](result) == result


def test_other_languages_keep_their_highlighting():
    html = '<code class="sourceCode bash">echo hello</code>'
    assert highlighter["highlight_page"](html) == html
