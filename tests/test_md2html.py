"""tests/test_md2html.py — md_to_html / write_md_and_html 单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis_v2.core.md2html import md_to_html, write_md_and_html


def test_title_from_h1() -> None:
    html_str = md_to_html("# My Report\nbody")
    assert "<title>My Report</title>" in html_str
    assert "<h1>My Report</h1>" in html_str


def test_title_fallback_when_no_h1() -> None:
    html_str = md_to_html("just a paragraph")
    assert "<title>Report</title>" in html_str


def test_title_explicit() -> None:
    html_str = md_to_html("# X", title="Custom")
    assert "<title>Custom</title>" in html_str


def test_chinese_does_not_garble() -> None:
    html_str = md_to_html("# 测试报告\n生成时间：2026-04-28")
    assert "测试报告" in html_str
    assert '<meta charset="utf-8">' in html_str


def test_emoji_preserved() -> None:
    html_str = md_to_html(
        "# 测试\n| 维度 | FDR显著 |\n|------|:------:|\n| A | ✅ |\n| B | ❌ |"
    )
    assert "✅" in html_str
    assert "❌" in html_str


def test_table_alignment_parsed() -> None:
    md = (
        "| 名称 | 数值 | 备注 |\n"
        "|------|:----:|-----:|\n"
        "| alpha | 0.05 | long |\n"
        "| beta | 0.10 | short |\n"
    )
    html_str = md_to_html(md)
    assert "<table>" in html_str
    assert "<thead>" in html_str
    assert "text-align:center" in html_str
    assert "text-align:right" in html_str
    assert "text-align:left" in html_str
    assert "<th" in html_str and "<td" in html_str
    assert "alpha" in html_str


def test_table_minimal_two_rows() -> None:
    """GitHub 风格表格：仅 header+分隔行（无数据行）也应当渲染。"""
    md = "| h1 | h2 |\n|----|----|\n"
    html_str = md_to_html(md)
    assert "<table>" in html_str
    assert "<thead><tr>" in html_str
    assert "h1" in html_str and "h2" in html_str


def test_codeblock_rendered() -> None:
    md = "```python\nprint('hi')\n```\n"
    html_str = md_to_html(md)
    assert "<pre>" in html_str and "<code" in html_str
    assert 'class="language-python"' in html_str
    assert "print(&#x27;hi&#x27;)" in html_str or "print('hi')" in html_str


def test_inline_code() -> None:
    html_str = md_to_html("Use `pip install` to install.")
    assert "<code>pip install</code>" in html_str


def test_bold_and_italic() -> None:
    html_str = md_to_html("**bold** and *italic*")
    assert "<strong>bold</strong>" in html_str
    assert "<em>italic</em>" in html_str


def test_link() -> None:
    html_str = md_to_html("[Google](https://google.com)")
    assert '<a href="https://google.com">Google</a>' in html_str


def test_blockquote() -> None:
    html_str = md_to_html("> 生成时间: 2026-04-28\n> 命令: backtest")
    assert "<blockquote>" in html_str
    assert "生成时间" in html_str and "backtest" in html_str


def test_unordered_list() -> None:
    html_str = md_to_html("- one\n- two\n- three")
    assert "<ul>" in html_str and "</ul>" in html_str
    assert "<li>one</li>" in html_str
    assert "<li>two</li>" in html_str


def test_ordered_list() -> None:
    html_str = md_to_html("1. first\n2. second")
    assert "<ol>" in html_str and "</ol>" in html_str
    assert "<li>first</li>" in html_str


def test_horizontal_rule() -> None:
    html_str = md_to_html("above\n\n---\n\nbelow")
    assert "<hr>" in html_str


def test_html_escape_in_text() -> None:
    html_str = md_to_html("safe <script>alert(1)</script> done")
    # Source < > must be HTML-escaped to < >, browser does not execute <script>
    assert "<script>alert" not in html_str
    assert "&lt;script&gt;alert" in html_str
    assert "&lt;/script&gt;" in html_str


def test_h2_and_h3() -> None:
    md = "## Section2\n### Sub3\n"
    html_str = md_to_html(md)
    assert "<h2>Section2</h2>" in html_str
    assert "<h3>Sub3</h3>" in html_str


def test_paragraph_with_break() -> None:
    """段落内部不加 <br>；只需 <p> 包住即可。"""
    md = "first line\nsecond line\n"
    html_str = md_to_html(md)
    assert "<p>" in html_str
    assert "first line" in html_str
    assert "second line" in html_str


# --- write_md_and_html ---


def test_write_md_and_html_writes_both_files(tmp_path: Path) -> None:
    path_md = tmp_path / "report.md"
    path_html = write_md_and_html(path_md, "# Title\nbody", title="Title")
    assert path_md.exists()
    assert path_html.exists()
    assert path_html.suffix == ".html"
    assert path_html.name == "report.html"
    assert path_html.parent == path_md.parent


def test_write_md_and_html_ensures_trailing_newline(tmp_path: Path) -> None:
    path_md = tmp_path / "x.md"
    write_md_and_html(path_md, "# Hello")
    content = path_md.read_text(encoding="utf-8")
    assert content.endswith("\n")


def test_write_md_and_html_includes_md_link_with_real_filename(tmp_path: Path) -> None:
    path_md = tmp_path / "weekly_report.md"
    path_html = write_md_and_html(path_md, "# Weekly")
    html_str = path_html.read_text(encoding="utf-8")
    # 链接指向真实同伴名（不是硬编码 report.md）
    assert 'href="./weekly_report.md"' in html_str
    assert "查看 Markdown 源" in html_str


def test_write_md_and_html_creates_parent_dir(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "c"
    path_md = nested / "x.md"
    path_html = write_md_and_html(path_md, "# X")
    assert path_md.exists()
    assert path_html.exists()


def test_write_md_and_html_title_from_md_h1(tmp_path: Path) -> None:
    path_md = tmp_path / "r.md"
    path_html = write_md_and_html(path_md, "# 大盘报告")
    html_str = path_html.read_text(encoding="utf-8")
    assert "<title>大盘报告</title>" in html_str


def test_write_md_and_html_returns_html_path(tmp_path: Path) -> None:
    path_md = tmp_path / "r.md"
    returned = write_md_and_html(path_md, "# X")
    assert isinstance(returned, Path)
    assert returned == path_md.with_suffix(".html")


def test_write_md_and_html_handles_empty_md(tmp_path: Path) -> None:
    path_md = tmp_path / "empty.md"
    path_html = write_md_and_html(path_md, "")
    assert path_md.exists()
    assert path_html.exists()
    html_str = path_html.read_text(encoding="utf-8")
    assert "<title>Report</title>" in html_str  # fallback


def test_md_to_html_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        md_to_html(b"bytes")  # type: ignore[arg-type]


def test_write_md_and_html_rejects_non_path() -> None:
    with pytest.raises(TypeError):
        write_md_and_html("not/a/path", "x")  # type: ignore[arg-type]
