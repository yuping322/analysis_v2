"""Markdown -> HTML 渲染（标准库实现，零外部依赖）。

提供给框架内所有写 ``report.md`` 的位置使用：在写 md 的同时镜像一份
``.html`` 到同目录同名文件，便于人工浏览。HTML 内嵌 GitHub 浅色 CSS，
顶部加一行 ``<a href="./{md_filename}">查看 Markdown 源</a>`` 互链。

支持的 Markdown 子集（够框架报告使用，不追求完整兼容）：

- 标题 ``# .. ######``
- 段落 / 强制换行
- 表格 ``| a | b |`` + 对齐分隔行 ``|:--:|--|--:|``
- 无序列表 ``- / *``
- 有序列表 ``1.``
- 代码块三反引号 ```` ```lang ````
- 行内代码 `` `code` ``
- 加粗 `` **x** `` / 斜体 `` *x* ``（斜体仅在不冲突加粗时生效）
- 链接 `` [text](url) ``
- 引用块 `` > ...``
- 水平线 ``---`` / ``***``
- 转义所有 HTML 特殊字符（防 XSS）

API:

    md_to_html(md, *, title="Report") -> str
    write_md_and_html(path_md, md, *, title=None) -> Path
"""

from __future__ import annotations

import html
import re
from pathlib import Path

__all__ = ["md_to_html", "write_md_and_html"]


_CSS = """
:root {
  --fg: #1f2328;
  --fg-muted: #59636e;
  --bg: #ffffff;
  --bg-soft: #f6f8fa;
  --border: #d0d7de;
  --border-soft: #d8dee4;
  --link: #0969da;
  --code-bg: #eff1f3;
  --table-stripe: #f6f8fa;
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
    "Hiragino Sans GB", "Microsoft YaHei", Helvetica, Arial, sans-serif;
  font-size: 15px;
  line-height: 1.6;
  color: var(--fg);
  background: var(--bg);
  margin: 0;
  padding: 32px 16px 64px;
}
.container {
  max-width: 980px;
  margin: 0 auto;
}
.md-source {
  display: block;
  font-size: 13px;
  color: var(--fg-muted);
  margin: 0 0 24px;
  padding: 8px 12px;
  background: var(--bg-soft);
  border: 1px solid var(--border-soft);
  border-radius: 6px;
}
.md-source a { color: var(--link); text-decoration: none; }
.md-source a:hover { text-decoration: underline; }
h1, h2, h3, h4, h5, h6 {
  margin: 28px 0 12px;
  font-weight: 600;
  line-height: 1.25;
  color: var(--fg);
}
h1 { font-size: 2em; padding-bottom: 0.3em; border-bottom: 1px solid var(--border); }
h2 { font-size: 1.5em; padding-bottom: 0.3em; border-bottom: 1px solid var(--border); }
h3 { font-size: 1.25em; }
h4 { font-size: 1em; }
h5 { font-size: 0.9em; color: var(--fg-muted); }
h6 { font-size: 0.85em; color: var(--fg-muted); }
p { margin: 0 0 16px; }
a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }
strong { font-weight: 600; }
em { font-style: italic; }
code {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
  font-size: 0.85em;
  background: var(--code-bg);
  padding: 0.2em 0.4em;
  border-radius: 4px;
}
pre {
  background: var(--bg-soft);
  border: 1px solid var(--border-soft);
  border-radius: 6px;
  padding: 16px;
  overflow-x: auto;
  margin: 0 0 16px;
}
pre code {
  background: transparent;
  padding: 0;
  border: 0;
  font-size: 0.85em;
  line-height: 1.45;
}
blockquote {
  margin: 0 0 16px;
  padding: 0 16px;
  color: var(--fg-muted);
  border-left: 4px solid var(--border);
}
blockquote p { margin: 0; }
ul, ol { margin: 0 0 16px; padding-left: 28px; }
li { margin: 4px 0; }
li > ul, li > ol { margin: 4px 0; }
hr {
  border: 0;
  border-top: 1px solid var(--border);
  margin: 24px 0;
}
table {
  border-collapse: collapse;
  margin: 0 0 16px;
  width: 100%;
  display: block;
  overflow-x: auto;
}
table th, table td {
  border: 1px solid var(--border);
  padding: 6px 13px;
  text-align: left;
}
table th { background: var(--bg-soft); font-weight: 600; }
table tr:nth-child(2n) { background: var(--table-stripe); }
table tr { background: var(--bg); }
"""


def _escape(text: str) -> str:
    return html.escape(text, quote=False)


def _inline(text: str) -> str:
    """行内格式：加粗 / 斜体 / 行内 code / 链接。

    输出已是 HTML 安全字符串（特殊字符已转义）。
    """
    # 1. 占位：行内 code、链接、加粗、斜体 → 先抽出并 escapse 内容
    placeholders: list[str] = []

    def stash(s: str) -> str:
        placeholders.append(s)
        return f"\x00{len(placeholders) - 1}\x00"

    # 1a. 行内代码 `...`
    text = re.sub(
        r"`([^`\n]+)`",
        lambda m: stash(f"<code>{_escape(m.group(1))}</code>"),
        text,
    )
    # 1b. 链接 [text](url)
    text = re.sub(
        r"\[([^\]\n]+)\]\(([^)\s]+)\)",
        lambda m: stash(f'<a href="{_escape(m.group(2))}">{_escape(m.group(1))}</a>'),
        text,
    )
    # 1c. 加粗 **...**
    text = re.sub(
        r"\*\*([^*\n]+)\*\*",
        lambda m: stash(f"<strong>{_escape(m.group(1))}</strong>"),
        text,
    )
    # 1d. 斜体 *...*（孤立单 * 包围）
    text = re.sub(
        r"(?<!\*)\*([^*\n]+)\*(?!\*)",
        lambda m: stash(f"<em>{_escape(m.group(1))}</em>"),
        text,
    )
    # 2. 转义剩余字符
    text = _escape(text)

    # 3. 把占位放回（占位符 \x00..N..\x00 不受 escape 影响）
    def restore(m: re.Match[str]) -> str:
        return placeholders[int(m.group(1))]

    return re.sub(r"\x00(\d+)\x00", restore, text)


def _table(rows: list[str]) -> str:
    """解析 markdown 表格（rows 不含空行）。返回 HTML <table>。"""
    if len(rows) < 2:
        return "".join(rows)
    sep = rows[1]
    if not re.fullmatch(r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*", sep):
        return "".join(rows)
    aligns = []
    for c in re.findall(r":?-{2,}:?", sep):
        left = c.startswith(":")
        right = c.endswith(":")
        if left and right:
            aligns.append("text-align:center")
        elif right:
            aligns.append("text-align:right")
        elif left:
            aligns.append("text-align:left")
        else:
            aligns.append("text-align:left")

    def cells(line: str) -> list[str]:
        s = line.strip()
        s = s.removeprefix("|")
        s = s.removesuffix("|")
        return [c.strip() for c in s.split("|")]

    head = cells(rows[0])
    out = ["<table>"]
    out.append("<thead><tr>")
    for idx, h in enumerate(head):
        align = aligns[idx] if idx < len(aligns) else "text-align:left"
        out.append(f'<th style="{align}">{_inline(h)}</th>')
    out.append("</tr></thead>")
    out.append("<tbody>")
    for r in rows[2:]:
        cell_list = cells(r)
        out.append("<tr>")
        for idx, c in enumerate(cell_list):
            align = aligns[idx] if idx < len(aligns) else "text-align:left"
            out.append(f'<td style="{align}">{_inline(c)}</td>')
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def md_to_html(md: str, *, title: str | None = None) -> str:
    """把 markdown 文本渲染为独立 HTML 文档字符串。

    Args:
        md: markdown 源字符串。
        title: HTML 文档标题。None 时尝试从源首行 ``# ...`` 提取；找不到回退 ``Report``。
    """
    if not isinstance(md, str):
        raise TypeError(f"md must be str, got {type(md).__name__}")

    # 提取标题
    html_title = title
    if html_title is None:
        m = re.search(r"^\s*#\s+(.+?)\s*$", md, re.MULTILINE)
        html_title = m.group(1) if m else "Report"
    safe_title = _escape(html_title)

    # 切块
    src_lines = md.split("\n")
    out_parts: list[str] = []
    i = 0
    n = len(src_lines)

    while i < n:
        line = src_lines[i]

        # 代码块
        if line.lstrip().startswith("```"):
            lang = line.lstrip()[3:].strip()
            code: list[str] = []
            i += 1
            while i < n and not src_lines[i].lstrip().startswith("```"):
                code.append(src_lines[i])
                i += 1
            i += 1  # 跳过结束 ```
            cls = f' class="language-{_escape(lang)}"' if lang else ""
            code_html = _escape("\n".join(code))
            out_parts.append(f"<pre><code{cls}>{code_html}</code></pre>")
            continue

        # 水平线
        if re.fullmatch(r"\s*(---|\*\*\*|___)\s*", line):
            out_parts.append("<hr>")
            i += 1
            continue

        # 标题
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if m:
            level = len(m.group(1))
            out_parts.append(f"<h{level}>{_inline(m.group(2))}</h{level}>")
            i += 1
            continue

        # 引用块
        if line.lstrip().startswith(">"):
            block: list[str] = []
            while i < n and src_lines[i].lstrip().startswith(">"):
                block.append(re.sub(r"^\s*>\s?", "", src_lines[i]))
                i += 1
            out_parts.append(
                f"<blockquote><p>{'<br>'.join(_inline(b) for b in block)}</p></blockquote>"
            )
            continue

        # 表格
        if (
            "|" in line
            and i + 1 < n
            and re.match(
                r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", src_lines[i + 1]
            )
            and line.strip().count("|") >= 1
        ):
            block = [line]
            i += 1
            block.append(src_lines[i])  # 分隔行
            i += 1
            while i < n and "|" in src_lines[i] and src_lines[i].strip():
                block.append(src_lines[i])
                i += 1
            out_parts.append(_table(block))
            continue

        # 无序列表 / 有序列表
        ul_m = re.match(r"^\s*[-*]\s+(.+?)\s*$", line)
        ol_m = re.match(r"^\s*\d+\.\s+(.+?)\s*$", line)
        if ul_m or ol_m:
            tag = "ul" if ul_m else "ol"
            items: list[str] = []
            while i < n:
                cur = src_lines[i]
                if ul_m:
                    m2 = re.match(r"^\s*[-*]\s+(.+?)\s*$", cur)
                else:
                    m2 = re.match(r"^\s*\d+\.\s+(.+?)\s*$", cur)
                if not m2:
                    break
                items.append(f"<li>{_inline(m2.group(1))}</li>")
                i += 1
            out_parts.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        # 空行
        if not line.strip():
            i += 1
            continue

        # 段落（连续非空非块行）
        para: list[str] = [line]
        i += 1
        while i < n:
            cur = src_lines[i]
            if not cur.strip():
                break
            if cur.lstrip().startswith("```"):
                break
            if re.match(r"^(#{1,6})\s+", cur):
                break
            if cur.lstrip().startswith(">"):
                break
            if re.match(r"^\s*(---|\*\*\*|___)\s*$", cur):
                break
            if re.match(r"^\s*[-*]\s+", cur) or re.match(r"^\s*\d+\.\s+", cur):
                break
            if (
                "|" in cur
                and i + 1 < n
                and re.match(
                    r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$",
                    src_lines[i + 1],
                )
            ):
                break
            para.append(cur)
            i += 1
        text_html = "<br>".join(_inline(x) for x in para)
        out_parts.append(f"<p>{text_html}</p>")

    body = "\n".join(out_parts)
    md_filename = "report.md"  # 由调用方传入正确的同伴名，这里仅占位
    return _wrap_document(safe_title, body, md_filename)


def _wrap_document(title: str, body: str, md_filename: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        f"<style>{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="container">\n'
        f'<p class="md-source"><a href="./{html.escape(md_filename)}">'
        "查看 Markdown 源</a></p>\n"
        f"{body}\n"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


def write_md_and_html(path_md: Path, md: str, *, title: str | None = None) -> Path:
    """写 md 文件 + 同时写同名 .html，返回 html 路径。

    Args:
        path_md: 目标 markdown 路径，如 ``out_dir / "report.md"``。
        md: markdown 文本。
        title: HTML 文档标题。None 自动从源首行 ``#`` 提取。

    Returns:
        同目录、同名、后缀 ``.html`` 的 Path。
    """
    if not isinstance(path_md, Path):
        raise TypeError(f"path_md must be Path, got {type(path_md).__name__}")
    path_md = Path(path_md)
    path_md.parent.mkdir(parents=True, exist_ok=True)
    # 末尾保证一个 \n，避免某些 parser 报怨
    md_text = md if md.endswith("\n") else md + "\n"
    path_md.write_text(md_text, encoding="utf-8")

    # 真实同伴名（写当前 md 的同名 .html）
    html_text = _render_with_link(md_text, title=title, md_filename=path_md.name)
    path_html = path_md.with_suffix(".html")
    path_html.write_text(html_text, encoding="utf-8")
    return path_html


def _render_with_link(md: str, *, title: str | None, md_filename: str) -> str:
    """渲染 HTML，同时把"查看 Markdown 源"链接指向真实 md_filename。"""
    if not isinstance(md, str):
        raise TypeError(f"md must be str, got {type(md).__name__}")
    html_title = title
    if html_title is None:
        m = re.search(r"^\s*#\s+(.+?)\s*$", md, re.MULTILINE)
        html_title = m.group(1) if m else "Report"
    safe_title = _escape(html_title)

    src_lines = md.split("\n")
    out_parts: list[str] = []
    i = 0
    n = len(src_lines)

    while i < n:
        line = src_lines[i]

        if line.lstrip().startswith("```"):
            lang = line.lstrip()[3:].strip()
            code: list[str] = []
            i += 1
            while i < n and not src_lines[i].lstrip().startswith("```"):
                code.append(src_lines[i])
                i += 1
            i += 1
            cls = f' class="language-{_escape(lang)}"' if lang else ""
            code_html = _escape("\n".join(code))
            out_parts.append(f"<pre><code{cls}>{code_html}</code></pre>")
            continue

        if re.fullmatch(r"\s*(---|\*\*\*|___)\s*", line):
            out_parts.append("<hr>")
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if m:
            level = len(m.group(1))
            out_parts.append(f"<h{level}>{_inline(m.group(2))}</h{level}>")
            i += 1
            continue

        if line.lstrip().startswith(">"):
            block: list[str] = []
            while i < n and src_lines[i].lstrip().startswith(">"):
                block.append(re.sub(r"^\s*>\s?", "", src_lines[i]))
                i += 1
            out_parts.append(
                f"<blockquote><p>{'<br>'.join(_inline(b) for b in block)}</p></blockquote>"
            )
            continue

        if (
            "|" in line
            and i + 1 < n
            and re.match(
                r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$",
                src_lines[i + 1],
            )
            and line.strip().count("|") >= 1
        ):
            block = [line]
            i += 1
            block.append(src_lines[i])
            i += 1
            while i < n and "|" in src_lines[i] and src_lines[i].strip():
                block.append(src_lines[i])
                i += 1
            out_parts.append(_table(block))
            continue

        ul_m = re.match(r"^\s*[-*]\s+(.+?)\s*$", line)
        ol_m = re.match(r"^\s*\d+\.\s+(.+?)\s*$", line)
        if ul_m or ol_m:
            tag = "ul" if ul_m else "ol"
            items: list[str] = []
            while i < n:
                cur = src_lines[i]
                m2 = (
                    re.match(r"^\s*[-*]\s+(.+?)\s*$", cur)
                    if ul_m
                    else re.match(r"^\s*\d+\.\s+(.+?)\s*$", cur)
                )
                if not m2:
                    break
                items.append(f"<li>{_inline(m2.group(1))}</li>")
                i += 1
            out_parts.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        if not line.strip():
            i += 1
            continue

        para: list[str] = [line]
        i += 1
        while i < n:
            cur = src_lines[i]
            if not cur.strip():
                break
            if cur.lstrip().startswith("```"):
                break
            if re.match(r"^(#{1,6})\s+", cur):
                break
            if cur.lstrip().startswith(">"):
                break
            if re.match(r"^\s*(---|\*\*\*|___)\s*$", cur):
                break
            if re.match(r"^\s*[-*]\s+", cur) or re.match(r"^\s*\d+\.\s+", cur):
                break
            if (
                "|" in cur
                and i + 1 < n
                and re.match(
                    r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$",
                    src_lines[i + 1],
                )
            ):
                break
            para.append(cur)
            i += 1
        text_html = "<br>".join(_inline(x) for x in para)
        out_parts.append(f"<p>{text_html}</p>")

    body = "\n".join(out_parts)
    return _wrap_document(safe_title, body, md_filename)
