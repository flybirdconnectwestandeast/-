# -*- coding: utf-8 -*-
"""Publication-grade Markdown -> HTML renderer for academic coursework reports.

Features:
- Booktabs three-line academic tables (三线表) with clean numeric typography
- Centered numbered display equation blocks ($$ expr || (1) $$) with serif math & sub/sup
- Orphan-heading prevention (break-after: avoid on h2/h3)
- Refined deep-navy academic color palette, abstract card, and figure containers
"""
import html
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math_fmt as mf

INLINE_CODE = re.compile(r'`([^`]+)`')
BOLD = re.compile(r'\*\*(.+?)\*\*')
LINK = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
IMG = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
NUMBERED_PARA = re.compile(r'^(?:\*\*)?(?:（\d+）|\(\d+\)|[①②③④⑤⑥⑦⑧⑨⑩]|\d+[.、])')


def format_math_html(expr: str) -> str:
    """Delegate display equation rendering to shared LaTeX-style math renderer."""
    return mf.render_math_html(expr)


def inline(text: str) -> str:
    codes, imgs = [], []

    def stash(m):
        codes.append(m.group(1))
        return '\u0000C%d\u0000' % (len(codes) - 1)

    def stash_img(m):
        imgs.append((m.group(1), m.group(2)))
        return '\u0000I%d\u0000' % (len(imgs) - 1)

    text = IMG.sub(stash_img, text)
    text = INLINE_CODE.sub(stash, text)
    text = html.escape(text, quote=False)
    text = BOLD.sub(r'<strong>\1</strong>', text)
    text = re.sub(r'(?<!\*)\*([^*\n]+)\*(?!\*)', r'<em>\1</em>', text)
    text = LINK.sub(lambda m: '<a href="%s">%s</a>' % (html.escape(m.group(2), quote=True), m.group(1)), text)
    for i, (alt, src) in enumerate(imgs):
        text = text.replace(
            '\u0000I%d\u0000' % i,
            '<figure class="fig"><img src="%s" alt="%s"/></figure>' % (html.escape(src, quote=True), alt),
        )
    for i, c in enumerate(codes):
        kind = mf.classify_token(c)
        if kind == 'math':
            repl = '<span class="math">%s</span>' % mf.render_math_html(c)
        elif kind == 'code':
            repl = '<code>%s</code>' % html.escape(c)
        else:
            repl = mf.render_prose_token(c)
        text = text.replace('\u0000C%d\u0000' % i, repl)
    return text


def split_row(line: str):
    line = line.strip()
    if line.startswith('|'):
        line = line[1:]
    if line.endswith('|'):
        line = line[:-1]
    parts, cur, i = [], '', 0
    while i < len(line):
        ch = line[i]
        if ch == '\\' and i + 1 < len(line) and line[i + 1] == '|':
            cur += '|'; i += 2; continue
        if ch == '|':
            parts.append(cur.strip()); cur = ''; i += 1; continue
        cur += ch; i += 1
    parts.append(cur.strip())
    return parts


def is_numeric_cell(raw: str) -> bool:
    clean = re.sub(r'[*` ]+', '', raw)
    return bool(re.match(r'^[+-]?\.?\d[\d.,±/%eE\-+]*$', clean))


def convert(md: str) -> str:
    lines = md.split('\n')
    out, i = [], 0
    prev_was_eq = False
    while i < len(lines):
        s = lines[i].rstrip()
        if not s.strip():
            i += 1
            continue

        # Centered display equation: $$ expr || (1) $$  or  $$ expr $$
        if s.strip().startswith('$$') and s.strip().endswith('$$') and len(s.strip()) > 4:
            inner = s.strip()[2:-2].strip()
            if '::' in inner:
                expr, eqno = inner.rsplit('::', 1)
                out.append(
                    '<div class="eq"><span class="eq-expr math">%s</span><span class="eq-no">%s</span></div>'
                    % (format_math_html(expr), html.escape(eqno.strip()))
                )
            else:
                out.append('<div class="eq"><span class="eq-expr math">%s</span></div>' % format_math_html(inner))
            prev_was_eq = True
            i += 1
            continue

        # Code block
        if s.startswith('```'):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith('```'):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append('<pre><code>%s</code></pre>' % html.escape('\n'.join(buf)))
            continue

        # Headings
        m = re.match(r'^(#{1,6})\s+(.*)$', s)
        if m:
            lvl = len(m.group(1))
            if lvl == 1:
                out.append('<div class="title-block"><h1>%s</h1><div class="title-rule"></div></div>' % inline(m.group(2)))
            else:
                out.append('<h%d>%s</h%d>' % (lvl, inline(m.group(2)), lvl))
            i += 1
            continue

        if s.strip() in ('---', '***', '___'):
            out.append('<hr/>')
            i += 1
            continue

        # Booktabs three-line table
        if s.startswith('|') and i + 1 < len(lines) and re.match(r'^\s*\|?[\s:|-]+\|', lines[i + 1]):
            header = split_row(s)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(split_row(lines[i]))
                i += 1
            ncols = len(header)
            t = ['<div class="table-wrap"><table class="booktabs cols-%d">' % ncols, '<thead><tr>']
            for idx, c in enumerate(header):
                cls = ' class="col-first"' if idx == 0 else ''
                t.append('<th%s>%s</th>' % (cls, inline(c)))
            t.append('</tr></thead><tbody>')
            for r in rows:
                tds = []
                for idx, c in enumerate(r):
                    classes = []
                    if idx == 0:
                        classes.append('col-first')
                    elif is_numeric_cell(c) or '±' in c or ('/' in c and re.search(r'\.\d{3,4}', c)):
                        classes.append('num')
                    cls_attr = (' class="%s"' % ' '.join(classes)) if classes else ''
                    tds.append('<td%s>%s</td>' % (cls_attr, inline(c)))
                t.append('<tr>' + ''.join(tds) + '</tr>')
            t.append('</tbody></table></div>')
            out.append(''.join(t))
            continue

        # Blockquote -> styled academic abstract card
        if s.startswith('>'):
            buf = []
            while i < len(lines) and lines[i].startswith('>'):
                content = lines[i].lstrip('>').lstrip()
                if content.strip():
                    buf.append('<p>%s</p>' % inline(content))
                i += 1
            out.append('<div class="abstract-card">%s</div>' % ''.join(buf))
            continue

        # Unordered list
        if re.match(r'^\s*[-*]\s+', s):
            buf = []
            while i < len(lines) and re.match(r'^\s*[-*]\s+', lines[i]):
                buf.append(re.sub(r'^\s*[-*]\s+', '', lines[i]))
                i += 1
            out.append('<ul>%s</ul>' % ''.join('<li>%s</li>' % inline(x) for x in buf))
            continue

        # Ordered list
        if re.match(r'^\s*\d+\.\s+', s):
            buf = []
            while i < len(lines) and re.match(r'^\s*\d+\.\s+', lines[i]):
                buf.append(re.sub(r'^\s*\d+\.\s+', '', lines[i]))
                i += 1
            out.append('<ol>%s</ol>' % ''.join('<li>%s</li>' % inline(x) for x in buf))
            continue

        # Standalone image line -> unwrapped figure (avoid <p><figure>)
        if IMG.fullmatch(s.strip()):
            out.append(inline(s.strip()))
            i += 1
            continue

        # Table caption convention: lines starting with **表 X**
        if re.match(r'^\*\*表\s*\d+', s.strip()):
            out.append('<p class="tbl-caption">%s</p>' % inline(s.strip()))
            prev_was_eq = False
            i += 1
            continue

        stripped = s.strip()
        if NUMBERED_PARA.match(stripped):
            out.append('<p class="numbered-p">%s</p>' % inline(s))
        elif prev_was_eq and not stripped.startswith('随后'):
            out.append('<p class="eq-cont">%s</p>' % inline(s))
        else:
            out.append('<p>%s</p>' % inline(s))
        prev_was_eq = False
        i += 1
    return '\n'.join(out)


CSS = '''
@page {
    size: A4;
    margin: 20mm 16mm 18mm 16mm;
}
* { box-sizing: border-box; }
body {
    font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
    font-size: 9.8pt;
    line-height: 1.62;
    color: #1F2937;
    margin: 0;
}

/* Title Block */
.title-block {
    text-align: center;
    margin: 0 0 12px 0;
}
h1 {
    font-size: 16.8pt;
    font-weight: 700;
    color: #152C52;
    letter-spacing: 0.4px;
    margin: 0 0 8px 0;
}
.title-rule {
    height: 2.2px;
    background: linear-gradient(90deg, #1B365D 0%, #3B75AF 50%, #1B365D 100%);
    border-radius: 2px;
    margin: 0 auto;
    width: 100%;
}

/* Section Headings with strict orphan-heading prevention */
h2 {
    font-size: 12.2pt;
    font-weight: 700;
    color: #1B365D;
    margin: 15px 0 7px 0;
    padding: 0 0 3px 8px;
    border-left: 3.5px solid #1B365D;
    border-bottom: 1px solid #CBD5E1;
    break-after: avoid;
    page-break-after: avoid;
}
h3 {
    font-size: 10.6pt;
    font-weight: 700;
    color: #243B53;
    margin: 10px 0 5px 0;
    break-after: avoid;
    page-break-after: avoid;
}

/* Body Paragraphs */
p {
    margin: 5px 0;
    text-align: justify;
    text-justify: inter-ideograph;
    text-indent: 2em;
    orphans: 3;
    widows: 3;
}
p.numbered-p, p.eq-cont, .abstract-card p, .tbl-caption {
    text-indent: 0;
}

/* Inline LaTeX-style Math & Overbars */
.math {
    font-family: "Cambria Math", "Times New Roman", "Noto Serif SC", serif;
    font-size: 9.9pt;
    color: #111827;
}
.math i { font-style: italic; }
.math .rm { font-style: normal; }
.math sub, .math sup, sub, sup {
    font-size: 72%;
    line-height: 0;
    position: relative;
    vertical-align: baseline;
}
.math sup, sup { top: -0.40em; }
.math sub, sub { bottom: -0.22em; }
.ov {
    display: inline-block;
    text-indent: 0;
    border-top: 0.6pt solid currentColor;
    line-height: 0.94;
    padding-top: 0.5px;
}
sub.sub2 {
    font-size: 78%;
    bottom: -0.18em;
}
.tok {
    font-variant-numeric: tabular-nums;
}

/* Abstract Card */
.abstract-card {
    background: #F6F9FC;
    border: 1px solid #D6E2F0;
    border-left: 4px solid #1B365D;
    border-radius: 4px;
    padding: 9px 13px;
    margin: 10px 0 12px 0;
    font-size: 9.0pt;
    line-height: 1.56;
    color: #263244;
    break-inside: avoid;
    page-break-inside: avoid;
}
.abstract-card p {
    margin: 3.5px 0;
}

/* Academic Display Equation Block */
.eq {
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    background: #FAFBFC;
    border-left: 2.5px solid #3B75AF;
    border-radius: 2px;
    padding: 6px 42px 6px 14px;
    margin: 7px 0 8px 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
.eq-expr {
    font-family: "Cambria Math", "Times New Roman", "Microsoft YaHei", serif;
    font-size: 10.2pt;
    color: #111827;
    letter-spacing: 0.2px;
}
.eq-no {
    position: absolute;
    right: 10px;
    font-family: "Times New Roman", serif;
    font-size: 9.5pt;
    color: #4B5563;
}

/* Inline Code */
code {
    font-family: "Consolas", "Courier New", monospace;
    background: #F1F5F9;
    color: #1E3A5F;
    padding: 0.5px 3.5px;
    border-radius: 2.5px;
    font-size: 8.6pt;
}

/* Table Caption */
.tbl-caption {
    text-align: center;
    font-size: 9.0pt;
    color: #1B365D;
    margin: 9px 0 3px 0;
    break-after: avoid;
    page-break-after: avoid;
}

/* Booktabs Three-Line Academic Table */
.table-wrap {
    margin: 4px 0 10px 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
table.booktabs {
    border-collapse: collapse;
    width: 100%;
    font-size: 8.2pt;
    line-height: 1.38;
    border-top: 1.6px solid #1B365D;
    border-bottom: 1.6px solid #1B365D;
}
table.booktabs thead tr {
    background: #F1F5FA;
    border-bottom: 1.0px solid #4A607A;
}
table.booktabs th {
    padding: 5px 5px;
    font-weight: 700;
    color: #152C52;
    text-align: center;
    vertical-align: middle;
    white-space: nowrap;
}
table.booktabs th.col-first {
    text-align: left;
}
table.booktabs td {
    padding: 4.2px 5px;
    border-bottom: 0.4px solid #E2E8F0;
    vertical-align: middle;
    color: #1F2937;
}
table.booktabs tbody tr:nth-child(even) {
    background: #F9FBFD;
}
table.booktabs tbody tr:last-child td {
    border-bottom: none;
}
table.booktabs td.col-first {
    text-align: left;
    font-weight: 500;
    white-space: nowrap;
}
table.booktabs td.num {
    text-align: center;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
table.booktabs td code, table.booktabs th code {
    background: transparent;
    padding: 0;
    color: inherit;
    font-size: 8.1pt;
    font-family: "Consolas", "Segoe UI", monospace;
}
/* Compact sizing for 6-column cross-framework & isolation tables (prevent overflow) */
table.booktabs.cols-6 {
    font-size: 7.65pt;
}
table.booktabs.cols-6 th, table.booktabs.cols-6 td {
    padding: 3.6px 4px;
    white-space: normal;
}
table.booktabs.cols-6 td.num, table.booktabs.cols-6 td.col-first {
    white-space: normal;
}
/* Compact sizing for wide 8-9 column main comparison tables */
table.booktabs.cols-8, table.booktabs.cols-9 {
    font-size: 7.7pt;
}
table.booktabs.cols-8 th, table.booktabs.cols-8 td,
table.booktabs.cols-9 th, table.booktabs.cols-9 td {
    padding: 3.8px 3.5px;
}
table.booktabs.cols-8 td code, table.booktabs.cols-9 td code {
    font-size: 7.6pt;
}
/* Division table (4 cols): keep member/id/ratio compact and non-wrapping */
table.booktabs.cols-4 td:nth-child(2),
table.booktabs.cols-4 td:nth-child(4) {
    text-align: center;
    white-space: nowrap;
}

/* Figures */
figure.fig {
    margin: 7px 0 9px 0;
    padding: 3px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
}
figure.fig img {
    max-width: 98%;
    height: auto;
    display: block;
    margin: 0 auto;
}

/* Lists & References */
ul, ol {
    margin: 5px 0 6px 20px;
    padding: 0;
}
li {
    margin: 2.5px 0;
    text-align: justify;
    font-size: 9.2pt;
    line-height: 1.5;
}
a {
    color: #1D4ED8;
    text-decoration: none;
    word-break: break-all;
}
hr {
    border: none;
    border-top: 1px solid #CBD5E1;
    margin: 10px 0;
}
'''


def main():
    src = sys.argv[1]
    dst = sys.argv[2]
    md = open(src, encoding='utf-8').read()
    body = convert(md)
    doc = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<style>%s</style></head><body>%s</body></html>'
    ) % (CSS, body)
    open(dst, 'w', encoding='utf-8').write(doc)
    print('html written:', dst, len(doc), 'bytes')


if __name__ == '__main__':
    main()
