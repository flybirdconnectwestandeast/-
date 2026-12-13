# -*- coding: utf-8 -*-
"""ACM SIGIR (acmart sigconf) two-column conference paper HTML renderer.

Converts report/GFormer_reproduction_report.md directly into an authentic
ACM SIGIR 2023 two-column academic conference paper layout (monochrome serif
body, Biolinum-style sans-serif headings, full-width title + 2-author banner,
CCS Concepts / Keywords / Reference Format block, full-width figure* & booktabs
table*, amsmath-style equations, and [1]-numbered hanging-indent references).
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

FIG_CAPTIONS = {
    'fig3_main_results.png': '图 1: 统一嵌入维度（emb_size=32）下 Grocery 与 ML_1MTOPK 的 100 路采样主对比结果。',
    'fig4_allrank_comparison.png': '图 2: 同批收敛权重在论文口径与 ReChorus 口径下的全库排序（All-Rank）性能对比。',
    'fig9_convergence_curves.png': '图 3: Grocery 与 ML_1MTOPK 验证集 NDCG@20 随训练轮次的收敛动力学曲线。',
    'fig5_ablation_dual.png': '图 4: Grocery 与 ML_1MTOPK 双数据集核心组件消融实验（同随机种子配对评测）。',
    'fig6_sparsity_robustness.png': '图 5: 分层删边协议（Grocery_sp20/50/80）下的稀疏鲁棒性与极端破碎图性能演变。',
    'fig7_noise_and_attention.png': '图 6: (a) 虚假边注入抗噪对比；(b) RQ6 混合用户邻域内真实边与噪声边相对注意力分布检验。',
    'fig8_lastfm_benchmark.png': '图 7: 原论文基准数据集 lastfm 上的全库双口径对比结果及与原论文报告值对照。',
    'fig1_gformer_da_arch.png': '图 8: 原版 GFormer 耦合编解码与本文 GFormer-DA 解耦对齐架构机理对比。',
    'fig2_diagnosis_hypotheses.png': '图 9: (a) 5 种子实测训练—推理表征范数主导与余弦偏移诊断；(b) 2×2 组件隔离与反例验证。',
}


def format_math_html(expr: str) -> str:
    """Delegate display equation rendering to shared LaTeX-style math renderer."""
    return mf.render_math_html(expr)


def inline(text: str, in_table: bool = False) -> str:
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
    text = LINK.sub(
        lambda m: '<a href="%s">%s</a>' % (html.escape(m.group(2), quote=True), m.group(1)),
        text,
    )
    for i, (alt, src) in enumerate(imgs):
        fname = src.split('/')[-1]
        cap = FIG_CAPTIONS.get(fname, alt)
        # Bold the leading "图 X:" label like ACM "Figure X:"
        cap_html = re.sub(r'^(图\s*\d+\s*[:：])', r'<strong>\1</strong>', html.escape(cap))
        text = text.replace(
            '\u0000I%d\u0000' % i,
            '<figure class="wide-fig"><img src="%s" alt="%s"/><figcaption>%s</figcaption></figure>'
            % (html.escape(src, quote=True), html.escape(alt, quote=True), cap_html),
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
            cur += '|'
            i += 2
            continue
        if ch == '|':
            parts.append(cur.strip())
            cur = ''
            i += 1
            continue
        cur += ch
        i += 1
    parts.append(cur.strip())
    return parts


def is_numeric_cell(raw: str) -> bool:
    clean = re.sub(r'[*` ]+', '', raw)
    return bool(re.match(r'^[+-]?\.?\d[\d.,±/%eE\-+]*$', clean))


def build_table_html(header, rows, caption_md=None) -> str:
    ncols = len(header)
    parts = ['<div class="wide-table">']
    if caption_md:
        cap = re.sub(r'^\*\*(表\s*\d+)\s+(.*)\*\*$', r'<strong>\1:</strong> \2', caption_md.strip())
        parts.append('<div class="tbl-caption">%s</div>' % inline(cap) if not cap.startswith('<strong>') else '<div class="tbl-caption">%s</div>' % cap)
    parts.append('<table class="acm-booktabs cols-%d"><thead><tr>' % ncols)
    for idx, c in enumerate(header):
        cls = ' class="col-first"' if idx == 0 else ''
        parts.append('<th%s>%s</th>' % (cls, inline(c)))
    parts.append('</tr></thead><tbody>')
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
        parts.append('<tr>' + ''.join(tds) + '</tr>')
    parts.append('</tbody></table></div>')
    return ''.join(parts)


def convert(md: str):
    lines = md.split('\n')
    title_html = ''
    abstract_text = ''
    orig_paper = ''
    repo_line = ''
    keywords = ''
    body_out = []

    i = 0
    in_references = False
    prev_was_eq = False

    while i < len(lines):
        s = lines[i].rstrip()
        if not s.strip():
            i += 1
            continue

        # Main document title (# ...)
        if s.startswith('# ') and not title_html:
            title_html = inline(s[2:].strip())
            prev_was_eq = False
            i += 1
            continue

        # Frontmatter blockquote (Abstract + metadata)
        if s.startswith('>') and not abstract_text:
            while i < len(lines) and lines[i].startswith('>'):
                content = lines[i].lstrip('>').strip()
                if content.startswith('**摘要**：'):
                    abstract_text = content[len('**摘要**：'):].strip()
                elif content.startswith('**原始论文**：'):
                    orig_paper = content[len('**原始论文**：'):].strip()
                elif content.startswith('**代码仓库'):
                    repo_line = re.sub(r'^\*\*[^*]+\*\*[：:]\s*', '', content).strip()
                elif content.startswith('**关键词**：'):
                    keywords = content[len('**关键词**：'):].strip()
                i += 1
            prev_was_eq = False
            continue

        # Centered display equation: $$ expr :: (N) $$
        if s.strip().startswith('$$') and s.strip().endswith('$$') and len(s.strip()) > 4:
            inner = s.strip()[2:-2].strip()
            if '::' in inner:
                expr, eqno = inner.rsplit('::', 1)
                body_out.append(
                    '<div class="acm-eq"><span class="eq-expr math">%s</span><span class="eq-no">%s</span></div>'
                    % (format_math_html(expr), html.escape(eqno.strip()))
                )
            else:
                body_out.append('<div class="acm-eq"><span class="eq-expr math">%s</span></div>' % format_math_html(inner))
            prev_was_eq = True
            i += 1
            continue

        # Headings (## / ###)
        m = re.match(r'^(#{2,6})\s+(.*)$', s)
        if m:
            lvl = len(m.group(1))
            raw_h = m.group(2).strip()
            if lvl == 2:
                in_references = ('参考文献' in raw_h)
                # Check if next non-empty line is directly a table caption (e.g., "7. 小组分工" -> "**表 5 ...**")
                nxt = i + 1
                while nxt < len(lines) and not lines[nxt].strip():
                    nxt += 1
                span_cls = ' class="span-head"' if (nxt < len(lines) and re.match(r'^\*\*表\s*\d+', lines[nxt].strip())) else ''
                # ACM SIGIR style: "1  背景介绍与选题动机" (no trailing dot after top-level number)
                hm = re.match(r'^(\d+)\.\s+(.*)$', raw_h)
                if hm:
                    body_out.append('<h2%s><span class="sec-num">%s</span>%s</h2>' % (span_cls, hm.group(1), inline(hm.group(2))))
                else:
                    body_out.append('<h2%s>%s</h2>' % (span_cls, inline(raw_h)))
            else:
                hm = re.match(r'^(\d+\.\d+)\s+(.*)$', raw_h)
                if hm:
                    body_out.append('<h%d><span class="subsec-num">%s</span>%s</h%d>' % (lvl, hm.group(1), inline(hm.group(2)), lvl))
                else:
                    body_out.append('<h%d>%s</h%d>' % (lvl, inline(raw_h), lvl))
            i += 1
            continue

        # Table caption immediately followed by a markdown table -> wrap together as wide-table (table*)
        if re.match(r'^\*\*表\s*\d+', s.strip()):
            cap_md = s.strip()
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].startswith('|') and j + 1 < len(lines) and re.match(r'^\s*\|?[\s:|-]+\|', lines[j + 1]):
                header = split_row(lines[j])
                j += 2
                rows = []
                while j < len(lines) and lines[j].strip().startswith('|'):
                    rows.append(split_row(lines[j]))
                    j += 1
                body_out.append(build_table_html(header, rows, cap_md))
                i = j
                continue

        # Standalone markdown table without preceding caption
        if s.startswith('|') and i + 1 < len(lines) and re.match(r'^\s*\|?[\s:|-]+\|', lines[i + 1]):
            header = split_row(s)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(split_row(lines[i]))
                i += 1
            body_out.append(build_table_html(header, rows, None))
            continue

        # Ordered list -> ACM [1] reference list if inside References section
        if re.match(r'^\s*\d+\.\s+', s):
            buf = []
            while i < len(lines) and re.match(r'^\s*\d+\.\s+', lines[i]):
                buf.append(re.sub(r'^\s*\d+\.\s+', '', lines[i]))
                i += 1
            if in_references:
                items = ''.join(
                    '<li><span class="ref-idx">[%d]</span><span class="ref-body">%s</span></li>'
                    % (idx, inline(x))
                    for idx, x in enumerate(buf, 1)
                )
                body_out.append('<ul class="acm-refs">%s</ul>' % items)
            else:
                body_out.append('<ol>%s</ol>' % ''.join('<li>%s</li>' % inline(x) for x in buf))
            continue

        # Unordered list
        if re.match(r'^\s*[-*]\s+', s):
            buf = []
            while i < len(lines) and re.match(r'^\s*[-*]\s+', lines[i]):
                buf.append(re.sub(r'^\s*[-*]\s+', '', lines[i]))
                i += 1
            body_out.append('<ul>%s</ul>' % ''.join('<li>%s</li>' % inline(x) for x in buf))
            continue

        # Standalone image -> full-width figure*
        if IMG.fullmatch(s.strip()):
            body_out.append(inline(s.strip()))
            i += 1
            continue

        # Regular paragraph:
        # - Paragraphs starting with a sequence number (e.g., （1）/（2）) -> no first-line indent
        # - Direct continuation sentence immediately after a display equation (e.g., 保留点积.../该目标...) -> no indent
        # - All other normal Chinese prose paragraphs -> consistent 2em first-line indent
        stripped = s.strip()
        if NUMBERED_PARA.match(stripped):
            body_out.append('<p class="numbered-p">%s</p>' % inline(s))
        elif prev_was_eq and not stripped.startswith('随后'):
            body_out.append('<p class="eq-cont">%s</p>' % inline(s))
        else:
            body_out.append('<p>%s</p>' % inline(s))
        prev_was_eq = False
        i += 1

    # Assemble ACM SIGIR frontmatter in column 1 (Abstract, CCS Concepts, Keywords, Reference Format)
    front_html = []
    if abstract_text:
        front_html.append('<div class="acm-front-head">ABSTRACT / 摘要</div>')
        front_html.append('<p class="acm-abstract">%s</p>' % inline(abstract_text))
    front_html.append('<div class="acm-front-head">CCS CONCEPTS / 分类主题</div>')
    front_html.append('<p class="acm-meta">&bull; <strong>Information systems</strong> &rarr; <strong>Recommender systems</strong>.</p>')
    if keywords:
        front_html.append('<div class="acm-front-head">KEYWORDS / 关键词</div>')
        front_html.append('<p class="acm-meta">%s</p>' % inline(keywords))
    front_html.append('<div class="acm-ref-format">')
    front_html.append('<div class="acm-ref-title">Reference &amp; Code Availability / 参考论文与代码仓库:</div>')
    if orig_paper:
        front_html.append('<p>原始复现论文：%s</p>' % inline(orig_paper))
    if repo_line:
        front_html.append('<p>源码仓库（GitHub，含 README）：%s</p>' % inline(repo_line))
    front_html.append('</div>')

    header_html = '''
<header class="acm-header">
  <h1 class="acm-title">%s</h1>
  <div class="acm-authors">
    <div class="acm-author">
      <div class="author-name">成员 1（[姓名]）</div>
      <div class="author-affil">学号：[学号]</div>
      <div class="author-affil">推荐系统课程研究小组</div>
      <div class="author-email">[学校 / 学院]</div>
    </div>
    <div class="acm-author">
      <div class="author-name">成员 2（[姓名]）</div>
      <div class="author-affil">学号：[学号]</div>
      <div class="author-affil">推荐系统课程研究小组</div>
      <div class="author-email">[学校 / 学院]</div>
    </div>
  </div>
</header>
''' % title_html

    return header_html + '\n<main class="two-col">\n' + '\n'.join(front_html) + '\n' + '\n'.join(body_out) + '\n</main>'


CSS = '''
@page {
    size: A4;
    margin: 18mm 14mm 17mm 14mm;
}
* { box-sizing: border-box; }
body {
    font-family: "Times New Roman", "Noto Serif SC", "SimSun", serif;
    font-size: 8.6pt;
    line-height: 1.44;
    color: #111111;
    margin: 0;
}

/* ===== ACM SIGIR Full-Width Title & Author Header ===== */
.acm-header {
    text-align: center;
    margin: 0 0 11px 0;
    padding: 0 6px 4px 6px;
}
.acm-title {
    font-family: "Arial", "Noto Sans SC", "Microsoft YaHei", sans-serif;
    font-size: 15.8pt;
    font-weight: 700;
    line-height: 1.24;
    color: #000000;
    letter-spacing: 0.2px;
    margin: 0 0 11px 0;
}
.acm-authors {
    display: flex;
    justify-content: center;
    gap: 54px;
    margin: 0 auto 2px auto;
}
.acm-author {
    text-align: center;
    line-height: 1.32;
}
.author-name {
    font-family: "Times New Roman", "Noto Serif SC", "SimSun", serif;
    font-size: 10.0pt;
    font-weight: 600;
    color: #000000;
    margin-bottom: 1.5px;
}
.author-affil {
    font-size: 8.2pt;
    color: #222222;
}
.author-email {
    font-size: 7.9pt;
    color: #333333;
    font-style: italic;
}

/* ===== ACM SIGIR Two-Column Body ===== */
.two-col {
    column-count: 2;
    column-gap: 6.2mm;
    column-fill: balance;
}

/* Frontmatter blocks in Left Column */
.acm-front-head {
    font-family: "Arial", "Noto Sans SC", "Microsoft YaHei", sans-serif;
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.35px;
    color: #000000;
    margin: 8px 0 3px 0;
    break-after: avoid;
    page-break-after: avoid;
}
.acm-front-head:first-child {
    margin-top: 0;
}
p.acm-abstract {
    margin: 0 0 5px 0;
    text-indent: 2em;
    text-align: justify;
    text-justify: inter-ideograph;
    font-size: 8.35pt;
    line-height: 1.44;
}
p.acm-meta {
    margin: 0 0 5px 0;
    text-indent: 0;
    text-align: left;
    font-size: 8.1pt;
    line-height: 1.38;
}
.acm-ref-format {
    margin: 7px 0 9px 0;
    padding: 5px 0 2px 0;
    border-top: 0.6pt solid #444444;
    border-bottom: 0.6pt solid #444444;
    font-size: 7.45pt;
    line-height: 1.36;
    color: #222222;
    break-inside: avoid;
}
.acm-ref-title {
    font-family: "Arial", "Noto Sans SC", "Microsoft YaHei", sans-serif;
    font-weight: 700;
    font-size: 7.45pt;
    margin-bottom: 2px;
    color: #000000;
}
.acm-ref-format p {
    margin: 1.5px 0;
    text-indent: 0;
    text-align: left;
}

/* ===== ACM Section Headings (Biolinum / Sans-Serif Bold, Monochrome) ===== */
h2 {
    font-family: "Arial", "Noto Sans SC", "Microsoft YaHei", sans-serif;
    font-size: 9.8pt;
    font-weight: 700;
    color: #000000;
    margin: 10px 0 4px 0;
    padding: 0;
    border: none;
    line-height: 1.28;
    break-after: avoid;
    page-break-after: avoid;
}
h2.span-head {
    column-span: all;
    margin: 9px 0 3px 0;
}
.sec-num {
    display: inline-block;
    min-width: 15px;
    margin-right: 4px;
}
h3 {
    font-family: "Arial", "Noto Sans SC", "Microsoft YaHei", sans-serif;
    font-size: 8.9pt;
    font-weight: 700;
    color: #000000;
    margin: 7px 0 3px 0;
    line-height: 1.28;
    break-after: avoid;
    page-break-after: avoid;
}
.subsec-num {
    display: inline-block;
    margin-right: 5px;
}

/* ===== Body Paragraphs (Consistent Chinese 2em indent unless numbered or eq continuation) ===== */
p {
    margin: 0 0 4.2px 0;
    text-align: justify;
    text-justify: inter-ideograph;
    text-indent: 2em;
    orphans: 3;
    widows: 3;
}
p.numbered-p {
    text-indent: 0;
}
p.eq-cont {
    text-indent: 0;
}
strong {
    color: #000000;
}

/* Inline LaTeX-style Math & Overbars (zero line-height inflation) */
.math {
    font-family: "Cambria Math", "Times New Roman", "Noto Serif SC", serif;
    font-size: 8.65pt;
    color: #000000;
    letter-spacing: 0.05px;
}
.math i {
    font-style: italic;
}
.math .rm {
    font-style: normal;
}
.math sub, .math sup, sub, sup {
    font-size: 72%;
    line-height: 0;
    position: relative;
    vertical-align: baseline;
}
.math sup, sup {
    top: -0.40em;
}
.math sub, sub {
    bottom: -0.22em;
}
.ov {
    display: inline-block;
    text-indent: 0;
    border-top: 0.55pt solid currentColor;
    line-height: 0.94;
    padding-top: 0.5px;
}
sub.sub2 {
    font-size: 78%;
    bottom: -0.18em;
}
.tok {
    font-family: "Times New Roman", "Noto Serif SC", "SimSun", serif;
    font-variant-numeric: tabular-nums;
}

/* Inline monospace (LaTeX \texttt style for actual code / CLI / paths only) */
code {
    font-family: "Consolas", "Courier New", monospace;
    background: transparent;
    color: #111111;
    padding: 0;
    font-size: 7.7pt;
    overflow-wrap: break-word;
    word-break: break-word;
}

/* ===== amsmath Display Equations ===== */
.acm-eq {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin: 6px 0 6px 0;
    padding: 2px 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
.eq-expr {
    flex: 1;
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", "Noto Serif SC", serif;
    font-size: 8.4pt;
    line-height: 1.38;
    color: #000000;
    word-break: break-word;
}
.eq-no {
    flex-shrink: 0;
    font-family: "Times New Roman", serif;
    font-size: 8.5pt;
    color: #000000;
}

/* ===== Full-Width Tables (LaTeX table* + booktabs) ===== */
.wide-table {
    column-span: all;
    margin: 4.5px 0 5.5px 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
.tbl-caption {
    text-align: center;
    font-family: "Times New Roman", "Noto Serif SC", "SimSun", serif;
    font-size: 8.4pt;
    color: #000000;
    margin: 0 0 3.5px 0;
    line-height: 1.35;
}
table.acm-booktabs {
    border-collapse: collapse;
    width: 100%;
    font-family: "Times New Roman", "Noto Serif SC", "SimSun", serif;
    font-size: 7.9pt;
    line-height: 1.34;
    border-top: 1.15pt solid #000000;
    border-bottom: 1.15pt solid #000000;
}
table.acm-booktabs thead tr {
    border-bottom: 0.6pt solid #000000;
    background: transparent;
}
table.acm-booktabs th {
    padding: 4px 4.5px;
    font-weight: 700;
    color: #000000;
    text-align: center;
    vertical-align: middle;
    white-space: nowrap;
}
table.acm-booktabs th.col-first {
    text-align: left;
}
table.acm-booktabs td {
    padding: 3.3px 4.5px;
    border: none;
    vertical-align: middle;
    color: #111111;
}
table.acm-booktabs td.col-first {
    text-align: left;
    white-space: nowrap;
}
table.acm-booktabs td.num {
    text-align: center;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
table.acm-booktabs td code, table.acm-booktabs th code {
    font-size: 7.6pt;
    font-family: "Consolas", "Times New Roman", monospace;
}
/* Compact sizing for 6-column cross-framework & ablation tables (prevent overflow) */
table.acm-booktabs.cols-6 {
    font-size: 7.35pt;
    table-layout: auto;
}
table.acm-booktabs.cols-6 th, table.acm-booktabs.cols-6 td {
    padding: 3px 3.5px;
    white-space: normal;
}
table.acm-booktabs.cols-6 td.num, table.acm-booktabs.cols-6 td.col-first {
    white-space: normal;
}
/* Compact sizing for 8-9 column comparison tables */
table.acm-booktabs.cols-8, table.acm-booktabs.cols-9 {
    font-size: 7.5pt;
}
table.acm-booktabs.cols-8 th, table.acm-booktabs.cols-8 td,
table.acm-booktabs.cols-9 th, table.acm-booktabs.cols-9 td {
    padding: 3px 3px;
}
/* Subtle row divider between datasets in 4-row main/allrank tables */
table.acm-booktabs.cols-9 tbody tr:nth-child(2) td,
table.acm-booktabs.cols-8 tbody tr:nth-child(2) td {
    border-bottom: 0.45pt solid #777777;
}
/* Prevent awkward wrap in 4-column division table */
table.acm-booktabs.cols-4 {
    font-size: 7.55pt;
}
table.acm-booktabs.cols-4 td:nth-child(2),
table.acm-booktabs.cols-4 td:nth-child(4) {
    white-space: nowrap;
    text-align: center;
}

/* ===== Full-Width Figures (LaTeX figure*) ===== */
.wide-fig {
    column-span: all;
    text-align: center;
    margin: 4px 0 5px 0;
    padding: 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
.wide-fig img {
    max-width: 99%;
    max-height: 172px;
    height: auto;
    display: block;
    margin: 0 auto 2.5px auto;
}
.wide-fig figcaption {
    font-family: "Times New Roman", "Noto Serif SC", "SimSun", serif;
    font-size: 8.0pt;
    color: #111111;
    line-height: 1.34;
    text-align: center;
    padding: 0 8px;
}

/* ===== ACM References (Two-Column Hanging Indent) ===== */
ul.acm-refs {
    list-style: none;
    padding: 0;
    margin: 3px 0 0 0;
    font-size: 7.65pt;
    line-height: 1.36;
}
ul.acm-refs li {
    display: flex;
    align-items: flex-start;
    margin-bottom: 3px;
    text-align: justify;
    break-inside: avoid;
}
.ref-idx {
    flex-shrink: 0;
    width: 19px;
    font-family: "Times New Roman", serif;
    color: #000000;
}
.ref-body {
    flex: 1;
}
'''

if __name__ == '__main__':
    src = sys.argv[1]
    dst = sys.argv[2]
    with open(src, 'r', encoding='utf-8') as f:
        md = f.read()
    body = convert(md)
    doc = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"/>'
        '<style>%s</style></head><body>%s</body></html>'
    ) % (CSS, body)
    with open(dst, 'w', encoding='utf-8') as f:
        f.write(doc)
    print('wrote SIGIR HTML:', dst, 'bytes:', len(doc))
