# -*- coding: utf-8 -*-
"""Minimal Markdown -> HTML renderer tuned for the coursework report (no external deps)."""
import html, re, sys, os

INLINE_CODE = re.compile(r'`([^`]+)`')
BOLD = re.compile(r'\*\*(.+?)\*\*')
LINK = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
IMG = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')

def inline(text):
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
        text = text.replace('\u0000I%d\u0000' % i, '<img src="%s" alt="%s"/>' % (html.escape(src, quote=True), alt))
    for i, c in enumerate(codes):
        text = text.replace('\u0000C%d\u0000' % i, '<code>%s</code>' % html.escape(c))
    return text

def split_row(line):
    line = line.strip()
    if line.startswith('|'): line = line[1:]
    if line.endswith('|'): line = line[:-1]
    parts, cur, i = [], '', 0
    while i < len(line):
        ch = line[i]
        if ch == '\\' and i + 1 < len(line) and line[i+1] == '|':
            cur += '|'; i += 2; continue
        if ch == '|':
            parts.append(cur.strip()); cur = ''; i += 1; continue
        cur += ch; i += 1
    parts.append(cur.strip())
    return parts

def convert(md):
    lines = md.split('\n')
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        s = line.rstrip()
        if not s.strip():
            i += 1; continue
        if s.startswith('```'):
            i += 1; buf = []
            while i < len(lines) and not lines[i].startswith('```'):
                buf.append(lines[i]); i += 1
            i += 1
            out.append('<pre><code>%s</code></pre>' % html.escape('\n'.join(buf)))
            continue
        m = re.match(r'^(#{1,6})\s+(.*)$', s)
        if m:
            lvl = len(m.group(1)); out.append('<h%d>%s</h%d>' % (lvl, inline(m.group(2)), lvl)); i += 1; continue
        if s.strip() in ('---', '***', '___'):
            out.append('<hr/>'); i += 1; continue
        if s.startswith('|') and i + 1 < len(lines) and re.match(r'^\s*\|?[\s:|-]+\|', lines[i+1]):
            header = split_row(s); i += 2; rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(split_row(lines[i])); i += 1
            t = ['<table>', '<thead><tr>'] + ['<th>%s</th>' % inline(c) for c in header] + ['</tr></thead><tbody>']
            for r in rows:
                t.append('<tr>' + ''.join('<td>%s</td>' % inline(c) for c in r) + '</tr>')
            t.append('</tbody></table>')
            out.append(''.join(t)); continue
        if s.startswith('>'):
            buf = []
            while i < len(lines) and lines[i].startswith('>'):
                buf.append(lines[i].lstrip('>').lstrip()); i += 1
            out.append('<blockquote>%s</blockquote>' % '<br/>'.join(inline(x) for x in buf if x.strip()))
            continue
        if re.match(r'^\s*[-*]\s+', s):
            buf = []
            while i < len(lines) and re.match(r'^\s*[-*]\s+', lines[i]):
                buf.append(re.sub(r'^\s*[-*]\s+', '', lines[i])); i += 1
            out.append('<ul>%s</ul>' % ''.join('<li>%s</li>' % inline(x) for x in buf))
            continue
        if re.match(r'^\s*\d+\.\s+', s):
            buf = []
            while i < len(lines) and re.match(r'^\s*\d+\.\s+', lines[i]):
                buf.append(re.sub(r'^\s*\d+\.\s+', '', lines[i])); i += 1
            out.append('<ol>%s</ol>' % ''.join('<li>%s</li>' % inline(x) for x in buf))
            continue
        out.append('<p>%s</p>' % inline(s)); i += 1
    return '\n'.join(out)

CSS = '''
@page { size: A4; margin: 18mm 15mm; }
body { font-family: "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 10.5pt; line-height: 1.65; color:#111; }
h1 { font-size: 19pt; text-align:center; margin: 0 0 10px 0; }
h2 { font-size: 13.5pt; margin: 18px 0 8px; border-bottom: 1.5px solid #333; padding-bottom: 3px; }
h3 { font-size: 11.5pt; margin: 13px 0 6px; color:#222; }
p { margin: 6px 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 8.8pt; page-break-inside: avoid; }
th, td { border: 1px solid #888; padding: 3px 5px; vertical-align: top; }
th { background: #eee; font-weight: 600; }
code { font-family: Consolas, monospace; background:#f2f2f2; padding: 0 2px; font-size: 9pt; }
pre { background:#f6f6f6; border:1px solid #ddd; padding:8px; font-size:8.5pt; white-space:pre-wrap; page-break-inside: avoid; }
blockquote { background:#f7f7f7; border-left:3px solid #bbb; padding:6px 10px; margin:8px 0; font-size:9.3pt; color:#333; }
ul, ol { margin: 6px 0 6px 22px; } li { margin: 2px 0; }
a { color:#0b57d0; text-decoration:none; word-break: break-all; }
img { max-width: 100%; height: auto; display: block; margin: 10px auto; page-break-inside: avoid; }
hr { border:none; border-top:1px solid #ccc; margin:12px 0; }
'''

def main():
    src = sys.argv[1]; dst = sys.argv[2]
    md = open(src, encoding='utf-8').read()
    body = convert(md)
    doc = '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><style>%s</style></head><body>%s</body></html>' % (CSS, body)
    open(dst, 'w', encoding='utf-8').write(doc)
    print('html written:', dst, len(doc), 'bytes')

if __name__ == '__main__':
    main()