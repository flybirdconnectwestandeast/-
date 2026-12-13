# -*- coding: utf-8 -*-
"""Stamp authentic ACM SIGIR (sigconf) alternating running headers & page numbers.

- Page 1: No top header; subtle bottom-left ACM-style venue footnote rule + page number.
- Even pages (2, 4, ...): Top-left venue label, Top-right short authors (no rule, acmart style).
- Odd pages (3, 5, ...): Top-left short title, Top-right venue label.
- All pages: Centered classic Times-Roman page number at bottom.
"""
import io
import os
import sys
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

SRC = sys.argv[1] if len(sys.argv) > 1 else '_raw_sigir.pdf'
DST = sys.argv[2] if len(sys.argv) > 2 else 'GFormer_reproduction_report_sigir.pdf'

VENUE = "ReChorus 2.0 推荐系统研究报告（SIGIR '23 复现与改进）"
SHORT_TITLE = '基于 ReChorus 的 GFormer 复现与解耦对齐改进研究'
SHORT_AUTHORS = '成员 1 & 成员 2'
FOOTNOTE_P1 = "推荐系统课程实验报告 · 参考 ACM SIGIR '23 (sigconf) 双栏学术论文排版"

FONT = 'Times-Roman'
for p in [r'C:\Windows\Fonts\simsun.ttc', r'C:\Windows\Fonts\STSONG.TTF', r'C:\Windows\Fonts\msyh.ttc']:
    if os.path.exists(p):
        try:
            if p.lower().endswith('.ttc'):
                pdfmetrics.registerFont(TTFont('CJKSerif', p, subfontIndex=0))
            else:
                pdfmetrics.registerFont(TTFont('CJKSerif', p))
            FONT = 'CJKSerif'
            break
        except Exception as e:
            print('font failed:', p, e)

writer = PdfWriter(clone_from=SRC)
n = len(writer.pages)
MARGIN_X = 40  # ~14mm matching @page margin

for i, page in enumerate(writer.pages, 1):
    w = float(page.mediabox.width)
    h = float(page.mediabox.height)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(w, h))

    if i == 1:
        # ACM-style subtle thin footnote rule in bottom-left column
        c.setStrokeColorRGB(0.25, 0.25, 0.25)
        c.setLineWidth(0.45)
        c.line(MARGIN_X, 29, MARGIN_X + 120, 29)
        c.setFillColorRGB(0.18, 0.18, 0.18)
        c.setFont(FONT, 6.8)
        c.drawString(MARGIN_X, 19, FOOTNOTE_P1)
        c.setFont('Times-Roman', 8.2)
        c.drawRightString(w - MARGIN_X, 19, str(i))
    else:
        # Authentic ACM sigconf alternating running headers (no heavy underline)
        c.setFillColorRGB(0.12, 0.12, 0.12)
        c.setFont(FONT, 7.6)
        if i % 2 == 0:
            c.drawString(MARGIN_X, h - 29, VENUE)
            c.drawRightString(w - MARGIN_X, h - 29, SHORT_AUTHORS)
        else:
            c.drawString(MARGIN_X, h - 29, SHORT_TITLE)
            c.drawRightString(w - MARGIN_X, h - 29, VENUE)

        # Clean centered Times-Roman page number at bottom
        c.setFont('Times-Roman', 8.2)
        c.drawCentredString(w / 2.0, 19, str(i))

    c.save()
    buf.seek(0)
    page.merge_page(PdfReader(buf).pages[0])

with open(DST, 'wb') as f:
    writer.write(f)
print('stamped SIGIR PDF:', DST, '| pages:', n, '| font:', FONT)
