# -*- coding: utf-8 -*-
"""Stamp academic running header (pages 2+) and crisp footer onto every PDF page."""
import io
import os
import sys
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

SRC = sys.argv[1] if len(sys.argv) > 1 else '_raw.pdf'
DST = sys.argv[2] if len(sys.argv) > 2 else 'GFormer_reproduction_report.pdf'
TITLE = '基于 ReChorus 的 GFormer 复现与解耦对齐改进研究'

FONT = 'Helvetica'
for p in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf']:
    if os.path.exists(p):
        try:
            if p.lower().endswith('.ttc'):
                pdfmetrics.registerFont(TTFont('CJK', p, subfontIndex=0))
            else:
                pdfmetrics.registerFont(TTFont('CJK', p))
            FONT = 'CJK'
            break
        except Exception as e:
            print('font failed:', p, e)

writer = PdfWriter(clone_from=SRC)
n = len(writer.pages)
for i, page in enumerate(writer.pages, 1):
    w = float(page.mediabox.width)
    h = float(page.mediabox.height)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(w, h))

    # Running header on pages 2..N
    if i >= 2:
        c.setStrokeColorRGB(0.76, 0.80, 0.86)
        c.setLineWidth(0.5)
        c.line(45, h - 34, w - 45, h - 34)
        c.setFillColorRGB(0.35, 0.42, 0.52)
        c.setFont(FONT, 7.6)
        c.drawString(45, h - 29, 'ReChorus 2.0 推荐系统实验报告')
        c.drawRightString(w - 45, h - 29, TITLE)

    # Running footer on all pages
    c.setStrokeColorRGB(0.76, 0.80, 0.86)
    c.setLineWidth(0.5)
    c.line(45, 32, w - 45, 32)
    c.setFillColorRGB(0.35, 0.42, 0.52)
    c.setFont(FONT, 7.8)
    c.drawString(45, 20, TITLE)
    c.drawRightString(w - 45, 20, '第 %d 页 / 共 %d 页' % (i, n))
    c.save()
    buf.seek(0)
    page.merge_page(PdfReader(buf).pages[0])

with open(DST, 'wb') as f:
    writer.write(f)
print('stamped:', DST, '| pages:', n, '| font:', FONT)
