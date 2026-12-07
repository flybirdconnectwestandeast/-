# -*- coding: utf-8 -*-
"""Stamp a footer (report title + page numbers) onto every PDF page."""
import io, os, sys
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

SRC = sys.argv[1] if len(sys.argv) > 1 else '_raw.pdf'
DST = sys.argv[2] if len(sys.argv) > 2 else 'GFormer_reproduction_report.pdf'
TITLE = 'GFormer 在 ReChorus 中的复现与对比实验'

FONT = 'Helvetica'
for p in [r'C:\Windows\Fonts\simhei.ttf', r'C:\Windows\Fonts\msyh.ttc']:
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
    w = float(page.mediabox.width); h = float(page.mediabox.height)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(w, h))
    c.setStrokeColorRGB(0.65, 0.65, 0.65); c.setLineWidth(0.4)
    c.line(42, 30, w - 42, 30)
    c.setFillColorRGB(0.35, 0.35, 0.35)
    c.setFont(FONT, 8)
    c.drawString(42, 18, TITLE)
    c.drawRightString(w - 42, 18, '第 %d 页 / 共 %d 页' % (i, n))
    c.save()
    buf.seek(0)
    page.merge_page(PdfReader(buf).pages[0])

with open(DST, 'wb') as f:
    writer.write(f)
print('stamped:', DST, '| pages:', n, '| font:', FONT)