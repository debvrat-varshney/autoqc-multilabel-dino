"""Approximate slide renderer for layout QA when LibreOffice is unavailable.
Draws fills, pictures, tables, chart frames and wrapped text at their real positions, and reports text boxes whose
wrapped text is taller than the box. Widths use DejaVu metrics x 0.92 (DejaVu is wider than Calibri/Cambria, so this
errs towards flagging overflow). Usage: python pptx_preview.py deck.pptx out_prefix
"""
import sys
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/tools/pylib")
from pptx import Presentation
from pptx.util import Emu
from PIL import Image, ImageDraw, ImageFont
import io

DPI = 110; WSCALE = 0.92
FONT = {False: "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", True: "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"}
inch = lambda e: Emu(e).inches

def font(pt, bold): return ImageFont.truetype(FONT[bool(bold)], max(6, int(round(pt * DPI / 72))))

def wrap_runs(runs, width_px):
    """runs: list of (text, pt, bold, rgb). Greedy word wrap; returns list of lines (list of (word, pt, bold, rgb))."""
    words = []
    for t, pt, b, c in runs:
        for i, w in enumerate(t.split(" ")):
            words.append((w, pt, b, c, i > 0 or (words and t.startswith(" "))))
    lines, cur, cw = [], [], 0
    for w, pt, b, c, _ in words:
        f = font(pt, b); ww = f.getlength(w) * WSCALE; sp = f.getlength(" ") * WSCALE
        if cur and cw + sp + ww > width_px: lines.append(cur); cur, cw = [], 0
        cur.append((w, pt, b, c)); cw += (sp if len(cur) > 1 else 0) + ww
    if cur: lines.append(cur)
    return lines

def render(path, prefix):
    prs = Presentation(path); SW, SH = inch(prs.slide_width), inch(prs.slide_height); issues = []
    for n, slide in enumerate(prs.slides, 1):
        bg = (255, 255, 255)
        try:
            if slide.background.fill.type == 1: bg = tuple(slide.background.fill.fore_color.rgb)
        except Exception: pass
        im = Image.new("RGB", (int(SW * DPI), int(SH * DPI)), bg); dr = ImageDraw.Draw(im)
        for sh in slide.shapes:
            x, y, w, h = [inch(v) * DPI for v in (sh.left, sh.top, sh.width, sh.height)]
            if sh.shape_type == 13:                                    # picture
                pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGB").resize((max(1, int(w)), max(1, int(h)))); im.paste(pic, (int(x), int(y))); continue
            if sh.has_chart:
                dr.rectangle([x, y, x + w, y + h], outline=(150, 150, 150)); dr.text((x + 6, y + 6), f"[chart: {sh.chart.chart_type}]", fill=(120, 120, 120), font=font(10, False)); continue
            if sh.has_table:
                t = sh.table; cy = y
                for r in t.rows:
                    rh = inch(r.height) * DPI; cx = x
                    for ci, c in enumerate(r.cells):
                        cwid = inch(t.columns[ci].width) * DPI
                        dr.rectangle([cx, cy, cx + cwid, cy + rh], outline=(180, 180, 180))
                        run = c.text_frame.paragraphs[0].runs[0] if c.text_frame.paragraphs[0].runs else None
                        if run: dr.text((cx + 6, cy + 4), c.text, fill=(0, 0, 0), font=font(run.font.size.pt, run.font.bold))
                        cx += cwid
                    cy += rh
                if cy > y + h + 2: issues.append(f"slide {n}: table '{sh.name}' taller than frame")
                continue
            try:
                if sh.fill.type == 1: dr.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=tuple(sh.fill.fore_color.rgb))
            except Exception: pass
            if getattr(sh, "line", None) is not None and sh.shape_type == 9:   # connector
                dr.line([x, y, x + w, y + h], fill=(95, 107, 117), width=2)
            if not sh.has_text_frame or not sh.text_frame.text.strip(): continue
            tf = sh.text_frame; ty = y; total = 0
            for p in tf.paragraphs:
                runs = [(r.text, r.font.size.pt if r.font.size else 18, r.font.bold, tuple(r.font.color.rgb) if r.font.color and r.font.color.type else (0, 0, 0)) for r in p.runs]
                if not runs: continue
                indent = 0.22 * DPI if p._p.pPr is not None and p._p.pPr.get("marL") else 0
                lines = wrap_runs(runs, w - indent)
                for li, line in enumerate(lines):
                    lh = max(pt for _, pt, _, _ in line) * DPI / 72 * 1.2
                    lw = sum(font(pt, b).getlength(wd + " ") * WSCALE for wd, pt, b, _ in line)
                    cx = x + indent + ((w - indent - lw) / 2 if p.alignment == 2 else 0)
                    if indent and li == 0: dr.text((x, ty), "•", fill=line[0][3], font=font(line[0][1], False))
                    for wd, pt, b, c in line:
                        f = font(pt, b); dr.text((cx, ty), wd, fill=c, font=f); cx += f.getlength(wd + " ") * WSCALE
                    ty += lh; total += lh
                sa = p.space_after.pt * DPI / 72 if p.space_after is not None else 0; ty += sa; total += sa
            if total - (sa if 'sa' in dir() else 0) > h + 2:
                issues.append(f"slide {n}: '{sh.name or sh.text_frame.text[:30]}' text {total / DPI:.2f}in > box {h / DPI:.2f}in")
        im.save(f"{prefix}{n}.png")
    return issues

if __name__ == "__main__":
    iss = render(sys.argv[1], sys.argv[2]); print("\n".join(iss) if iss else "no overflow detected")
