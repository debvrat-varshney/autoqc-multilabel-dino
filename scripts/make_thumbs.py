import os, csv, math
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ProcessPoolExecutor
Image.MAX_IMAGE_PIXELS=None
W="/data/shared/autoqc/claude_multilabel"; D="/data/shared/autoqc/claude_multilabel/data"
L=["striping","fpa_norm","flattening","act_color_banding","isofit_color"]
rows=list(csv.DictReader(open(f"{D}/dataset_5class_60d_train.csv")))
def thumb(sid):
    out=f"{W}/thumbs/{sid}.png"
    if not os.path.exists(out):
        im=Image.open(f"{W}/tci/{sid}.jpeg"); im.draft("RGB",(im.width//8,im.height//8)); im=im.convert("RGB")
        im.thumbnail((1024,1024)); im.save(out)
    return sid
with ProcessPoolExecutor(12) as ex: list(ex.map(thumb,[r["scene_id"] for r in rows]))
# portal examples -> png
for f in os.listdir(f"{W}/portal_examples"):
    if f.endswith(".webp"):
        im=Image.open(f"{W}/portal_examples/{f}").convert("RGB"); print(f, im.size); im.save(f"{W}/portal_examples/{f[:-5]}.png")
font=ImageFont.load_default()
def sheet(name, sel, cell=300, ncol=6):
    n=len(sel); nrow=math.ceil(n/ncol)
    S=Image.new("RGB",(ncol*cell, nrow*(cell+28)),"white"); d=ImageDraw.Draw(S)
    for i,r in enumerate(sel):
        t=Image.open(f"{W}/thumbs/{r['scene_id']}.png"); t.thumbnail((cell-6,cell-6))
        x,y=(i%ncol)*cell,(i//ncol)*(cell+28)
        S.paste(t,(x+3,y+3)); labs="+".join(k[:4] for k in L if r[k]=="1") or "clean"
        d.text((x+3,y+cell),f"{r['scene_id'][-10:]} {labs}",fill="black",font=font)
    S.save(f"{W}/reports/contact/{name}.png"); print(name,n)
for k in L: sheet(k,[r for r in rows if r[k]=="1"])
sheet("clean",[r for r in rows if all(r[k]=="0" for k in L)][:36])
