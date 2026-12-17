import pandas as pd, math
from PIL import Image, ImageDraw, ImageFont
W="/data/shared/autoqc/claude_multilabel"
R=pd.read_csv(f"{W}/reports/label_review.csv"); O=pd.read_csv(f"{W}/reports/oof_predictions_train.csv",index_col=0)
L=["striping","fpa_norm","flattening","act_color_banding","isofit_color"]
font=ImageFont.load_default()
for l in L:
    for flag in ["possible MISSING label","possible WRONG label"]:
        sel=R[(R.label==l)&(R.flag==flag)].head(8)
        if sel.empty: continue
        cell=420; ncol=4; nrow=math.ceil(len(sel)/ncol)
        S=Image.new("RGB",(ncol*cell,nrow*(cell+30)),"white"); d=ImageDraw.Draw(S)
        for i,(_,r) in enumerate(sel.iterrows()):
            t=Image.open(f"{W}/thumbs/{r.scene_id}.png"); t.thumbnail((cell-6,cell-6)); x,y=(i%ncol)*cell,(i//ncol)*(cell+30)
            S.paste(t,(x+3,y+3)); labs="+".join(k[:4] for k in L if O.loc[r.scene_id,k]==1) or "clean"
            d.text((x+3,y+cell),f"{r.scene_id[-10:]} p={r.oof_prob:.2f} labels:{labs}",fill="black",font=font)
        S.save(f"{W}/reports/review_{l}_{flag.split()[1].lower()}.png")
