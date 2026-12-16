"""Label the ungraded Cycles frames and make a native-channel overview."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

qa = Path("qa")
bg = "#151819"
ink = "#f1eae1"
muted = "#bcb7ae"
copper = "#ebb073"


def label(im,x,y,s,size=17,color=ink,bold=False,align="lm"):
    face = "segoeuib.ttf" if bold else "segoeui.ttf"
    ImageDraw.Draw(im).text((x,y),s,fill=color,font=ImageFont.truetype(face,size),anchor=align)


def sheet(w,h,title,meta):
    im = Image.new("RGB",(w,h),bg)
    label(im,28,36,title,29,ink,True)
    label(im,w-28,39,meta,17,copper,False,"rm")
    ImageDraw.Draw(im).line((28,72,w-28,72),fill="#4b4742")
    return im


def raw(name):
    return Image.open(qa/"raw"/(name+".png")).convert("RGB")


def wood():
    im = sheet(1400,1512,"Coated pine   /   Virtual cuts and scan","CYCLES   •   64 SPP     /     SEED 747")
    atlas = raw("wood")
    macro = raw("knots")
    for x,offset,a,b in [(28,0,"Flat cut   /   240 × 90 mm","Branch junction   /   78 mm"),
                         (708,680,"Poly Haven   /   Coated Pine scan   /   240 × 90 mm","Scan detail   /   78 mm")]:
        label(im,x,98,a,18,ink,True)
        im.paste(atlas.crop((offset,0,offset+664,249)),(x,122))
        label(im,x,396,b)
        im.paste(macro.crop((offset,0,offset+664,295)),(x,418))
    label(im,28,743,"Quarter cut   /   Scots pine",18,ink,True)
    label(im,708,743,"End grain   /   Scots pine",18,ink,True)
    im.paste(atlas.crop((0,265,664,597)),(28,768))
    label(im,28,1122,"Flat cut   /   Black walnut",18,ink,True)
    im.paste(atlas.crop((0,613,664,945)),(28,1142))
    im.paste(atlas.crop((680,281,1344,945)),(708,768))
    label(im,708,1454,"240 mm wide    •    0.361 mm/px    •    Scan uses diffuse color only",16,muted)
    im.save(qa/"wood_vs_scan_cycles.png")


def bark():
    im = sheet(1544,1370,"Ponderosa pine   /   Cork and fissures","CYCLES   •   64 SPP     /     900 × 900 mm TILE")
    label(im,28,100,"Displaced trunk   /   900 mm nominal girth",18,ink,True)
    label(im,540,100,"Plate detail   /   315 mm wide",18,ink,True)
    im.paste(raw("trunk"),(28,126))
    im.paste(raw("detail"),(540,126))
    label(im,540,682,"Wrap test   /   2 × 2 tiles",18,ink,True)
    label(im,1212,682,"Clay   /   124° around trunk",18,ink,True)
    im.paste(raw("tile"),(540,706))
    im.paste(raw("clay"),(1212,706))
    label(im,28,1345,"Raking sun   /   Orthographic projection",16,muted)
    im.save(qa/"bark_trunk_cycles.png")


def maps():
    im = sheet(1560,1388,"Material channels   /   2K packs","sRGB COLOR     /     LINEAR DATA")
    for col,key in enumerate(["basecolor","normalGL","roughness","height16","ao","anisotropy"]):
        x = 28+col*252
        label(im,x,102,key,18,copper,True)
        for row,name in enumerate(["pine_flat","pine_quarter","pine_end","walnut_flat","ponderosa_bark"]):
            y = 158+row*246
            if not col:
                label(im,28,y-19,name.replace("_"," ").capitalize(),16,ink,True)
            if key=="anisotropy" and row==4:
                label(im,x+122,y+104,"No fiber map",16,muted,False,"mm")
                continue
            src = Image.open(Path("out")/name/(key+".png"))
            if key=="height16":
                src = Image.fromarray((np.array(src)/257).astype("uint8"))
            w,h = src.size
            # Detail windows keep native aspect ratio and channel range.
            cx,cy = (.66,.4) if h<w else (.5,.5)
            l,t = int(cx*w-480), int(cy*h-406)
            im.paste(src.crop((l,t,l+960,t+812)).convert("RGB").resize((244,206),Image.Resampling.LANCZOS),(x,y))
    label(im,28,1368,"Each panel shows a 960 × 812 px crop. Height uses the full encoded range. Fiber RGB encodes angle, strength and end exposure.",15,muted)
    im.save(qa/"pbr_maps_sheet.png")


if __name__ == "__main__":
    wood()
    bark()
    maps()
