import numpy as np
from PIL import Image, ImageDraw, ImageFont
names=["1-pressed","2-release","3-equaliser","4-ripple","5-sound-disc","6-die-cut"]
_g=Image.open("grid.png").convert("RGBA"); _w=Image.new("RGBA",_g.size,(255,255,255,255)); _w.alpha_composite(_g); g=np.asarray(_w.convert("L"))
mask=Image.fromarray(((255-g)>100).astype(np.uint8)*255)
T=400; pad=20
sheet=Image.new("RGB",(pad+3*(T+pad), pad+2*(T+pad)+10),(236,236,240))
f=ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc",20)
for i,n in enumerate(names):
    im=Image.open(f"renders/{n}/Default-1024.png").convert("RGBA")
    ov=Image.new("RGBA",(1024,1024),(255,40,120,0)); ov.putalpha(mask.point(lambda v: 200 if v else 0))
    im.alpha_composite(ov)
    im=im.resize((T,T),Image.LANCZOS)
    x=pad+(i%3)*(T+pad); y=pad+(i//3)*(T+pad)
    sheet.paste(im,(x,y),im)
    ImageDraw.Draw(sheet).text((x+6,y+T-26),n,font=f,fill=(20,20,20))
sheet.save("out/concepts-grid.jpg",quality=85,optimize=True)
