import csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
out=Path(__file__).resolve().parent/'results'
with (out/'summary.csv').open() as f:
    data={(r['data'],r['method']):r for r in csv.DictReader(f)}
im=Image.new('RGB',(1420,490),'white')
d=ImageDraw.Draw(im)
def label(x,y,s,size=22,color='#213445',anchor='lm'):
    try:font=ImageFont.truetype('segoeui.ttf',size)
    except OSError:font=ImageFont.truetype('DejaVuSans.ttf',size)
    d.text((x,y),s,fill=color,font=font,anchor=anchor)
label(28,35,'Change vs EXP-008 after CRF     /     mIoU points, 95% paired class bootstrap',29)
for j,title in enumerate(['Re-rank','Top-3 union','Two votes','Halo','Area rule']):
    label(28,138+j*61,title)
for i,(key,title) in enumerate([('paco','PACO-Part'),('pin','PartImageNet'),('fss','FSS-1000')]):
    center=365+i*408
    label(center-28,87,title,25,anchor='mm')
    for tick in [-1.5,-1,-.5,0,.5,1]:
        x=center+tick*108
        d.line((x,111,x,411),fill='#8293a4' if tick==0 else '#e4eaee',width=2)
        label(x,437,f'{tick:g}',19,anchor='mm')
    for j,n in enumerate(['main','upper','add2','halo','area_three']):
        r=data[key,n+'__crf']
        y=138+j*61
        v=float(r['vs_cycle'])
        color='#057568' if v>=0 else '#b64926'
        x=center+108*v
        d.line((center+108*float(r['lo']),y,center+108*float(r['hi']),y),fill=color,width=4)
        d.ellipse((x-8,y-8,x+8,y+8),fill=color)
        label(center+142,y,f'{v:+.2f}',21,color)
im.save(out/'transfer.png')
