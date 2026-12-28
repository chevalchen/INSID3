"""Draw CRF scores, with a separate detail plot of matched deltas and uncertainty."""
import csv,os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
dest=root/'figures'
dest.mkdir(exist_ok=True)
def read(k):
    with (root/'results'/(k+'.csv')).open() as f:return {r['method']:r for r in csv.DictReader(f)}
score=read('summary');diff=read('contrasts')
names=[('cycle','EXP-008 cycle'),('main','Static local IoU'),('static_hamming','Static Hamming'),
       ('global_static','Static global IoU'),('factor','Separate axes'),('halo','Boundary rescue'),
       ('vote9','Vote 9'),('vote3','Vote 3'),('large','Largest of 3'),('upper','Union of 3'),
       ('consensus_edit','Unanimous edit'),('raw_direct','Raw patch labels'),('add2','Expand on 2 of 3'),('area_three','Area rule')]
img=Image.new('RGB',(2630,1550),'white'); draw=ImageDraw.Draw(img)
ink='#112b42';teal='#007169';orange='#b04623';muted='#536778'
def text(x,y,s,px=18,anchor='lm',bold=False,color=ink):
    for f in (['segoeuib.ttf','DejaVuSans-Bold.ttf'] if bold else ['segoeui.ttf','DejaVuSans.ttf']):
        try:font=ImageFont.truetype(f,px*2);break
        except OSError:pass
    draw.text((2*x,2*y),s,font=font,anchor=anchor,fill=color)
def line(x,y,x2,y2,c=ink,w=1):
    draw.line((2*x,2*y,2*x2,2*y2),fill=c,width=w*2)
text(36,40,'EXP-009     /     PASCAL-Part     •     Class-mIoU after CRF (%)',27,bold=True)
text(36,84,'8,459 pairs    /    4 equally weighted folds    /    Paired 95% intervals over 3,523 query images',18,color=muted)
for j,s in enumerate(['Animals','Indoor','Person','Vehicles','Mean']):
    text(285+99*j,132,s,17,'mm',True)
text(35,132,'Decision rule',18,bold=True)
text(1020,132,'Change vs. EXP-008 (pp)',17,'mm',True)
line(32,153,1280,153,'#b4c5cd')
key=lambda n:n+'__crf'
items=[diff[key(n)] for n,_ in names[1:]]
lo=min(-1,min(float(r['low']) for r in items));hi=max(1,max(float(r['high']) for r in items))
axis=lambda x:776+365*(x-lo)/(hi-lo)
for n in range(int(lo),int(hi)+1):
    x=axis(n)
    line(x,156,x,701,'#79919d' if n==0 else '#e5ebef')
    text(x,718,str(n),15,'mm',color=muted)
for i,(n,label) in enumerate(names):
    r=score[key(n)];d=diff[key(n)];y=174+i*38+int(i>=1)*6+int(i>=6)*6+int(i>=10)*6
    if i in [1,6,10]:line(32,y-22,738,y-22,'#ccd9df')
    text(36,y,label,17,bold=n in ['cycle','main','consensus_edit','factor'])
    for j,k in enumerate(['fold0','fold1','fold2','fold3','C']):
        text(285+99*j,y,f"{float(r[k]):.2f}",18,'mm',j==4)
    if i:
        a,b,c=[float(d[k]) for k in ['low','delta','high']]
        color=teal if a>0 else orange if c<0 else muted
        line(axis(a),y,axis(c),y,color,2)
        x=2*axis(b)
        draw.ellipse((x-9,y*2-9,x+9,y*2+9),color)
        text(1260,y,f'{b:+.2f}',18,'rm',True,color)
text(34,750,'Intervals compare fixed methods. See contrasts.csv for simultaneous bands across all tested CRF methods.',15,color=muted)
img.resize((1315,775),Image.Resampling.LANCZOS).save(dest/'overview.png',optimize=True)
