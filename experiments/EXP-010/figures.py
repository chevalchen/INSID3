"""Draw directly from the measured latency and four-fold tables."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import csv,math
base=Path(__file__).resolve().parent
dest=base/'figures'
dest.mkdir(exist_ok=True)
def table(key,col):
    with (base/'results'/(key+'.csv')).open() as f:return {r[col]:r for r in csv.DictReader(f)}
a=table('summary_4fold','config')
t=table('latency','tag')
tags=['insid3_orig','exp008_cyc_both','frost_repro','wtc_repro','lin_cond','selected_cond']
names=['INSID3','EXP-008','FROST','Where to Cut?','Linear + graph','RBF + graph']
colors=['#69758b','#2555a4','#785491','#ba651c','#087d73','#c24949']
fontbase=Path('/usr/share/fonts/truetype/dejavu')
canvas=Image.new('RGB',(1800,840),'#f8fafc')
d=ImageDraw.Draw(canvas)
ink='#142a41'
def label(x,y,s,size=23,c=ink,bold=False,anchor='lm'):
    try:font=ImageFont.truetype(str(fontbase/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
    except OSError:font=ImageFont.truetype('segoeuib.ttf' if bold else 'segoeui.ttf',size)
    d.text((x,y),str(s),fill=c,font=font,anchor=anchor)
label(48,54,'PASCAL-Part   /   1-shot transfer',42,bold=True)
label(49,111,'8,459 pairs    •    4 equally weighted folds    •    official GPU CRF    •    1024 × 1024',25)
for x,r in [(40,843),(873,1760)]:d.rounded_rectangle((x,165,r,780),radius=22,fill='white',outline='#dde5eb')
label(73,212,'Accuracy vs. latency',29,bold=True)
label(906,212,'Class mIoU by fold (%)',29,bold=True)
points=[(float(t[k]['total_ms']),float(a[k+'__crf']['C']),i) for i,k in enumerate(tags)]
max_x=math.ceil(max(x for x,y,i in points)/250)*250
X=lambda x:125+660*x/max_x
Y=lambda y:667-12*(y-30)
for y in range(30,61,5):
    d.line((125,Y(y),785,Y(y)),fill='#e2e9ee',width=2)
    label(110,Y(y),y,20,anchor='rm')
for j in range(6):
    x=max_x*j/5
    label(X(x),699,int(x),20,anchor='mm')
label(448,742,'Mean ms per pair, including backbone and CRF',21,anchor='mm')
label(75,257,'mIoU (%)',18)
front=[];v=-1
for x,y,i in sorted(points):
    if y>v:front.append((X(x),Y(y)));v=y
if len(front)>1:d.line(front,fill='#859baf',width=3)
for x,y,i in points:
    cx=X(x);cy=Y(y)
    d.ellipse((cx-16,cy-16,cx+16,cy+16),fill=colors[i],outline='white',width=2)
    label(cx,cy-1,i+1,17,'white',True,'mm')
for i,col in enumerate(['F0','F1','F2','F3','Mean','ms']):label(1210+i*94,280,col,21,bold=True,anchor='mm')
for j,k in enumerate(tags):
    y=337+j*73
    if j%2==0:d.rectangle((895,y-33,1740,y+33),fill='#f3f6fa')
    label(909,y,f'{j+1}  '+names[j],21,colors[j],True)
    for i,col in enumerate(['fold0','fold1','fold2','fold3','C']):
        v=float(a[k+'__crf'][col])
        label(1210+i*94,y,f'{v:.2f}',21,ink,i==4,'mm')
    label(1680,y,round(float(t[k]['total_ms'])),21,anchor='mm')
label(48,812,'Latency measured on 200 Fold 0 pairs, batch 1, RTX 3090. Line connects non-dominated methods.',21)
canvas.save(dest/'overview_4fold.png')
