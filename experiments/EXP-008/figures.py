"""Plot only measured values. Requires Pillow and NumPy."""
import csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from groups import BASE,LEVELS,CRF
root=Path(__file__).resolve().parent
fig=root/'figures'
fig.mkdir(exist_ok=True)
def read(name):
    with (root/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

navy='#12324c'
grey='#567084'
def canvas(w,h):
    global im,d
    im=Image.new('RGB',(w*2,h*2),'white')
    d=ImageDraw.Draw(im)
def label(x,y,s,size=17,color=navy,anchor='lm',bold=False):
    for f in (['segoeuib.ttf','DejaVuSans-Bold.ttf'] if bold else ['segoeui.ttf','DejaVuSans.ttf']):
        try:font=ImageFont.truetype(f,size*2);break
        except OSError:pass
    d.text((x*2,y*2),s,font=font,fill=color,anchor=anchor)
def box(x,y,w,h,color):d.rectangle((x*2,y*2,(x+w)*2,(y+h)*2),fill=color)
def save(name):im.resize((im.width//2,im.height//2),Image.Resampling.LANCZOS).save(fig/(name+'.png'),optimize=True)
def shade(v):
    v=np.clip(v,0,1)
    return tuple(np.round(np.array([242,248,250])*(1-v)+np.array([0,102,107])*v).astype(int))
table={r['config']:r for r in read('summary_4fold')}
display=['INSID3','Static  .20','Static  .12','D1  rel .30','D2  .12']
for k in CRF[5:]:
    b,t=k.split('__')
    display.append(dict(ident='Static',nocent='D1',qbg05='D2')[b]+'  /  '+dict(ada_joint='Joint',cyc_e0_9='E0 cycle',cyc_both_9='Both',ada_cyc_both='Joint + both')[t])
canvas(1300,814)
label(30,35,'PASCAL-Part    /    Class-mIoU (%)',26,bold=True)
label(30,74,'D1   Within-class whitening      D2   Background centering + whitening      Mean   Equal fold weights',18,grey)
for j,stage in enumerate(('pre','crf')):
    x=255+522*j
    label(x,121,['Before CRF','After CRF'][j],21,bold=True)
    for i,t in enumerate(['Animals','Indoor','Person','Vehicles','Mean']):
        label(x+49+98*i,162,t,17,grey,'mm',True)
    data=np.array([[float(table[name+'__'+stage][k]) for k in ['fold0','fold1','fold2','fold3','C']] for name in CRF])
    for a,name in enumerate(display):
        y=183+36*a+(a>=5)*8+(a>=14)*8
        if not j:label(30,y+17,name,17,bold=a<5)
        for i,val in enumerate(data[a]):
            v=(val-data[:,i].min())/max(np.ptp(data[:,i]),.01)
            box(x+98*i,y,95,33,shade(v))
            label(x+98*i+48,y+16,f'{val:.2f}',18,'white' if v>.59 else navy,'mm',val==data[:,i].max())
label(30,797,'Darker cells indicate higher scores within each column.   E0 cycle and Both use nine candidates.   Joint + both adds one adaptive candidate.',15,grey)
save('overview_4fold')
rows=read('cycle_diagnostics')
canvas(1370,930)
label(28,34,'CycleVerify    /    Selected candidates (%)',26,bold=True)
label(28,74,'Columns within each grid show tree thresholds. Rows show merge thresholds, from strict to loose. Color scale 0 to 50% (clipped).',17,grey)
for j,title in enumerate(['Animals','Indoor','Person','Vehicles']):
    x=250+j*278
    label(x+106,116,title,20,navy,'mm',True)
    for k,t in enumerate(['.70','.80','.85']):label(x+35+71*k,151,t,17,grey,'mm')
for bi,(b,levels) in enumerate(LEVELS.items()):
    for si,s in enumerate(['cand','e0','both']):
        y=172+(bi*3+si)*81+bi*13
        label(28,y+34,['Static','D2','D1'][bi],17,navy,bold=True)
        label(101,y+34,['Cand','E0','Both'][si],17,grey)
        for j in range(4):
            cells=[r for r in rows if r['space']==b and r['score']==s and int(r['fold'])==j]
            assert len(cells)==9
            for k,r in enumerate(cells):
                x=250+j*278+71*(k//3)
                yy=y+24*(k%3)
                if j==0 and k<3:label(228,yy+11,f'{levels[k]:.2f}',14,grey,'rm')
                v=float(r['pct'])
                box(x,yy,68,22,shade(v/50))
                label(x+34,yy+11,f'{v:.1f}',15,'white' if v>29 else navy,'mm')
save('selected_granularity_dist')
