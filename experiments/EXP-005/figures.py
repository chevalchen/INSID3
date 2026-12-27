"""One accuracy/depth chart and one unannotated mask strip per case."""
import csv,json,math,os,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from cuts import GLOBAL,FIXED,CAND,ADAPT,DP
here=Path(__file__).resolve().parent
results=here/'results'
fig=here/'figures'
def read(file):
    with (results/(file+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
@lru_cache(None)
def font(size,strong=False):
    for name in [os.getenv('CHART_FONT'),'msyhbd.ttc' if strong else 'msyh.ttc',
                 'NotoSansCJK-Regular.ttc','DejaVuSans.ttf']:
        if not name:continue
        try:return ImageFont.truetype(name,size*2)
        except OSError:pass
    raise RuntimeError('Set CHART_FONT to a TrueType font path.')

def chart():
    best=json.loads((results/'audit.json').read_text())['best']
    table={row['group']:row for row in read('summary')}
    depths=[row for row in read('depth_stats') if row['group']==best['adaptive'] and row['axis']!='all']
    w,h=1480,636
    im=Image.new('RGB',(2*w,2*h),'white')
    draw=ImageDraw.Draw(im)
    ink='#142c43';muted='#51677d';grid='#dfe6eb';blue='#175f9c';teal='#008475';red='#bd4f2d';gold='#b68321'
    def label(x,y,s,c=ink,size=18,anchor='lm',bold=False):
        draw.text((2*x,2*y),s,fill=c,font=font(size,bold),anchor=anchor)
    def line(x,y,u,v,c=grid,t=1):
        draw.line((2*x,2*y,2*u,2*v),fill=c,width=round(2*t))
    def dot(x,y,c,r,shape=0):
        box=((x-r)*2,(y-r)*2,(x+r)*2,(y+r)*2)
        if shape==1:draw.rectangle(box,c,outline='white',width=2)
        elif shape==2:draw.polygon([(2*x,2*(y-r-1)),(2*(x-r-1),2*(y+r)),(2*(x+r+1),2*(y+r))],c,outline='white',width=2)
        else:draw.ellipse(box,c,outline='white',width=2)
    label(36,34,'A   Class-mIoU (%)',ink,24,bold=True)
    label(780,34,'B   Split similarity  /  '+best['adaptive'],ink,24,bold=True)
    line(745,18,745,h-26,grid)
    specs=[(GLOBAL,'Global',blue,0),(FIXED,'Gain',teal,1),(CAND,'Binary',gold,2),(ADAPT,'Adaptive',red,0)]
    xs=[float(table[g]['clusters']) for names,*_ in specs for g in names]
    ys=[float(table[g]['C']) for names,*_ in specs for g in names]
    left,right,top,bottom=82,700,125,546
    xmin,xmax=math.log(min(xs))-.08,math.log(max(xs))+.09
    ymin,ymax=math.floor(min(ys))-1,math.ceil(max(ys))+1
    def xval(k):return left+(math.log(k)-xmin)/(xmax-xmin)*(right-left)
    def yval(v):return bottom-(v-ymin)/(ymax-ymin)*(bottom-top)
    for k in [20,25,30,40,50,75,100,150,200,300,400,600,800]:
        x=xval(k)
        if left<=x<=right:
            line(x,top,x,bottom,grid,.5)
            label(x,bottom+21,str(k),muted,15,'mm')
    for y in range(ymin,ymax+1,math.ceil((ymax-ymin)/7)):
        yp=yval(y)
        label(left-15,yp,str(y),muted,16,'rm')
        line(left,yp,right,yp)
    label(388,606,'Mean clusters per query (log scale)',muted,18,'mm')
    for i,(groups,name,color,shape) in enumerate(specs):
        x=86+145*i
        dot(x,82,color,7,shape)
        label(x+17,82,name,color,18,bold=True)
        points=[(xval(float(table[g]['clusters'])),yval(float(table[g]['C']))) for g in groups]
        if groups!=ADAPT:
            for (a,b),(u,v) in zip(points,points[1:]):line(a,b,u,v,color,2.5)
        for g,(a,b) in zip(groups,points):
            dot(a,b,color,6,shape)
            if g in GLOBAL:
                label(a,b+23 if g in GLOBAL[:3] else b-21,'0.'+g[-2:],color,16,'mm',True)
    label(783,82,'Bar  p25–p75     •  median     End tick  p90',muted,17)
    label(1344,82,'Splits',muted,16,'mm')
    label(1420,82,'Zero',muted,16,'mm')
    def xp(v):return 896+393*(v-.6)/.30
    for k in range(60,91,5):
        x=xp(k/100)
        line(x,116,x,551,grid if k!=70 else '#aabac8',1 if k!=70 else 2)
        label(x,571,f'{k/100:.2f}',muted,15,'mm')
    for j,row in enumerate(depths):
        y=135+j*47+int(j>=6)*22
        if j==6:line(775,y-35,1450,y-35)
        color=teal if j<6 else blue
        label(780,y,row['level'],ink,16,bold=True)
        if row['p50']:
            a,m,b,e=[xp(float(row[k])) for k in ('p25','p50','p75','p90')]
            line(a,y,e,y,color,2)
            line(e,y-7,e,y+7,color,2)
            line(a,y,b,y,color,12)
            dot(m,y,ink,5)
        label(1344,y,f"{float(row['added']):.2f}",ink,17,'mm')
        label(1420,y,f"{float(row['zero_pct']):.1f}%",muted,16,'mm')
    label(1090,606,'1 − merge distance',muted,18,'mm')
    im.resize((w,h),Image.Resampling.LANCZOS).save(fig/'overview.png',optimize=True)

def examples(file):
    with np.load(file,allow_pickle=False) as source:
        for record in read('examples'):
            index=record['index']
            def fetch(k):return source[index+'_'+k]
            def tile(key,mask,color):
                im=Image.fromarray(fetch(key)).convert('RGB')
                alpha=Image.fromarray(np.uint8(mask)*255).resize(im.size,Image.Resampling.NEAREST)
                target=(round(250*im.width/max(im.size)),round(250*im.height/max(im.size)))
                im=im.resize(target,Image.Resampling.LANCZOS)
                alpha=alpha.resize(target,Image.Resampling.NEAREST)
                outer=alpha.filter(ImageFilter.MaxFilter(3))
                inner=alpha.filter(ImageFilter.MinFilter(3))
                blend=Image.blend(im,Image.new('RGB',target,color),.44)
                layer=Image.composite(blend,im,alpha)
                outline=Image.fromarray(np.asarray(outer)-np.asarray(inner))
                return Image.composite(Image.new('RGB',target,color),layer,outline)
            panels=[tile('support',fetch('supmask'),'#40edce')]
            for k,color in [('gt','#40edce'),(record['reference'],'#ffbf44'),
                            (record['method'],'#66baff'),(record['adaptive'],'#df93ff')]:
                panels.append(tile('query',np.unpackbits(fetch(k)).reshape(1024,1024),color))
            height=max(p.height for p in panels)
            row=Image.new('RGB',(sum(p.width for p in panels)+16,height),'white')
            x=0
            for panel in panels:
                row.paste(panel,(x,(height-panel.height)//2))
                x+=panel.width+4
            row.save(fig/f'case_{int(index):04}.png',optimize=True)
if __name__=='__main__':
    fig.mkdir(exist_ok=True)
    chart()
    if len(sys.argv)>1:examples(Path(sys.argv[1]))
