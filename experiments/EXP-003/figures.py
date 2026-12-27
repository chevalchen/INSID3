"""Plot experimental arrays. Verify pixel counts before reducing resolution for display."""
from pathlib import Path
import io, csv, zipfile, ast, argparse, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from functools import lru_cache

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("n",type=int)
parser.add_argument("--rows",type=int,nargs=3)
parser.add_argument("--pair",type=int,nargs=2)
args=parser.parse_args()
out=root/('results' if args.n==2500 else f'pilot{args.n}')
out.mkdir(exist_ok=True)
if not (root/f'export{args.n}.zip').is_file():
    parser.error('Rendering needs the original export with snapshots from pack.py. The published counts archive supports analysis only.')
z=zipfile.ZipFile(root/f'export{args.n}.zip')
chosen,pairs=ast.literal_eval(z.read('examples.txt').decode())
table={(int(r['index']),r['group']):r for r in csv.DictReader(io.StringIO(z.read('episodes.csv').decode()))}
partnames=dict(bird='鸟',cat='猫',cow='牛',dog='狗',horse='马',sheep='羊',FACE='脸部',
               LEG='腿部',TORSO='躯干',NECK='颈部',TAIL='尾巴',WINGS='翅膀')
def part(i):
    return ' · '.join(partnames[k] for k in table[i,'base']['part'].split('+'))
ink='#142b43'
muted='#455e76'
green='#00786a'
red='#bd453b'
paper='#f5f7fa'
tp=(20,203,173)
fp=(255,88,77)
fn=(255,196,48)
@lru_cache(None)
def font(size,b):
    path=os.environ.get('FIG_BOLD' if b else 'FIG_FONT','C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc')
    return ImageFont.truetype(path,size)

def text(x,y,s,size=24,color=ink,b=False,anchor='lm'):
    draw.text((x,y),s,fill=color,font=font(size,b),anchor=anchor)
def key(x,y,c,s):
    draw.rounded_rectangle((x,y-9,x+18,y+9),4,c)
    text(x+29,y,s,21)
def setup(w,h,title,sub):
    global canvas,draw
    canvas=Image.new('RGB',(w,h),paper)
    draw=ImageDraw.Draw(canvas)
    text(44,44,title,36,b=True)
    text(46,96,sub,22,muted)
    text(w-44,45,'WORK II    /    EXP–003',22,green,True,'rm')
def save(name):
    canvas.save(out/f'{name}.png')
    canvas.resize((1080,round(canvas.height*1080/canvas.width)),Image.Resampling.LANCZOS).save(out/f'{name}_preview.png')
def load(i):
    with np.load(io.BytesIO(z.read(f'snap/{i:04}.npz'))) as data:
        d=dict(data)
    for k in ['gt','gain_5','tree_5','base','dp_5','tau70','gain_3','gain_10']:
        d[k]=np.unpackbits(d[k]).reshape(1024,1024).astype(bool)
        if k=='gt': continue
        pred,gt=d[k],d['gt']
        measured=[int(np.sum(pred & gt)),int(np.sum(pred&~gt)),int(np.sum(~pred & gt))]
        assert measured==[int(table[i,k]['C_'+j]) for j in ('tp','fp','fn')]
        d[k+'_iou']=100*measured[0]/max(1,sum(measured))
    assert np.min(d['p'])>=0 and np.max(d['p'])<=1.00001
    return d
def resize(a,w,labels=False):
    return Image.fromarray(a).resize((w,w),Image.Resampling.NEAREST if labels else Image.Resampling.LANCZOS)
def overlay(im,items,w):
    base=resize(im,w).convert('RGB')
    for mask,col,opacity in items:
        m=resize(mask,w,True).convert('L')
        a=np.array(m,dtype=float)*opacity
        edge=np.asarray(m.filter(ImageFilter.MaxFilter(3)))!=np.asarray(m.filter(ImageFilter.MinFilter(3)))
        a[edge]=255
        base.paste(col,(0,0,w,w),Image.fromarray(a.astype('uint8')))
    return base
def pred(d,k,w):
    gt=d['gt']
    p=d[k]
    return overlay(d['query'],[(p & gt,tp,.56),(p&~gt,fp,.73),(~p & gt,fn,.72)],w)
def reference(d,w):
    return overlay(d['support'],[(d['supmask'],tp,.54)],w)
def truth(d,w):
    return overlay(d['query'],[(d['gt'],tp,.50)],w)
def panel(image,x,y):
    canvas.paste(image,(x,y))
    draw.rectangle((x,y,x+image.width-1,y+image.height-1),outline='#cfd8df',width=1)

def compare(ids):
    w=282; step=w+14; start=259
    W=start+step*6+30
    setup(W,1324,'同一棵树上新增 5 个簇，切分位置如何影响掩码？',
          '每行来自同一配对，预测下方为单对 IoU。左侧变化以等量树切分为基准，统一细化的簇数随图变化。')
    key(W-630,96,tp,'正确前景')
    key(W-440,96,fp,'误分')
    key(W-300,96,fn,'漏分')
    labels=['支持图与标注','查询图与真值','原版  τ = 0.6','等量树切分','支持引导切分','统一细化  τ = 0.7']
    for j,label in enumerate(labels):
        text(start+step*j+w//2,160,label,24,green if j==4 else ink,True,'mm')
    for row,i in enumerate(ids):
        d=load(i)
        y=193+row*355
        delta=d['gain_5_iou']-d['tree_5_iou']
        assert int(table[i,'gain_5']['added'])==5
        text(44,y+48,part(i),27,b=True)
        text(45,y+94,'样本  '+str(i),21,muted)
        text(44,y+182,f'{delta:+.2f} 点' if abs(delta)>1e-8 else '持平',29,green if delta>0 else red if delta<0 else muted,True)
        text(45,y+226,'支持引导 − 等量',19,muted)
        panel(reference(d,w),start,y)
        panel(truth(d,w),start+step,y)
        for j,k in enumerate(['base','tree_5','gain_5','tau70'],2):
            x=start+step*j
            panel(pred(d,k,w),x,y)
            text(x+w//2,y+w+29,f"{d[k+'_iou']:.2f}%",25,green if k=='gain_5' else ink,k=='gain_5','mm')
        for j,k in enumerate(['support','query']):
            text(start+step*j+w//2,y+w+28,table[i,'base'][k],19,muted,False,'mm')
    text(44,1285,'PASCAL-Part  /  动物折   ·   1-shot   ·   CRF 前     |     预测按原始 1024 × 1024 掩码计分，图片按模型输入比例展示。',21,muted)
    save('masks')

ramp=np.array([[32,42,91],[20,103,154],[24,172,170],[148,207,111],[253,226,65]],float)
def color(p):
    return np.stack([np.interp(p,np.linspace(0,1,len(ramp)),c) for c in ramp.T],-1).astype('uint8')
def heat(d,w):
    layer=resize(color(d['p']),w,True)
    return Image.blend(resize(d['query'],w),layer,.76)
def edges(d,name,w):
    base=d['z_base']; after=d['z_'+name]
    img=resize(d['query'],w).convert('RGB')
    img=Image.blend(img,Image.new('RGB',img.size,(0,10,30)),.24)
    lines=[]
    for r,c in zip(*np.where((base[:,1:]==base[:,:-1])&(after[:,1:]!=after[:,:-1]))):
        lines.append((c+1,r,c+1,r+1))
    for r,c in zip(*np.where((base[1:]==base[:-1])&(after[1:]!=after[:-1]))):
        lines.append((c,r+1,c+1,r+1))
    pen=ImageDraw.Draw(img)
    for size,col in [(4,'#122437'),(2,'#fff387')]:
        for line in lines:
            pen.line(tuple(round(t*w/64) for t in line),fill=col,width=size)
    return img

def mechanism(ids):
    assert len(ids)==2
    a,b=map(load,ids)
    assert np.array_equal(a['query'],b['query']) and np.array_equal(a['z_base'],b['z_base'])
    assert np.array_equal(a['z_tree_5'],b['z_tree_5'])
    assert table[ids[0],'gain_5']['parents']!=table[ids[1],'gain_5']['parents']
    w=316; step=w+16; start=220
    W=start+6*step+29
    setup(W,1064,'同一查询实例，更换目标部件后，树上的切分位置也会变化',
          '两行使用不同的支持图与标注。黄线只显示相对原版新增的相邻网格边界，每种方法都增加 5 个簇。')
    labels=['支持图与标注','查询图与真值','Top-5 支持响应','等量树切分','支持引导切分','支持引导预测']
    for j,l in enumerate(labels):
        text(start+j*step+w//2,164,l,25,green if j in (2,4) else ink,True,'mm')
    for row,(d,i) in enumerate(zip((a,b),ids)):
        y=198+row*384
        text(36,y+95,part(i),27,b=True)
        text(37,y+144,'样本  '+str(i),21,muted)
        text(37,y+214,'查询图',19,muted)
        text(37,y+249,table[i,'base']['query'],20,ink)
        panels=[reference(d,w),truth(d,w),heat(d,w),edges(d,'tree_5',w),edges(d,'gain_5',w),pred(d,'gain_5',w)]
        for j,img in enumerate(panels):
            panel(img,start+step*j,y)
        text(start+w//2,y+w+28,table[i,'base']['support'],20,muted,False,'mm')
        text(start+step*5+w//2,y+w+28,f"IoU    {d['gain_5_iou']:.2f}%",23,green,True,'mm')
    text(40,1007,'支持响应',23,ink,True)
    text(175,1007,'0',21)
    canvas.paste(Image.fromarray(color(np.linspace(0,1,270)[None,:])).resize((270,20)),(202,997))
    text(490,1007,'1',21)
    text(548,1007,'近邻标注的加权均值，色标固定。热力图与原图叠加显示。',21,muted)
    key(W-660,1007,tp,'正确前景')
    key(W-440,1007,fp,'误分')
    key(W-260,1007,fn,'漏分')
    save('heatmap')
compare(args.rows or [chosen[0],chosen[4],chosen[8]])
mechanism(args.pair or pairs[0])
