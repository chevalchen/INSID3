from pathlib import Path
import sys
old=Path.cwd().parent/'exp013_em_01'
sys.path.insert(0,str(old))
from run_exp013 import Prior,oldfield,torch,embed,init,sample,decode,counts,diag,downsample_mask,refine,F,np,hashlib,label,json,time
N=[2500,959,2500,2500]
def iou(x):return 100*x[...,0]/x[...,:3].sum(-1).clip(1)

tags=['base','minus25','plus10','plus25','plus50','iou','evidence','cross','local','joint','once','once_joint']
constants=[-.25,.1,.25,.5]
locked=['base','plus25','iou','evidence','joint']

def field(p,last=4):
    return p.trace('CM9',last,oldfield(p)[1])

def decide(p,u):
    a=u>0
    prob=u.sigmoid()
    j=(prob*a).sum()/(a.sum()+(prob*~a).sum()).clamp_min(1e-6)
    d=.5*(-j.clamp_min(1e-6).log()).clamp(0,1)
    band=(u>-.5)&~a
    n=band.sum()
    cross=p.votes>=1
    local=p.solve('bg',0,'deb','kde')>0
    def rate(v):return (band&v).sum()/n.clamp_min(1)
    g=rate(cross&local)
    valid=(n>0)&a.any()
    return d*valid,g,cross,local,band,j

def predict(p,k):
    if k not in tags:raise ValueError(k)
    u=field(p,0 if k.startswith('once') else 4)[-1][0]
    if p.n in (0,4096) or k=='base':return u
    if k=='once':return u
    if k in tags[1:5]:return u+constants[tags.index(k)-1]
    d,g,x,h,b,_=decide(p,u)
    if k=='iou':return u+d
    if k=='evidence':return u+.5*g*(u>0).any()
    if k in ('cross','local'):return u+d*((b&(x if k=='cross' else h)).sum()/b.sum().clamp_min(1))
    return u+d*g

def all_scores(p):
    tr=field(p)
    u,v=tr[-1][0],tr[0][0]
    if p.n in (0,4096):return u.repeat(len(tags),1),u.new_zeros(11)
    d,g,x,h,b,j=decide(p,u)
    e,q,*_=decide(p,v)
    n=b.sum()
    def rate(y):return (b&y).sum()/n.clamp_min(1)
    delta=torch.stack([d,.5*g*(u>0).any(),d*rate(x),d*rate(h),d*g])
    scores=torch.stack([u,*[u+c for c in constants],*[u+c for c in delta],v,v+e*q])
    return scores,torch.stack([d,g,d*g,n,j,rate(x),rate(h),tr[-1][1],u.gt(0).sum(),e,q])

def masks(u):return decode(u,torch.ones_like(u,dtype=torch.bool))

def first(p,gt):
    u,z=all_scores(p)
    g=downsample_mask(gt[None,None],64,64).flatten()
    band=(u[0]>-.5)&(u[0]<=0)
    offsets=torch.arange(-10,11,device='cuda')/10
    scan=counts(u[0,None]+offsets[:,None]>0,g)
    y=torch.cat([counts(masks(chunk),gt) for chunk in u.split(4)])
    return dict(u=u[:10],stats=z,X=y,grid=counts(u>0,g),scan=scan,
        D=diag(u[:1],torch.ones_like(u[:1],dtype=torch.bool),g),
        band_tp=(band&g).sum(),truth=g)

def second(u,gt,q,crf):
    g=downsample_mask(gt[None,None],64,64).reshape(64,64)
    cc,n=label(g.cpu().numpy())
    size=np.bincount(cc.flatten())[1:]
    y=masks(u)
    out=[];hits=[];cache=[]
    for a in y:
        z=next((v for k,v in cache if torch.equal(k,a)),None)
        if z is None:
            z=refine(crf,q,a)
            cache.append((a,z))
        out.append(counts(torch.stack([a,z]),gt))
        small=F.avg_pool2d(z.float()[None,None],16)[0,0]>.5
        cover=np.bincount(cc[small.cpu().numpy()],minlength=n+1)[1:]
        hits.append(((size>=4)&(2*cover>=size)).sum())
    return dict(X=torch.stack(out),hits=np.array(hits))

@torch.no_grad()
def run(phase):
    model,crf=init()
    assert hashlib.sha256(model.positional_basis.cpu().numpy().tobytes()).hexdigest()=='700e7dee5ec00b454deb5878a679e7524edff168ebdc4cf1c327e2bae0130b71'
    if phase==2:cols=[tags.index(k) for k in json.loads(Path('short.json').read_text())]
    done=0
    for offset in range(0,sum(N),10):
        try:Path(f'locks{phase}/{offset}').mkdir()
        except FileExistsError:continue
        for idx in range(offset,min(offset+10,sum(N))):
            f=int(np.searchsorted(np.cumsum(N),idx,side='right'))
            i=idx-sum(N[:f])
            out=Path(f'p{phase}/{idx}.npz')
            if out.exists():continue
            s,q,m,packed=sample(model,f,i)
            gt=torch.tensor(np.unpackbits(packed).reshape(1024,1024),device='cuda').bool()
            if phase==1:
                p=Prior(model,embed(model,s,q),m,q)
                data=first(p,gt)
                data['area']=p.n
                del p
            else:
                u=torch.tensor(np.load(f'p1/{idx}.npz')['u'][cols],device='cuda')
                data=second(u,gt,q,crf)
            with out.with_suffix('.tmp').open('wb') as file:
                np.savez(file,idx=idx,**{k:v.cpu().numpy() if torch.is_tensor(v) else v for k,v in data.items()})
            out.with_suffix('.tmp').replace(out)
            done+=1
            if done==1 or done%100==0:print(done,time.ctime(),flush=True)
    print('DONE',done)

if __name__=='__main__':run(int(sys.argv[1]))
