"""EXP-010. From the job directory, see run.sh. Prediction functions never receive query labels."""
from pathlib import Path
import sys,random,time,json,hashlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ref10.frost.model import FROST
from ref10.model.model import FROST as Cut
from ref10.frost.density import bilateral_propagate,kde_log_posterior
from ref10.frost.data import denormalize
ROOT=Path(__file__).resolve().parent.parent
E8=ROOT/'exp008_adapt_01'
E9=ROOT/'exp009_verify_01'
sys.path[:0]=[str(ROOT/'area_e08b4be_01'),str(E8)]
from models.insid3 import INSID3
from utils.data import downsample_mask,load_image,load_mask
from utils.refinement import crf_refine,init_crf,upsample_mask
N=[2500,959,2500,2500]
SNAP={int(p.stem):p for p in (ROOT/'exp003_tree_01').glob('*/snap/*.npz')}
assert set(SNAP)==set(range(N[0]))
GRID={f'rbf_{s}_{l}':(s/100,l/100) for s in [15,30] for l in [1,5,20]}
SCORERS=['kde','lin',*GRID,*['w'+k for k in GRID]]
REF=['frost_repro','wtc_repro']
def init():
    torch.set_num_threads(1)
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.hub.set_dir(str(ROOT/'hub'))
    weight=ROOT/'attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    enc=torch.hub.load(str(ROOT/'dinov3'),'dinov3_vitl16',source='local',weights=str(weight))
    model=INSID3(enc,resize_to_orig_size=False,mask_refiner='bilinear').cuda().eval()
    assert model.positional_basis.shape==(1024,500)
    return model,init_crf(640,'cuda')

def sample(model,f,i):
    p=SNAP[i] if not f else (E8 if f!=1 else ROOT/'exp007c_f01_01')/f'fold{f}_snaps/{i:04}.npz'
    with np.load(p) as z:
        s,q=[load_image(Image.fromarray(z[k]),model._transform,'cuda')[0] for k in ['support','query']]
        mask=load_mask(torch.tensor(z['supmask'],dtype=torch.float32),1024,'cuda')
        return s,q,mask,z['gt']

def embed(model,s,q):
    return model._extract_features(torch.cat([s,q]).unsqueeze(0))

def reference(cls,model,maps,s,q,mask):
    # Use upstream prediction verbatim except for cached backbone, shared basis, no TTA.
    obj=cls.__new__(cls)
    torch.nn.Module.__init__(obj)
    obj._extract_features=lambda x:maps
    obj.positional_basis=model.positional_basis[:,:250]
    obj._orig_tgt_size=(1024,1024)
    obj.resize_to_orig_size=False
    obj._flip_augment=lambda x,m:(x,m)
    obj.device='cuda'
    obj.image_size=1024
    return obj.predict_mask(s,mask,q).bool().squeeze()

def flat(x):return F.normalize(x.flatten(1).T.float(),dim=1)
def fields(model,maps,mask,white=True):
    norm=F.normalize(maps,dim=2)
    sr,qr=map(flat,norm[0])
    sd,qd=map(flat,model._debias_features(norm)[0])
    m=downsample_mask(mask[:,None],64,64).flatten().bool()
    sw=qw=gate=None
    if white:
        class Basis:positional_basis=model.positional_basis[:,:250]
        d=FROST._debias_features(Basis,norm)
        x,y=FROST._shrinkage_whiten(None,d[:,:1],d[:,1],mask[:,None],1,64,64)
        sw,qw=flat(x[0,0]),flat(y[0])
        gate=m[(y[0].flatten(1).T@x[0,0].flatten(1)).topk(3,1).indices].any(1)
        if not gate.any():gate=torch.ones_like(gate)
    return sr,qr,sd,qd,m,sw,qw,gate

def ridge(a,b,m,config=None):
    y=m.float()*2-1
    if not m.any() or m.all():return y
    w=torch.where(m,.5/m.sum(),.5/(~m).sum())
    if config is None:
        x=F.pad(a,(0,1),value=1)
        h=x.T@(w[:,None]*x)
        h.diagonal().add_(.01)
        theta=torch.cholesky_solve((x.T@(w*y))[:,None],torch.linalg.cholesky(h))
        return (b@theta[:-1]+theta[-1]).flatten()
    sigma,lam=config
    r=w.sqrt()
    h=(a@a.T).sub_(1).div_(sigma).exp_().add_(1)
    h.mul_(r[:,None]).mul_(r[None,:])
    h.diagonal().add_(lam)
    z=torch.cholesky_solve((r*y)[:,None],torch.linalg.cholesky(h))
    dual=r*z.flatten()
    return (b@a.T).sub_(1).div_(sigma).exp_().add_(1)@dual

def coords():
    return torch.stack(torch.meshgrid(*[torch.arange(64,device='cuda')]*2,indexing='ij'),2).float().reshape(-1,2)
def edges(q):
    p=coords()
    w=(q@q.T).clamp_min_(0).square_()
    w.mul_(torch.cdist(p,p).square_().div_(-128).exp_())
    w.fill_diagonal_(0)
    v,j=w.topk(50,1)
    return j,v
def diffuse(u,edge,beta=1.,alpha=.7,joint=None):
    # Directed scatter and gather implement both halves of the symmetrised sparse graph.
    j,v=edge
    if beta:
        a=u.clamp(-1,1)
        v=v*torch.exp(-beta*(a[:,None]-a[j]).square())
    def incoming(z):return torch.zeros_like(u).scatter_add_(0,j.flatten(),z.flatten())
    deg=(v.sum(1)+incoming(v))*.5
    z=deg.clamp_min(1e-12).rsqrt()
    w=.5*v*z[:,None]*z[j]
    base=(1-alpha)*u
    if joint is not None:base=base+.15*joint
    s=u
    for _ in range(15):
        s=base+alpha*((w*s[j]).sum(1)+incoming(w*s[:,None]))
    return s

def up(u,n=1024):
    return F.interpolate(u.float().reshape(1,1,64,64),(n,n),mode='bilinear',align_corners=False)[0,0]
def refine(crf,q,pre):
    if not pre.any() or pre.all():return pre
    image=F.interpolate(q,(640,640),mode='bilinear',align_corners=False)
    return upsample_mask(crf_refine(*crf,image,upsample_mask(pre,640,640)),1024,1024)
def score(name,features):
    sr,qr,a,b,m,x,y,_=features
    if not m.any() or m.all():return m.float()*2-1
    if name=='lin':return ridge(a,b,m)
    if name=='kde':return kde_log_posterior(y,x[m],x[~m],.05)
    if name.startswith('w'):a,b=x,y
    return ridge(a,b,m,GRID[name.lstrip('w')])

def stage1(model,maps,s,q,mask):
    for key,cls in zip(REF,[FROST,Cut]):
        yield key,reference(cls,model,maps,s,q,mask),True
    feat=fields(model,maps,mask)
    edge=edges(feat[1])
    for name in SCORERS:
        u=score(name,feat)
        yield name+'_unary',up(u)>0,False
        yield name+'_cond',up(diffuse(u,edge))>0,True

def verify_target(f,i,packed,mask):
    with np.load(E9/f'rows_fold{f}/{i:04}.npz') as z:
        assert z['index']==i and np.array_equal(packed.flatten(),z['gt'].flatten())
        grid=np.unpackbits(z['grid'],axis=1).astype(bool)
        assert grid.shape==(9,4096)
        assert np.array_equal(np.unpackbits(z['sup']).flatten(),downsample_mask(mask[:,None],64,64).cpu().numpy().ravel())
        top=grid[z['scores'][:,2].argmax()]
    gt=torch.as_tensor(np.unpackbits(packed).reshape(1024,1024),device='cuda').bool()
    outside=torch.as_tensor(~grid.any(0).reshape(64,64),device='cuda').repeat_interleave(16,0).repeat_interleave(16,1)
    old=torch.as_tensor(top.reshape(64,64),device='cuda')
    return gt,gt&outside,upsample_mask(old,1024,1024)

def measure(pred,gt,miss):
    tp=(pred&gt).sum(dtype=torch.int32)
    return torch.stack([tp,pred.sum(dtype=torch.int32)-tp,gt.sum(dtype=torch.int32)-tp,(pred&miss).sum(dtype=torch.int32)])

@torch.no_grad()
def main():
    phase,rank,workers=map(int,sys.argv[1:4])
    limit=int(sys.argv[4]) if len(sys.argv)>4 else sum(N)
    model,crf=init()
    print('basis',hashlib.sha256(model.positional_basis.cpu().numpy().tobytes()).hexdigest(),flush=True)
    if phase==2:
        from second import stage2
    start=time.time();done=0
    indices=range(rank,limit,workers)
    reverse='--reverse' in sys.argv
    for index in (reversed(indices) if reverse else indices):
        f=int(np.searchsorted(np.cumsum(N),index,side='right'))
        i=index-sum(N[:f])
        folder=Path(f'p{phase}_{f}');folder.mkdir(exist_ok=True)
        out=folder/f'{i:04}.npz'
        if out.exists():continue
        s,q,mask,packed=sample(model,f,i)
        gt,miss,top=verify_target(f,i,packed,mask)
        maps=embed(model,s,q)
        if not f and phase==1:
            old=torch.load(ROOT/f'exp005_deep_01/features/{i:04}.pt',map_location='cpu',weights_only=False)
            similarity=float((flat(old['raw'].cuda()[0])*flat(maps[0,1])).sum(1).mean())
            assert similarity>.999,similarity
            del old
        else:similarity=1.
        result={}
        if phase==1:result['cycle_reference']=measure(top,gt,miss)
        for key,y,post in (stage1 if phase==1 else stage2)(model,maps,s,q,mask):
            assert y.shape==gt.shape and y.dtype==torch.bool
            result[key+'__pre']=measure(y,gt,miss)
            if post:result[key+'__crf']=measure(refine(crf,q,y),gt,miss)
        X=torch.stack(list(result.values())).cpu().numpy()
        tmp=out.with_suffix('.back.tmp' if reverse else '.tmp')
        with tmp.open('wb') as buf:
            np.savez(buf,index=i,names=list(result),X=X,area=int(downsample_mask(mask[:,None],64,64).sum()),miss=int(miss.sum()),similarity=similarity)
        if not out.exists():tmp.replace(out)
        else:
            with np.load(out) as prev:
                assert prev['index']==i and np.array_equal(prev['names'],list(result))
                print('overlap',f,i,int(abs(prev['X']-X).max()),flush=True)
            tmp.unlink()
        done+=1
        if done<=3 or done%100==0:print(f,i,done,round(time.time()-start,2),torch.cuda.max_memory_allocated()//1048576,flush=True)
    print('DONE',done,flush=True)
if __name__=='__main__':main()
