"""One-shot transfer of fixed PASCAL-Part rules, with full reverse inference."""
from concurrent.futures import ThreadPoolExecutor
import sys,time,random,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from data import read
here=Path(__file__).resolve().parent
exp_root=Path('/data6/chensq/UFSAM2/insid3_round1')
sys.path[:0]=[str(here.parents[1]/'EXP-008'),str(exp_root/'exp008_adapt_01')]
from run_exp008 import agglom_cut_tau,tree,zca_matrix,prepare_signals,seed_and_aggregate,LEVELS,TAU

def predict(sr,sd,qr,qd,m,raw,qt,st):
    ident=prepare_signals(sd,qd,m)
    def agg(sig,x,y,l,h):
        return seed_and_aggregate(sig,x,y,l,int(l.max())+1,h,False).flatten()
    baseline=agg(ident,qd,qr,raw,.2)
    valid=bool(m.any() and (~m).any())
    s,q=sd,qd
    if valid:
        fg,bg=sd[m],sd[~m]
        u,v=fg-fg.mean(0),bg-bg.mean(0)
        w=zca_matrix(*torch.linalg.eigh((u.T@u+v.T@v)/4096.),.4)
        qbg=qd[~ident['cm_flat']]
        mu=qbg.mean(0) if len(qbg) else bg.mean(0)
        s=F.normalize((sd-.5*bg.mean(0))@w,dim=1)
        q=F.normalize((qd-.5*mu)@w,dim=1)
    sig=prepare_signals(s,q,m)
    def iou(g):return float((g&m).sum()/(g|m).sum().clamp_min(1))
    grids=[];scores=[]
    for t in TAU:
        for h in LEVELS['qbg05']:
            g=agg(sig,q,qr,qt[t],h)
            grids.append(g)
            if not g.any():
                scores.append(0.)
                continue
            proto=F.normalize(q[g].mean(0),dim=0)
            sim=s@proto
            f=sim>0
            if not f.any():f=sim>torch.quantile(sim,.9)
            cm=f & g[sig['rev']]
            back=dict(empty=False,ref_proto=proto,fg_sim=sim,cm_flat=cm)
            e=agg(back,s,sr,st[t],h)
            scores.append((iou(cm)+iou(e))/2)
    pool=torch.stack(grids)
    three=pool[np.argsort(-np.array(scores),kind='stable')[:3]]
    top=three[0];union=three.any(0);core=three.all(0)
    main=add2=halo=direct=top
    if valid:
        yes=[];nn=[]
        for a,b in [(sd,qd),(s,q),(sr,qr)]:
            mat=b@a.T
            p=mat[:,m];n=mat[:,~m]
            yes.append(p.topk(min(5,p.shape[1]),1).values.mean(1)>n.topk(min(5,n.shape[1]),1).values.mean(1))
            nn.append(m[mat.argmax(1)])
        local=core|(union&yes[0])
        main=three[((three&local).sum(1).double()/(three|local).sum(1).clamp_min(1)).argmax()]
        direct=core|(union&yes[2])
        pos=torch.stack(yes).sum(0)
        add2=top|(union&(pos>=2))
        near=F.max_pool2d(union.float().reshape(1,1,64,64),3,1,1).flatten().bool()
        halo=add2|(~pool.any(0)&near&(pos==3)&torch.stack(nn).all(0))
    area=float(m.float().mean())
    return dict(original=baseline,cycle=top,main=main,upper=union,add2=add2,halo=halo,
                area_three=direct if area<.05 else add2 if area<.20 else union)

@torch.no_grad()
def main():
    rank,workers=map(int,sys.argv[1:3])
    plan=json.loads(Path('plan.json').read_text())
    rows=Path('rows')
    rows.mkdir(exist_ok=True)
    repo = exp_root / "area_e08b4be_01"
    sys.path.insert(0, str(repo))
    from models.insid3 import INSID3
    from utils.data import downsample_mask, load_image, load_mask
    from utils.refinement import crf_refine, init_crf, upsample_mask

    # Deterministic/TF32 flags matching official INSID3 BEFORE building positional basis
    weight = exp_root / "attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    assert weight.is_file() and weight.stat().st_size > 1_000_000_000
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.hub.set_dir(str(exp_root / "hub"))
    enc = torch.hub.load(str(exp_root / "dinov3"), "dinov3_vitl16", source="local", weights=str(weight))
    model = INSID3(enc, resize_to_orig_size=False, mask_refiner="bilinear").cuda().eval()
    crf_mod, band_px, p_core = init_crf(640, "cuda")


    pool=ThreadPoolExecutor(3)
    start=time.time()
    done=0
    for i in range(rank,len(plan),workers):
        if plan[i][0]=='pin' and plan[i][3]==2453:continue
        path=rows/f'{i}.json'
        if path.exists():continue
        sup_img,sup_mask_np,qry_img,y,c,qn,sn=read(plan[i])
        assert qn!=sn
        sup_tensor, _ = load_image(sup_img, model._transform, "cuda")
        qry_tensor, _ = load_image(qry_img, model._transform, "cuda")
        imgs = torch.cat([sup_tensor, qry_tensor], dim=0).unsqueeze(0)  # (1, 2, 3, 1024, 1024)
        fmaps = model._extract_features(imgs)
        fmaps_norm = F.normalize(fmaps, p=2, dim=2)
        fmaps_deb = model._debias_features(fmaps_norm)

        sr=F.normalize(fmaps_norm[0,0].flatten(1).T.float(),dim=1)
        qry_raw = F.normalize(fmaps_norm[0, 1].flatten(1).T.float(), p=2, dim=1)
        sup_deb = F.normalize(fmaps_deb[0, 0].flatten(1).T.float(), p=2, dim=1)
        qry_deb = F.normalize(fmaps_deb[0, 1].flatten(1).T.float(), p=2, dim=1)

        sup_mask_t = load_mask(torch.from_numpy(sup_mask_np).float(), 1024, "cuda").unsqueeze(1)
        mask_s = downsample_mask(sup_mask_t, 64, 64).squeeze()
        mask_s_flat = mask_s.reshape(-1).bool()


        a=pool.submit(agglom_cut_tau,qry_raw,.6)
        b=pool.submit(tree,qry_deb)
        d=pool.submit(tree,sup_deb)
        raw=torch.as_tensor(a.result()[0],device='cuda')
        pred=predict(sr,sup_deb,qry_raw,qry_deb,mask_s_flat,raw,b.result(),d.result())
        truth=load_mask(torch.from_numpy(y).float(),1024,'cuda').squeeze().bool()
        crf_image=F.interpolate(qry_tensor,size=(640,640),mode='bilinear',align_corners=False)
        def measure(y):
            tp=(y&truth).sum(dtype=torch.int32)
            return torch.stack([tp,y.sum(dtype=torch.int32)-tp,truth.sum(dtype=torch.int32)-tp])
        # Reuse identical grid outputs within this episode.
        memo={}; vals={}
        for key in pred:
            g=pred[key].reshape(64,64)
            code=g.cpu().numpy().tobytes()
            if code not in memo:
                pre=measure(upsample_mask(g,1024,1024))
                if g.any() and not g.all():
                    refined=crf_refine(crf_mod,band_px,p_core,crf_image,upsample_mask(g,640,640))
                    post=measure(upsample_mask(refined,1024,1024))
                else:post=pre
                memo[code]=pre,post
            vals[key+'__pre'],vals[key+'__crf']=memo[code]

        record=dict(index=i,data=plan[i][0],fold=plan[i][1],cls=c,q=qn,s=sn,gt=int(truth.sum()),
                    area=int(mask_s_flat.sum()),counts={k:v.tolist() for k,v in vals.items()})
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(record))
        tmp.replace(path)
        done+=1
        if done<=3 or done%100==0:
            print(i,done,round(time.time()-start,1),torch.cuda.max_memory_allocated()//1048576,flush=True)
    print('done',rank,done,flush=True)
if __name__=='__main__':main()
