"""EXP-008. Frozen INSID3 and official CRF, with EXP-007c preprocessing."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.cluster._agglomerative import _hc_cut
import torch
import torch.nn.functional as F

from groups import *

def cluster_prototypes_tensor(feats_gpu: torch.Tensor, lbl_t: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.zeros((k, feats_gpu.shape[1]), device=feats_gpu.device, dtype=torch.float32)
    out.index_add_(0, lbl_t, feats_gpu)
    counts = torch.bincount(lbl_t, minlength=k).clamp_min(1).float().unsqueeze(1)
    return F.normalize(out / counts, p=2, dim=1)


def agglom_cut_tau(feats_gpu: torch.Tensor, tau: float) -> tuple[np.ndarray, int]:
    sim = (feats_gpu @ feats_gpu.T).clamp(-1.0, 1.0)
    dist_mat = (1.0 - sim).cpu().numpy()
    np.fill_diagonal(dist_mat, 0.0)
    condensed = np.clip(squareform(dist_mat, checks=False), 0.0, 2.0)
    z = linkage(condensed, method="average")
    ch = z[:, :2].astype(np.int64)
    dists = z[:, 2].astype(np.float64)
    k = int(np.count_nonzero(dists >= (1.0 - tau))) + 1
    k = min(max(k, 1), feats_gpu.shape[0])
    labels = np.zeros(feats_gpu.shape[0], dtype=np.int64) if k <= 1 else _hc_cut(k, ch, feats_gpu.shape[0]).astype(np.int64)
    return labels, k


def zca_matrix(evals: torch.Tensor, evecs: torch.Tensor, alpha: float) -> torch.Tensor:
    ev = evals.clamp_min(0.0)
    s1 = ev[-1].clamp_min(1e-6)
    return (evecs * (ev + alpha * s1).rsqrt().unsqueeze(0)) @ evecs.T


def prepare_signals(sup_f: torch.Tensor, qry_f: torch.Tensor, mask_s_flat: torch.Tensor) -> dict:
    if int(mask_s_flat.sum().item()) == 0:
        empty = torch.zeros(4096, device=qry_f.device, dtype=torch.bool)
        return {"empty": True, "ref_proto": None, "fg_sim": torch.zeros(4096, device=qry_f.device), "cm_flat": empty}
    ref_proto = F.normalize(sup_f[mask_s_flat].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
    fg_sim = qry_f @ ref_proto
    fwd = fg_sim > 0.0
    if not fwd.any():
        fwd = fg_sim > torch.quantile(fg_sim, 0.9)
    matrix=qry_f @ sup_f.T
    best_idx = matrix.argmax(dim=1)
    bwd = mask_s_flat[best_idx]
    return {"rev":matrix.argmax(dim=0), "empty": False, "ref_proto": ref_proto, "fg_sim": fg_sim, "cm_flat": fwd & bwd}


def seed_and_aggregate(
    sig: dict,
    qry_f: torch.Tensor,
    intra_f: torch.Tensor,
    lbl_t: torch.Tensor,
    k: int,
    mth: float = 0.2,
    relative: bool = False,
    cm_override: torch.Tensor | None = None,
) -> torch.Tensor:
    cm_flat = sig["cm_flat"] if cm_override is None else cm_override
    if sig["empty"] or not cm_flat.any():
        return cm_flat.reshape(64, 64)
    counts_all = torch.bincount(lbl_t, minlength=k).float().clamp_min(1.0)
    counts_cand = torch.bincount(lbl_t[cm_flat], minlength=k).float()
    matched = counts_cand > 0
    if not matched.any():
        return cm_flat.reshape(64, 64)

    area_weights = counts_cand / counts_all
    cluster_protos = cluster_prototypes_tensor(qry_f, lbl_t, k)
    cross_proto = cluster_protos @ sig["ref_proto"]
    seed_id = int(torch.where(matched, cross_proto, torch.full_like(cross_proto, -1e9)).argmax().item())

    intra_protos = cluster_prototypes_tensor(intra_f, lbl_t, k)
    intra_sim = intra_protos @ intra_protos[seed_id]

    cross_sum = torch.zeros(k, device=qry_f.device, dtype=torch.float32)
    cross_sum.index_add_(0, lbl_t, sig["fg_sim"])
    cross_sim = cross_sum / counts_all

    if relative:
        sv = float(cross_sim[seed_id].item())
        cross_eff = cross_sim / sv if sv > 1e-4 else torch.zeros_like(cross_sim)
    else:
        cross_eff = cross_sim

    combined = cross_eff * intra_sim
    area_weights[seed_id] = 1.0
    combined = combined * area_weights
    return (combined > mth)[lbl_t].reshape(64, 64)


def cuts(ch,d):
    return {t:torch.as_tensor(_hc_cut(int((d>=1-t/100).sum())+1,ch.astype(np.int64),4096),device='cuda',dtype=torch.long) for t in TAU}

def tree(x):
    z=linkage(squareform((1-(x@x.T).clamp(-1,1)).cpu().numpy(),checks=False),method='average')
    return cuts(z[:,:2],z[:,2])

def predict(sr,sd,qr,qd,m,raw,qtrees,strees,seed):
    # No evaluation labels in this function.
    out={}; scores=[]; params=[]
    rng=np.random.default_rng(seed)
    ident=prepare_signals(sd,qd,m)
    ops={'ident':(sd,qd)}
    if m.any() and (~m).any():
        fg,bg=sd[m],sd[~m]
        u,v=fg-fg.mean(0),bg-bg.mean(0)
        eig=torch.linalg.eigh((u.T@u+v.T@v)/4096.)
        w=zca_matrix(*eig,.15)
        norm=lambda x:F.normalize(x,dim=1)
        ops['nocent']=norm(sd@w),norm(qd@w)
        w=zca_matrix(*eig,.4)
        qbg=qd[~ident['cm_flat']]
        mu=qbg.mean(0) if len(qbg) else bg.mean(0)
        ops['qbg05']=norm((sd-.5*bg.mean(0))@w),norm((qd-.5*mu)@w)
    else:ops.update(nocent=(sd,qd),qbg05=(sd,qd))
    ratio=float(m.float().mean())
    u=np.clip((ratio-.05)/.35,0,1)
    intra=float(sr[m].mean(0).norm()) if ratio else 0.
    def agg(sig,x,y,l,th,rel):
        return seed_and_aggregate(sig,x,y,l,int(l.max())+1,th,rel)
    out[BASE[0]]=agg(ident,qd,qr,raw,.2,False)
    def iou(g):
        return float((g&m).sum()/(g|m).sum().clamp_min(1))
    for j,(b,levels) in enumerate(LEVELS.items()):
        s,q=ops[b]
        sig=ident if j==0 else prepare_signals(s,q,m)
        nn=sig.get('rev')
        relative=b=='nocent'
        cross=float(s[m].mean(0).norm()) if ratio else 0.
        coh=lambda a:float(np.clip(a*cross*intra,.04,.25))
        area=[.22-.12*u,.15-.09*u,.34-.16*u][j]
        joint=coh(.46-.2*u)
        params.append([ratio,cross,intra,area,joint])
        prefix=b+'__'
        def forward(t,h,r):return agg(sig,q,qr,qtrees[t],h,r)
        for name,h in [('coh32',coh(.32)),('coh42',coh(.42)),('area',area),('joint',joint)]:
            out[prefix+'ada_'+name]=forward(80,h,relative and name=='area')
        grids=[]; sc=[]
        for t,h,r in [(t,h,relative) for t in TAU for h in levels]+[(80,joint,False)]:
            g=forward(t,h,r) if len(grids)<9 else out[prefix+'ada_joint']
            grids.append(g)
            if not g.any():
                sc.append([0.,0.]);continue
            proto=F.normalize(q[g.flatten()].mean(0),dim=0)
            sim=s@proto
            f=sim>0
            if not f.any():f=sim>torch.quantile(sim,.9)
            cm=f & g.flatten()[nn]
            back=dict(empty=False,ref_proto=proto,fg_sim=sim,cm_flat=cm)
            e=agg(back,s,sr,strees[t],h,r)
            sc.append([iou(cm),iou(e.flatten())])
        a=np.array(sc)
        a=np.column_stack((a,a.mean(1)))
        scores.append(a)
        for k in range(9):out[fixed(b,k)]=grids[k]
        out[prefix+'pool9_rand']=grids[rng.integers(9)]
        out[prefix+'pool9_vote']=torch.stack(grids[:9]).sum(0)>=5
        for k,name in enumerate(SC):
            for pool,ids in POOLS.items():
                out[prefix+'cyc_'+name+'_'+pool]=grids[ids[a[ids,k].argmax()]]
        if j!=2:out[prefix+'ada_cyc_both']=grids[a[:,2].argmax()]
        if not j:out[BASE[1]],out[BASE[2]]=grids[3:5]
        else:out[BASE[4 if j==1 else 3]]=forward(80,.12 if j==1 else .30,relative)
    return out,np.array(scores),np.array(params)

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, choices=range(4))
    parser.add_argument("--exp-root", type=Path, default=Path("/data6/chensq/UFSAM2/insid3_round1"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lo", type=int, default=0)
    parser.add_argument("--hi", type=int, default=2500)
    args = parser.parse_args()

    exp_root = args.exp_root.resolve()
    out_dir = args.out_dir.resolve()
    rows_dir = out_dir / f"rows_fold{args.fold}"
    rows_dir.mkdir(parents=True, exist_ok=True)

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

    if args.fold == 0:
        manifest_bytes = (exp_root / "insid3_run01/full/manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(manifest_bytes).hexdigest() == "a2e8b06d999bf007ce2660d77cd36f528a278c7676a2e3b38bd693ffb7908456"
        n_total = 2500
        snap003 = {int(f.stem): f for f in (exp_root / "exp003_tree_01").glob("*/snap/*.npz")}
        exp005_dir = exp_root / "exp005_deep_01"
        with np.load(exp005_dir / "counts2500.zip", allow_pickle=False) as c5:
            groups5 = list(c5["groups"])
        idx5_tau60 = groups5.index("tau60")
        idx5_deb80 = groups5.index("deb_tau80")
    else:
        n_total = N[args.fold]
        fold1_snaps = (exp_root/'exp007c_f01_01' if args.fold==1 else out_dir)/f'fold{args.fold}_snaps'

    hi = min(args.hi, n_total)
    start = time.time()
    done = 0
    for i in range(args.lo, hi):
        row_path = rows_dir / f"{i:04}.npz"
        if row_path.exists():
            done += 1
            continue

        if args.fold == 0:
            feat5 = torch.load(exp005_dir / f"features/{i:04}.pt", map_location="cpu", weights_only=False)
            qry_raw = F.normalize(feat5["raw"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
            qry_deb = F.normalize(feat5["deb"].cuda()[0].flatten(1).T.float(), p=2, dim=1)
            qt=cuts(*feat5['deb_tree'][:2])
            ref5 = feat5["ref"].cuda().float()
            with np.load(exp005_dir / f"rows/{i:04}.npz") as r5:
                z_tau60 = r5["z"][idx5_tau60]
                z_deb80 = r5["z"][idx5_deb80]
            with np.load(snap003[i]) as s3:
                sup_img = Image.fromarray(s3["support"])
                qry_img = Image.fromarray(s3["query"])
                sup_mask_np = s3["supmask"].astype(np.uint8)
                gt_packed = s3["gt"]

            sup_tensor, _ = load_image(sup_img, model._transform, "cuda")
            qry_tensor, _ = load_image(qry_img, model._transform, "cuda")
            sup_fmap = model._extract_features(sup_tensor.unsqueeze(0))
            sup_fmap_norm = F.normalize(sup_fmap, p=2, dim=2)
            sr=F.normalize(sup_fmap_norm[0,0].flatten(1).T.float(),dim=1)
            sup_deb_map = model._debias_features(sup_fmap_norm)[:, 0]
            sup_deb = F.normalize(sup_deb_map[0].flatten(1).T.float(), p=2, dim=1)

            sup_mask_t = load_mask(torch.from_numpy(sup_mask_np).float(), 1024, "cuda").unsqueeze(1)
            mask_s = downsample_mask(sup_mask_t, 64, 64).squeeze()
            mask_s_flat = mask_s.reshape(-1).bool()
            if int(mask_s_flat.sum().item()) > 0:
                p_chk = F.normalize(sup_deb[mask_s_flat].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
                assert float((p_chk * ref5.squeeze(1)).sum().item()) > 0.9999

            lbl_tau60 = torch.as_tensor(z_tau60, device="cuda", dtype=torch.long)
            k_tau60 = int(z_tau60.max()) + 1
            lbl_deb80 = torch.as_tensor(z_deb80, device="cuda", dtype=torch.long)
            k_deb80 = int(z_deb80.max()) + 1
        else:
            with np.load(fold1_snaps / f"{i:04}.npz") as s1:
                sup_img = Image.fromarray(s1["support"])
                qry_img = Image.fromarray(s1["query"])
                sup_mask_np = s1["supmask"].astype(np.uint8)
                gt_packed = s1["gt"]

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

            z_tau60, k_tau60 = agglom_cut_tau(qry_raw, 0.60)
            qt=tree(qry_deb)
            lbl_tau60=torch.as_tensor(z_tau60,device='cuda',dtype=torch.long)
        assert mask_s.shape==(64,64)
        if args.fold==0:assert torch.equal(lbl_deb80,qt[80])
        st=tree(sup_deb)
        pred,sc,params=predict(sr,sup_deb,qry_raw,qry_deb,mask_s_flat,lbl_tau60,qt,st,args.fold*10000+i)
        crf_image=F.interpolate(qry_tensor,size=(640,640),mode='bilinear',align_corners=False)
        truth=torch.as_tensor(np.unpackbits(gt_packed).reshape(1024,1024),device='cuda').bool()
        def measure(y):
            tp=(y&truth).sum(dtype=torch.int32)
            return torch.stack([tp,y.sum(dtype=torch.int32)-tp,truth.sum(dtype=torch.int32)-tp])
        # Reuse identical grid outputs within this episode.
        memo={}; vals={}
        for key in sorted(pred,key=lambda k:k not in CRF):
            g=pred[key]
            code=g.cpu().numpy().tobytes()
            if code not in memo:
                pre=measure(upsample_mask(g,1024,1024))
                post=None
                if key in CRF:
                    if g.any() and not g.all():
                        refined=crf_refine(crf_mod,band_px,p_core,crf_image,upsample_mask(g,640,640))
                        post=measure(upsample_mask(refined,1024,1024))
                    else:post=pre
                memo[code]=pre,post
            vals[key+'__pre'],vals[key+'__crf']=memo[code]
        for b in LEVELS:
            pool=torch.stack([vals[fixed(b,k)+'__pre'] for k in range(9)])
            vals[b+'__pool9_oracle__pre']=pool[(pool[:,0].double()/pool.sum(1).clamp_min(1)).argmax()]
        counts=torch.stack([vals[k] for k in NAMES]).cpu().numpy()
        tmp=row_path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,index=i,counts=counts,scores=sc,params=params)
        tmp.replace(row_path)
        done+=1
        if done<=3 or done%50==0 or i==hi-1:
            print(args.fold,i,done,round(time.time()-start,1),torch.cuda.max_memory_allocated()//1048576,flush=True)
if __name__=='__main__':main()
