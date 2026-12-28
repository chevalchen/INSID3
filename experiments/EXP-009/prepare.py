"""Regenerate EXP-008's nine D2 grids, local witnesses and reverse mappings once."""
import argparse, hashlib, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'EXP-008'),str(here.parent/'exp008_adapt_01')]
from run_exp008 import cuts, tree, zca_matrix, prepare_signals, seed_and_aggregate
from groups import fixed,TAU,LEVELS,N

def compute(sr,sd,qr,qd,m,qt):
    s,q=sd,qd
    if m.any() and (~m).any():
        initial=prepare_signals(sd,qd,m)
        fg,bg=sd[m],sd[~m]
        u,v=fg-fg.mean(0),bg-bg.mean(0)
        w=zca_matrix(*torch.linalg.eigh((u.T@u+v.T@v)/4096.),.4)
        qbg=qd[~initial['cm_flat']]
        mu=qbg.mean(0) if len(qbg) else bg.mean(0)
        s=F.normalize((sd-.5*bg.mean(0))@w,dim=1)
        q=F.normalize((qd-.5*mu)@w,dim=1)
    sig=prepare_signals(s,q,m)
    grids=torch.stack([seed_and_aggregate(sig,q,qr,qt[t],int(qt[t].max())+1,h,False)
                       for t in TAU for h in LEVELS['qbg05']]).flatten(1)
    # All three evaluation spaces see the exact same hypotheses.
    gap=[];reverse=[];nearest=[];back=[]
    for a,b in [(sd,qd),(s,q),(sr,qr)]:
        mat=b@a.T
        j=mat.argmax(0)
        reverse.append(j)
        nearest.append(mat.argmax(1))
        if m.any() and (~m).any():
            p=mat[:,m];n=mat[:,~m]
            margin=p.topk(min(5,p.shape[1]),1).values.mean(1)-n.topk(min(5,n.shape[1]),1).values.mean(1)
        else:margin=torch.zeros(4096,device=b.device)
        gap.append(margin)
        masks=[]
        for g in grids:
            if not g.any():masks.append(torch.zeros_like(m));continue
            sim=a@F.normalize(b[g].mean(0),dim=0)
            f=sim>0
            if not f.any():f=sim>torch.quantile(sim,.9)
            masks.append(f & g[j])
        back.append(torch.stack(masks))
    pack=lambda z:np.packbits(z.cpu().numpy(),axis=-1)
    return grids,dict(grid=pack(grids),sup=pack(m),back=pack(torch.stack(back)),
        gap=torch.stack(gap).cpu().numpy(),rev=torch.stack(reverse).short().cpu().numpy(),
        nn=torch.stack(nearest).short().cpu().numpy())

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
    old=exp_root/"exp008_adapt_01"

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
        fold1_snaps = (exp_root/'exp007c_f01_01' if args.fold==1 else old)/f'fold{args.fold}_snaps'

    with np.load(old/f'counts_fold{args.fold}.zip') as z:
        idx=[list(z['configs']).index(fixed('qbg05',k)+'__pre') for k in range(9)]
        hist=z['counts'][:,idx]; scores=z['scores'][:,1,:9]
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

            qt=tree(qry_deb)
        assert mask_s.shape==(64,64)
        if args.fold==0:assert torch.equal(qt[80],lbl_deb80)
        grids,data=compute(sr,sup_deb,qry_raw,qry_deb,mask_s_flat,qt)
        gt=torch.as_tensor(np.unpackbits(gt_packed).reshape(1024,1024),device='cuda').bool()
        pred=F.interpolate(grids.view(9,1,64,64).float(),size=(1024,1024),mode='bilinear',align_corners=False)[:,0]>.5
        cnt=torch.stack([(pred & gt).sum((1,2)),(pred & ~gt).sum((1,2)),(~pred & gt).sum((1,2))],1).cpu().numpy()
        delta=cnt-hist[i]
        tmp=row_path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,**data,index=i,gt=gt_packed,counts=cnt.astype('int32'),delta=delta.astype('int32'),scores=scores[i])
        tmp.replace(row_path)
        done+=1
        if done in (1,5) or done%100==0 or i==hi-1 or delta.any():
            print(args.fold,i,done,round(time.time()-start,1),'maxdiff',abs(delta).max(),flush=True)

if __name__=='__main__':main()
