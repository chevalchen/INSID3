"""One process, no evaluation, archive reads or image decoding inside the timer."""
import csv,subprocess,os,platform
from variants import Pair,predict
from run_exp010 import *
from run_exp008 import agglom_cut_tau,tree,zca_matrix,prepare_signals,seed_and_aggregate,LEVELS,TAU
BEST=Path('winner.txt').read_text().strip()
LOCK=json.loads(Path('lock.json').read_text())
TAGS=['insid3_orig','exp008_cyc_both',*REF,*dict.fromkeys([BEST,LOCK['wtc'],LOCK['bidir']])]
def old_method(name,sr,qr,sd,qd,m):
    ident=prepare_signals(sd,qd,m)
    def agg(sig,x,y,l,h):
        return seed_and_aggregate(sig,x,y,l,int(l.max())+1,h,False).flatten()
    if name=="insid3_orig":
        raw=torch.as_tensor(agglom_cut_tau(qr,.6)[0],device="cuda")
        return agg(ident,qd,qr,raw,.2).view(64,64)
    qt,st=tree(qd),tree(sd)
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

    return pool[np.argmax(scores)].view(64,64)

def infer(tag,model,maps,s,q,mask):
    if tag in REF:
        return reference(FROST if tag==REF[0] else Cut,model,maps,s,q,mask),None
    if tag not in TAGS[:2]:
        return predict(Pair(model,maps,mask,q),tag),None
    feat=fields(model,maps,mask,False)
    if tag in TAGS[:2]:
        grid=old_method(tag,*feat[:5])
        return upsample_mask(grid,1024,1024),grid

def sync():
    torch.cuda.synchronize()
    return time.perf_counter_ns()

@torch.no_grad()
def timed(tag,model,crf,s,q,mask):
    torch.cuda.reset_peak_memory_stats()
    t0=sync()
    maps=embed(model,s,q)
    t1=sync()
    pre,grid=infer(tag,model,maps,s,q,mask)
    t2=sync()
    if grid is not None:
        post=pre
        if grid.any() and not grid.all():
            im=F.interpolate(q,(640,640),mode='bilinear',align_corners=False)
            post=upsample_mask(crf_refine(*crf,im,upsample_mask(grid,640,640)),1024,1024)
    else:post=refine(crf,q,pre)
    t3=sync()
    times=[(b-a)/1e6 for a,b in [(t0,t1),(t1,t2),(t2,t3),(t1,t3),(t0,t2),(t0,t3)]]
    return times+[torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20],pre,post

def foreign():
    ids=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-compute-apps=pid','--format=csv,noheader'],text=True)
    return [int(s) for s in ids.split() if s.isdigit() and int(s)!=os.getpid()]

def main():
    def wait_idle():
        while foreign():
            time.sleep(10)
    wait_idle()
    model,crf=init()
    dest=Path('results');dest.mkdir(exist_ok=True)
    labels=['backbone_ms','head_ms','crf_ms','postprocess_ms','pre_total_ms','total_ms','peak_mib','reserved_mib']
    stats={tag:[] for tag in TAGS}
    with (dest/'latency_pairs.csv').open('w',newline='') as file:
        w=csv.writer(file);w.writerow(['index','tag',*labels,'pre_tp','pre_fp','pre_fn','post_tp','post_fp','post_fn'])
        i=-10
        while i<200:
            wait_idle()
            s,q,m,packed=sample(model,0,i%200)
            if i%10==0:print(i,flush=True)
            batch=[]
            for j in range(len(TAGS)):
                tag=TAGS[(j+i)%len(TAGS)]
                data,pre,post=timed(tag,model,crf,s,q,m)
                if i>=0:
                    gt=torch.as_tensor(np.unpackbits(packed).reshape(1024,1024),device='cuda').bool()
                    counts=[int(x) for p in [pre,post] for x in measure(p,gt,gt)[:3]]
                    batch.append((tag,data,counts))
                    del gt
                del pre,post
            if foreign():
                print('retry after contention',i,flush=True)
                continue
            for tag,data,counts in batch:
                stats[tag].append(data)
                w.writerow([i,tag,*data,*counts])
            file.flush()
            i+=1
    with (dest/'latency.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['tag','n',*labels,'total_p50','total_p95','total_sd','gpu','torch','cuda','cpu','selected'])
        for tag,rows in stats.items():
            a=np.array(rows);v=a.mean(0);v[-2:]=a[:,-2:].max(0)
            w.writerow([tag,len(rows),*v,*np.percentile(a[:,5],[50,95]),a[:,5].std(),torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,platform.processor(),BEST])
    print('BENCH_DONE')
if __name__=='__main__':main()
