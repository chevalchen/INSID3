"""Independent inferences, no shared feature or CRF cache during timing."""
import csv,subprocess,os,platform,time
from controls import *
from cycle import Cut,reference,glas,interp_mask
BEST=Path('winner.txt').read_text().strip()
family,step,gate=parse(BEST)
TAGS=['wtc_repro','kde_glas','old','valley',key(family,step,'free'),'U'+BEST[1:],BEST]
TAGS+=['fixedCM9','fixedUM9']

def sync():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


@torch.no_grad()
def timed(tag,model,crf,s,q,mask):
    torch.cuda.reset_peak_memory_stats()
    t0=sync()
    maps=embed(model,s,q)
    t1=sync();cal=component=0.
    if tag=='wtc_repro':
        pre=reference(Cut,model,maps,s,q,mask)
    else:
        p=Prior(model,maps,mask,q)
        if tag=='kde_glas':
            if p.n in (0,4096):pre=p.predict('bg-0-deb-kde-free')
            else:pre=interp_mask(p.signal,p.gate(1),glas(p.signal))
        elif tag=='old':pre=p.predict('bg-0-deb-kde-free')
        elif tag=='valley':
            u=valley(oldfield(p)[1]);pre=decode(u,torch.ones_like(u,dtype=torch.bool))[0]
        elif tag.startswith('fixed'):
            if tag.startswith('fixedC'):
                b0=sync();_=p.beta;cal=(sync()-b0)/1e6
            u=p.trace(tag[5:],4,oldfield(p)[1])[-1][0]
            pre=decode(u,torch.ones_like(u,dtype=torch.bool))[0]
        else:
            f,t,g=parse(tag)
            if f[0]=='C':
                b0=sync();_=p.beta;cal=(sync()-b0)/1e6
            u=p.trace(f,t)[-1][0]
            if g=='free':v=torch.ones_like(u,dtype=torch.bool)
            else:
                b0=sync()
                u,v=apply_component(u,p.filters(u[None],[g])[g][0],g)
                component=(sync()-b0)/1e6
            pre=decode(u,v)[0]
        del p
    t2=sync()
    post=refine(crf,q,pre)
    t3=sync()
    times=[(b-a)/1e6 for a,b in [(t0,t1),(t1,t2),(t2,t3),(t1,t3),(t0,t2),(t0,t3)]]
    return times+[times[1]-component-cal,cal,component,torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20],pre,post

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
    labels=['backbone_ms','head_ms','crf_ms','postprocess_ms','pre_total_ms','total_ms','field_decode_ms','calibration_ms','component_ms','peak_mib','reserved_mib']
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
                    counts=[int(x) for p in [pre,post] for x in [(p & gt).sum(),(p&~gt).sum(),(~p & gt).sum()]]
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
