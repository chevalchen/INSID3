from run14 import *
import os,csv,subprocess

def foreign():
    rows=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-compute-apps=pid','--format=csv,noheader'],text=True)
    return any(s.isdigit() and int(s)!=os.getpid() for s in rows.split())

def sync():
    torch.cuda.synchronize()
    return time.perf_counter_ns()

@torch.no_grad()
def timed(model,crf,s,q,m,k):
    torch.cuda.reset_peak_memory_stats()
    t0=sync()
    maps=embed(model,s,q)
    t1=sync()
    p=Prior(model,maps,m,q)
    u=field(p)[-1][0]
    t2=sync()
    if p.n not in (0,4096) and k!='base':
        if k=='plus25':u=u+.25
        elif k=='plus50':u=u+.5
        elif k=='evidence':
            _,g,*_=decide(p,u)
            u=u+.5*g*(u>0).any()
        else:
            d,g,*_=decide(p,u)
            u=u+(d if k=='iou' else d*g)
    t3=sync()
    pre=masks(u)[0]
    del p
    t4=sync()
    post=refine(crf,q,pre)
    t5=sync()
    return pre,post,[(b-a)/1e6 for a,b in [(t0,t1),(t1,t2),(t2,t3),(t3,t4),(t1,t4),(t4,t5),(t0,t5)]]+[torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]

def main():
    while foreign():time.sleep(15)
    model,crf=init()
    if sys.argv[1:] not in ([],['--extra']):raise ValueError(sys.argv)
    extra='--extra' in sys.argv
    names=['base','evidence','plus50'] if extra else ['base','plus25','iou','joint']
    prefix='results/extra' if extra else 'results/latency'
    labels='backbone field decision decode head crf total peak reserved'.split()
    with open(prefix+'_pairs.csv','x',newline='') as h:
        w=csv.writer(h)
        w.writerow(['index','tag',*labels,'pre_tp','pre_fp','pre_fn','tp','fp','fn'])
        i=-10
        while i<200:
            if foreign():
                time.sleep(15)
                continue
            s,q,m,packed=sample(model,0,i%200)
            batch=[]
            for j in range(len(names)):
                k=names[(i+j)%len(names)]
                y,z,t=timed(model,crf,s,q,m,k)
                gt=torch.tensor(np.unpackbits(packed).reshape(1024,1024),device='cuda').bool()
                batch.append([i,k,*t,*counts(torch.stack([y,z]),gt).flatten().tolist()])
                del y,z,gt
            if foreign():continue
            if i>=0:w.writerows(batch)
            if i%10==0:print(i,flush=True)
            h.flush()
            i+=1
    rows=list(csv.DictReader(open(prefix+'_pairs.csv')))
    common=set(range(200))-{int(r['index']) for r in rows if int(r['pre_tp'])+int(r['pre_fp']) in (0,1024**2)}
    with open(prefix+'.csv','x',newline='') as h:
        w=csv.writer(h)
        w.writerow(['tag',*labels,'p50','p95','common_n','common_ms','skip','gpu','torch','card'])
        for k in names:
            data=[r for r in rows if r['tag']==k]
            assert [int(r['index']) for r in data]==list(range(200))
            a=np.array([[float(r[l]) for l in labels] for r in data])
            w.writerow([k,*a[:,:7].mean(0),*a[:,7:].max(0),*np.percentile(a[:,6],[50,95]),len(common),a[sorted(common),6].mean(),sum(a[:,5]<5),torch.cuda.get_device_name(),torch.__version__,os.environ['CUDA_VISIBLE_DEVICES']])
    if extra:
        r=dict(np.load('fold0p2.npz'))
        for k in names:
            vals=np.array([[int(row[p+c]) for p in ('pre_','') for c in ('tp','fp','fn')] for row in rows if row['tag']==k])
            err=abs(vals.reshape(200,2,3)-r['X'][:200,r['names'].tolist().index(k)])
            print(k,'max_abs',err.max(),'different',err.any(2).any(1).sum())
    print('BENCH_DONE')
if __name__=='__main__':main()
