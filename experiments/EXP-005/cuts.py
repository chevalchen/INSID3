"""Read-only partitions. Inputs exclude evaluation masks and part names."""
import heapq
import numpy as np
from functools import lru_cache
N=4096
GLOBAL=['tau'+str(t) for t in (60,65,70,75,80,85,90)]
BUDGETS=(5,10,15,25)
FIXED=['gain_deep_'+str(b) for b in BUDGETS]
CAND=['cand_deep_'+str(b) for b in BUDGETS]
DP=['dp_deep_10','dp_deep_15']
ADAPT=['adapt_rel_0.01','adapt_rel_0.02','adapt_rel_0.05','adapt_abs_1.0','adapt_abs_2.0','adapt_abs_4.0','adapt_cand_abs_2.0','adapt_cand_rel_0.02']
DEB=['deb_tau'+str(t) for t in (60,70,75,80,85)]+['deb_gain_'+str(b) for b in (5,10,15)]+['deb_adapt_abs_2.0','deb_adapt_rel_0.02']
NAMES=GLOBAL+['gain_5_cap70']+['tree_deep_'+str(b) for b in BUDGETS]+FIXED+CAND+DP+ADAPT+DEB
assert len(NAMES)==len(set(NAMES))==40

def dp(roots,kids,gain,cap):
    # Exact tree knapsack. A split at depth d costs d+1 nodes including all ancestors.
    def join(a,b,m):
        out={}
        for i,(u,p) in a.items():
            for j,(v,q) in b.items():
                if i+j<=m and (i+j not in out or u+v>out[i+j][0]):
                    out[i+j]=(u+v,p+q)
        return out
    zero={0:(0.,())}
    def solve(t,m):
        if not m or t not in kids:return zero
        a,b=kids[t]
        pair=join(solve(a,m-1),solve(b,m-1),m-1)
        return {0:(0.,()),**{k+1:(u+gain[t],(t,)+s) for k,(u,s) in pair.items()}}
    ans=zero
    for t in sorted(roots):ans=join(ans,solve(t,cap),cap)
    return ans

def partitions(tree,p,cm,deb=False):
    from sklearn.cluster._agglomerative import _hc_cut
    ch,dist,base=tree
    ch=ch.astype(np.int64)
    assert np.all(np.diff(dist)>=0)
    def cut(t):return int(np.count_nonzero(dist>=1-t/100))+1
    k=cut(60)
    last=2*N-k
    first=2*N-cut(90)
    cap70=2*N-cut(70)
    assert np.array_equal(_hc_cut(k,ch,N),base)
    h=[-(2*N-2)]
    for t in range(2*N-2,last-1,-1):
        a,b=ch[t-N]
        heapq.heappush(h,-int(a))
        assert -heapq.heappushpop(h,-int(b))==t
    roots=[-x for x in h]
    kids={t:tuple(map(int,ch[t-N])) for t in range(first,last)}
    @lru_cache(None)
    def leaves(t):
        if t<N:return np.array([t],np.int32)
        if t>=first:
            a,b=kids[t]
            return np.concatenate((leaves(a),leaves(b)))
        st=[t]; idx=[]
        while st:
            n=st.pop()
            if n<N:idx.append(n)
            else:st.extend(ch[n-N])
        return np.array(idx,np.int32)
    p=p.astype(np.float64)
    cm=cm.astype(bool)
    gains={}; cand={}; valid=set()
    for t,(a,b) in kids.items():
        x,y=leaves(a),leaves(b)
        weight=len(x)*len(y)/(len(x)+len(y))
        gains[t]=weight*(p[x].mean()-p[y].mean())**2
        cand[t]=weight*(cm[x].mean()-cm[y].mean())**2
        if (cm[x].any() or cm[y].any()) and np.ptp(p[leaves(t)])>0:valid.add(t)
    sse=0.; local=0.
    for t in roots:
        ids=leaves(t)
        val=((p[ids]-p[ids].mean())**2).sum()
        sse+=val
        if cm[ids].any():local+=val
    def order(scores,low,restricted=False):
        def push(t):
            if t>=low and (not restricted or t in valid):
                heapq.heappush(front,(-scores[t],-t))
        front=[]
        for t in roots:push(t)
        out=[]
        while front and len(out)<30:
            t=-heapq.heappop(front)[1]; out.append(t)
            for child in kids[t]:push(child)
        return out
    greedy=order(gains,first)
    restricted=order(gains,first,True)
    cache={():base.astype(np.int16)}
    def emit(name,ids):
        key=tuple(sorted(ids,reverse=True))
        if key not in cache:
            if all(v==last-1-j for j,v in enumerate(key)):
                z=_hc_cut(k+len(ids),ch,N).astype(np.int16)
            else:
                heap=list(h)
                for t in key:
                    a,b=kids[t]
                    if -heap[0]==t:
                        heapq.heappush(heap,-a)
                        assert -heapq.heappushpop(heap,-b)==t
                    else:
                        heap.remove(-t); heapq.heapify(heap)
                        heapq.heappush(heap,-a); heapq.heappush(heap,-b)
                z=np.full(N,-1,np.int16)
                for j,t in enumerate(heap):z[leaves(-t)]=j
                assert z.min()==0
            assert z.max()+1==k+len(key)
            cache[key]=z
        return name,cache[key],k,np.array(ids,np.int32),1.-dist[np.asarray(ids,dtype=int)-N]
    for name in (DEB[:5] if deb else GLOBAL):
        yield emit(name,range(last-1,2*N-cut(int(name[-2:]))-1,-1))
    if not deb:
        yield emit('gain_5_cap70',order(gains,cap70)[:5])
        binary=order(cand,first)
        for b in BUDGETS:
            yield emit('tree_deep_'+str(b),range(last-1,last-1-min(b,last-first),-1))
            yield emit('cand_deep_'+str(b),binary[:b])
        best=dp(roots,kids,gains,15)
        for b in (10,15):
            val,sequence=best[min(b,last-first)]
            assert val+1e-7>=sum(gains[t] for t in greedy[:b])
            yield emit('dp_deep_'+str(b),sequence)
    for b in (BUDGETS[:3] if deb else BUDGETS):
        assert len(greedy[:b])==min(b,last-first)
        yield emit(('deb_gain_' if deb else 'gain_deep_')+str(b),greedy[:b])
    for name in (DEB[-2:] if deb else ADAPT):
        limited='cand' in name
        threshold=float(name.split('_')[-1])
        denom=max((local if limited else sse),1e-6) if 'rel' in name else 1.
        ids=[]
        for t in (restricted if limited else greedy):
            if gains[t]/denom<threshold:break
            ids.append(t)
        yield emit(name,ids)
    leaves.cache_clear()

def make_plans(d):
    result={}
    for deb in (False,True):
        for key,z,k,ids,depth in partitions(d['deb_tree' if deb else 'raw_tree'],d['p'],d['cm'],deb):
            result[key]=(z,k,ids,depth)
    assert set(result)==set(NAMES)
    return [result[g] for g in NAMES]
