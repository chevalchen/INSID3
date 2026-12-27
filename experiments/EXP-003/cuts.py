"""Support-conditioned cuts on a fixed average-linkage forest. No query labels."""
import numpy as np
import heapq
BUDGETS=(3,5,10)
METHODS=('tree','random','gap','candidate','nn','shuffled','gain','dp')

def optimize(roots,children,score,limit):
    # Exact best total SSE reduction for each split count.
    def join(a,b):
        out={}
        for i,(u,p) in a.items():
            for j,(v,q) in b.items():
                if i+j<=limit and (i+j not in out or u+v>out[i+j][0]):
                    out[i+j]=(u+v,p+q)
        return out
    zero={0:(0.,())}
    def visit(t):
        if t not in children:
            return zero
        left,right=children[t]
        both=join(visit(left),visit(right))
        return {0:(0.,()),**{k+1:(v+score[t],(t,)+p) for k,(v,p) in both.items() if k<limit}}
    ans=zero
    for t in roots:
        ans=join(ans,visit(t))
    return ans

def plan(i,tree,base,signals):
    n=len(base)
    k=tree.n_clusters_
    high=int(np.count_nonzero(tree.distances_>=1.-.7))+1
    assert np.array_equal(base,tree.labels_)
    first,last=2*n-high,2*n-k
    # Each merge id in [first,last) can be undone once inside the forest.
    # Include singleton patches that have not merged at tau=0.6.
    roots=sorted(set(range(last))-set(tree.children_[:n-k].ravel()))
    assert len(roots)==k
    children={t:tuple(map(int,tree.children_[t-n])) for t in range(first,last)}
    members={}
    def patches(t):
        if t not in members:
            pending=[t]
            idx=[]
            while pending:
                x=pending.pop()
                if x<n:
                    idx.append(x)
                else:
                    pending.extend(tree.children_[x-n])
            members[t]=np.array(idx,dtype=int)
        return members[t]
    # Reproduce sklearn's node order for ordinary horizontal cuts.
    heap=[-(2*n-2)]
    for t in range(2*n-2,last-1,-1):
        a,b=tree.children_[t-n]
        heapq.heappush(heap,-int(a))
        assert -heapq.heappushpop(heap,-int(b))==t
    assert set(-x for x in heap)==set(roots)
    def labels(ids):
        h=list(heap)
        for t in sorted(ids,reverse=True):
            a,b=children[t]
            if -h[0]==t:
                heapq.heappush(h,-a)
                assert -heapq.heappushpop(h,-b)==t
            else:
                h.remove(-t)
                heapq.heapify(h)
                heapq.heappush(h,-a)
                heapq.heappush(h,-b)
        z=np.full(n,-1,dtype=np.int64)
        for j,x in enumerate(h):
            z[patches(-x)]=j
        assert z.min()==0 and len(h)==k+len(ids)
        return z
    assert np.array_equal(labels([]),base)
    scores={m:{} for m in METHODS if m!='dp'}
    stats=[]
    for t,(a,b) in children.items():
        x,y=patches(a),patches(b)
        left,right=signals[:,x].mean(1),signals[:,y].mean(1)
        gap=abs(left-right)
        gain=len(x)*len(y)/(len(x)+len(y))*gap**2
        scores['tree'][t]=t
        scores['gap'][t]=gap[0]
        for j,m in enumerate(('gain','nn','candidate','shuffled')):
            scores[m][t]=gain[j]
        stats.append(dict(index=i,node=t,left=a,right=b,nl=len(x),nr=len(y),
                          pl=left[0],pr=right[0],gain=gain[0],distance=tree.distances_[t-n]))
    limit=min(len(children),max(BUDGETS))
    rng=np.random.default_rng(30000+i)
    orders={}
    for m,s in scores.items():
        front={t for t in roots if t in children}
        ids=[]
        for _ in range(limit):
            t=int(rng.choice(sorted(front))) if m=='random' else max(front,key=lambda j:(s[j],j))
            front.remove(t)
            ids.append(t)
            front.update(x for x in children[t] if x in children)
        orders[m]=ids
    best=optimize(roots,children,scores['gain'],limit)
    cache={():base}
    out=[('base',base,())]
    for budget in BUDGETS:
        count=min(budget,limit)
        assert best[count][0]+1e-8>=sum(scores['gain'][t] for t in orders['gain'][:count])
        for m in METHODS:
            ids=tuple(sorted(best[count][1] if m=='dp' else orders[m][:count],reverse=True))
            if ids not in cache:
                cache[ids]=labels(ids)
            out.append((m+'_'+str(budget),cache[ids],ids))
    out.append(('tau70',labels(list(children)),tuple(reversed(children))))
    return out,stats
