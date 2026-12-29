"""Four cases frozen by EXP-011. Generate predictions before loading evaluation masks."""
from collect import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import csv
from scope import Scope,torch,embed,init,up,dilate
from cycle import sample,refine,denormalize,reference,Cut
out=Path('figures');out.mkdir(exist_ok=True)
best=Path('winner.txt').read_text().strip()
twin=best.replace('ring-','bg-')
def table(name):
    with open('results/'+name+'.csv') as file:return list(csv.DictReader(file))
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#bdcdd8','text.color':'#16324b','axes.labelcolor':'#16324b'})
def save(fig,key):
    fig.savefig(out/(key+'.png'),dpi=145,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def pareto():
    tags=['insid3_orig','frost_repro','wtc_repro','exp008_cyc_both','x_kde',twin,best]
    names=['INSID3','FROST','Where to Cut?','EXP-008','Cross KDE','No ring','Dual anchor']
    C={r['config']:float(r['C']) for r in table('summary_4fold')}
    t={r['tag']:float(r['total_ms']) for r in table('latency')}
    fig,ax=plt.subplots(figsize=(9,5.2))
    pts=sorted((t[k],C[k+'__crf'],i) for i,k in enumerate(tags))
    frontier=[];v=-1.
    for x,y,i in pts:
        if y>v:frontier.append((x,y));v=y
    ax.plot(*zip(*frontier),color='#8babc0',lw=1.4,zorder=1)
    ax.set(xlim=(min(t.values())-60,max(t.values())+65),ylim=(min(y for x,y,i in pts)-1.2,max(57.6,max(y for x,y,i in pts)+.9)),
           xlabel='Latency per pair (ms)   /   RTX 3090, n = 200',ylabel='Four-fold class mIoU (%)')
    ax.axhline(57,color='#abc7c2',ls='--',lw=1)
    ax.axvline(400,color='#abc7c2',ls='--',lw=1)
    for j,(x,y,i) in enumerate(sorted(pts,key=lambda p:-p[1])):
        col=['#667586','#79569e','#bf6c28','#285b96','#437e98','#96604b','#008577'][i]
        ax.scatter(x,y,s=100,c=col,edgecolors='white',zorder=3)
        ax.annotate(f'{names[i]}    {y:.2f}%   /   {x:.0f} ms',(x,y),xycoords='data',
            xytext=(.96,.79-j*.087),textcoords='axes fraction',ha='right',va='center',color=col,weight='bold',
            bbox=dict(boxstyle='round,pad=.25',facecolor='white',edgecolor='none',alpha=.93),
            arrowprops=dict(arrowstyle='-',lw=.8,color=col,alpha=.55,connectionstyle='angle3,angleA=0,angleB=85'))
    ax.grid(alpha=.12);ax.set_title('PASCAL-Part   /   1-shot with CRF   •   8,459 pairs',loc='left',pad=14,weight='bold')
    save(fig,'pareto_4fold')
def bars():
    tags=['x_wtc','x_kde','ring-0-deb-rw-pure','ring-0-deb-kde-pure','bg-0-deb-kde-pure',
          'ring-0-deb-kde-free','bg-0-deb-kde-free']
    titles=['WTC field','Cross KDE','RW   /   ring','Query KDE   /   ring','Query KDE   /   no ring','Blend   /   ring','Blend   /   no ring']
    d={(r['config'],r['gate']):r for r in table('matched_gate') if r['fold']=='fold_mean'}
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.4),sharey=True)
    y=np.arange(len(tags))
    for ax,gate,title in zip(axes,['common','free'],['Shared top-3 gate','No final gate']):
        for i,k in enumerate(tags):
            start,end=[float(d[k,gate][a]) for a in ['actual','oracle']]
            ax.plot([start,end],[i,i],color='#cfdae4',lw=3,zorder=1)
            ax.text(start-.65,i,f'{start:.2f}',ha='right',va='center',fontsize=9,color='#047b70')
            ax.text(end+.65,i,f'{end:.2f}',ha='left',va='center',fontsize=9,color='#4d6893')
        for a,label,c in [('actual','Actual','#047b70'),('oracle','Best threshold','#4d6893')]:
            ax.scatter([float(d[k,gate][a]) for k in tags],y,label=label,c=c,s=50,zorder=2)
        ax.set_yticks(y,titles);ax.set_xlim(47,75);ax.margins(y=.1)
        ax.set_xlabel('64 × 64 patch IoU (%)');ax.grid(axis='x',alpha=.18)
        ax.set_title(title,loc='left',weight='bold',pad=12)
    axes[0].invert_yaxis()
    axes[1].legend(loc='lower right',bbox_to_anchor=(1,1),frameon=False,ncol=2,fontsize=9)
    fig.tight_layout()
    save(fig,'oracle_vs_cut')
@torch.no_grad()
def cases():
    model,crf=init()
    rows=[]
    role,soft,space,method,_=best.split('-')
    def rgb(x):return denormalize(x[0]).clamp(0,1).permute(1,2,0).cpu().numpy()
    def overlay(x,y,c,alpha=.52):
        return np.where(y[:,:,None],x*(1-alpha)+alpha*np.asarray(c),x).clip(0,1)
    def grid(y):return np.repeat(np.repeat(y.cpu().numpy().reshape(64,64),16,0),16,1)
    for f,i in enumerate([800,428,1734,802]):
        s,q,m,packed=sample(model,f,i)
        maps=embed(model,s,q);p=Scope(model,maps,m,q)
        pos,neg,bg=p.anchors(role,int(soft))
        h=p.solve(role,int(soft),space,method)
        pre=[reference(Cut,model,maps,s,q,m),p.predict(twin),p.predict(best)]
        result=[refine(crf,q,pred).cpu().numpy().astype(bool) for pred in pre]
        gt=np.unpackbits(packed).reshape(1024,1024).astype(bool)
        with np.load(f'sib{f}/{i:04}.npz') as z:sib=np.unpackbits(z['sib']).reshape(1024,1024).astype(bool)
        d=read(f,2);g=dict(np.load(eleven/f'fold{f}p1.npz'))
        row=dict(fold=f,index=i,part=str(d['part'][i]),query=str(d['query'][i]),support=str(d['support'][i]))
        img=rgb(q);green=[.02,1,.64];red=[1,.15,.08];blue=[.25,.52,1]
        a=overlay(rgb(s),grid(p.m),green)
        a=overlay(a,grid(dilate(p.m,p.ring_width)&~p.m),red)
        b=overlay(overlay(overlay(img,grid(bg>0),blue,.35),grid(neg>0),red,.75),grid(pos>0),green,.72)
        fig,axes=plt.subplots(1,8,figsize=(14,2.1))
        for ax,pic in zip(axes[:3],[a,img,b]):ax.imshow(pic)
        heat=up(h).cpu().numpy();lim=max(.1,np.percentile(abs(heat),98))
        axes[3].imshow(heat,cmap='RdBu_r',vmin=-lim,vmax=lim)
        for j,(tag,pred) in enumerate(zip(['wtc_repro',twin,best],result)):
            tp=(pred&gt).sum();fp=(pred&~gt).sum();fn=(~pred&gt).sum()
            score=float(100*tp/max(1,tp+fp+fn))
            counts=g['ref'][i,1] if j==0 else d['X'][i,d['names'].tolist().index(tag),1,:3]
            row[tag]=dict(iou=score,fp_sibling=int((pred&sib).sum()),max_abs=int(abs(counts-[tp,fp,fn]).max()))
            axes[4+j].imshow(overlay(img,pred,[1,.6,.04] if j==0 else green))
            axes[4+j].set_xlabel(f'{score:.1f}%',weight='bold')
        axes[7].imshow(overlay(img,gt,blue))
        for ax,title in zip(axes,['Support','Query','Anchors','Query field','WTC','No ring','Dual anchor','Ground truth']):
            ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,weight='bold',fontsize=10)
            for spine in ax.spines.values():spine.set_visible(False)
        fig.subplots_adjust(wspace=.035)
        save(fig,f'case_f{f}');rows.append(row)
    Path('results/cases.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':pareto();bars();cases()
