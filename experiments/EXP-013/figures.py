from collect import *
from controls import *
from cycle import denormalize,reference,Cut
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
out=Path('figures');out.mkdir(exist_ok=True)
best=Path('winner.txt').read_text().strip()
fam,t,gate=parse(best)
free=key(fam,t,'free');pix=key(fam,t,'pix')
def table(name):
    with open('results/'+name+'.csv') as file:return list(csv.DictReader(file))
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#bdcdd8','text.color':'#16324b','axes.labelcolor':'#16324b'})
def save(fig,key):
    fig.savefig(out/(key+'.png'),dpi=145,bbox_inches='tight',facecolor='white')
    plt.close(fig)
C={r['config']:float(r['C']) for r in table('summary_4fold')}
def pareto():
    tags=['wtc_repro','kde_glas','old','valley',free,'U'+best[1:],best,'fixedCM9','fixedUM9']
    names=['WTC','KDE + valley','EXP-012','Dual + valley','No gate','Unit slope','EXP-013','Fixed C','Fixed U']
    speed={r['tag']:float(r['total_ms']) for r in table('latency')}
    fig,(ax,notes)=plt.subplots(1,2,figsize=(10,4.5),gridspec_kw={'width_ratios':[1.6,1]})
    pts=sorted((speed[k],C[k+'__crf'],i) for i,k in enumerate(tags))
    front=[];v=-1
    for x,y,i in pts:
        if y>v:front.append((x,y));v=y
    ax.plot(*zip(*front),color='#8babc0',lw=1.5)
    ax.axhline(57,color='#abc7c2',ls='--');ax.axvline(380,color='#abc7c2',ls='--')
    notes.axis('off')
    notes.text(.04,.95,'Method',weight='bold');notes.text(.74,.95,'mIoU',ha='right',weight='bold');notes.text(.98,.95,'ms',ha='right',weight='bold')
    for j,(x,y,i) in enumerate(sorted(pts,key=lambda p:-p[1])):
        col=['#4b6482','#87539d','#c76c27','#a44f4f','#3d8bb3','#94a144','#00776c','#2a5395','#99692b'][i]
        ax.scatter(x,y,s=120,c=col,edgecolors='white',zorder=4)
        h=.85-.097*j
        notes.scatter(.03,h,s=70,c=col)
        notes.text(.10,h,names[i],va='center');notes.text(.74,h,f'{y:.2f}',ha='right',va='center',weight='bold')
        notes.text(.98,h,f'{x:.1f}',va='center',ha='right')
    notes.set(xlim=(0,1),ylim=(0,1))
    ax.set(xlabel='Latency per pair (ms)   /   RTX 3090, n = 200',ylabel='Four-fold class mIoU (%)')
    ax.margins(x=.09,y=.16);ax.grid(alpha=.14)
    ax.set_title('PASCAL-Part   /   1-shot with CRF   •   8,459 pairs',loc='left',pad=14,weight='bold')
    fig.tight_layout();save(fig,'pareto_4fold')
def trajectory():
    fig,axs=plt.subplots(1,3,figsize=(13,4.1))
    d={r['config']:r for r in table('oracle1d') if r['fold']=='fold_mean'}
    a={(r['config'],r['band']):float(r['bias_pp']) for r in table('prior_bias') if r['grouping']=='query_gt'}
    steps=list(range(5));green='#008579';blue='#425d87';gold='#cc702a'
    for rule,label,col in [('free','Ungated',blue),(gate,'Component',green)]:
        tags=[key(fam,i,rule) for i in steps]
        axs[0].plot(steps,[C[k+'__crf'] for k in tags],'-o',label=label,c=col)
        axs[2].plot(steps,[float(d[k]['capture']) for k in tags],'-o',label=label,c=col)
    for band,col in [('small',gold),('medium',blue),('large',green)]:
        axs[1].plot(steps,[a[key(fam,i,'free'),band] for i in steps],'-o',label=band,c=col)
    axs[0].axhline(C['old__crf'],color=gold,ls='--',label='EXP-012')
    axs[1].axhline(0,color='#b6c3cd',ls='--')
    axs[2].axhline(float(d['old']['capture']),color=gold,ls='--',label='EXP-012')
    for ax,title in zip(axs,['Official CRF   /   mIoU (%)','Prior bias by true size (pp)','Grid IoU / ungated oracle (%)']):
        ax.set_xticks(steps);ax.set_xlabel('Update step');ax.grid(alpha=.14);ax.set_title(title,loc='left',weight='bold')
        ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.17),fontsize=8)
    fig.tight_layout();save(fig,'trajectory')
@torch.no_grad()
def cases():
    model,crf=init()
    rows=[]
    for f,i in enumerate([800,428,1734,802]):
        s,q,m,packed=sample(model,f,i)
        p=Prior(model,embed(model,s,q),m,q)
        u=p.trace(fam,t)[-1][0]
        v=p.filters(u[None],[gate])[gate][0]
        pred={k:refine(crf,q,decode(*single(p,k))[0]).cpu().numpy().astype(bool) for k in ['old','valley',pix,free,best]}
        gt=np.unpackbits(packed).reshape(1024,1024).astype(bool)
        r=read(f,2)
        row=dict(fold=f,index=i,part=str(r['part'][i]),query=str(r['query'][i]),support=str(r['support'][i]))
        def rgb(z):return denormalize(z[0]).clamp(0,1).permute(1,2,0).cpu().numpy()
        def overlay(x,y,c):return np.where(y[:,:,None],x*.44+.56*np.asarray(c),x).clip(0,1)
        def full(z):return np.repeat(np.repeat(z.reshape(64,64).cpu().numpy(),16,0),16,1)
        img=rgb(q);green=[.02,1,.64];red=[1,.15,.08];blue=[.25,.52,1]
        fig,axes=plt.subplots(1,9,figsize=(15,2.1))
        axes[0].imshow(overlay(rgb(s),m.squeeze().cpu().numpy().astype(bool),green))
        axes[1].imshow(img)
        vis=overlay(overlay(img,full((u>0)&v),green),full((u>0)&~v),red)
        axes[2].imshow(vis)
        row['removed_cells']=int(((u>0)&~v).sum())
        for j,(k,y) in enumerate(pred.items()):
            a,b,c=(y & gt).sum(),(y & ~gt).sum(),(~y & gt).sum()
            score=float(100*a/max(1,a+b+c))
            expected=r['X'][i,r['names'].tolist().index(k),1]
            row[k]=dict(iou=score,tp=int(a),fp=int(b),fn=int(c),max_abs=int(abs(expected-[a,b,c]).max()))
            axes[3+j].imshow(overlay(img,y,[1,.6,.04] if j<2 else green))
            axes[3+j].set_xlabel(f'{score:.1f}%',weight='bold')
        axes[8].imshow(overlay(img,gt,blue))
        for ax,title in zip(axes,['Support','Query','Keep / drop','EXP-012','Valley','Pixel','No gate','Component','Ground truth']):
            ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,weight='bold',fontsize=10)
            for spine in ax.spines.values():spine.set_visible(False)
        fig.subplots_adjust(wspace=.035)
        save(fig,f'case_f{f}');rows.append(row)
    Path('results/cases.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':pareto();trajectory();cases()
