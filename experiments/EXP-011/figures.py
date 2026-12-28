"""Profiles and diagnostic cases selected after all inference. No oracle input at prediction."""
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from collect import *
from variants import *
from PIL import Image
out=Path('figures');out.mkdir(exist_ok=True)
def read(name):
    with open('results/'+name+'.csv') as file:return list(csv.DictReader(file))
mpl.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c4d3','text.color':'#16324b','axes.labelcolor':'#16324b'})
def save(fig,key):
    fig.savefig(out/(key+'.png'),dpi=145,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def pareto():
    tag=Path('winner.txt').read_text().strip()
    methods=['insid3_orig','frost_repro','wtc_repro','exp008_cyc_both',tag]
    titles=['INSID3','FROST','Where to Cut?','EXP-008','EXP-011']
    scores={r['config']:float(r['C']) for r in read('summary_4fold')}
    t={r['tag']:float(r['total_ms']) for r in read('latency')}
    fig,ax=plt.subplots(figsize=(10,5))
    pts=sorted((t[k],scores[k+'__crf'],i) for i,k in enumerate(methods))
    front=[];v=-1.
    for x,y,i in pts:
        if y>v:front.append((x,y));v=y
    ax.plot(*zip(*front),color='#91acbe',lw=1.6,zorder=1)
    for x,y,i in pts:
        c=['#6a7785','#7752a3','#db7a25','#275d9f','#057e73'][i]
        ax.scatter(x,y,s=115,c=c,edgecolors='white',zorder=3)
        ax.annotate(f'{titles[i]}   {y:.2f}%\n{x:.0f} ms',(x,y),xytext=([(10,8),(8,-36),(9,9),(-12,-37),(70,-5)][i]),textcoords='offset points',ha='right' if i==3 else 'left',color=c,weight='bold')
    ax.set(xlim=(min(t.values())-70,max(t.values())+65),ylim=(min(y for x,y,i in pts)-1.5,58.8),
           xlabel='End-to-end latency per pair (ms)    /    RTX 3090, n = 200',ylabel='Four-fold class mIoU (%)')
    ax.grid(alpha=.17);ax.set_title('PASCAL-Part   •   1-shot, official CRF   /   8,459 pairs',loc='left',pad=16,weight='bold')
    save(fig,'pareto_4fold')
def bars():
    vals={(r['fold'],r['config']):r for r in read('oracle1d')}
    fig,axs=plt.subplots(2,2,figsize=(15,8),sharey=True)
    for f,ax in enumerate(axs.ravel()):
        field=lambda n,k:vals[str(f),n+'__'+k]
        for i,(k,metric,title,c) in enumerate([('glas','oracle_pair','Oracle','#bac8d8'),('glas','cut_pair','Glasbey','#d38537'),('soft_d10','cut_pair','Cycle-Cut','#007f78')]):
            ax.bar(np.arange(10)+(i-1)*.26,[float(field(n,k)[metric]) for n in FIELDS],.25,color=c,label=title)
        ax.set_xticks(np.arange(10),['KDE','WTC','T-d10','T-w05','D-d10/.5','D-d10/1','D-w05/.5','D-w05/1','LR .01','LR .05'],rotation=26,ha='right',fontsize=9)
        ax.set_title('Fold '+str(f),loc='left',weight='bold')
        ax.set_ylim(0,86);ax.grid(axis='y',alpha=.2)
    axs[0,0].legend(ncol=3,frameon=False,loc='upper right')
    fig.suptitle('Patch-grid IoU   /   mean per pair (%)   •   same field and veto',weight='bold',fontsize=16)
    fig.tight_layout()
    save(fig,'oracle_vs_cut')
@torch.no_grad()
def cases():
    model,_=init()
    fig,axes=plt.subplots(4,7,figsize=(16,9),gridspec_kw={'width_ratios':[1,1,1,1.55,1,1,1]})
    rows=[]
    for f,axs in enumerate(axes):
        z=load(f,1);names=z['names'].tolist()
        a,b=[ciou(z['X'][:,names.index('wtc__'+k),:3]) for k in ['glas','soft_d10']]
        delta=b-a
        candidates=np.where((a>10)&(b>10)&(z['area']>0)&(z['area']<4096))[0]
        target=np.quantile(delta[candidates],.95 if f in [0,2] else .05)
        i=int(candidates[np.abs(delta[candidates]-target).argmin()])
        s,q,m,packed=sample(model,f,i)
        p=Pair(model,embed(model,s,q),m,q)
        u=p.field('wtc');v=p.gate(1)
        _,fg,bg=p.transport('d10')
        j,t,end=order(u,v);curve=soft_curve(j,fg,bg,p.n)
        tc=float(best_tau(curve,t,end));tg=float(glas(u))
        yc=interp_mask(u,v,tc).cpu().numpy();yg=interp_mask(u,v,tg).cpu().numpy()
        gt=np.unpackbits(packed).reshape(1024,1024).astype(bool)
        def rgb(x):return denormalize(x[0]).clamp(0,1).permute(1,2,0).cpu().numpy()
        def overlay(x,y,color):return np.where(y[:,:,None],.5*x+.5*np.array(color),x)
        im=rgb(q)
        axs[0].imshow(overlay(rgb(s),m.squeeze().cpu().numpy().astype(bool),[.1,.9,.7]))
        axs[1].imshow(im)
        axs[2].imshow(up(u).cpu().numpy(),cmap='inferno')
        line=axs[3]
        line.plot(t[end].cpu(),curve[end].cpu(),color='#32547a')
        for cut,c in [(tg,'#db7a25'),(tc,'#008777')]:line.axvline(cut,c=c,lw=2,ls='--')
        line.tick_params(labelsize=8);line.set_xlabel('threshold',fontsize=8)
        for j,(y,color) in enumerate([(yg,[1,.48,.05]),(yc,[.05,.9,.7]),(gt,[.18,.6,1])]):
            axs[4+j].imshow(overlay(im,y,color))
        for j,ax in enumerate(axs):
            if j!=3:ax.set_xticks([]);ax.set_yticks([])
        axs[0].set_ylabel(f'F{f} / {i}',weight='bold')
        axs[4].set_xlabel(f'{a[i]:.1f}%',color='#ba651c')
        axs[5].set_xlabel(f'{b[i]:.1f}%',color='#007a69')
        rows.append(dict(fold=f,index=i,part=str(z['part'][i]),query=str(z['query'][i]),support=str(z['support'][i]),
                         glas=float(a[i]),cycle=float(b[i]),glas_tau=tg,cycle_tau=tc))
    for ax,s in zip(axes[0],['Support','Query','WTC field','CycleSoftIoU','Glasbey','Cycle-Cut','Ground truth']):ax.set_title(s,weight='bold')
    fig.tight_layout();save(fig,'qualitative_cycle_cut')
    Path('results/cases.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':pareto();bars();cases()
