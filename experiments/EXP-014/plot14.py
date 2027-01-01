from run14 import *
from cycle import denormalize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

out=Path('figures')
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c6d0dc','text.color':'#18304a','axes.labelcolor':'#18304a','font.size':10})
def rows(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)

def charts():
    fig,axs=plt.subplots(1,2,figsize=(11,4.3))
    colors=['#205493','#048575','#c06424','#86579d']
    for f,c in enumerate(colors):
        data=[r for r in rows('sweep') if int(r['fold'])==f and r['band']=='all']
        y=np.array([float(r['grid_pair']) for r in data])
        axs[0].plot([float(r['offset']) for r in data],y-y[10],color=c,label='F'+str(f),lw=2)
    axs[0].axhline(0,color='grey',lw=.7)
    axs[0].axvline(0,color='grey',lw=.7)
    axs[0].legend(frameon=False,ncol=2)
    axs[0].set(xlabel='Logit offset   /   positive expands',ylabel='Change in mean pair IoU (pp)',title='Single-threshold sweep   /   64 x 64')
    diag=rows('diagnostics')[1:]
    for k,label,c in [('band_purity','Candidate band',colors[0]),('added_purity','Added pixels',colors[1])]:
        axs[1].plot([float(r['g']) for r in diag],[float(r[k]) for r in diag],'o-',label=label,c=c)
    axs[1].set(xlabel='Mean dual support within bin',ylabel='Foreground fraction (%)',title='Does dual support predict purity?')
    axs[1].legend(frameon=False)
    for ax in axs:ax.grid(alpha=.16)
    fig.tight_layout();save(fig,'cut')
    fig,axs=plt.subplots(1,2,figsize=(11,4.4))
    tab={r['tag']:r for r in rows('summary') if r['stage']=='crf'}
    keys=['base','plus25','iou','joint']
    for i,k in enumerate(keys):
        diff=[float(tab[k]['F'+str(f)])-float(tab['base']['F'+str(f)]) for f in range(4)]
        if i:axs[0].bar(np.arange(4)+(i-2)*.24,diff,.22,color=colors[i],label=k)
    axs[0].set_xticks(range(4),['F0','F1','F2','F3'])
    axs[0].legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.07))
    axs[0].axhline(0,color='gray',lw=.8)
    axs[0].set(title='Official CRF   /   change from fixedCM9',ylabel='Class mIoU difference (pp)')
    for r in rows('latency'):
        k=r['tag'];x=float(r['total']);y=float(tab[k]['C'])
        axs[1].scatter(x,y,c=colors[keys.index(k)],s=72,label=f'{k}   {x:.1f} ms    {y:.2f}%')
    axs[1].legend(frameon=False,loc='upper left',fontsize=9,bbox_to_anchor=(1,1))
    axs[1].set(title='RTX 3090   /   200 pairs',xlabel='Mean latency (ms)',ylabel='Four-fold class mIoU (%)')
    for ax in axs:ax.grid(alpha=.16)
    fig.tight_layout();save(fig,'speed')

@torch.no_grad()
def cases():
    model,crf=init()
    short=json.loads(Path('short.json').read_text())
    fig,axes=plt.subplots(4,7,figsize=(15,9))
    records=[]
    for f,i in enumerate([800,428,1734,802]):
        s,q,m,packed=sample(model,f,i)
        img=denormalize(q[0]).clamp(0,1).permute(1,2,0).cpu().numpy()
        gt=np.unpackbits(packed).reshape(1024,1024).astype(bool)
        z=dict(np.load(f'p1/{sum(N[:f])+i}.npz'))
        ref=np.load(f'fold{f}p2.npz')['X'][i]
        ax=axes[f]
        ax[0].imshow(img)
        ax[0].set_ylabel(f'F{f}  /  {i}',weight='bold')
        ax[6].imshow(np.where(gt[...,None],.4*img+.6*np.array([.15,.55,.98]),img).clip(0,1))
        for j,k in enumerate(['base','plus25','iou','joint','plus50'],1):
            y=masks(torch.tensor(z['u'][tags.index(k)],device='cuda'))[0]
            mask=refine(crf,q,y).cpu().numpy().astype(bool)
            t,p,n=[int(v.sum()) for v in [mask & gt,mask & ~gt,~mask & gt]]
            v=img.copy()
            for sel,c in [(mask & gt,[0,1,.65]),(mask & ~gt,[1,.32,.05]),(~mask & gt,[.3,.55,1])]:
                v[sel]=.4*img[sel]+.6*np.array(c)
            score=100*t/max(t+p+n,1)
            ax[j].imshow(v)
            ax[j].set_xlabel(f'{score:.2f}%')
            records.append(dict(fold=f,index=i,tag=k,tp=t,fp=p,fn=n,iou=score,delta=float(z['stats'][2]),max_abs=int(abs(ref[short.index(k),1]-[t,p,n]).max())))
    for a in axes.flat:
        a.set(xticks=[],yticks=[])
        for spine in a.spines.values():spine.set_visible(False)
    for a,k in zip(axes[0],['Query','fixedCM9','Offset +0.25','Soft IoU','Joint','Offset +0.50','Ground truth']):a.set_title(k,weight='bold')
    fig.subplots_adjust(wspace=.05,hspace=.23)
    save(fig,'cases')
    Path('results/cases.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    charts()
    cases()
