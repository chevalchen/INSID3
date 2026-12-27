"""Plot actual prediction gains and paired intervals. Input from batch_summary.py."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

root=Path(__file__).parent/'batch'
if Path('C:/Windows/Fonts/msyh.ttc').exists():
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
    'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
    'text.color':'#16344a','axes.labelcolor':'#29455a','xtick.color':'#395363','ytick.color':'#395363'})

def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if r['scope']=='full']


s={r['group']:r for r in read('summary')}
c={(r['group'],r['reference']):r for r in read('contrasts')}
fig,(ax,bx)=plt.subplots(1,2,figsize=(13.6,6.5),dpi=160,gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.06,right=.966,top=.78,bottom=.25,wspace=.56)
fig.text(.043,.92,'EXP-002    |    拆分数量与选簇策略',fontsize=20,weight='bold')
fig.text(.043,.858,'PASCAL-Part  ·  Fold 0  ·  1-shot  ·  2500 对  ·  CRF 前 class-mIoU     /     差值均为百分点',color='#4e6978')
styles={'tree':('凝聚树','#72559d','s'),'rnd':('随机','#728699','X'),'cut':('最小 NCut','#de7a2b','^'),
        'sem':('支持语义','#006b70','o'),'cov':('覆盖率差','#3c74c1','D')}
ax.set_title('相对原版的变化',loc='left',pad=13,fontsize=14)
ax.grid(axis='y',color='#e7edf0')
ax.axhline(0,color='#8799a8',lw=1.1)
for m,(desc,color,marker) in styles.items():
    xs=[1,2,3,5]
    ys=[float(s[m+'_'+str(x)]['delta']) for x in xs]
    ax.plot(xs,ys,marker=marker,color=color,label=desc,lw=2.2,ms=7,alpha=.96,linestyle='--' if m=='rnd' else '-')
ax.set_xticks(xs,[str(x)+' 个' for x in xs])
ax.set_xlabel('每图拆分上限',labelpad=8)
ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
ax.margins(x=.045,y=.1)
ax.legend(loc='upper center',bbox_to_anchor=(.48,-.224),frameon=False,ncol=3,fontsize=10,columnspacing=1.5)
bx.set_title('逐图等簇数的配对比较',loc='left',pad=13,fontsize=14)
bx.axvline(0,color='#8799a8',lw=1.1)
bx.grid(axis='x',color='#e7edf0')
labels=[]
for row,(m,h) in enumerate([('cut','tree'),('sem','tree'),('cov','tree'),('sem','cut'),('sem','cov')]):
    if row:
        bx.axhline(row*2-.5,lw=.9,color='#e7edf0')
    for col,b in enumerate(['1','5']):
        y=row*2+col
        label=styles[m][0]+' − '+styles[h][0]
        labels.append(label+'   '+b+' 个' if not col else '5 个')
        a=c[m+'_'+b,h+'_'+b]
        lo,d,hi=[float(a[k]) for k in ('low','delta_C','high')]
        color=styles[m][1]
        bx.plot([lo,hi],[y,y],color=color,lw=2.2,solid_capstyle='round')
        bx.scatter([d],[y],s=48,facecolors=color if col else 'white',edgecolors=color,linewidth=2,zorder=4)
        bx.text(1.02,y,f'{d:+.2f}',transform=bx.get_yaxis_transform(),va='center',size=10)
bx.set_yticks(range(10),labels,fontsize=9.7)
bx.set_ylim(9.65,-.65)
bx.set_xlim(right=bx.get_xlim()[1])
bx.xaxis.set_major_locator(MaxNLocator(nbins=5))
bx.set_xlabel('前者减后者',labelpad=8)
fig.text(.593,.093,'圆点为实测差值，横线为按查询图分组的 95% 自助法区间。',fontsize=9.3,color='#4e6978')
fig.text(.593,.052,'候选不足时按实际可拆数配对。区间未校正多重比较。',fontsize=9.3,color='#4e6978')
fig.savefig(root/'comparison.png',bbox_inches='tight',pad_inches=.22,facecolor='white')
