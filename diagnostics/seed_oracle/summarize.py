import sys
from pathlib import Path
import numpy as np
import pandas as pd
src=Path(sys.argv[1])
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(src)
assert len(df)==2500 and df.part.nunique()==31 and list(df['index'])==list(range(2500))
names=['original','top3','best']
def summary(g):
    row={'n':len(g)}
    for name in names:
        tp,fp,fn=g[[name+'_'+k for k in ('tp','fp','fn')]].sum()
        row[name]=tp/max(1,tp+fp+fn)
    return row
def macro(g):
    return pd.DataFrame([summary(part) for _,part in g.groupby('part')])[names].mean().to_dict()
classes=pd.DataFrame([dict(part=p,**summary(g)) for p,g in df.groupby('part')])
classes.loc[len(classes)]={'part':'macro','n':len(df),**macro(df)}
for name in names[1:]:
    classes[name+'_gain']=classes[name]-classes.original
    df[name+'_gain']=df[name]-df.original
half_gains=[]
for idx in np.array_split(df.index,2):
    half=df.loc[idx]
    half_gains.append({part:summary(g)['top3']-summary(g)['original'] for part,g in half.groupby('part')})
print('classes with top3 gain over 1pt in both halves',sum(min(g[part] for g in half_gains)>.01 for part in half_gains[0]))
for j,g in enumerate(half_gains):
    classes[f'top3_gain_half{j+1}']=classes.part.map(g)
classes.to_csv(out/'classes.csv',index=False)
df.to_csv(out/'episodes.csv',index=False)
blocks=pd.DataFrame([dict(block=i+1,**macro(df.loc[idx])) for i,idx in enumerate(np.array_split(df.index,10))])
blocks.to_csv(out/'blocks.csv',index=False)
for k in ['best_gain','top3_gain']:
    print(k,df[k].median(),(df[k]>.05+1e-12).sum(),(df[k]>0).sum())
print(classes.tail(1).to_string(index=False))
print('top3 class gains > 1pt',sum(classes.iloc[:-1].top3_gain>.01))
print('block gains', (blocks.top3-blocks.original).min(),(blocks.top3-blocks.original).max())
print('empty/single',sum(df.candidates==0),sum(df.candidates==1))
print(classes[classes.part.isin(['bird+WINGS','bird+TORSO'])].to_string(index=False))
