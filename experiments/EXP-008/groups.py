BASE=['insid3_orig','exp005_deb80','deb80_ident_m12','dir2_nocent_rel30','dir2_qbg05_ww040_m12']
LEVELS={'ident':(.20,.12,.06),'qbg05':(.16,.10,.05),'nocent':(.36,.26,.18)}
TAU=(70,80,85)
POOLS={'9':list(range(9)),'mth3':[3,4,5],'tau3':[1,4,7]}
SC=['cand','e0','both']
CRF=BASE+[b+'__'+g for b in LEVELS for g in ['ada_joint','cyc_e0_9','cyc_both_9']]+[b+'__ada_cyc_both' for b in ('ident','qbg05')]
def fixed(b,i):return b+'__fixed_'+str(TAU[i//3])+'_'+str(round(100*LEVELS[b][i%3]))
PRE=BASE.copy()
for b in LEVELS:
    PRE.extend(fixed(b,i) for i in range(9))
    PRE.extend(b+'__'+k for k in ['ada_coh32','ada_coh42','ada_area','ada_joint','pool9_rand','pool9_vote','pool9_oracle'])
    PRE.extend(b+'__cyc_'+s+'_'+p for s in SC for p in POOLS)
    if b!='nocent':PRE.append(b+'__ada_cyc_both')
NAMES=[k+'__pre' for k in PRE]+[k+'__crf' for k in CRF]
N=[2500,959,2500,2500]
