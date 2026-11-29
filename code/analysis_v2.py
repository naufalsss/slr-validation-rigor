import json,re,sys,math
import numpy as np, pandas as pd
from scipy import stats
S=sys.argv[1]
M=json.load(open(S+'/work/master.json')); mp=json.load(open(S+'/work/map_raw.json')); keys=sorted(mp)
x=json.load(open(S+'/work/xmap.json')); rows={str(r[0]):r for r in x['rows']}
inc=pd.DataFrame(M['included']); inc=inc[inc.idx!=35].reset_index(drop=True)  # v2: proceedings paper excluded (EC6)
def txt(i):
    t=re.sub(r'\s+',' ',open(S+'/work/txt/'+keys[i]+'.full.txt',errors='ignore').read())
    r=[m.start() for m in re.finditer(r'\bReferences\b|\bREFERENCES\b|\bBibliography\b',t)]
    if r and r[-1]>len(t)*0.5: t=t[:r[-1]]
    return t
def cnt(t,p): return len(re.findall(p,t,flags=re.I))
LEAK={6,8,15,28,29,32,39,42,43,46,49,61}
EXT={28,30,39}
recs=[]
for _,r in inc.iterrows():
    i=r.idx; t=txt(i); d=mp[keys[i]][0]; w=rows[str(x['doi2row'][d])]
    f={}
    f['doi']=d; f['year']=int(w[2]); f['journal']=w[4]; f['quartile']=w[7] or 'NR'
    f['V']=int(r.val!='NR')
    f['M']=int((r.auc is not None and not pd.isna(r.auc)) or (r.f1 is not None and not pd.isna(r.f1)) or ('balanced acc' in str(r.note)) or ('F1 reported' in str(r.note)))
    f['L']=int(i in LEAK)
    f['B']=int(cnt(t,r'majority[- ]class (baseline|classifier|predictor|rate)|dummy classifier|naive (baseline|classifier|predictor)|chance[- ]level|random (guess(ing)?|baseline)|rule-based (baseline|model|procedure|profiling)|uniform strategy|zero-?R\b|no-information rate|most[- ]frequent (class|baseline|strategy)')>=1)
    f['S']=int(cnt(t,r'wilcoxon|friedman|mcnemar|nemenyi|delong|paired t-?test|95 ?% ?(CI|confidence)|confidence intervals?|corrected resampled t')>=1)
    f['E']=int(i in EXT)
    f['C']=int(cnt(t,r'calibration (curve|plot|error|slope|in-the-large)|brier|well[- ]calibrated|reliability diagram|O:E|expected calibration')>=1)
    f['R']=int(cnt(t,r'github\.com|gitlab|zenodo|figshare|osf\.io|code (is|are) (publicly )?available|source code (is|are) available|available at https?://(?!doi)')>=1)
    f['imb']=int(cnt(t,r'\bSMOTE\b|ADASYN|over-?sampling|under-?sampling|class[_ ]weights?|CTGAN|GAN-based|cost-sensitive')>=2)
    f['tune']=int(cnt(t,r'grid ?search|random(ized)? search|bayesian optimi[sz]|optuna|hyper-?parameter (tuning|optimi[sz]ation|search)|TPOT|genetic algorithm')>=2)
    f['shap']=int(cnt(t,r'\bSHAP\b|shapley')>=3); f['lime']=int(cnt(t,r'\bLIME\b')>=3)
    f['pdp']=int(cnt(t,r'partial dependence|accumulated local effect')>=1)
    f['perm']=int(cnt(t,r'permutation (feature )?importance')>=1)
    f['fi']=int(cnt(t,r'feature importance|variable importance|gini importance|mean decrease')>=2)
    f['fair']=int(cnt(t,r'fairness|demographic parity|equal(ized)? (opportunity|odds)|disparate impact|bias audit|subgroup fairness|protected attribute|sensitive attribute')>=10)
    f['n_models']=None
    recs.append(f)
F=pd.DataFrame(recs); D=pd.concat([inc.reset_index(drop=True),F],axis=1)
D['ERI']=D[['V','M','L','B','S','E','C','R']].sum(axis=1)
IBM_SYN={6,7,8,15,28,29,33,45,53,56,61,63,64}; LLM_SYN={57,58}; SIM_STATED={3}
D['synth']=D.idx.isin(IBM_SYN|LLM_SYN|SIM_STATED).astype(int)
TRAIN={6,8,15,28,29,32,46,61,17,27,56,64}; BEFORE={16,20,33,37,55,67}
D['resamp']=np.where(D.idx.isin(BEFORE),'before',np.where(D.idx.isin(TRAIN),'train-only',np.where(D.imb==1,'unclear','none')))
NIR={**{i:1233/1470 for i in [6,7,8,15,28,29,33,45,53,56,63,64]},61:0.881,46:11429/14999,67:11429/14999,3:0.69,21:0.9148,25:1729/2000,26:0.65,27:2286/2494,36:481/731,37:0.808,48:0.60}
D['nir']=D.idx.map(NIR)
def rob(r):
    if r.resamp=='before' or r.V==0: return 'high'
    if r.V and r.L and r.M and (r.B or r.S): return 'low'
    return 'unclear'
D['rob']=D.apply(rob,axis=1); D['rob_high']=(D.rob=='high').astype(int)
D['open_data']=(D.data_src.isin(['IBM HR benchmark','Kaggle HR benchmark','Public (other Kaggle)'])|D.idx.isin([16])).astype(int)
D['recent']=(D.year>=2025).astype(int)
D['xai_any']=((D.shap+D.lime+D.pdp+D.perm)>0).astype(int)
D['benchmark']=D.data_src.isin(['IBM HR benchmark','Kaggle HR benchmark']).astype(int)
# effective n
def neff(r):
    if r.n_test and not pd.isna(r.n_test): return float(r.n_test),0
    if r.N is None or pd.isna(r.N): return None,0
    if r.val=='cv': return float(r.N),0
    return 0.2*float(r.N),1
nn=[neff(r) for _,r in D.iterrows()]; D['n_eff']=[a for a,b in nn]; D['n_imputed']=[b for a,b in nn]
D.to_csv(S+'/work/extraction_v2.csv',index=False)
# ---------- meta-analysis of logit accuracy ----------
def reml(y,v,X=None,iters=200):
    y=np.asarray(y,float); v=np.asarray(v,float); k=len(y)
    if X is None: X=np.ones((k,1))
    t2=max(0.0,np.var(y,ddof=1)-v.mean())
    for _ in range(iters):
        W=np.diag(1/(v+t2)); XtWX=X.T@W@X; b=np.linalg.solve(XtWX,X.T@W@y)
        P=W-W@X@np.linalg.solve(XtWX,X.T@W); r=y-X@b
        # Fisher scoring update
        g=-0.5*np.trace(P)+0.5*r@W@W@r
        h=0.5*np.trace(P@P)
        t2n=max(0.0,t2+g/h)
        if abs(t2n-t2)<1e-10: t2=t2n;break
        t2=t2n
    W=np.diag(1/(v+t2)); XtWX=X.T@W@X; b=np.linalg.solve(XtWX,X.T@W@y); se=np.sqrt(np.diag(np.linalg.inv(XtWX)))
    Wf=np.diag(1/v); bf=np.linalg.solve(X.T@Wf@X,X.T@Wf@y); Q=float((y-X@bf)@Wf@(y-X@bf)); df=k-X.shape[1]
    I2=max(0.0,(Q-df)/Q)*100 if Q>0 else 0.0
    return dict(b=b,se=se,t2=t2,Q=Q,df=df,pQ=1-stats.chi2.cdf(Q,df),I2=I2,k=k)
inv=lambda z:1/(1+np.exp(-z))
A=D[(D.acc.notna())&(D.n_eff.notna())].copy()
A['acc_c']=A.acc.clip(upper=1-0.5/A.n_eff)
A['y']=np.log(A.acc_c/(1-A.acc_c)); A['v']=1/(A.n_eff*A.acc_c*(1-A.acc_c))
res={}
def summar(sub,name):
    r=reml(sub.y,sub.v); b=r['b'][0]; se=r['se'][0]
    tcrit=stats.t.ppf(0.975,max(r['k']-2,1)); pi=(b-tcrit*math.sqrt(se**2+r['t2']),b+tcrit*math.sqrt(se**2+r['t2']))
    out=dict(k=r['k'],pooled=inv(b),lo=inv(b-1.96*se),hi=inv(b+1.96*se),pi_lo=inv(pi[0]),pi_hi=inv(pi[1]),I2=r['I2'],tau2=r['t2'],Q=r['Q'],pQ=r['pQ'])
    res[name]=out; return out
summar(A,'overall')
summar(A[A.n_imputed==0],'no_imputed_n')
for g,sub in A.groupby('task'):
    if len(sub)>=3: summar(sub,'task:'+g)
for g,sub in A.groupby('benchmark'):
    summar(sub,'benchmark:'+str(g))
for g,sub in A.groupby('L'):
    if len(sub)>=3: summar(sub,'leak:'+str(g))
# meta-regressions
def mreg(cols,name):
    X=np.column_stack([np.ones(len(A))]+[A[c].astype(float) for c in cols]); r=reml(A.y,A.v,X)
    z=r['b']/r['se']; p=2*(1-stats.norm.cdf(abs(z)))
    # R2 analog
    t2_0=reml(A.y,A.v)['t2']; R2=max(0,(t2_0-r['t2'])/t2_0)*100 if t2_0>0 else 0
    res['mreg:'+name]=dict(coef=dict(zip(['intercept']+cols,r['b'].round(4).tolist())),se=dict(zip(['intercept']+cols,r['se'].round(4).tolist())),p=dict(zip(['intercept']+cols,p.round(4).tolist())),tau2=r['t2'],R2=R2,k=r['k'])
mreg(['ERI'],'VRS'); mreg(['synth'],'synthetic'); mreg(['rob_high'],'rob_high'); mreg(['L'],'leak'); mreg(['recent'],'recent'); mreg(['benchmark'],'benchmark')
A['yr']=A.year-2018; mreg(['yr'],'year')
for g,sub in A.groupby('synth'): summar(sub,'synth:'+str(g))
for g,sub in A.groupby('rob'):
    if len(sub)>=3: summar(sub,'rob:'+g)
N_=A[A.nir.notna()].copy(); N_['gap']=N_.acc-N_.nir
Xn=np.column_stack([np.ones(len(N_)),N_.nir]); rn=reml(N_.y,N_.v,Xn); zn=rn['b']/rn['se']
res['nir']=dict(k=len(N_),slope=float(rn['b'][1]),se=float(rn['se'][1]),p=float(2*(1-stats.norm.cdf(abs(zn[1])))),median_gap=float(N_.gap.median()),within_2_5pp=int((N_.gap<=0.025).sum()),
  close=N_[N_.gap<=0.025][['idx','acc','nir']].round(3).values.tolist())
# Egger test
sei=np.sqrt(A.v); zz=A.y/sei; prec=1/sei; sl=stats.linregress(prec,zz)
tE=sl.intercept/sl.intercept_stderr; pE=2*(1-stats.t.cdf(abs(tE),len(A)-2))
res['egger']=dict(intercept=sl.intercept,se=sl.intercept_stderr,t=tE,p=pE,k=len(A))
# leave-one-out range
loo=[inv(reml(A.y.drop(i),A.v.drop(i))['b'][0]) for i in A.index]; res['loo']=dict(min=min(loo),max=max(loo))
# AUC descriptive
U=D[D.auc.notna()]; res['auc']=dict(k=len(U),median=float(U.auc.median()),q1=float(U.auc.quantile(.25)),q3=float(U.auc.quantile(.75)),min=float(U.auc.min()),max=float(U.auc.max()))
res['auc_leak']={str(k):dict(k=len(g),median=float(g.auc.median())) for k,g in U.groupby('L')}
A.to_csv(S+'/work/ma_accuracy_v2.csv',index=False)
json.dump(res,open(S+'/work/ma_results_v2.json','w'),indent=1,default=float)
for k,v in res.items(): print(k,{a:(round(b,4) if isinstance(b,float) else b) for a,b in v.items()} if isinstance(v,dict) else v)
