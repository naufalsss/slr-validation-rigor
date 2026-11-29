import json,re,sys,csv
S=sys.argv[1]
m=json.load(open(S+'/work/map_raw.json')); keys=sorted(m)
F={
'cv':r'cross[- ]?validation|\b\d+[- ]fold\b|k-fold|stratified k',
'holdout':r'train[- ]?test split|hold[- ]?out|\b(80|70|75|90)\s?[/:–-]\s?(20|30|25|10)\b|test set|testing set',
'external':r'external validation|out[- ]of[- ]time|temporal validation|cross-dataset|independent (test )?dataset|second dataset|two (benchmark |public |publicly available )?datasets',
'imb_handling':r'\bSMOTE\b|ADASYN|over-?sampling|under-?sampling|class[_ ]weight|CTGAN|GAN-based|cost-sensitive|random oversampling',
'imb_metric':r'\bF1|f-score|f-measure|AUC|balanced accuracy|\bMCC\b|matthews|G-mean|kappa|PR-AUC|average precision',
'leak_aware':r'leakage|leak-free|within (each|the) (training )?fold|only (to|on) the training|exclusively (to|on|within) the training|applied (only )?(to|on) the training (data|set|portion)|after (the )?(train|data)[- ]?(test )?split',
'baseline':r'\bbaseline\b|majority[- ]class|dummy classifier|naive (baseline|classifier)|zero ?r\b',
'stat_test':r'wilcoxon|friedman|mcnemar|nemenyi|delong|t-test|paired t|confidence interval|95% ci|bootstrap',
'tuning':r'grid ?search|random(ized)? search|bayesian optimi|optuna|hyper-?parameter (tuning|optimi)|tpot|genetic algorithm',
'shap':r'\bSHAP\b|shapley',
'lime':r'\bLIME\b',
'perm_imp':r'permutation (feature )?importance',
'feat_imp':r'feature importance|variable importance|gini importance|importance scores?',
'pdp':r'partial dependence|\bPDP\b|\bICE\b|accumulated local',
'fairness':r'fairness|demographic parity|equal(ized)? (opportunity|odds)|disparate impact|bias audit|subgroup (fairness|analysis)|protected attribute|sensitive attribute',
'calibration':r'calibration|brier',
'code_avail':r'github\.com|code (is |are )?(publicly )?available|source code|zenodo|figshare|osf\.io',
'ibm':r'IBM|watson',
'kaggle':r'kaggle',
'synthetic_note':r'fictional|synthetic (data|dataset|employee)',
}
rows=[]
for k in keys:
    t=re.sub(r'\s+',' ',open(S+'/work/txt/'+k+'.full.txt',errors='ignore').read())
    r=[x.start() for x in re.finditer(r'\bReferences\b|\bREFERENCES\b|\bBibliography\b',t)]
    if r and r[-1]>len(t)*0.5: t=t[:r[-1]]
    row={'doi':m[k][0],'file':k}
    for f,p in F.items(): row[f]=len(re.findall(p,t,flags=re.I))
    rows.append(row)
json.dump(rows,open(S+'/work/flags_raw.json','w'),indent=0)
cols=list(F)
print('i  '+' '.join(c[:5] for c in cols))
for i,r in enumerate(rows): print(f'{i:2d} '+' '.join(f'{min(r[c],99):5d}' for c in cols),r['file'][:25])
