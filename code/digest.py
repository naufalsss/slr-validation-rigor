import json,re,sys
S=sys.argv[1]; idx=[int(x) for x in sys.argv[2].split(',')]
m=json.load(open(S+'/work/map_raw.json')); keys=sorted(m)
P=re.compile(r'[^.]{0,140}\b(accuracy|AUC|AUROC|ROC-AUC|F1|F-measure|balanced accuracy|R2|R²|RMSE|MCC)\b[^.]{0,40}?\d+(\.\d+)?\s?%?[^.]{0,120}',re.I)
N=re.compile(r'[^.]{0,80}\b(\d{1,3}(,\d{3})+|\d{3,6})\s+(employees|records|instances|samples|observations|graduates|students|job postings|postings|participants|respondents|rows|candidates|resumes|applicants|job seekers|individuals)\b[^.]{0,60}',re.I)
for i in idx:
    k=keys[i]; t=re.sub(r'\s+',' ',open(S+'/work/txt/'+k+'.full.txt',errors='ignore').read())
    r=[x.start() for x in re.finditer(r'\bReferences\b|\bREFERENCES\b',t)]
    if r and r[-1]>len(t)*0.5: t=t[:r[-1]]
    head=t[:4500]
    print(f'### [{i}] {m[k][0]} | {k[:45]}')
    seen=set()
    for mm in list(P.finditer(head))[:3]+list(P.finditer(t[int(len(t)*0.55):]))[:3]:
        s=mm.group(0).strip()
        if s[:60] in seen: continue
        seen.add(s[:60]); print('  M:',s[:300])
    for mm in list(N.finditer(t))[:2]: print('  N:',mm.group(0).strip()[:200])
