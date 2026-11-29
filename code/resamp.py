import json,re,sys
S=sys.argv[1]; idx=[int(x) for x in sys.argv[2].split(',')]
m=json.load(open(S+'/work/map_raw.json')); keys=sorted(m)
R=re.compile(r'\bSMOTE\w*|ADASYN|over-?sampl\w*|under-?sampl\w*|\bGAN\b|CTGAN|class[_ ]weight\w*|resampl\w*')
C=re.compile(r'split|training (set|data|fold|portion|subset)|test(ing)? (set|data)|before|after|prior to|entire (data|dataset)|whole dataset|full dataset|only (to|on)',re.I)
for i in idx:
    t=re.sub(r'\s+',' ',open(S+'/work/txt/'+keys[i]+'.full.txt',errors='ignore').read())
    r=[x.start() for x in re.finditer(r'\bReferences\b|\bREFERENCES\b',t)]
    if r and r[-1]>len(t)*0.5: t=t[:r[-1]]
    sents=re.split(r'(?<=[.!?])\s+',t); out=[s for s in sents if R.search(s) and C.search(s)]
    print(f'### [{i}] n={len(out)}')
    for s in out[:4]: print('  -',s[:300])
