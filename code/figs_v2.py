import json,sys,math
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
S=sys.argv[1]; O=S+'/paper/figures/'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
D=pd.read_csv(S+'/work/extraction_v2.csv'); A=pd.read_csv(S+'/work/ma_accuracy_v2.csv'); R=json.load(open(S+'/work/ma_results_v2.json')); O=S+'/paper_v2/figures/'
BLUE='#1f5aa6'; GREY='#7f7f7f'; ORANGE='#d9822b'
TASKS=['Attrition & turnover','Graduate employability & placement','Recruitment & matching','Job postings & labour-market intelligence','Unemployment & public employment services','Engagement & satisfaction']
COL=['#1f5aa6','#5b9bd5','#d9822b','#70ad47','#8064a2','#a5a5a5']
# ---- Fig PRISMA
fig,ax=plt.subplots(figsize=(7.0,6.2)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,100)
def box(x,y,w,h,t,fc='white',fs=7.2,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='square,pad=0',fc=fc,ec='black',lw=0.8))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,wrap=True,fontweight='bold' if bold else 'normal')
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=0.8,color='black'))
for (y,h,lab) in [(76,22,'Identification'),(18,56,'Screening'),(0,16,'Included')]:
    box(0,y,6,h,'',fc='#dbe5f1'); ax.text(3,y+h/2,lab,rotation=90,ha='center',va='center',fontsize=8,fontweight='bold')
box(8,80,40,18,'Records identified from Scopus\n(TITLE-ABS-KEY; 12 search strings;\nsearch run from 3 Nov 2026)\n(n = 694)')
box(54,78,44,20,'Records removed before screening:\nDuplicate records (n = 78)\nOutside 2016–2026 (n = 18)\nSource not ranked Q1–Q4 in SJR (n = 31)\nRecords without abstract (n = 0)',fs=6.8)
arr(48,89,54,89)
box(8,60,40,10,'Records screened (title/abstract)\n(n = 567)'); arr(28,80,28,70)
box(54,60,44,10,'Records excluded\n(n = 387)'); arr(48,65,54,65)
box(8,42,40,10,'Reports sought for retrieval\n(n = 180)'); arr(28,60,28,52)
box(54,42,44,10,'Reports not retrieved\n(n = 112: 100 unavailable in the tool,\n12 paywalled/inaccessible)',fs=6.8); arr(48,47,54,47)
box(8,20,40,14,'Reports assessed for eligibility\n(full text)\n(n = 68)'); arr(28,42,28,34)
box(54,17,44,20,'Reports excluded (n = 9):\nSecondary studies (n = 3)\nNo evaluated ML model (n = 2)\nOutcome not workforce-related (n = 2)\nNo empirical evaluation (n = 1)\nConference proceedings (n = 1)',fs=6.6); arr(48,27,54,27)
box(8,1,40,14,'Studies included in the\nsystematic review (n = 59)\nof which in the meta-analysis\nof accuracy (k = 39)',fs=6.8); arr(28,20,28,14)
fig.savefig(O+'prisma.pdf',bbox_inches='tight'); fig.savefig(O+'prisma.png',dpi=200,bbox_inches='tight'); plt.close(fig)
# ---- Fig year x task
yrs=list(range(2018,2027)); fig,ax=plt.subplots(figsize=(3.45,2.3)); bottom=np.zeros(len(yrs))
for t,c in zip(TASKS,COL):
    v=np.array([((D.year==y)&(D.task==t)).sum() for y in yrs]); ax.bar(yrs,v,bottom=bottom,color=c,label=t,width=0.75,edgecolor='white',lw=0.3); bottom+=v
for y,b in zip(yrs,bottom):
    if b>0: ax.text(y,b+0.3,int(b),ha='center',fontsize=7)
ax.set_xticks(yrs); ax.set_xticklabels([str(y)[2:] for y in yrs]); ax.set_xlabel('Publication year (20xx)'); ax.set_ylabel('Number of studies'); ax.set_ylim(0,24)
ax.legend(fontsize=5.6,frameon=False,loc='upper left')
fig.savefig(O+'years.pdf',bbox_inches='tight'); plt.close(fig)
# ---- Fig rigor prevalence
items=[('V','Validation design stated'),('M','Imbalance-aware metric reported'),('B','Naive/rule baseline'),('S','Significance test or CI'),('L','Leakage-safe preprocessing stated'),('R','Code/data availability'),('C','Calibration assessed'),('E','External/temporal validation')]
D['resamp_any']=(D.resamp!='none').astype(int); D['resamp_before']=(D.resamp=='before').astype(int)
extra=[('resamp_any','Resampling used'),('resamp_before','Resampling before split'),('synth','Synthetic/fictional data'),('xai_any','Post-hoc XAI (SHAP/LIME/PDP/PI)'),('fair','Fairness assessment'),('open_data','Public dataset')]
fig,ax=plt.subplots(figsize=(3.45,3.1)); labs=[];vals=[];cols=[]
for k,l in items+extra: labs.append(l); vals.append(D[k].mean()*100); cols.append(BLUE if (k,l) in items else ORANGE)
yy=np.arange(len(labs))[::-1]; ax.barh(yy,vals,color=cols,height=0.65)
for y,v,k in zip(yy,vals,[k for k,_ in items+extra]): ax.text(v+1,y,f'{v:.0f}% ({int(D[k].sum())})',va='center',fontsize=6.5)
ax.set_yticks(yy); ax.set_yticklabels(labs,fontsize=6.8); ax.set_xlim(0,115); ax.set_xlabel('Share of included studies (%), n = 59')
ax.axhline(len(extra)-0.5,color=GREY,lw=0.5,ls='--')
fig.savefig(O+'rigor.pdf',bbox_inches='tight'); plt.close(fig)
# ---- Forest plot
names=json.load(open(S+'/work/shortnames.json'))
A=A.sort_values('acc'); k=len(A)
fig,ax=plt.subplots(figsize=(3.45,7.4)); inv=lambda z:1/(1+np.exp(-z))
for j,(_,r) in enumerate(A.iterrows()):
    se=math.sqrt(r.v); lo,hi=inv(r.y-1.96*se),inv(r.y+1.96*se); y=k-j+1
    c=ORANGE if r.synth==1 else BLUE
    ax.plot([lo,hi],[y,y],color=c,lw=0.8); ax.plot(r.acc,y,'s',color=c,ms=2.5+6*(1/r.v)/(1/A.v).max())
    ax.text(0.385,y,names[str(int(r.idx))],fontsize=5.6,va='center')
    ax.text(1.005,y,f'{r.acc:.3f}  {int(round(r.n_eff))}{"*" if r.n_imputed==1 else ""}',fontsize=5.4,va='center')
o=R['overall']; y0=0
ax.fill([o['lo'],o['pooled'],o['hi'],o['pooled']],[y0,y0+0.45,y0,y0-0.45],color='black')
ax.plot([o['pi_lo'],o['pi_hi']],[y0-1,y0-1],color='black',lw=0.8); ax.text(0.385,y0,'RE pooled (REML)',fontsize=6,va='center',fontweight='bold'); ax.text(0.385,y0-1,'95% PI',fontsize=5.6,va='center')
ax.text(1.005,y0,f"{o['pooled']:.3f}",fontsize=5.6,va='center',fontweight='bold')
ax.axvline(o['pooled'],color=GREY,lw=0.5,ls=':'); ax.set_xlim(0.38,1.12); ax.set_xticks([0.5,0.6,0.7,0.8,0.9,1.0]); ax.set_yticks([]); ax.set_ylim(-2,k+4)
ax.spines['left'].set_visible(False); ax.set_xlabel('Reported accuracy (95% CI)')
ax.text(1.005,k+2,'Acc   n',fontsize=5.6,fontweight='bold'); ax.text(0.385,k+2,'Study',fontsize=5.6,fontweight='bold')
ax.plot([],[],'s',color=BLUE,label='Real or unverified data'); ax.plot([],[],'s',color=ORANGE,label='Synthetic/fictional data'); ax.legend(fontsize=5.5,frameon=False,loc='upper left',bbox_to_anchor=(0.0,1.035),ncol=2)
fig.savefig(O+'forest.pdf',bbox_inches='tight'); plt.close(fig)
# ---- Funnel
fig,ax=plt.subplots(figsize=(3.45,2.4)); se=np.sqrt(A.v); b=math.log(o['pooled']/(1-o['pooled']))
ax.scatter(A.y,se,s=10,c=[ORANGE if x==1 else BLUE for x in A.synth],edgecolor='none')
ss=np.linspace(0,se.max()*1.05,50); ax.plot(b-1.96*ss,ss,color=GREY,lw=0.6,ls='--'); ax.plot(b+1.96*ss,ss,color=GREY,lw=0.6,ls='--'); ax.axvline(b,color='black',lw=0.6)
ax.invert_yaxis(); ax.set_xlabel('Logit(accuracy)'); ax.set_ylabel('Standard error')
fig.savefig(O+'funnel.pdf',bbox_inches='tight'); plt.close(fig)
# ---- accuracy vs no-information rate
N_=A[A.nir.notna()].copy(); fig,ax=plt.subplots(figsize=(3.45,2.7))
ax.plot([0.55,1],[0.55,1],color='black',lw=0.7,ls='--'); ax.fill_between([0.55,1],[0.55,1],[0.575,1.025],color='#dddddd',lw=0)
for _,r in N_.iterrows():
    ax.plot(r.nir,r.acc,'o',color=BLUE if r.L==1 else ORANGE,ms=4)
for _,r in N_[(N_.acc-N_.nir)<=0.025].iterrows(): ax.annotate(names[str(int(r.idx))],(r.nir,r.acc),fontsize=5.3,xytext=(4,-7),textcoords='offset points')
ax.set_xlim(0.58,0.95); ax.set_ylim(0.62,1.005); ax.set_xlabel('No-information rate (majority-class accuracy)'); ax.set_ylabel('Reported accuracy')
ax.text(0.94,0.635,'dashed: accuracy = no-information rate\ngrey band: within 2.5 pp',fontsize=5.4,ha='right')
ax.plot([],[],'o',color=BLUE,label='Leakage-safe stated'); ax.plot([],[],'o',color=ORANGE,label='Not stated'); ax.legend(fontsize=5.6,frameon=False,loc='upper left')
fig.savefig(O+'nir.pdf',bbox_inches='tight'); plt.close(fig)
print('ok')
