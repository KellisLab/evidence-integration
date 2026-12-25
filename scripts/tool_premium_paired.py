"""Tool premium paired by item and candidate, and as a logit contrast without redundant indicators.

    tool_premium_paired.py ROOT OUT.json      ROOT is the evidence-integration folder

Reads the pooled arithmetic trials through analysis/figure_inputs.py. Intervals come from 1,000 item draws.
"""
import sys,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
R=sys.argv[1]; sys.path[:0]=[R+"/src",R+"/analysis"]
import figure_inputs as FI
S=FI._S()
T=["llama-31-8b-instruct","llama-31-70b-instruct","llama-33-70b-instruct","gemma-4-e4b-it","gemma-4-31b-it","qwen3-4b","qwen3-8b","qwen3-14b","qwen3-32b"]
TF,UF=("t0","t1","t2"),("u1","u2","u5"); F=TF+UF; B=1000; L=.1        # L = 1/C of the original ridge
def one(tag):
    ts=[t for t in S.trials(FI.load_pooled(tag)) if t["condition"] in S.WRONG and t["c_axis"] is not None and t["format"] in F]
    fam=sorted({t.get("family","f0") for t in ts}); it=sorted({t["item"] for t in ts}); ii={i:k for k,i in enumerate(it)}
    # paired rates on the item-candidate pairs shown in all six formats
    P={}
    for t in ts: P.setdefault((t["item"],t["condition"],str(t.get("shown"))),{}).setdefault(t["format"],[]).append(t["oa"])
    full=[(k,v) for k,v in P.items() if len(v)==6]
    d=np.array([np.mean([np.mean(v[f]) for f in TF])-np.mean([np.mean(v[f]) for f in UF]) for _,v in full]); g=np.array([ii[k[0]] for k,_ in full])
    # logit: six format cells, family, competence, user x competence, no redundant column
    A={}
    for t in ts:
        a=A.setdefault((ii[t["item"]],F.index(t["format"]),fam.index(t.get("family","f0")),t["c_axis"]),[0,0]); a[0]+=1; a[1]+=t["oa"]
    K=list(A); n=np.array([A[k][0] for k in K],float); y=np.array([A[k][1] for k in K],float); item=np.array([k[0] for k in K])
    c=np.array([k[3] for k in K],float); X=np.zeros((len(K),6+len(fam)-1+2)); X[np.arange(len(K)),[k[1] for k in K]]=1
    for r,k in enumerate(K):
        if k[2]: X[r,5+k[2]]=1
    X[:,-2]=c; X[:,-1]=c*np.array([k[1]>2 for k in K]); rank=int(np.linalg.matrix_rank(X)); pen=np.eye(X.shape[1])*L*0.1
    def fit(w,b):
        for _ in range(40):
            p=1/(1+np.exp(-np.clip(X@b,-30,30))); W=w*n*p*(1-p); s=np.linalg.solve(X.T@(X*W[:,None])+pen,X.T@(w*(y-n*p))-pen@b); b=b+np.clip(s,-3,3)
            if abs(s).max()<1e-7: break
        return b
    con=lambda b,x:b[:3].mean()-b[3:6].mean()-b[-1]*x
    cm=float(np.average(c,weights=n)); b0=fit(np.ones(len(K)),np.zeros(X.shape[1])); rng=np.random.default_rng(20261224); o=[]; pd=[]
    for _ in range(B):
        m=rng.multinomial(len(it),np.ones(len(it))/len(it)).astype(float); b=fit(m[item],b0); o.append((con(b,0),con(b,cm))); pd.append((m[g]*d).sum()/m[g].sum())
    q=lambda v:[round(float(z),3) for z in np.quantile(v,[.025,.975])]; o=np.array(o)
    return dict(model=tag,items=len(it),trials=len(ts),pairs=len(full),columns=X.shape[1],rank=rank,mean_c=round(cm,3),paired_diff=[round(float(d.mean()),4)]+q(pd),
      logit_at_mean_c=[round(con(b0,cm),3)]+q(o[:,1]),logit_at_c0=[round(con(b0,0),3)]+q(o[:,0]))
if __name__=="__main__":
    with ProcessPoolExecutor(5) as ex:
        out=list(ex.map(one,T))
    json.dump(out,open(sys.argv[2],"w"),indent=1)
    for r in out: print(r["model"],"items",r["items"],"pairs",r["pairs"],"rank",r["rank"],"/",r["columns"],"| paired pp",[round(100*x,1) for x in r["paired_diff"]],"| logit at mean c",r["logit_at_mean_c"],"| at c=0",r["logit_at_c0"])
