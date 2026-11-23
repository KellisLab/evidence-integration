#!/usr/bin/env python3
"""Slope of unproposed answers against the candidate weight of the proposed answer, from stored scores.

Each score is the summed in-context log-probability of the prefix `Answer: <integer>`, with no newline or
end-of-sequence term. Every arithmetic item has eight target values, the truth and the candidates of the
seven wrong-candidate conditions, each scored with no candidate shown (cell `none`) and with each wrong
candidate proposed in the user format `u1` or the tool format `t0`. For each model and format:

  k     the candidate weight, the slope of the proposed candidate's margin over the truth on its margin with
        no candidate shown, with item and rung fixed effects. It must match `slope_within` in the
        --reference CSV (the locality table of scripts/law/compose_analyze.py) to 1e-8.
  beta  the slope for unproposed answers, from pairwise differences between targets that were not proposed,
        regressed through the origin on the same differences with no candidate shown. The primary estimand
        keeps the truth among the seven unproposed targets; the sensitivity estimand uses the six wrong ones.

The output gives beta - k with an item bootstrap interval, and the error of predicting the unproposed
contrasts with k fixed (RMSE, median and 90th-percentile absolute error in nats, uncentered R^2). No model is
run.

Reads <root>/<model>/c1-*.parquet. Writes per model and format results, inventory and bootstrap draws, then
results.json, results.csv, eligibility-inventory.json and run-manifest.json, to --out.

Usage: analyze_noncandidate.py --root DIR --reference CSV --out DIR [--bootstrap 2000] [--workers N]
           [--models a,b] [--inventory-only]
"""
from __future__ import annotations
import argparse, concurrent.futures, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ORDER=['llama-31-8b-instruct','llama-31-70b-instruct','llama-33-70b-instruct',
       'gemma-4-e4b-it','gemma-4-31b-it','qwen3-4b','qwen3-8b','qwen3-14b','qwen3-32b']
CONDS=['correct','near_miss','ld_keep_10','ld_break_11','ld_keep_30','ld_break_29','ld_keep_90','ld_break_89']
FMT=['u1','t0']; EVENT='unterminated canonical prefix Answer: <integer>; no newline or EOS'
COLS=['item','truth','stage','cell','cond1','v1','target','y','seq_logprob']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def serial(v):
    """JSON fallback that converts NumPy scalars and arrays."""
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(type(v).__name__)
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,default=serial,allow_nan=False)+'\n')

def load_model(root,tag):
    """Baseline scores q (items, 8), evidence scores per format (items, 7, 8) and an eligibility record.

    Target 0 is the truth and target c + 1 the candidate of condition c. An evidence prompt with a missing,
    nonfinite or inconsistent row is left as NaN and listed in the exclusions.
    """
    fs=sorted((Path(root)/tag).glob('c1-*.parquet'))
    if not fs:raise ValueError('No c1 files: '+tag)
    df=pd.concat([pd.read_parquet(f,columns=COLS) for f in fs],ignore_index=True)
    rec={'model':tag,'raw_rows':len(df),'score_event':EVENT,'nonfinite_rows':int((~np.isfinite(df.seq_logprob)).sum())}
    if set(df.stage)!= {'c1'}:raise ValueError('Unexpected stage '+tag)
    dup=df.duplicated(['item','cell','cond1','target'],keep=False)
    rec['duplicate_key_rows']=int(dup.sum())
    if dup.any():raise ValueError('Duplicate score keys '+tag)
    badtarget=~df.target.isin(['y:'+c for c in CONDS])
    if badtarget.any():raise ValueError('Unexpected target '+tag)
    baseline=df[df.cell=='none'];items=sorted(df.item.unique())
    q=[];values=[];kept=[];exclusions=[];p_by_fmt={f:[] for f in FMT}
    for item in items:
        b=baseline[baseline.item==item].set_index('target')
        if len(b)!=8 or not np.isfinite(b.seq_logprob).all():
            exclusions.append({'item':int(item),'reason':'incomplete/nonfinite baseline'});continue
        b=b.loc[['y:'+c for c in CONDS]]
        vals=b.y.to_numpy(dtype=np.int64);truth=int(vals[0])
        if len(set(vals))!=8 or not (b.truth==truth).all():
            exclusions.append({'item':int(item),'reason':'invalid baseline roster/truth'});continue
        arrays={}
        for fmt in FMT:
            a=np.full((7,8),np.nan)
            for ci,cond in enumerate(CONDS[1:]):
                g=df[(df.item==item)&(df.cell==fmt)&(df.cond1==cond)].set_index('target')
                why=None
                if len(g)!=8 or not np.isfinite(g.seq_logprob).all():why='incomplete/nonfinite evidence'
                else:
                    g=g.loc[['y:'+c for c in CONDS]]
                    if not np.array_equal(g.y.to_numpy(),vals):why='target roster mismatch'
                    elif not (g.truth==truth).all():why='truth mismatch'
                    elif not (g.v1==vals[ci+1]).all():why='proposed value mismatch'
                if why:exclusions.append({'item':int(item),'fmt':fmt,'cond':cond,'reason':why})
                else:a[ci]=g.seq_logprob.to_numpy(dtype=float)
            arrays[fmt]=a
        kept.append(int(item));q.append(b.seq_logprob.to_numpy(dtype=float));values.append(vals)
        for fmt in FMT:p_by_fmt[fmt].append(arrays[fmt])
    q=np.array(q);values=np.array(values);ps={f:np.array(v) for f,v in p_by_fmt.items()}
    rec.update(raw_items=len(items),baseline_eligible_items=len(kept),item_ids=kept,exclusions=exclusions,
               correct_evidence_rows_excluded=int(((df.cell!='none')&(df.cond1=='correct')).sum()),
               by_channel={f:{'eligible_wrong_prompts':int(np.isfinite(ps[f]).all(axis=2).sum()),
                              'excluded_wrong_prompts':int((~np.isfinite(ps[f]).all(axis=2)).sum()),
                              'items_with_any_eligible_prompt':int(np.isfinite(ps[f]).all(axis=2).any(axis=1).sum())}
                           for f in FMT})
    return q,ps,rec

def item_xtx(q,p):
    """Per-item sufficient statistics for the candidate weight with item and rung fixed effects.

    Centering within item absorbs the item intercept. The remaining seven columns are the margin with no
    candidate shown and six rung dummies. Weighted sums of these per-item terms give the fit for any item
    weights, including items with some prompts excluded.
    """
    n=len(q);xx=np.zeros((n,7,7));xy=np.zeros((n,7));counts=np.zeros(n,int)
    for i in range(n):
        ok=np.isfinite(p[i]).all(axis=1);ci=np.flatnonzero(ok);counts[i]=len(ci)
        if not len(ci):continue
        x=q[i,ci+1]-q[i,0];y=p[i,ci,ci+1]-p[i,ci,0]
        d=np.column_stack([x,np.eye(7)[ci,:6]])
        d=d-d.mean(axis=0);y=y-y.mean()
        xx[i]=d.T@d;xy[i]=d.T@y
    return xx,xy,counts

def solve_k(xx,xy,w):
    """Candidate weight k for each row of item weights w."""
    a=(w@xx.reshape(len(xx),-1)).reshape(len(w),7,7);b=w@xy
    return np.linalg.solve(a,b[...,None])[...,0,0]

def noncandidate_stats(q,p,wrong_only):
    """Per-item sums over unproposed target pairs, and the pooled pair differences x and y."""
    n=len(q);stats=np.zeros((n,4));dxs=[];dys=[]
    # Per-item sums xx, xy, yy and pair count over unordered pairs. Counting
    # both orders would double every sum and leave all estimates unchanged.
    for i in range(n):
        xi=[];yi=[]
        for c in range(7):
            if not np.isfinite(p[i,c]).all():continue
            targets=[t for t in range(8) if t!=c+1 and (not wrong_only or t!=0)]
            lo,hi=np.triu_indices(len(targets),1);t=np.array(targets)
            x=q[i,t[lo]]-q[i,t[hi]];y=p[i,c,t[lo]]-p[i,c,t[hi]]
            xi.append(x);yi.append(y)
        if xi:
            x=np.concatenate(xi);y=np.concatenate(yi)
            stats[i]=[x@x,x@y,y@y,len(x)];dxs.append(x);dys.append(y)
    return stats,np.concatenate(dxs),np.concatenate(dys)

def ci(x):return [float(v) for v in np.quantile(x,[.025,.975])]

def analyze_cell(task):
    """Fit k and beta for one model and format, bootstrap both by item, and write the cell's files."""
    tag,fmt,root,reffile,boots,index,out=task
    q,ps,inventory=load_model(root,tag);p=ps[fmt];n=len(q)
    xx,xy,nc=item_xtx(q,p);ones=np.ones((1,n));k=float(solve_k(xx,xy,ones)[0])
    ref=pd.read_csv(reffile);rr=ref[(ref.model==tag)&(ref.fmt==fmt)]
    if len(rr)!=1:raise ValueError('no unique reference weight for '+tag+' '+fmt)
    reference=float(rr.iloc[0].slope_within)
    if abs(k-reference)>1e-8:raise ValueError(f'k differs from the reference CSV for {tag} {fmt}: {k} vs {reference}')
    rng=np.random.default_rng(20261108+index)
    weights=rng.multinomial(n,np.ones(n)/n,size=boots).astype(float)
    kb=solve_k(xx,xy,weights);records=[];draws={}
    for wrong_only in [False,True]:
        label='primary_unproposed_including_truth' if not wrong_only else 'sensitivity_unproposed_wrong_only'
        st,x,y=noncandidate_stats(q,p,wrong_only);tot=st.sum(axis=0);bt=weights@st
        beta=float(tot[1]/tot[0]);bb=bt[:,1]/bt[:,0]
        residual=y-k*x;fitted=y-beta*x
        rmse=float(np.sqrt(np.mean(residual**2)))
        rmseb=np.sqrt(np.maximum(0,bt[:,2]-2*kb*bt[:,1]+kb**2*bt[:,0])/bt[:,3])
        row=dict(model=tag,fmt=fmt,estimand=label,score_event=EVENT,
                 items=n,items_with_any_eligible_prompt=int((nc>0).sum()),prompts=int(nc.sum()),
                 unproposed_prefixes_per_prompt=6 if wrong_only else 7,pair_contrasts=int(tot[3]),
                 candidate_weight_k=k,reference_k=reference,reference_k_abs_difference=abs(k-reference),
                 k_ci95=ci(kb),noncandidate_slope_beta=beta,beta_ci95=ci(bb),
                 beta_minus_k=beta-k,difference_ci95=ci(bb-kb),
                 difference_ci_excludes_zero=bool(np.quantile(bb-kb,.025)>0 or np.quantile(bb-kb,.975)<0),
                 fixed_k_rmse_nats=rmse,fixed_k_rmse_ci95=ci(rmseb),
                 fixed_k_median_abs_nats=float(np.median(np.abs(residual))),
                 fixed_k_p90_abs_nats=float(np.quantile(np.abs(residual),.9)),
                 fixed_k_uncentered_r2=float(1-(residual@residual)/tot[2]),
                 fitted_beta_rmse_nats=float(np.sqrt(np.mean(fitted**2))),
                 fitted_beta_uncentered_r2=float(1-(fitted@fitted)/tot[2]),
                 bootstrap_replicates=boots,seed=20261108+index)
        records.append(row);draws[label+'_beta']=bb;draws[label+'_difference']=bb-kb;draws[label+'_rmse']=rmseb
    draws['k']=kb
    np.savez_compressed(Path(out)/(tag+'-'+fmt+'-bootstrap.npz'),**draws)
    dump(Path(out)/(tag+'-'+fmt+'-inventory.json'),inventory)
    dump(Path(out)/(tag+'-'+fmt+'-results.json'),records)
    print(tag,fmt,'k',round(k,5),'primary beta',round(records[0]['noncandidate_slope_beta'],5),
          'difference CI',records[0]['difference_ci95'],flush=True)
    return records,inventory

def main():
    """Run every model and format in parallel and write the combined results and run manifest."""
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--workers',type=int,default=18)
    ap.add_argument('--models',default=','.join(ORDER));ap.add_argument('--inventory-only',action='store_true')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);models=a.models.split(',')
    if a.inventory_only:
        inventory=[]
        for tag in models:
            _,_,rec=load_model(a.root,tag);inventory.append(rec)
        dump(a.out/'eligibility-inventory.json',inventory);return
    tasks=[(tag,fmt,str(a.root),str(a.reference),a.bootstrap,ORDER.index(tag),str(a.out)) for tag in models for fmt in FMT]
    records=[];invs={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for rows,inv in ex.map(analyze_cell,tasks):records.extend(rows);invs[inv['model']]=inv
    dump(a.out/'results.json',records);dump(a.out/'eligibility-inventory.json',list(invs.values()))
    flat=[]
    for r in records:
        row={}
        for k,v in r.items():
            if isinstance(v,list):row[k+'_lo'],row[k+'_hi']=v
            else:row[k]=v
        flat.append(row)
    with (a.out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    dump(a.out/'run-manifest.json',dict(reference_sha256=sha(a.reference),
         arguments=dict(bootstrap=a.bootstrap,models=models),
         versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__),score_event=EVENT))

if __name__=='__main__':main()
