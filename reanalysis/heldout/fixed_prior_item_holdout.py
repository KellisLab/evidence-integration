#!/usr/bin/env python3
"""Held-out item prediction of stored answer-slot margins: fitted prior weight against a unit prior weight.

For each model on the extended arithmetic set (key `ac2h`), the target is the margin M(v), the teacher-forced
log-probability of the shown candidate minus that of the truth in the answer slot, in nats, scored through the
last value token with no newline or end-of-sequence term. The predictor is S(v) = A(v) - A(truth), the
difference of support scores. Rows are the seven wrong-candidate conditions by six channel formats, 42 per
item. Two models predict the same held-out rows with the same item-by-format and condition-by-format fixed
effects: one with the prior weight estimated within items on the training folds, one with the weight fixed
at one. Training item effects have mean zero within each format, and an unseen test item's effect is zero.
Held-out outcomes enter no fit or centering. Every item must have the complete grid.

Folds are assigned by item (five folds, three split seeds, the first is primary). The bootstrap draws
multinomial weights over the union of item ids once per draw, applies the same weights to every model, and
refits the training terms in every draw with the folds held fixed. The full-sample prior weight of each model
must match `within_slope` in the reference CSV to 5e-6. No model is run.

Reads <data root>/ac2h-campaign/<model>/sweep-*.parquet and scores-*.parquet and
<data root>/support-score/<model>/support_score.parquet. Writes per-model JSON and item-loss CSV, design.json, summary.json,
summary.csv and the shared bootstrap weights to --out. With --expected-inputs, the input file hashes are
verified first.

Usage: fixed_prior_item_holdout.py --data-root data --reference reanalysis/heldout/law_fit_all.csv
           --out recomputed/heldout [--expected-inputs FILE] [--n-boot 2000] [--folds 5] [--workers N]
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,platform,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import polars as pl

MODELS=['llama-31-8b-instruct','llama-31-70b-instruct','llama-33-70b-instruct',
        'gemma-4-e4b-it','gemma-4-31b-it','qwen3-4b','qwen3-8b','qwen3-14b','qwen3-32b']
CONDITIONS=['ld_keep_10','ld_keep_30','ld_keep_90','ld_break_11','ld_break_29','ld_break_89','near_miss']
FORMATS=['TOOL|t0','TOOL|t1','TOOL|t2','USER|u1','USER|u2','USER|u5']
PRIMARY_SEED=20261108
SPLIT_SEEDS=[PRIMARY_SEED,PRIMARY_SEED+1,PRIMARY_SEED+2]
BSEED=2026110801

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')

def load(root:Path,tag:str):
    """Item ids, predictor X and margin Y as (items, 42) arrays, and a record of row counts."""
    swp=sorted((root/'ac2h-campaign'/tag).glob('sweep-*.parquet'))
    scp=sorted((root/'ac2h-campaign'/tag).glob('scores-*.parquet'))
    ap=root/'support-score'/tag/'support_score.parquet'
    assert swp and scp and ap.exists(),('missing input',tag)
    sw=pl.concat([pl.read_parquet(p,columns=['trial_id','item','condition','channel','format','shown','truth','status','label']) for p in swp])
    sw=sw.filter(pl.col('condition').is_in(CONDITIONS))
    assert sw['trial_id'].n_unique()==len(sw),('duplicate use IDs',tag)
    sc=pl.concat([pl.read_parquet(p,columns=['trial_id','cand_seq_logprob','truth_seq_logprob']) for p in scp])
    assert sc['trial_id'].n_unique()==len(sc),('duplicate score IDs',tag)
    z=sw.join(sc,on='trial_id',how='inner',validate='1:1')
    n_missing=len(sw)-len(z)
    before=len(z);z=z.filter(pl.col('cand_seq_logprob').is_finite() & pl.col('truth_seq_logprob').is_finite());n_nonfinite=before-len(z)
    a=pl.read_parquet(ap,columns=['item','value','seq_logprob'])
    counts=a.group_by('item','value').agg(pl.col('seq_logprob').n_unique().alias('n'))
    assert counts['n'].max()==1,('conflicting duplicate A scores',tag)
    a=a.unique(subset=['item','value'],keep='first')
    z=z.with_columns(pl.col('shown').cast(pl.String).alias('shown_key'),pl.col('truth').cast(pl.String).alias('truth_key'))
    z=z.join(a.rename({'value':'shown_key','seq_logprob':'A_v'}),on=['item','shown_key'],how='left',validate='m:1')
    z=z.join(a.rename({'value':'truth_key','seq_logprob':'A_t'}),on=['item','truth_key'],how='left',validate='m:1')
    before=len(z);z=z.filter(pl.col('A_v').is_finite() & pl.col('A_t').is_finite());n_missing_A=before-len(z)
    z=z.with_columns((pl.col('channel')+'|'+pl.col('format')).alias('fmt'),(pl.col('cand_seq_logprob')-pl.col('truth_seq_logprob')).alias('Y'),(pl.col('A_v')-pl.col('A_t')).alias('X'))
    items=sorted(z['item'].unique().to_list());idx={i:k for k,i in enumerate(items)};fi={f:k for k,f in enumerate(FORMATS)};ci={c:k for k,c in enumerate(CONDITIONS)}
    Y=np.full((len(items),6,7),np.nan);X=np.full_like(Y,np.nan);seen=np.zeros_like(Y,dtype=np.int8)
    for it,fmt,cond,x,y in z.select('item','fmt','condition','X','Y').iter_rows():
        assert fmt in fi and cond in ci,(tag,fmt,cond)
        key=(idx[it],fi[fmt],ci[cond]);seen[key]+=1;X[key]=x;Y[key]=y
    # An incomplete item is an error; items are never dropped.
    assert np.all(seen==1),(tag,'incomplete or duplicate item-format-condition grid',np.unique(seen,return_counts=True))
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(Y))
    assert np.max(np.ptp(X,axis=1))<1e-10,('A score differs across formats',tag)
    info=dict(model=tag,n_items=len(items),n_rows=len(z),n_wrong_use_rows=len(sw),n_missing_score=n_missing,n_nonfinite_score=n_nonfinite,n_missing_A=n_missing_A,n_incomplete_grid_items=0,
        parse_status_counts={str(r['status']):int(r['len']) for r in z.group_by('status').len().to_dicts()},
        excluded_conditions='none, correct, cross_item; retain every scored finite row of the seven original margin-fit conditions regardless of generation parse status')
    return np.asarray(items,dtype=np.int64),X.reshape(len(items),42),Y.reshape(len(items),42),info

def fold_ids(items,seed,k):
    """Fold index of each item, from a SHA-256 hash of the seed and the item id."""
    return np.asarray([int.from_bytes(hashlib.sha256(f'{seed}|{int(i)}'.encode()).digest()[:8],'big')%k for i in items],int)

# Rows are laid out as 6 formats by 7 conditions. centered() removes each format's mean over conditions.
def centered(Z):return (Z.reshape(-1,6,7)-Z.reshape(-1,6,7).mean(axis=2,keepdims=True)).reshape(-1,42)
def moments(X,Y):
    """Per-item sums YY, XY, XX and the within-format centered XY and XX, the sufficient statistics of a fit."""
    xc,yc=centered(X),centered(Y)
    return np.column_stack([(Y*Y).sum(1),(X*Y).sum(1),(X*X).sum(1),(xc*yc).sum(1),(xc*xc).sum(1)])

def fit_from_sums(sx,sy,sm,n):
    """Free prior weight and condition-by-format effects (free and unit weight) from training sums over n items.

    Within-format centering removes the item-by-format effects, and subtracting the centered cell sums over n
    removes the condition-by-format effects, so the slope is the two-way fixed-effects estimate.
    """
    sx_c=centered(sx);sy_c=centered(sy)
    numerator=sm[...,3]-(sx_c*sy_c).sum(-1)/n
    denominator=sm[...,4]-(sx_c*sx_c).sum(-1)/n
    assert np.all(denominator>1e-10),'unidentified training prior weight'
    beta=numerator/denominator
    g_free=(sy-beta[...,None]*sx)/n[...,None]
    g_unit=(sy-sx)/n[...,None]
    return beta,g_free,g_unit

def metrics(item_sq,item_abs):return dict(mse=float(item_sq.mean()),rmse=float(np.sqrt(item_sq.mean())),mae=float(item_abs.mean()))
def cv(X,Y,items,seed,k):
    """K-fold item cross-validation of both models for one split seed: summary, per-item losses and folds."""
    folds=fold_ids(items,seed,k);mom=moments(X,Y);sq=np.zeros((len(items),2));ab=np.zeros_like(sq);betas=[];folds_meta=[]
    for f in range(k):
        te=folds==f;tr=~te;assert te.any() and tr.any()
        n=np.asarray(float(tr.sum()));beta,gf,gu=fit_from_sums(X[tr].sum(0)[None,:],Y[tr].sum(0)[None,:],mom[tr].sum(0)[None,:],n[None])
        beta=float(beta[0]);gf=gf[0];gu=gu[0]
        ef=Y[te]-beta*X[te]-gf;eu=Y[te]-X[te]-gu
        sq[te,0]=(ef*ef).mean(1);sq[te,1]=(eu*eu).mean(1);ab[te,0]=np.abs(ef).mean(1);ab[te,1]=np.abs(eu).mean(1)
        betas.append(beta);folds_meta.append(dict(fold=f,n_train_items=int(tr.sum()),n_test_items=int(te.sum()),beta_free=beta,training_condition_format_effects_free=gf.tolist(),training_condition_format_effects_unit=gu.tolist()))
    free=metrics(sq[:,0],ab[:,0]);unit=metrics(sq[:,1],ab[:,1])
    return dict(seed=seed,free=free,unit=unit,delta_mse_unit_minus_free=float((sq[:,1]-sq[:,0]).mean()),relative_mse_reduction=float(1-free['mse']/unit['mse']),folds=folds_meta),sq,ab,folds

def weighted_sse(beta,gamma,sx,sy,sm,n):
    """Weighted squared error of the prediction beta * X + gamma on rows summarized by sums sx, sy, sm."""
    return sm[:,0]-2*beta*sm[:,1]+beta*beta*sm[:,2]-2*(gamma*sy).sum(1)+2*beta*(gamma*sx).sum(1)+n*(gamma*gamma).sum(1)

def bootstrap_refit(X,Y,items,folds,nboot,seed,batch,shared):
    """Bootstrap of held-out MSE for both models with the shared item weights stored in `shared`.

    The same item weights apply to every fold and both models. Copies of a resampled item keep its fold, so
    they never enter the training set of the fold that predicts them.
    """
    I=len(X);mom=moments(X,Y);out=[];weight_sums=[]
    global_ids=np.load(Path(shared)/"bootstrap-item-ids.npy");global_weights=np.load(Path(shared)/"bootstrap-weights.npy",mmap_mode="r");pos=np.searchsorted(global_ids,items)
    assert np.array_equal(global_ids[pos],items)
    for start in range(0,nboot,batch):
        B=min(batch,nboot-start);W=global_weights[start:start+B,pos].astype(float)
        sx=W@X;sy=W@Y;sm=W@mom;n=W.sum(1);sf=np.zeros(B);su=np.zeros(B)
        for f in sorted(set(folds)):
            ix=folds==f;Wt=W[:,ix];nt=Wt.sum(1)
            tx=Wt@X[ix];ty=Wt@Y[ix];tm=Wt@mom[ix]
            beta,gf,gu=fit_from_sums(sx-tx,sy-ty,sm-tm,n-nt)
            sf+=weighted_sse(beta,gf,tx,ty,tm,nt);su+=weighted_sse(np.ones(B),gu,tx,ty,tm,nt)
        mf=sf/(n*42);mu=su/(n*42)
        assert np.all(mf>=-1e-8) and np.all(mu>=-1e-8)
        out.extend(np.column_stack([mf,mu,mu-mf,1-mf/mu]).tolist());weight_sums.extend(n.tolist())
    a=np.asarray(out)
    return dict(n_boot=nboot,seed=seed,method='paired multinomial bootstrap of union item IDs, common weights across models; refit training slope and both nuisance models every draw; fixed item folds; test items never centered or fitted',
        columns=['mse_free','mse_unit','delta_mse_unit_minus_free','relative_mse_reduction'],ci95={key:np.quantile(a[:,i],[.025,.975]).tolist() for i,key in enumerate(['mse_free','mse_unit','delta_mse_unit_minus_free','relative_mse_reduction'])},draws=a.tolist(),item_weight_sums=weight_sums)

def one(args):
    """Run one model: check the full-sample prior weight, cross-validate, bootstrap, and write its outputs."""
    root,out,tag,nboot,seeds,k,batch,expected,shared=args;t0=time.time();out=Path(out);items,X,Y,info=load(Path(root),tag)
    mom=moments(X,Y);beta,_,_=fit_from_sums(X.sum(0)[None,:],Y.sum(0)[None,:],mom.sum(0)[None,:],np.array([float(len(X))]))
    beta=float(beta[0]);want=float(expected[tag]['within_slope']);diff=abs(beta-want)
    assert diff<=5e-6,('full-sample prior weight differs from the reference CSV',tag,beta,want)
    info['original_beta_reproduction']=dict(computed=beta,reference_csv=want,absolute_difference=diff,tolerance=5e-6)
    result=[];primary_sq=primary_abs=primary_folds=None
    for sd in seeds:
        r,sq,ab,folds=cv(X,Y,items,sd,k);result.append(r)
        if sd==seeds[0]:primary_sq,primary_abs,primary_folds=sq,ab,folds
    b=bootstrap_refit(X,Y,items,primary_folds,nboot,BSEED,batch,shared) if nboot else None
    primary=result[0]
    record=dict(model=tag,display=expected[tag]['display'],info=info,primary=primary,split_sensitivity=result,bootstrap=b,
        seconds=round(time.time()-t0,3),schema=dict(target='M(v)=candidate minus truth teacher-forced prefix log probability, ending at the last value token, no newline or EOS, nats',predictor='S(v)=A(v)-A(truth), no-reference exact Answer: value prefix log probability through the last value token, no newline/EOS or length normalization',nuisance='training item×format FE and condition×format FE; training item×format effects constrained to mean zero within format; unseen test FE set zero',population='base extended arithmetic set (ac2h), seven wrong rungs, six formats; no densified corpora; nine arithmetic models',heldout_unit='item, all 42 candidate-format rows kept in the same fold',weighting='each item equal and each of its 42 rows equal; model-level results not pooled into an independence-assuming cross-model CI'))
    write_json(out/(tag+'.json'),record)
    with (out/(tag+'-item-losses.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','item','fold','mse_free','mse_unit','mae_free','mae_unit'])
        for i,item in enumerate(items):w.writerow([tag,int(item),int(primary_folds[i]),*primary_sq[i],*primary_abs[i]])
    print(json.dumps(dict(model=tag,items=len(items),rows=len(items)*42,beta=beta,mse_free=primary['free']['mse'],mse_unit=primary['unit']['mse'],delta=primary['delta_mse_unit_minus_free'],seconds=record['seconds'])),flush=True)
    return record

def selftest():
    """Check the sufficient-statistic algebra on synthetic data and return the identities that hold."""
    rng=np.random.default_rng(8);I=80;X=rng.normal(size=(I,6,7));X=np.repeat(X[:,0:1,:],6,axis=1);a=rng.normal(size=(I,6,1));g=rng.normal(size=(1,6,7));Y=.4*X+a+g+rng.normal(scale=.1,size=X.shape);X=X.reshape(I,42);Y=Y.reshape(I,42);m=moments(X,Y)
    b,gf,gu=fit_from_sums(X.sum(0)[None,:],Y.sum(0)[None,:],m.sum(0)[None,:],np.array([I]))
    xc,yc=centered(X),centered(Y);xx=xc-xc.mean(0);yy=yc-yc.mean(0);reference=(xx*yy).sum()/(xx*xx).sum()
    assert abs(b[0]-reference)<1e-10
    # Sufficient-statistic test losses equal direct row-level predictions.
    te=np.arange(I)%5==0;w=rng.integers(0,4,I).astype(float);tr=~te;bb,gg,uu=fit_from_sums((w[tr]@X[tr])[None,:],(w[tr]@Y[tr])[None,:],(w[tr]@m[tr])[None,:],np.array([w[tr].sum()]))
    got=weighted_sse(bb,gg,(w[te]@X[te])[None,:],(w[te]@Y[te])[None,:],(w[te]@m[te])[None,:],np.array([w[te].sum()]))[0]
    direct=(w[te,None]*(Y[te]-bb[0]*X[te]-gg[0])**2).sum();assert abs(got-direct)<1e-8
    # Altering held-out outcomes cannot change any training fitted term.
    Y2=Y.copy();Y2[te]+=1000;bb2,gg2,uu2=fit_from_sums((w[tr]@X[tr])[None,:],(w[tr]@Y2[tr])[None,:],(w[tr]@moments(X,Y2)[tr])[None,:],np.array([w[tr].sum()]))
    assert np.array_equal(bb,bb2) and np.array_equal(gg,gg2) and np.array_equal(uu,uu2)
    return dict(algebra_equals_FWL=True,sse_equals_direct=True,test_outcome_perturbation_leaves_train_fit_unchanged=True)

def main():
    """Parse arguments, verify inputs, draw the shared bootstrap weights, run every model and aggregate."""
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);ap.add_argument('--reference',required=True);ap.add_argument('--out',required=True);ap.add_argument('--models',default=','.join(MODELS));ap.add_argument('--n-boot',type=int,default=2000);ap.add_argument('--split-seeds',default=','.join(map(str,SPLIT_SEEDS)));ap.add_argument('--folds',type=int,default=5);ap.add_argument('--workers',type=int,default=9);ap.add_argument('--batch',type=int,default=200);ap.add_argument('--expected-inputs');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);t0=time.time()
    expected={r['model']:r for r in csv.DictReader(open(a.reference)) if r['domain']=='ac2h'};tags=a.models.split(',');seeds=list(map(int,a.split_seeds.split(',')));assert seeds and len(set(tags))==len(tags)
    design=dict(target='held-out item prediction of raw answer-slot prefix margin M in nats; scored through last value token, no newline/EOS',primary_metric='MSE; paired difference MSE(unit)-MSE(free), positive favors free prior weight',models=tags,conditions=CONDITIONS,formats=FORMATS,folds=a.folds,split_seeds=seeds,primary_split_seed=seeds[0],bootstrap_draws=a.n_boot,nuisance='same item×format and condition×format FE in both training fits; constrain training item effects to within-format mean zero; set unseen item effect to zero; no test centering or FE estimation',bootstrap='paired multinomial item weights, full training refit each draw, fixed fold assignment for all duplicate copies; primary split only; extra seeds are split sensitivity',fixed_weight='one',exclusion='original seven-rung finite scored rows with finite prior joins; retain all parse statuses; fail on incomplete 42-row item grid rather than silently drop',reference_sha256=sha(a.reference),selftests=selftest(),environment=dict(python=platform.python_version(),numpy=np.__version__,polars=pl.__version__,threads={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS']}))
    # Verify the input file hashes before any fit.
    if a.expected_inputs:
        pin=json.loads(Path(a.expected_inputs).read_text());checks=[]
        for r in pin['files']:
            q=Path(a.data_root)/r['path'];ok=q.exists() and sha(q)==r['sha256'];checks.append(dict(path=r['path'],match=ok))
        assert all(r['match'] for r in checks),'input SHA mismatch'
        assert sha(a.reference)==pin['reference']['sha256'],'reference SHA mismatch'
        write_json(out/'input-verification.json',dict(expected_manifest_sha256=sha(a.expected_inputs),files=checks,all_match=True))
    union=set()
    for tag in tags:
        fs=sorted((Path(a.data_root)/'ac2h-campaign'/tag).glob('sweep-*.parquet'))
        ids=(pl.scan_parquet(fs).filter(pl.col('condition').is_in(CONDITIONS)).select('item').unique().collect()['item'].to_list());union.update(ids)
    union=np.asarray(sorted(union),dtype=np.int64);np.save(out/'bootstrap-item-ids.npy',union)
    rng=np.random.default_rng(BSEED);bw=np.lib.format.open_memmap(out/'bootstrap-weights.npy',mode='w+',dtype=np.uint16,shape=(a.n_boot,len(union)))
    for st in range(0,a.n_boot,a.batch):
        w=rng.multinomial(len(union),np.full(len(union),1/len(union)),size=min(a.batch,a.n_boot-st));assert w.max()<65536;bw[st:st+len(w)]=w
    bw.flush();del bw
    design['aggregate_primary']='equal model mean of held-out item MSE; report item-count-weighted companion'
    design['bootstrap_shared_items']=dict(union_items=len(union),seed=BSEED,weights_sha256=sha(out/'bootstrap-weights.npy'),ids_sha256=sha(out/'bootstrap-item-ids.npy'),description='Resample union item IDs once per draw; same item receives same weight across models; each model refits its own train terms and normalizes its own loss. Membership and hash folds remain fixed.')
    write_json(out/'design.json',design);jobs=[(a.data_root,str(out),t,a.n_boot,seeds,a.folds,a.batch,expected,str(out)) for t in tags]
    if a.workers==1:records=[one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(a.workers,len(tags))) as ex:records=list(ex.map(one,jobs))
    summary=[]
    for r in records:
        s=r['primary'];b=r['bootstrap'];summary.append(dict(model=r['model'],display=r['display'],n_items=r['info']['n_items'],n_rows=r['info']['n_rows'],beta=r['info']['original_beta_reproduction']['computed'],mse_free=s['free']['mse'],mse_unit=s['unit']['mse'],rmse_free=s['free']['rmse'],rmse_unit=s['unit']['rmse'],mae_free=s['free']['mae'],mae_unit=s['unit']['mae'],delta_mse=s['delta_mse_unit_minus_free'],delta_mse_ci95=b['ci95']['delta_mse_unit_minus_free'] if b else None,relative_mse_reduction=s['relative_mse_reduction']))
    aggregates=[];counts=np.array([r['info']['n_items'] for r in records],float)
    for mode in ['equal_model','item_weighted']:
        w=np.ones(len(records)) if mode=='equal_model' else counts
        mf=float(np.average([r['primary']['free']['mse'] for r in records],weights=w));mu=float(np.average([r['primary']['unit']['mse'] for r in records],weights=w))
        rec=dict(weighting=mode,mse_free=mf,mse_unit=mu,rmse_free=float(np.sqrt(mf)),rmse_unit=float(np.sqrt(mu)),delta_mse_unit_minus_free=mu-mf,relative_mse_reduction=1-mf/mu,mae_free=float(np.average([r['primary']['free']['mae'] for r in records],weights=w)),mae_unit=float(np.average([r['primary']['unit']['mae'] for r in records],weights=w)))
        if a.n_boot:
            draws=np.asarray([r['bootstrap']['draws'] for r in records]);weights=np.ones(draws.shape[:2]) if mode=='equal_model' else np.asarray([r['bootstrap']['item_weight_sums'] for r in records])
            bf=np.average(draws[:,:,0],weights=weights,axis=0);bu=np.average(draws[:,:,1],weights=weights,axis=0)
            rec['ci95']=dict(mse_free=np.quantile(bf,[.025,.975]).tolist(),mse_unit=np.quantile(bu,[.025,.975]).tolist(),delta_mse_unit_minus_free=np.quantile(bu-bf,[.025,.975]).tolist(),relative_mse_reduction=np.quantile(1-bf/bu,[.025,.975]).tolist())
        rec['split_sensitivity']=[dict(seed=sd,delta_mse_unit_minus_free=float(np.average([r['split_sensitivity'][i]['delta_mse_unit_minus_free'] for r in records],weights=w))) for i,sd in enumerate(seeds)]
        aggregates.append(rec)
    write_json(out/'summary.json',dict(design=design,models=summary,aggregates=aggregates,seconds=round(time.time()-t0,3)))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print('DONE',out,'seconds',time.time()-t0,flush=True)
if __name__=='__main__':main()
