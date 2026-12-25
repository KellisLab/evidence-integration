#!/usr/bin/env python3
"""Hierarchy of per-domain adoption coefficients, with and without the frontier fits that show separation.

The baseline is the Firth-flagged construction of scripts/robustness/hierarchy_table_firth.py: flagged cells
are taken from the Firth fits and cells that are not estimable are removed. The sensitivity variant also
empties every frontier block (model by domain) whose linear-programming separation check is not "none".
Each term of scripts/law/hierarchy_fit.py is then refit with its REML random-effects fit (model, domain and
interaction components) on the stored per-cell estimates, using cells whose interval is at most ten logits
wide. Sampling variances come from the stored bootstrap intervals, ((hi - lo) / (2 * 1.959964))**2, so no
logistic regression or bootstrap is rerun. The baseline fit is checked against hierarchy-firth-summary.json
and the largest absolute difference is recorded.

Reads tables/cross_domain/cross-domain-fit.json and tables/robustness/separation-firth/, and writes the
design, fitted summaries, per-term comparison and included cells to recomputed/separation/.

Usage: python reanalysis/separation/refit_excluding_separated.py
"""
from pathlib import Path
import sys,json,csv,time,platform,copy
import numpy as np,scipy
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'recomputed'/'separation'
OUT.mkdir(parents=True,exist_ok=True)
SEP=ROOT/'tables/robustness/separation-firth'
SRC=ROOT/'tables/cross_domain/cross-domain-fit.json'
sys.path[:0]=[str(ROOT/'scripts/robustness'),str(ROOT/'scripts/law')]
import hierarchy_fit as hf
from hierarchy_firth import flagged_cells,variant_recs
from cross_domain_table_firth import not_estimable
src=json.loads(SRC.read_text());firth=json.loads((SEP/'cross-domain-firth.json').read_text())
blocks=json.loads((SEP/'blocks.json').read_text())
flags=flagged_cells(str(SEP/'diagnostics.csv'))
base=variant_recs(src,firth,flags)['firth_flagged']
nonest=not_estimable(blocks)
removed_nonest=[]
for tag,dom,term in sorted(nonest):
 coef=base['models'][tag]['domains'][dom]['fit_frontier'].get('coef') or {}
 if coef.pop(term,None) is not None:removed_nonest.append([tag,dom,term])
frontier=[b for b in blocks if b['key'][2]=='fit_frontier']
excluded={(b['key'][0],b['key'][1]):b['separation']['separation'] for b in frontier
          if b['separation']['separation']!='none'}
variant=copy.deepcopy(base)
for tag,dom in excluded:variant['models'][tag]['domains'][dom]['fit_frontier']['coef']={}
design={'baseline':'Exact hierarchy_table_firth.py firth_flagged construction including not_estimable exclusions.',
        'sensitivity':'Remove every term from each fit_frontier block with LP separation!=none, not only the flagged or infinite coefficient cells.',
        'frontier_blocks':len(frontier),'excluded_blocks':[{'model':m,'domain':d,'separation':s} for (m,d),s in sorted(excluded.items())],
        'remaining_blocks':len(frontier)-len(excluded),'baseline_nonestimable_removals':removed_nonest,
        'estimator':'hierarchy_fit.collect and fit_term, unchanged; identified CI width<=10, finite positive SE; REML125starts, bounds logvariance[-16,8], components<1e-6 reported0.',
        'sampling_variance':'((CIhi-CIlo)/(2*1.959964))**2, fixed known per-cell variances from stored bootstrap intervals.',
        'units':'Shared coefficients in adoption-logit units per native predictor unit; TOOL is tool versus user log-odds; A per sequence-support nat; comp per competence unit; Z and ctrl retain domain-native scales. Variance components are squared coefficient units; SE/CI are conditional GLS given fitted variance components, not a new bootstrap.',
        'execution':'Local aggregate linear algebra only, single BLAS thread. No raw-data logistic refits, bootstrap or inference.',
        'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()}}
(OUT/'design.json').write_text(json.dumps(design,indent=2))
(OUT/'design.txt').write_text('\n'.join(f'{k}: {v}' for k,v in design.items()))
stored_summary=json.loads((SEP/'hierarchy-firth-summary.json').read_text())
results={};comparison=[];cell_counts=[];cells_out=[]
t0=time.perf_counter()
for name,rec in [('baseline_firth_flagged',base),('exclude_all_separated_blocks',variant)]:
 results[name]={}
 for term,label in hf.TERMS:
  eligible=hf.collect(rec,term,'fit_frontier',True);allrows=hf.collect(rec,term,'fit_frontier',False)
  before=hf.collect(base,term,'fit_frontier',True)
  afterkeys={(r[0],r[1]) for r in eligible}
  lost=[r for r in before if (r[0],r[1]) not in afterkeys] if name!='baseline_firth_flagged' else []
  cell_counts.append({'variant':name,'term':term,'n_collected_positive_variance':len(allrows),'n_fit':len(eligible),
                'n_wide_excluded':len(allrows)-len(eligible),'n_baseline_terms_removed_by_separation':len(lost),
                'removed_terms':[{'model':r[0],'domain':r[1],'est':r[2],'se':r[3],
                   'was_firth_flagged':(r[0],r[1],term) in flags} for r in lost]})
  print(f'START {name} {term} n={len(eligible)}',flush=True)
  start=time.perf_counter();summary,cells=hf.fit_term(eligible)
  summary['ci95_conditional_gls']=[summary['theta_bar']-hf.Z975*summary['se_theta_bar'],
                                 summary['theta_bar']+hf.Z975*summary['se_theta_bar']]
  summary['elapsed_seconds']=time.perf_counter()-start
  results[name][term]=summary
  for c in cells:cells_out.append({'variant':name,'term':term,**c,'firth_flagged':(c['model'],c['domain'],term) in flags})
  if name=='baseline_firth_flagged':
   summary['reproduction_max_abs_difference']=max(abs(float(summary[k])-float(stored_summary[term][k])) for k in stored_summary[term] if k in summary)
  print(f"DONE {name} {term}: {summary['theta_bar']:+.9f} SE={summary['se_theta_bar']:.9f} t={summary['elapsed_seconds']:.2f}s",flush=True)
  (OUT/'fit-results-progress.json').write_text(json.dumps(results,indent=2,default=float))
for term,_ in hf.TERMS:
 a=results['baseline_firth_flagged'][term];b=results['exclude_all_separated_blocks'][term]
 comparison.append({'term':term,'baseline_n':a['n_cells'],'sensitivity_n':b['n_cells'],
   'baseline_estimate':a['theta_bar'],'baseline_se':a['se_theta_bar'],'baseline_ci95_conditional_gls':a['ci95_conditional_gls'],
   'sensitivity_estimate':b['theta_bar'],'sensitivity_se':b['se_theta_bar'],'sensitivity_ci95_conditional_gls':b['ci95_conditional_gls'],
   'estimate_movement':b['theta_bar']-a['theta_bar'],'baseline_share_mod_dom_int':[a['share_mod'],a['share_dom'],a['share_int']],
   'sensitivity_share_mod_dom_int':[b['share_mod'],b['share_dom'],b['share_int']]})
report={'design':design,'results':results,'comparison':comparison,'cell_counts':cell_counts,'elapsed_seconds':time.perf_counter()-t0}
(OUT/'fit-results.json').write_text(json.dumps(report,indent=2,default=float))
with (OUT/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
with (OUT/'included-cells.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(cells_out[0]));w.writeheader();w.writerows(cells_out)
print('COMPLETE seconds',report['elapsed_seconds'],flush=True)
