"""Read-only verification of the archived V4.6 metrics and file integrity."""
import csv, json, hashlib, math
from pathlib import Path
from statistics import mean
root = Path(__file__).resolve().parent
r = root / 'results'
def read(name):
    with (r/name).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def yes(s): return str(s).lower() in {'true','1','1.0'}
def check(ok,label):
    if not ok: raise RuntimeError(label)
    print('PASS:',label)
with (root/'SHA256SUMS.txt').open(encoding='utf-8') as f:
    pairs = [line.rstrip('\n').split('  ',1) for line in f if line.strip()]
check(all((root/name).is_file() and sha(root/name)==digest for digest,name in pairs),f'{len(pairs)} archived file SHA-256 hashes')
sig=json.loads((r/'run_signature.json').read_text())
check(sha(root/'v2g_ran_resilience.py')==sig['code_sha256'],'exact executed V4.6 source')
main=read('run_B_main/scenario_results.csv')
check(len(main)==2800 and len({(x['policy'],x['scenario_index']) for x in main})==2800,'400 scenarios x 7 policies')
check(all(0 <= float(x['qos']) <= 1+1e-8 for x in main),'valid MTR range')
for pol in sorted({x['policy'] for x in main}):
    xs=[x for x in main if x['policy']==pol]; ext=[x for x in xs if yes(x['is_hilf'])]
    check(len(xs)==400 and len(ext)==136,pol+' scenario coverage')
    print(f"  {pol}: all={100*mean(float(x['qos']) for x in xs):.4f}%, extended={100*mean(float(x['qos']) for x in ext):.4f}%")
audit=read('run_B_main/constraint_audit_summary.csv')
check(len(audit)==216 and len({x['constraint_class'] for x in audit})==36,'36 main constraint classes')
check(sum(int(x['n_checks']) for x in audit)==9938404 and sum(int(x['n_violations']) for x in audit)==0,'9,938,404 main checks; no detected violations')
new=read('run_C_final_validation/scenario_results_all_experiments.csv')
check(len(new)==12400 and len({(x['experiment'],x['policy'],x['scenario_index']) for x in new})==12400,'12,400 validation runs')
prop={x['scenario_index']:float(x['qos']) for x in new if x['experiment']=='original_aggregate' and x['policy']=='lyapunov_anchor' and yes(x['is_hilf'])}
no={x['scenario_index']:float(x['qos']) for x in new if x['experiment']=='original_aggregate' and x['policy']=='matched_no_pacing' and yes(x['is_hilf'])}
check(len(prop)==136 and prop.keys()==no.keys(),'matched pacing scenario pairs')
gain=100*mean(prop[k]-no[k] for k in prop)
check(abs(gain-1.953460)<1e-5,'matched pacing gain '+str(round(gain,6))+' pp')
bounds=read('run_C_final_validation/milp_bounds_verified.csv')
check(len(bounds)==400 and sum(yes(x['reference_certified']) for x in bounds)==326,'MILP certification counts')
check(all(not yes(x['bound_conflict']) and float(x['upper_bound'])+1e-8>=max(float(x['reference_incumbent']),float(x['proposed'])) for x in bounds),'verified bound consistency')
gap=mean(float(x['gap_to_upper_bound_pp']) for x in bounds if yes(x['is_hilf']))
check(round(gap,2)==4.70,'mean verified extended upper-bound gap '+str(round(gap,6))+' pp')
status=json.loads((r/'FINAL_REVIEW_STATUS.json').read_text())
check(status['aggregate_constraint_checks']==51561894 and status['aggregate_violations']==0 and status['vehicle_checks']==1490040 and status['vehicle_violations']==0,'reported validation counts')
print('Archive checks passed. No simulation or Gurobi solve was performed.')
