"""Independent reconstruction of the primary current tariff extension and classes."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/six_area_price_space_revision_v1/run_20260907_01'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    checks=[]
    def check(name,ok,value):
        checks.append({'check_id':name,'status':'PASS' if ok else 'FAIL','observed':str(value)})
    manifest=json.loads((OUT/'qa/run_manifest.json').read_text())
    check('published_file_hashes',all(digest(OUT/p)==h for p,h in manifest['files'].items()),len(manifest['files']))
    costroot=ROOT/manifest['upstream']['cost']['run'];riskroot=ROOT/manifest['upstream']['risk']['run'];priceroot=ROOT/manifest['price_run'];hiddenroot=ROOT/manifest['upstream']['hidden']['run']
    price_pointer=json.loads((priceroot.parent/'canonical_run.json').read_text())
    check('corrected_price_publication_pass',price_pointer['qa_status']=='PASS' and price_pointer['relative_path']==priceroot.name,price_pointer['run_id'])
    check('corrected_price_manifest_identity',digest(priceroot/'qa/run_manifest.json')==manifest['price_manifest_sha256']==price_pointer['run_manifest_sha256'],manifest['price_manifest_sha256'])
    result=pd.read_parquet(OUT/'analytical/corrected_S6c_property_burdens.parquet')
    ids=result.property_id
    base=pd.read_parquet(costroot/'analytical/property_required_cost_baseline.parquet',columns=['property_id','structural_required_cost_index_s0']).set_index('property_id').reindex(ids)
    w=pd.read_parquet(costroot/'analytical/property_service_fuel_weights.parquet',columns=['property_id','weight_mains_gas','weight_electricity','gas_meter_exposure_flag','electricity_meter_exposure_flag']).set_index('property_id').reindex(ids)
    columns=['property_id','income_q10','income_q50','income_mean']+[f'income_component_{j}_{c}' for j in [1,2] for c in ['weight','a','b_gbp','p']]
    income=pd.read_parquet(riskroot/'analytical/property_core_risk_metrics.parquet',columns=columns,filters=[('income_anchor','==','msoa_mean'),('price_geography','==','actual_region'),('payment_method','==','Direct Debit')]).set_index('property_id').reindex(ids)
    region=pd.read_parquet(priceroot/'analytical/property_price_region_bridge.parquet',columns=['property_id','ofgem_region']).set_index('property_id').reindex(ids).ofgem_region
    price=pd.read_csv(priceroot/'analytical/regional_price_spine.csv')
    x=base.structural_required_cost_index_s0.to_numpy().copy()
    for fuel,wcol,mcol in [('gas','weight_mains_gas','gas_meter_exposure_flag'),('electricity','weight_electricity','electricity_meter_exposure_flag')]:
        parts=[]
        for s in ['S0','S6c']:
            t=price.loc[price.scenario_id.eq(s)&price.fuel.eq(fuel)&price.payment_method.eq('Direct Debit')].set_index('ofgem_region')
            parts.append((region.map(t.unit_rate_p_per_kwh_inc_vat).to_numpy(),region.map(t.standing_p_per_day_inc_vat).to_numpy()))
        x+=base.structural_required_cost_index_s0.to_numpy()*w[wcol].to_numpy()*(parts[1][0]/parts[0][0]-1)+3.65*w[mcol].to_numpy()*(parts[1][1]-parts[0][1])
    x=np.maximum(x,0);err=float(np.max(np.abs(x-result.scenario_structural_required_cost_index.to_numpy())));check('independent_current_cost_all_properties',err<1e-8,err)
    check('unique_complete_core',len(ids)==962869 and ids.is_unique,len(ids))
    for col,denom in [('scenario_burden_P90','income_q10'),('scenario_burden_P50','income_q50'),('scenario_burden_at_mean_income','income_mean')]:
        err=float(np.max(np.abs(result[col].to_numpy()-x/income[denom].to_numpy())));check('independent_'+col,err<1e-10,err)
    probability=np.zeros(len(x)); y=x/.1;positive=y>0
    for j in [1,2]:
        weight=income[f'income_component_{j}_weight'].fillna(0).to_numpy();use=(weight>0)&positive
        a=income[f'income_component_{j}_a'].to_numpy();b=income[f'income_component_{j}_b_gbp'].to_numpy();p=income[f'income_component_{j}_p'].to_numpy()
        probability[use]+=weight[use]*np.exp(-p[use]*np.logaddexp(0,a[use]*(np.log(b[use])-np.log(y[use]))))
    err=float(np.max(np.abs(probability-result.scenario_threshold_prob_gt_10.to_numpy())));check('independent_dagum_mixture_probability',err<1e-10,err)
    component_cols=['unit_electricity_burden_contribution','unit_gas_burden_contribution','standing_total_burden_contribution','zero_floor_burden_contribution']
    err=float(np.max(np.abs(result[component_cols].sum(axis=1)-result.total_uplift_burden_contribution)));check('current_contributions_reconcile',err<1e-10,err)
    summary=pd.read_csv(OUT/'analytical/scenario_summary.csv');r=summary.query("scenario_id=='S6c' and scope_dimension=='all_core'").iloc[0]
    check('current_aggregate_probability',abs(r.mean_threshold_probability-probability.mean())<1e-10,float(probability.mean()))
    check('current_aggregate_high_share',abs(r.share_property_p90_ge_10-np.mean(x/income.income_q10.to_numpy()>=.1))<1e-12,r.share_property_p90_ge_10)
    lsoa=pd.read_csv(OUT/'analytical/scenario_lsoa.csv');ref=pd.read_parquet(hiddenroot/'analytical/lsoa_hidden_exposure_core.parquet')
    robust=pd.read_csv(OUT/'analytical/composition_robustness.csv').set_index('scenario_id')
    fixed=pd.read_csv(OUT/'analytical/fixed_reference_group_response.csv')
    for s,t in lsoa.groupby('scenario_id'):
        t=t.loc[t.assessable].merge(ref[['lsoa21cd','official_fuel_poverty_rate_2024','hidden_fuel_price_exposure_broad']],on='lsoa21cd',validate='one_to_one')
        predicted=[]
        for lad,u in t.groupby('ladcd'):
            h=u.mean_p90.ge(np.percentile(u.mean_p90,75))&u.official_fuel_poverty_rate_2024.lt(np.percentile(u.official_fuel_poverty_rate_2024,75))
            predicted.extend(zip(u.lsoa21cd,h))
        expected=dict(predicted);calc=t.lsoa21cd.map(expected).to_numpy(bool);published=t.hidden_single_state_p90.astype(bool).to_numpy()
        reference=t.hidden_fuel_price_exposure_broad.astype(bool).to_numpy();jac=np.sum(calc&reference)/np.sum(calc|reference)
        check(s+'_independent_classification',np.array_equal(calc,published) and int(calc.sum())==int(robust.loc[s,'hidden_count']) and abs(jac-robust.loc[s,'hidden_jaccard_vs_reference_fpar'])<1e-12,int(calc.sum()))
    check('fixed_group_counts',fixed.groupby('reference_group').lsoa_count.unique().apply(lambda z:len(z)==1).all() and set(fixed.lsoa_count)=={182,259,1131},sorted(fixed.lsoa_count.unique()))
    check('scope_and_state_count',len(summary)==120 and len(robust)==15,(len(summary),len(robust)))
    table=pd.DataFrame(checks);table.to_csv(OUT/'qa/independent_validation.csv',index=False)
    print(table.to_string(index=False),flush=True)
    if table.status.eq('FAIL').any():raise RuntimeError('Independent validation failed')
    manifest['independent_validation']={'script_sha256':digest(Path(__file__)),'PASS':len(table),'FAIL':0,'report_sha256':digest(OUT/'qa/independent_validation.csv')}
    (OUT/'qa/run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    pointer={'run_id':'20260907_01','relative_path':OUT.name,'qa_status':'PASS','run_manifest_sha256':digest(OUT/'qa/run_manifest.json'),'scope':'primary contemporary correction and declared fifteen-state price-space extension'}
    (OUT.parent/'canonical_run.json').write_text(json.dumps(pointer,indent=2)+'\n')
if __name__=='__main__':main()
