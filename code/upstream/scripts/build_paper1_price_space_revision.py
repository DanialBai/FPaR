"""Reproducible Paper 1 price-space extension; never edits sealed upstream runs."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from six_area_parametric_price_response.inputs import resolve_inputs, load_inputs, sha256_file
from six_area_parametric_price_response.pipeline import prepare_property_panel, _scope_registry, _aggregate_scopes, _property_metrics, build_historical_coordinates
from income_distribution_mqd import component_arrays, mixture_cdf
from six_area_hidden_fuel_price_exposure.constructs import add_hidden_exposure_constructs

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/six_area_price_space_revision_v1/run_20260907_01'
PRICE=ROOT/'outputs/six_area_price_spine_v2/run_20260907_01'
PLAN=ROOT/'docs/paper1-price-space-revision-design-20260907.json'

def main():
    if (OUT/'qa/run_manifest.json').exists(): raise RuntimeError('Refusing to overwrite sealed revision')
    a=OUT/'analytical'; q=OUT/'qa'; a.mkdir(parents=True,exist_ok=True);q.mkdir(exist_ok=True)
    plan=json.loads(PLAN.read_text()); checks=[]
    def check(name,ok,observed):
        checks.append({'check_id':name,'status':'PASS' if ok else 'FAIL','observed':str(observed)})
        if not ok: raise AssertionError((name,observed))
    print('Loading pinned accepted core',flush=True)
    inputs=resolve_inputs(); data=load_inputs(inputs); base,accepted=prepare_property_panel(data)
    registry=_scope_registry(base); comp=component_arrays(base)
    price=pd.read_parquet(PRICE/'analytical/regional_price_spine.parquet')
    common=pd.read_parquet(PRICE/'analytical/six_lad_common_price_spine.parquet')
    bridge=pd.read_parquet(PRICE/'analytical/property_price_region_bridge.parquet',columns=['property_id','ofgem_region'])
    base=base.merge(bridge,on='property_id',how='left',validate='one_to_one')
    check('core_count',len(base)==962869,len(base)); check('complete_regions',base.ofgem_region.notna().all(),base.ofgem_region.isna().sum())
    c0=base.structural_required_cost_index_s0.to_numpy(float); wg=base.weight_mains_gas.to_numpy(float);we=base.weight_electricity.to_numpy(float)
    gm=base.gas_meter_exposure_flag.to_numpy(bool);em=base.electricity_meter_exposure_flag.to_numpy(bool)
    q10=base.income_q10.to_numpy(float); mean=base.income_mean.to_numpy(float)
    def values(s,f,col):
        t=price.loc[(price.scenario_id==s)&(price.payment_method=='Direct Debit')&(price.fuel==f)].set_index('ofgem_region')
        z=base.ofgem_region.map(t[col]).to_numpy(float);assert np.isfinite(z).all();return z
    unit='unit_rate_p_per_kwh_inc_vat';sc='standing_p_per_day_inc_vat'
    g0=values('S0','gas',unit);e0=values('S0','electricity',unit);sg0=values('S0','gas',sc);se0=values('S0','electricity',sc)
    def factors(s,g=1.,e=1.):
        return values(s,'gas',unit)/g0*g,values(s,'electricity',unit)/e0*e,3.65*gm*(values(s,'gas',sc)-sg0),3.65*em*(values(s,'electricity',sc)-se0)
    states={s:factors(s) for s in plan['scenario_states']}
    states.update({s:(g,e,gm*fee,em*fee) for s,(g,e,fee) in plan['composition_states'].items()})
    states.update({s:factors('S6c',g,e) for s,(g,e) in plan['current_relative_states'].items()})
    hidden=data['hidden'].sort_values('lsoa21cd').reset_index(drop=True)
    refhigh=hidden.high_future_risk.fillna(False).to_numpy(bool);refhidden=hidden.hidden_fuel_price_exposure_broad.fillna(False).to_numpy(bool)
    assess=hidden.high_future_risk.notna().to_numpy();lsoas=hidden.lsoa21cd
    fixed=np.select([refhidden,refhigh&~refhidden,(~refhigh)&hidden.not_high_official_fuel_poverty.fillna(False).to_numpy(bool)],['hidden','visible','below_both'],default='other')
    def jac(x,y): return float(np.sum(x&y)/np.sum(x|y)) if np.any(x|y) else 1.
    summaries=[]; lsoa_rows=[]; robustness=[]; fixed_rows=[];frontiers=[];s0classes=None;s0mean=None;current_cost=None;correction=None
    # Independent column reduction of S1-S3 before any exploratory comparisons.
    for j,s in enumerate(['S1','S2','S3']):
        g,e,sg,se=states[s];reconstructed=np.maximum(0,c0*(wg*g+we*e)+sg+se)
        error=float(np.max(np.abs(reconstructed-accepted[:,j])));check(s+'_accepted_cost_identity',error<1e-8,error)
    for s,(g,e,sg,se) in states.items():
        print('Calculating '+s,flush=True)
        cost=np.maximum(0,c0*(wg*g+we*e)+sg+se); met=_property_metrics(base,cost,income_components=comp)
        met['mean_burden_at_mean_income']=cost/mean
        for row in _aggregate_scopes(base,met,registry): row['scenario_id']=s;summaries.append(row)
        frame=pd.DataFrame({'lsoa21cd':base.lsoa21cd,'p90':met['mean_burden_p90'],'prob':met['mean_threshold_probability']}).groupby('lsoa21cd').agg(mean_p90=('p90','mean'),mean_prob=('prob','mean'),risk_mass=('prob','sum'),core_count=('p90','size')).reindex(lsoas)
        test=hidden[['lsoa21cd','ladcd','hidden_exposure_assessability_status','official_fuel_poverty_rate_2024']].copy()
        test['mean_property_FPaR_P90_core_eligible']=frame.mean_p90.to_numpy()
        classified=add_hidden_exposure_constructs(test)
        high=classified.high_future_risk.fillna(False).to_numpy(bool);h=classified.hidden_fuel_price_exposure_broad.fillna(False).to_numpy(bool)
        if s=='S0': s0classes=(high.copy(),h.copy());s0mean=frame.mean_p90.to_numpy()
        row={'scenario_id':s,'metric':'mean single-state property P90 burden (not FPaR)','assessable_lsoas':int(assess.sum()),'high_count':int(high.sum()),'hidden_count':int(h.sum()),'property_spearman_vs_s0':float(spearmanr(c0/q10,cost/q10).statistic),'lsoa_spearman_vs_s0':float(spearmanr(s0mean[assess],frame.mean_p90.to_numpy()[assess]).statistic),'lsoa_spearman_vs_reference_fpar':float(spearmanr(hidden.mean_property_FPaR_P90_core_eligible.to_numpy()[assess],frame.mean_p90.to_numpy()[assess]).statistic),'high_jaccard_vs_s0':jac(high,s0classes[0]),'hidden_jaccard_vs_s0':jac(h,s0classes[1]),'high_jaccard_vs_reference_fpar':jac(high,refhigh),'hidden_jaccard_vs_reference_fpar':jac(h,refhidden)}
        robustness.append(row)
        frame=frame.reset_index();frame['ladcd']=hidden.ladcd;frame['scenario_id']=s;frame['assessable']=assess;frame['high_single_state_p90']=pd.array(np.where(assess,high,None),dtype='boolean');frame['hidden_single_state_p90']=pd.array(np.where(assess,h,None),dtype='boolean');frame['reference_group']=fixed;lsoa_rows.append(frame)
        for group in ['hidden','visible','below_both']:
            sub=frame.loc[frame.reference_group==group];fixed_rows.append({'scenario_id':s,'reference_group':group,'lsoa_count':len(sub),'share_lsoa_mean_p90_ge_10':float(sub.mean_p90.ge(.1).mean()),'mean_lsoa_p90':float(sub.mean_p90.mean()),'mean_lsoa_threshold_probability':float(sub.mean_prob.mean())})
        for lad,sub in frame.groupby('ladcd'):
            sub=sub.sort_values(['mean_prob','lsoa21cd'],ascending=[False,True]);cumulative=sub.risk_mass.cumsum().to_numpy()/sub.risk_mass.sum()
            for target in [.5,.9]:frontiers.append({'scenario_id':s,'ladcd':lad,'target':target,'lsoa_count':int(np.searchsorted(cumulative,target,'left')+1)})
        if s=='S6c':
            current_cost=cost.copy()
            old=pd.read_parquet(inputs.paths['scenario'],filters=[('scenario_id','==','S6c')]).set_index('property_id').reindex(base.property_id).reset_index()
            correction=old.copy();correction['scenario_structural_required_cost_index']=cost;correction['scenario_absolute_change']=cost-c0
            for col,denom in [('scenario_burden_at_mean_income',mean),('scenario_burden_P50',base.income_q50),('scenario_burden_P90',q10)]:correction[col]=cost/denom
            correction['scenario_threshold_prob_gt_10']=met['mean_threshold_probability'];correction['scenario_new_threshold_crossing_prob_gt_10']=np.maximum(0,met['mean_threshold_probability']-mixture_cdf(c0/.1,*comp));correction['scenario_AGaR_P90']=met['mean_agar_p90_gbp']
            correction['unit_electricity_burden_contribution']=c0*we*(e-1)/mean;correction['unit_gas_burden_contribution']=c0*wg*(g-1)/mean
            correction['total_uplift_burden_contribution']=(cost-c0)/mean
            correction.to_parquet(a/'corrected_S6c_property_burdens.parquet',index=False)
            pd.DataFrame([{'old_mean_p90':old.scenario_burden_P90.mean(),'corrected_mean_p90':np.mean(cost/q10),'old_high_burden_share':old.scenario_burden_P90.ge(.1).mean(),'corrected_high_burden_share':np.mean(cost/q10>=.1)}]).to_csv(a/'S6c_correction_summary.csv',index=False)
        if s in ['S0','S1','S2','S3','S4','S6a','S6b']:
            old=pd.read_parquet(inputs.paths['scenario'],columns=['property_id','scenario_structural_required_cost_index','scenario_burden_P90','scenario_threshold_prob_gt_10'],filters=[('scenario_id','==',s)]).set_index('property_id').reindex(base.property_id)
            err=float(np.max(np.abs(old.scenario_burden_P90.to_numpy()-cost/q10)));check(s+'_unaffected_burden_reproduction',err<1e-10,err)
            err=float(np.max(np.abs(old.scenario_threshold_prob_gt_10.to_numpy()-met['mean_threshold_probability'])));check(s+'_unaffected_probability_reproduction',err<1e-10,err)
        check(s+'_probability_bounds',np.all((met['mean_threshold_probability']>=0)&(met['mean_threshold_probability']<=1)),'[0,1]')
        if s.startswith('current_'):check(s+'_monotone_from_current',bool(np.all(cost>=current_cost-1e-8)),float(np.min(cost-current_cost)))
    summary=pd.DataFrame(summaries);robust=pd.DataFrame(robustness)
    check('proportional_class_identity',np.isclose(robust.loc[robust.scenario_id=='common_3x','hidden_jaccard_vs_s0'].iloc[0],1),'common3 vs S0')
    check('fixed_reference_hidden_count',int(refhidden.sum())==182,int(refhidden.sum()))
    # Scenario summary is replaced only for S6c; S3-S4 difference rows are unchanged.
    mech=pd.read_csv(inputs.layers['risk'].run_dir/'analytical/scenario_mechanism_summary.csv')
    for lad,group in correction.groupby('ladcd'):
        mask=mech.ladcd.eq(lad)&mech.scenario_id.eq('S6c')
        for col in mech.columns:
            if col.startswith('mean_') and col[5:] in group:mech.loc[mask,col]=group[col[5:]].mean()
    mech.to_csv(a/'scenario_mechanism_summary.csv',index=False)
    build_historical_coordinates(common,base).to_csv(a/'historical_price_state_coordinates.csv',index=False)
    for name,frame in [('scenario_summary',summary),('composition_robustness',robust),('scenario_lsoa',pd.concat(lsoa_rows,ignore_index=True)),('fixed_reference_group_response',pd.DataFrame(fixed_rows)),('scenario_risk_coverage',pd.DataFrame(frontiers))]:frame.to_csv(a/(name+'.csv'),index=False)
    # Current-relative mean-LSOA headroom: retain actual S6c fees and change one unit channel.
    g,e,sg,se=states['S6c'];head=[]
    for channel,slope in [('gas',c0*wg*g/q10),('electricity',c0*we*e/q10),('common',c0*(wg*g+we*e)/q10)]:
        t=pd.DataFrame({'lsoa21cd':base.lsoa21cd,'p90':current_cost/q10,'slope':slope}).groupby('lsoa21cd').mean()
        t['already_at_threshold']=t.p90.ge(.1);t['additional_unit_increase_fraction']=np.where(t.already_at_threshold,0,np.where(t.slope>0,(.1-t.p90)/t.slope,np.nan));t['reachable']=t.already_at_threshold|t.slope.gt(0);t['channel']=channel;head.append(t.reset_index())
    pd.concat(head).to_csv(a/'current_relative_lsoa_headroom.csv',index=False)
    qa=pd.DataFrame(checks);qa.to_csv(q/'production_qa.csv',index=False)
    manifest={'revision':'20260907_01','purpose':plan['purpose'],'scope':'Primary coverage/MSOA-mean/actual-region/Direct-Debit path; corrected regional and common price spine covers all payment tracks. Archived S6c cost/risk products are superseded for this primary path only. FPaR and reference classes use unchanged S1-S3.','price_run':str(PRICE.relative_to(ROOT)),'price_manifest_sha256':sha256_file(PRICE/'qa/run_manifest.json'),'upstream':{k:{'run':str(v.run_dir.relative_to(ROOT)),'manifest_sha256':v.manifest_sha256} for k,v in inputs.layers.items()},'design_sha256':sha256_file(PLAN),'script_sha256':sha256_file(Path(__file__)),'files':{str(p.relative_to(OUT)):sha256_file(p) for p in sorted(a.iterdir())},'qa':{'PASS':int(qa.status.eq('PASS').sum()),'FAIL':0},'interpretation':plan['interpretation']}
    (q/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary.loc[summary.scope_dimension=='all_core',['scenario_id','mean_burden_p90','share_property_p90_ge_10','mean_threshold_probability']].to_string(index=False),flush=True)
    print(robust.to_string(index=False),flush=True)
    print('Published extension; independent validation required before canonical pointer.',flush=True)
if __name__=='__main__':main()
