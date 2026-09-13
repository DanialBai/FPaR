"""Publish validated price-space extension figures, source tables and TeX values."""
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
from generate_paper1_parametric_price_response_figures import configure_style,export_figure
from generate_paper1_wp6_supplementary import build_pooled_scenario,table_scenario
ROOT=Path(__file__).resolve().parents[1];WRITING=ROOT.parent/'Household Fuel Price Risk Paper'
RUN=ROOT/'outputs/six_area_price_space_revision_v1/run_20260907_01'
F=WRITING/'paper1/figures';SOURCE=WRITING/'paper1/supplementary/source_data';TABLE=WRITING/'paper1/supplementary/sections/tables'
LABELS={'S0': 'S0: Apr-Sep 2021', 'S1': 'S1: Oct 2021-Mar 2022', 'S2': 'S2: Apr-Sep 2022', 'S3': 'S3: unmitigated late 2022', 'S4': 'S4: buffered late 2022', 'S6a': 'S6a: Jan-Mar 2026', 'S6b': 'S6b: Apr-Jun 2026', 'S6c': 'S6c: Jul-Sep 2026', 'gas_3x': 'Gas x3; electricity x1', 'electricity_3x': 'Gas x1; electricity x3', 'common_3x': 'Both unit prices x3', 'standing_100': 'S0 + GBP100 per meter', 'current_gas_150': 'S6c + 50% gas', 'current_electricity_150': 'S6c + 50% electricity', 'current_common_150': 'S6c + 50% both'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def architecture():
    fig,ax=plt.subplots(figsize=(7.2,4.5));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.012',facecolor=color,edgecolor='#5C6B73',linewidth=.7))
        ax.text(x+w/2,y+h-.025,title,ha='center',va='top',fontsize=9,fontweight='bold',color='#172F3E')
        ax.text(x+w/2,y+h-.073,body,ha='center',va='top',fontsize=8,linespacing=1.5,color='#23343E')
    def arrow(start,end):ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=10,lw=.8,color='#526979',connectionstyle='arc3'))
    box(.035,.835,.93,.14,'Fixed structural baseline','962,869 properties in six local authorities\nRequired energy cost, fuel shares, meter exposure and fitted local incomes','#EEF2F5')
    box(.035,.61,.93,.15,'Joint gas-electricity unit-price space','Gas x1.0-4.5; electricity x1.0-3.0; separate standing-charge increments\nHistorical structures  |  Dated contemporary tariffs  |  Hypothetical further stress','#EAF3F8')
    arrow((.5,.823),(.5,.775))
    box(.035,.27,.44,.255,'Each specified price state','Scenario-specific P90 burden\nFitted-income threshold probability\nFirst crossing and risk-mass coverage\nComplete-tariff contemporary comparison','#EDF5F2')
    box(.525,.27,.44,.255,'Fixed reference ensemble: S1-S3','Equal-design-weight FPaR P90\nCompare with official 2024 fuel poverty\nIdentify and map diagnostic disagreement\nExplain associations with housing and income','#FCF0E7')
    arrow((.30,.597),(.25,.539));arrow((.70,.597),(.75,.539))
    box(.035,.02,.93,.155,'Two distinct sensitivity questions','How do the fixed reference groups respond under other prices?\nHow do single-state ranks and class identities change with fuel composition?','#F5F3F7')
    arrow((.25,.258),(.30,.19));arrow((.75,.258),(.70,.19))
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    return export_figure(fig,F,'fig_06_price_space_architecture')
def supplementary(summary,robust,fixed):
    fig=plt.figure(figsize=(7.2,5.4));grid=fig.add_gridspec(2,2,hspace=.58,wspace=.5)
    ax=fig.add_subplot(grid[0,:]); selected=['gas_3x','electricity_3x','common_3x','standing_100','S6c'];t=robust.set_index('scenario_id').loc[selected];x=np.arange(len(t))
    ax.plot(x,t.lsoa_spearman_vs_reference_fpar,'o-',color='#0072B2',label='LSOA rank correlation',ms=4,lw=1)
    ax.plot(x,t.hidden_jaccard_vs_reference_fpar,'s--',color='#D55E00',label='Hidden-class Jaccard',ms=4,lw=1)
    for i,(_,r) in enumerate(t.iterrows()):
        ax.annotate(f'{r.lsoa_spearman_vs_reference_fpar:.3f}',(i,r.lsoa_spearman_vs_reference_fpar),xytext=(0,5),textcoords='offset points',ha='center',fontsize=6.5,color='#0072B2')
        ax.annotate(f'{r.hidden_jaccard_vs_reference_fpar:.3f}',(i,r.hidden_jaccard_vs_reference_fpar),xytext=(0,-11),textcoords='offset points',ha='center',fontsize=6.5,color='#D55E00')
    ax.set_xticks(x,['Gas x3','Electricity x3','Both x3','S0 + GBP100\nper meter','S6c\nJul-Sep 2026']);ax.set_ylim(0,1.10);ax.set_yticks([0,.25,.5,.75,1]);ax.set_ylabel('Agreement with reference FPaR');ax.set_title('a   Continuous ranks and exact class identities',loc='left',fontweight='bold');ax.legend(loc='lower left',frameon=False,ncol=2)
    ax=fig.add_subplot(grid[1,0]);order=['S6c','current_gas_150','current_electricity_150','current_common_150'];t=summary.query("scope_dimension=='all_core'").set_index('scenario_id').loc[order]
    ax.bar(np.arange(4),t.share_property_p90_ge_10,color=['#0072B2','#D55E00','#56B4E9','#009E73'],width=.64)
    for i,v in enumerate(t.share_property_p90_ge_10):ax.text(i,v+.015,f'{v:.1%}',ha='center',fontsize=6.5)
    ax.set_xticks(range(4),['S6c','Gas\n+50%','Electricity\n+50%','Both\n+50%']);ax.set_ylim(0,1);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Share with P90 burden >=10%');ax.set_title('b   Further stress from S6c prices',loc='left',fontweight='bold')
    ax=fig.add_subplot(grid[1,1]);order=['S0','gas_3x','electricity_3x','S6c']
    for group,color,label in [('hidden','#D55E00','Hidden (182)'),('visible','#0072B2','Visible (259)'),('below_both','#777777','Below both (1,131)')]:
        t=fixed.loc[fixed.reference_group.eq(group)].set_index('scenario_id').loc[order];ax.plot(range(4),t.mean_lsoa_p90,marker='o',color=color,ms=3,label=label)
    ax.set_xticks(range(4),['S0','Gas x3','Electricity\nx3','S6c']);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(bottom=0);ax.set_ylabel('Mean LSOA P90 burden');ax.set_title('c   Fixed reference groups',loc='left',fontweight='bold');ax.legend(frameon=False,fontsize=6,loc='upper left')
    for ax in fig.axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#dddddd',lw=.4);ax.set_axisbelow(True)
    fig.subplots_adjust(left=.095,right=.98,bottom=.12,top=.94)
    return export_figure(fig,F,'fig_s11_price_space_composition')
def table(caption,label,header,rows,note,path,spec):
    text=[r'\begin{table}[!htbp]',r'\centering\footnotesize\setlength{\tabcolsep}{4pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+spec+'}',r'\toprule',header+r' \\',r'\midrule',*rows,r'\bottomrule',r'\end{tabular}',r'\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} '+note+r'\end{minipage}',r'\end{table}']
    path.write_text('\n'.join(text)+'\n',encoding='utf-8')
def texlabel(s):return LABELS[s].replace('%',r'\%')
def main():
    pointer=json.loads((RUN.parent/'canonical_run.json').read_text());assert pointer['qa_status']=='PASS' and sha(RUN/'qa/run_manifest.json')==pointer['run_manifest_sha256']
    summary=pd.read_csv(RUN/'analytical/scenario_summary.csv');robust=pd.read_csv(RUN/'analytical/composition_robustness.csv');fixed=pd.read_csv(RUN/'analytical/fixed_reference_group_response.csv')
    configure_style(); outputs=architecture()+supplementary(summary,robust,fixed)
    for name in ['scenario_summary','composition_robustness','scenario_lsoa','fixed_reference_group_response','scenario_risk_coverage','current_relative_lsoa_headroom','S6c_correction_summary']:
        target=SOURCE/('price_space_'+name+'.csv');shutil.copyfile(RUN/'analytical'/(name+'.csv'),target);outputs.append(target)
    pooled=summary.query("scope_dimension=='all_core'").set_index('scenario_id');comp=robust.set_index('scenario_id').loc[['gas_3x','electricity_3x','common_3x','standing_100']];current=robust.set_index('scenario_id').loc['S6c']
    values={'CurrentHighShare':f'{100*pooled.loc["S6c","share_property_p90_ge_10"]:.1f}','CurrentMeanPninety':f'{100*pooled.loc["S6c","mean_burden_p90"]:.1f}','CurrentMeanProbability':f'{100*pooled.loc["S6c","mean_threshold_probability"]:.1f}','CurrentGasHighShare':f'{100*pooled.loc["current_gas_150","share_property_p90_ge_10"]:.1f}','CurrentElectricHighShare':f'{100*pooled.loc["current_electricity_150","share_property_p90_ge_10"]:.1f}','CurrentCommonHighShare':f'{100*pooled.loc["current_common_150","share_property_p90_ge_10"]:.1f}','CompositionMinRho':f'{comp.lsoa_spearman_vs_reference_fpar.min():.3f}','CompositionMaxRho':f'{comp.lsoa_spearman_vs_reference_fpar.max():.3f}','CompositionMinJaccard':f'{comp.hidden_jaccard_vs_reference_fpar.min():.3f}','CompositionMaxJaccard':f'{comp.hidden_jaccard_vs_reference_fpar.max():.3f}','CurrentHiddenCount':str(int(current.hidden_count)),'CurrentHiddenJaccard':f'{current.hidden_jaccard_vs_reference_fpar:.3f}'}
    path=WRITING/'paper1/sections/price_space_values.tex';path.write_text('% Generated from independently validated price-space revision 20260907_01.\n'+'\n'.join(chr(92)+'newcommand{'+chr(92)+k+'}{'+v+'}' for k,v in values.items())+'\n');outputs.append(path)
    rows=[]
    for s,r in pooled.iterrows():rows.append(texlabel(s)+f' & {100*r.mean_burden_p90:.1f} & {100*r.share_property_p90_ge_10:.1f} & {100*r.mean_threshold_probability:.1f}'+r' \\')
    path=TABLE/'price_space_scenarios.tex';table('Complete tariff states and selected conditional price stresses.','tab:supp-price-space-scenarios',r'Price condition & Mean P90 (\%) & High share (\%) & Mean probability (\%)',rows,r'All estimates use the same 962,869 core properties, MSOA-mean income anchor and actual-region Direct Debit prices. High share is the proportion with property P90 burden at or above 10\%; mean probability integrates over fitted incomes. Gas-only and electricity-only threefold prices hold the other price at S0; the GBP100 increment applies to each active meter. Further S6c stresses hold S6c standing charges fixed. Complete tariff comparisons use their actual component rates; the two-dimensional zero-increment surface does not reproduce them.',path,'lrrr');outputs.append(path)
    rows=[]
    for _,r in robust.iterrows():rows.append(texlabel(r.scenario_id)+f' & {r.lsoa_spearman_vs_reference_fpar:.3f} & {int(r.hidden_count)} & {r.high_jaccard_vs_reference_fpar:.3f} & {r.hidden_jaccard_vs_reference_fpar:.3f}'+r' \\')
    path=TABLE/'price_space_composition.tex';table('Single-state classification sensitivity to price composition.','tab:supp-price-space-composition',r'Price condition & Rank $\rho$ & Hidden $n$ & High $J$ & Hidden $J$',rows,r'Spearman correlation and Jaccard overlap compare each single-state mean-property-P90 diagnostic with the equal-weight S1--S3 reference FPaR across 1,754 assessable LSOAs. The within-LAD high quarter contains 441 areas in each test; official 2024 fuel-poverty boundaries stay fixed. These are distinct single-state P90 classifications, not reweighted FPaR ensembles. The reference hidden class remains 182. Source Data additionally report agreement with S0, property ranks, all-LSOA responses and responses of the fixed reference groups.',path,'lrrrr');outputs.append(path)
    scenario=pd.read_csv(RUN/'analytical/scenario_mechanism_summary.csv');pooled_scenario=build_pooled_scenario(scenario)
    for name,frame in [('figure_s02_lad_scenario_response.csv',scenario),('table_pooled_scenario_response.csv',pooled_scenario)]:
        path=SOURCE/name;frame.to_csv(path,index=False,float_format='%.12g');outputs.append(path)
    path=TABLE/'canonical_scenario_response.tex';table_scenario(pooled_scenario,path);outputs.append(path)
    # S2 plots S0-S4 only, so its image is unchanged; its full source includes the corrected S6c row.
    manifest={'revision_pointer':pointer,'source_run':str(RUN.relative_to(ROOT)),'script_sha256':sha(Path(__file__)),'outputs':{str(p.relative_to(WRITING)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in outputs},'figure_qa':{'all_nonempty':all(p.stat().st_size>0 for p in outputs),'all_under_50MB':all(p.stat().st_size<50*1024**2 for p in outputs)},'unchanged_reference':'Figures 3-5 and S1-S3 FPaR classes remain fixed; S2 image uses unchanged S0-S4 only.','interpretation':'Single-state P90 classes are distinct from the reference FPaR ensemble.'}
    assert all(manifest['figure_qa'].values());(F/'price_space_revision_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(values,indent=2));print('Published figures, tables, source data and manuscript values.')
if __name__=='__main__':main()
