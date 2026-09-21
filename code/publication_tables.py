"""Public-input interface for the original price-space table computation.

The function body is extracted without numerical edits from the original
publication main(), between its pooled-summary and scenario-read statements.
"""
from generate_paper1_price_space_revision import table, texlabel


def write_price_space_tables(summary, robust, writing, table_dir):
    WRITING = writing
    TABLE = table_dir
    outputs = []
    pooled=summary.query("scope_dimension=='all_core'").set_index('scenario_id');comp=robust.set_index('scenario_id').loc[['gas_3x','electricity_3x','common_3x','standing_100']];current=robust.set_index('scenario_id').loc['S6c']
    values={'CurrentHighShare':f'{100*pooled.loc["S6c","share_property_p90_ge_10"]:.1f}','CurrentMeanPninety':f'{100*pooled.loc["S6c","mean_burden_p90"]:.1f}','CurrentMeanProbability':f'{100*pooled.loc["S6c","mean_threshold_probability"]:.1f}','CurrentGasHighShare':f'{100*pooled.loc["current_gas_150","share_property_p90_ge_10"]:.1f}','CurrentElectricHighShare':f'{100*pooled.loc["current_electricity_150","share_property_p90_ge_10"]:.1f}','CurrentCommonHighShare':f'{100*pooled.loc["current_common_150","share_property_p90_ge_10"]:.1f}','CompositionMinRho':f'{comp.lsoa_spearman_vs_reference_fpar.min():.3f}','CompositionMaxRho':f'{comp.lsoa_spearman_vs_reference_fpar.max():.3f}','CompositionMinJaccard':f'{comp.hidden_jaccard_vs_reference_fpar.min():.3f}','CompositionMaxJaccard':f'{comp.hidden_jaccard_vs_reference_fpar.max():.3f}','CurrentHiddenCount':str(int(current.hidden_count)),'CurrentHiddenJaccard':f'{current.hidden_jaccard_vs_reference_fpar:.3f}'}
    path=WRITING/'paper1/sections/price_space_values.tex';path.write_text('% Generated from independently validated price-space revision 20260907_01.\n'+'\n'.join(chr(92)+'newcommand{'+chr(92)+k+'}{'+v+'}' for k,v in values.items())+'\n');outputs.append(path)
    rows=[]
    for s,r in pooled.iterrows():rows.append(texlabel(s)+f' & {100*r.mean_burden_p90:.1f} & {100*r.share_property_p90_ge_10:.1f} & {100*r.mean_threshold_probability:.1f}'+r' \\')
    path=TABLE/'price_space_scenarios.tex';table('Complete tariff states and selected conditional price stresses.','tab:supp-price-space-scenarios',r'Price condition & Mean P90 (\%) & High share (\%) & Mean probability (\%)',rows,r'All estimates use the same 962,869 core properties, MSOA-mean income anchor and actual-region Direct Debit prices. High share is the proportion with property P90 burden at or above 10\%; mean probability integrates over fitted incomes. Gas-only and electricity-only threefold prices hold the other price at S0; the GBP100 increment applies to each active meter. Further S6c stresses hold S6c standing charges fixed. Complete tariff comparisons use their actual component rates; the two-dimensional zero-increment surface does not reproduce them.',path,'lrrr');outputs.append(path)
    rows=[]
    for _,r in robust.iterrows():rows.append(texlabel(r.scenario_id)+f' & {r.lsoa_spearman_vs_reference_fpar:.3f} & {int(r.hidden_count)} & {r.high_jaccard_vs_reference_fpar:.3f} & {r.hidden_jaccard_vs_reference_fpar:.3f}'+r' \\')
    path=TABLE/'price_space_composition.tex';table('Single-state classification sensitivity to price composition.','tab:supp-price-space-composition',r'Price condition & Rank $\rho$ & Hidden $n$ & High $J$ & Hidden $J$',rows,r'Spearman correlation and Jaccard overlap compare each single-state mean-property-P90 diagnostic with the equal-weight S1--S3 reference FPaR across 1,754 assessable LSOAs. The within-LAD high quarter contains 441 areas in each test; official 2024 fuel-poverty boundaries stay fixed. These are distinct single-state P90 classifications, not reweighted FPaR ensembles. The reference hidden class remains 182. Source Data additionally report agreement with S0, property ranks, all-LSOA responses and responses of the fixed reference groups.',path,'lrrrr');outputs.append(path)
    return outputs


def synchronize_table_notes(reference_dir, output_root):
    """Apply adopted table notes after checking every other generated line."""
    reports = []
    authored_tables = {"income_context_sources.tex"}
    for reference in sorted(reference_dir.glob("*.tex")):
        folder = "paper1/sections/tables" if reference.name == "area_context_response.tex" else "paper1/supplementary/sections/tables"
        generated = output_root / folder / reference.name
        accepted = reference.read_text(encoding="utf-8-sig")
        if not generated.exists():
            if reference.name not in authored_tables:
                raise AssertionError(f"Missing computed table: {reference.name}")
            generated.parent.mkdir(parents=True, exist_ok=True)
            generated.write_bytes(reference.read_bytes())
            reports.append({"table": reference.name, "status": "PASS", "mode": "authored_source"})
            continue
        computed = generated.read_text(encoding="utf-8-sig")
        computed_lines, accepted_lines = computed.splitlines(keepends=True), accepted.splitlines(keepends=True)
        is_note = lambda line: "\\textit{Notes:}" in line
        computed_body = [line for line in computed_lines if not is_note(line)]
        accepted_body = [line for line in accepted_lines if not is_note(line)]
        computed_notes = [line for line in computed_lines if is_note(line)]
        accepted_notes = [line for line in accepted_lines if is_note(line)]
        if computed_body != accepted_body or len(computed_notes) != len(accepted_notes):
            raise AssertionError(f"Computed table content differs from the manuscript: {reference.name}")
        note_iter = iter(accepted_notes)
        updated = "".join(next(note_iter) if is_note(line) else line for line in computed_lines)
        if updated != accepted:
            raise AssertionError(f"Table note synchronization failed: {reference.name}")
        ending = "\r\n" if b"\r\n" in reference.read_bytes() else "\n"
        generated.write_bytes(updated.replace("\n", ending).encode("utf-8"))
        reports.append({"table": reference.name, "status": "PASS", "mode": "computed_content_verified",
                        "notes_updated": computed_notes != accepted_notes})
    return reports
