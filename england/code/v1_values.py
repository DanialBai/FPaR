"""Write the LaTeX macros for the v1 additions from out/v1_results.json.  Usage: python3 v1_values.py out ../LaTeX/paper1_england/sections/values_v1.tex"""
import json, sys
from pathlib import Path
R = json.loads((Path(sys.argv[1]) / "v1_results.json").read_text(encoding="utf-8"))
p = lambda v, d=0: f"{100 * v:.{d}f}"
c = lambda v: f"{int(round(v)):,}"
h = lambda v: f"{int(round(v, -2)):,}"
es, bf, hb, tv, ts, rv = R["by_electric_system"], R["by_fuel"], R["hidden_breakdown"], R["turnover"], R["turnover_sensitivity"], R["rule_validation"]
pr = hb["profiles"]
rng = lambda k: (min(ts[k].values()), max(ts[k].values()))
M = {
 "VoneReachGasHomesSzero": p(bf["mains_gas"]["reach_S0"], 1), "VoneReachElecHomesSzero": p(bf["electricity"]["reach_S0"], 1),
 "VoneReachGasHomesSzeroRound": p(bf["mains_gas"]["reach_S0"]), "VoneReachElecHomesSzeroRound": p(bf["electricity"]["reach_S0"]),
 "VoneReachGasHomesSseven": p(bf["mains_gas"]["reach_S7"]), "VoneReachElecHomesSseven": p(bf["electricity"]["reach_S7"]),
 "VoneReachHeatPumpSseven": p(es["heat_pump"]["reach_S7"]), "VoneReachDirectSseven": p(es["direct_or_other"]["reach_S7"]),
 "VoneReachStorageSseven": p(es["storage"]["reach_S7"]),
 "VoneProbGasHomesSseven": p(bf["mains_gas"]["probability_S7"]), "VoneProbElecHomesSseven": p(bf["electricity"]["probability_S7"]),
 "VoneReachGasHomesGasThree": p(bf["mains_gas"]["reach_gas_3x"]), "VoneReachElecHomesGasThree": p(bf["electricity"]["reach_gas_3x"]),
 "VoneReachGasHomesElecThree": p(bf["mains_gas"]["reach_electricity_3x"]), "VoneReachElecHomesElecThree": p(bf["electricity"]["reach_electricity_3x"]),
 "VoneSampleElectricShare": p(R["sample_electric_share"], 1), "VoneReachFuelReweighted": p(R["reweighted"]["S7"]["reach_fuel_reweighted"], 1),
 "VoneReachHouseholdWeighted": p(R["reweighted"]["S7"]["reach_household_weighted"], 1),
 "VoneUprateBase": p(R["uprating_property"]["1.00"], 1), "VoneUprateTen": p(R["uprating_property"]["1.10"], 1),
 "VoneUprateTwenty": p(R["uprating_property"]["1.20"], 1), "VoneUprateDrop": f"{100 * (R['uprating_property']['1.00'] - R['uprating_property']['1.20']):.0f}",
 "VoneRhoSseven": f"{R['states']['S7']['rho']:.2f}", "VoneRhoSthree": f"{R['states']['S3']['rho']:.2f}", "VoneRhoGasBack": f"{tv['gas_at_2021_electricity_2027']['rho']:.2f}",
 "VoneHiddenRuleShare": p(hb["crisis_exposure_vs_rule"]["hidden_share"], 1), "VoneHiddenRule": c(hb["crisis_exposure_vs_rule"]["hidden"]),
 "VoneHiddenShareTwentyOne": p(hb["2021_exposure_vs_published"]["hidden_share"], 1), "VoneHiddenRuleShareTwentyOne": p(hb["2021_exposure_vs_rule"]["hidden_share"], 1),
 "VoneHiddenShareTwentySeven": p(hb["2027_exposure_vs_published"]["hidden_share"], 1), "VoneHiddenRuleShareTwentySeven": p(hb["2027_exposure_vs_rule"]["hidden_share"], 1),
 "VoneHiddenDataPoints": f"{100 * (hb['crisis_exposure_vs_published']['hidden_share'] - hb['crisis_exposure_vs_rule']['hidden_share']):.0f}",
 "VoneHiddenUnderBoth": c(hb["hidden_under_both"]), "VoneHiddenPublishedOnly": c(hb["hidden_published_only"]),
 "VoneHiddenBothFloor": c(pr["hidden_both"]["floor_area"]), "VoneVisibleFloor": c(pr["visible"]["floor_area"]),
 "VoneHiddenBothLowerIncome": h(pr["hidden_both"]["income_p10"]), "VoneVisibleLowerIncome": h(pr["visible"]["income_p10"]),
 "VoneHiddenBothMeanIncome": h(pr["hidden_both"]["income_mean"]), "VoneVisibleMeanIncome": h(pr["visible"]["income_mean"]),
 "VoneHiddenBothLowBand": p(pr["hidden_both"]["low_band_share"]), "VoneVisibleLowBand": p(pr["visible"]["low_band_share"]),
 "VoneTurnSthree": p(tv["2022_unmitigated_S3"]["new_vs_2027"]), "VoneTurnPlusFifty": p(tv["2027_electricity_plus50"]["new_vs_2027"]),
 "VoneTurnParity": p(tv["electricity_catches_gas"]["new_vs_2027"]), "VoneTurnGasBack": p(tv["gas_at_2021_electricity_2027"]["new_vs_2027"]),
 "VoneTurnTwo": p(tv["rho_2"]["new_vs_2027"]), "VoneTurnThree": p(tv["electricity_only_x3"]["new_vs_2027"]),
 "VoneTurnGasThree": p(R["primary_like_for_like"]["new_vs_2027__gas_x3"]),
 "VoneTurnParityLow": p(rng("electricity_catches_gas")[0]), "VoneTurnParityHigh": p(rng("electricity_catches_gas")[1]),
 "VoneTurnGasBackLow": p(rng("gas_at_2021_electricity_2027")[0]), "VoneTurnGasBackHigh": p(rng("gas_at_2021_electricity_2027")[1]),
 "VoneTurnThreeLow": p(rng("electricity_only_x3")[0]), "VoneTurnThreeHigh": p(rng("electricity_only_x3")[1]),
 "VoneTurnThreeAppliance": p(ts["electricity_only_x3"]["appliances"]), "VoneTurnThreeRating": p(ts["electricity_only_x3"]["rating"]),
 "VoneTurnThreeBoth": p(ts["electricity_only_x3"]["rating_appliances"]),
 "VoneElecShareHeating": p(R["electricity_share_of_cost"]["primary_median"]), "VoneElecShareAppliance": p(R["electricity_share_of_cost"]["with_appliances_median"]),
 "VoneApplianceCost": c(R["appliance_cost_s0_gbp"]), "VoneElecShareRating": p(R["electricity_share_of_cost"]["rating_median"]),
 "VoneFixedShare": p(R["electricity_share_of_cost"]["fixed_share_median"]),
 "VoneRatingJaccard": f"{R['rating_prices']['jaccard_2027_with_primary']:.2f}", "VoneApplianceJaccard": f"{R['with_appliance_load']['jaccard_2027_with_primary']:.2f}",
 "VoneRatingHiddenShare": p(R["rating_prices"]["hidden_share_2027"]), "VoneApplianceHiddenShare": p(R["with_appliance_load"]["hidden_share_2027"]),
 "VonePairRankJaccard": f"{R['income_pairing_2027']['rank_matched']['jaccard_with_p10']:.2f}",
 "VonePairRankHiddenShare": p(R["income_pairing_2027"]["rank_matched"]["hidden_share"]),
 "VonePairRankReach": p(R["income_pairing_2027"]["rank_matched"]["reach_S7"]),
 "VonePairReverseJaccard": f"{R['income_pairing_2027']['rank_reversed']['jaccard_with_p10']:.2f}",
 "VonePairReverseHiddenShare": p(R["income_pairing_2027"]["rank_reversed"]["hidden_share"]),
 "VonePairReverseReach": p(R["income_pairing_2027"]["rank_reversed"]["reach_S7"]),
 "VonePairQuarterJaccard": f"{R['income_pairing_2027']['income_q25']['jaccard_with_p10']:.2f}", "VonePairMedianJaccard": f"{R['income_pairing_2027']['income_q50']['jaccard_with_p10']:.2f}",
 "VonePairProbJaccard": f"{R['income_pairing_2027']['mean_probability']['jaccard_with_p10']:.2f}", "VonePairProbHiddenShare": p(R["income_pairing_2027"]["mean_probability"]["hidden_share"]),
 "VoneRuleAuthorities": str(rv["authorities"]),
 "VoneRuleElecR": f"{rv['electricity_x3']['pearson']:.2f}", "VoneRuleElecPred": p(rv["electricity_x3"]["mean_predicted"]), "VoneRuleElecObs": p(rv["electricity_x3"]["mean_observed"]),
 "VoneRuleGasR": f"{rv['gas_x3']['pearson']:.2f}", "VoneRuleGasPred": p(rv["gas_x3"]["mean_predicted"]), "VoneRuleGasObs": p(rv["gas_x3"]["mean_observed"]),
 "VoneRuleCapR": f"{rv['cap_2027']['pearson']:.2f}", "VoneRuleCapPred": p(rv["cap_2027"]["mean_predicted"]), "VoneRuleCapObs": p(rv["cap_2027"]["mean_observed"]),
 "VoneRuleElecMae": p(rv["electricity_x3"]["mean_abs_error"]), "VoneRuleGasMae": p(rv["gas_x3"]["mean_abs_error"]),
 "RoundSzero": p(R["national"]["S0"]["reach"]),
 **{"VoneBase" + n: p(R["turnover_2021"][k]["mean"]) for n, k in (("Cap", "2027_cap_S7"), ("Sthree", "2022_unmitigated_S3"), ("PlusFifty", "2027_electricity_plus50"),
    ("GasBack", "gas_at_2021_electricity_2027"), ("Two", "rho_2"), ("ElecThree", "electricity_only_x3"), ("GasThree", "gas_only_x3"))},
 **{"VoneBase" + n + "Low": p(min(R["turnover_2021"][k][c] for c in ("mean", "appliances", "rating", "rating_appliances"))) for n, k in
    (("GasBack", "gas_at_2021_electricity_2027"), ("ElecThree", "electricity_only_x3"), ("GasThree", "gas_only_x3"), ("Cap", "2027_cap_S7"))},
 **{"VoneBase" + n + "High": p(max(R["turnover_2021"][k][c] for c in ("mean", "appliances", "rating", "rating_appliances"))) for n, k in
    (("GasBack", "gas_at_2021_electricity_2027"), ("ElecThree", "electricity_only_x3"), ("GasThree", "gas_only_x3"), ("Cap", "2027_cap_S7"))},
 "VoneBaseElecThreeAppliance": p(R["turnover_2021"]["electricity_only_x3"]["appliances"]), "VoneBaseElecThreeRating": p(R["turnover_2021"]["electricity_only_x3"]["rating"]),
 "VoneBaseElecThreeBoth": p(R["turnover_2021"]["electricity_only_x3"]["rating_appliances"]),
 "VoneBaseGasThreeRating": p(R["turnover_2021"]["gas_only_x3"]["rating"]), "VoneBaseCapRating": p(R["turnover_2021"]["2027_cap_S7"]["rating"]),
 "VoneMoveCapToGasBack": p(tv["gas_at_2021_electricity_2027"]["top_quarter_new_vs_2027"]), "VoneMoveCapToElecThree": p(tv["electricity_only_x3"]["top_quarter_new_vs_2027"]),
 "VoneBaseAuthorities": str(R["turnover_2021_authorities"]),
 "VoneBaseGasThreeAppliance": p(R["turnover_2021"]["gas_only_x3"]["appliances"]),
 "VoneSsevenUnitJaccard": f"{R['S7_unit_vs_full_hidden_jaccard']:.2f}",
 "VoneHiddenAtSseven": p(hb["areas_at_10pct"]["hidden"]["S7"], 1), "VoneHiddenAtStwo": p(hb["areas_at_10pct"]["hidden"]["S2"], 1),
 "VoneHiddenAtSthree": p(hb["areas_at_10pct"]["hidden"]["S3"], 1),
 "VonePairQuarterReplaced": p(R["income_pairing_2027"]["income_q25"]["replaced"]), "VonePairProbReplaced": p(R["income_pairing_2027"]["mean_probability"]["replaced"]),
 "VonePairRankReplaced": p(R["income_pairing_2027"]["rank_matched"]["replaced"]),
 "VoneSsevenSame": c(R["s7_vs_reference"]["same"]), "VoneSsevenNew": c(R["s7_vs_reference"]["new"]),
 "VoneSsevenDropped": c(R["s7_vs_reference"]["dropped"]),
}
lines = ["% Generated by v1/analysis/v1_values.py from out/v1_results.json (public neighbourhood aggregates)."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
Path(sys.argv[2]).write_text("\n".join(lines) + "\n")
print("\n".join(lines))
