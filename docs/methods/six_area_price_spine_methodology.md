# Six-Area Regional and Common-Reference Price-Spine Methodology

Status: current canonical method

Accepted: 2026-07-29

Canonical run: `outputs/six_area_price_spine_v1/run_20260729_05/`

Canonical pointer: `outputs/six_area_price_spine_v1/canonical_run.json`

The user accepted `run_20260729_03` as the Work Package 2 evidence package.
After its branch was fast-forwarded into `main`, the price layer was
republished from the trusted main-repository root as `run_20260729_05`.
All ten analytical artifacts are SHA-256-identical between the two runs.
The later run changes only repository-root-bound provenance, absolute source
paths, and timestamps; it does not change prices, geography, sample
membership, or any analytical value.

The price-spine design specification and implementation plan are immutable
signed inputs to the accepted run: the independent validator rehashes both
files on every validation. Their historical status lines are therefore not
edited after publication. This note, the parent six-area design, `AGENTS.md`,
and the latest dated override in `TASKS.md` are the current authorities for
implementation and acceptance status.

## 1. Scope and analytical boundary

This note documents the accepted price-input layer for Paper 1's structured
comparison of Bristol, Manchester, Liverpool, Birmingham, Solihull, and
Westminster. It replaces the Westminster-only price spine for all current
six-area work.

The layer provides:

- official regional gas and electricity unit rates and standing charges;
- a separate national heating-oil branch;
- property/postcode assignment to the applicable Ofgem region;
- an equal-LAD common-price counterfactual; and
- a price-only cap-period context timeline.

It does not calculate required energy quantities, annual required costs,
scenario-repriced costs, burden, Fuel Price-at-Risk, threshold-crossing risk,
affordability gap-at-risk, divergence, or any intervention effect. Historical
price structures will be applied downstream to the harmonised latest-known
2026-06-30 housing-stock snapshot. They are not a historical household panel
and are not forecasts.

The following pre-reset assets are legacy Westminster audit material and are
not current source, scenario, or implementation authorities:

```text
docs/superpowers/specs/2026-06-03-fuel-price-risk-presentation-design.md
materials/fuel_price_scenarios_implementation.md
materials/fuel_price_work/docs/fuel_price_scenarios_implementation.md
materials/fuel_price_work/data/processed/fuel_price_scenario_set.csv
materials/fuel_price_work/data/processed/ofgem_average_price_cap_rates_2026q2_q3.csv
materials/fuel_price_work/figures/make_figures.py
```

Legacy labels such as `pre_ukraine_severe_cap_2022H1`,
`standing_charge_reallocation_2026Q2_to_Q3`, `GB_average_proxy`, and
`London_scaled_proxy` remain only for provenance and must never enter the
canonical six-area build.

## 2. Accepted run identity

| Field | Accepted value |
|---|---|
| Run ID | `20260729_05` |
| Run manifest SHA-256 | `e511d65255feba9e3d22f848c7d792bc8fcbe03ab98ffa0c376c771a97b17623` |
| Git head | `46265f3a2ae920d942190b9eccd6841f4924a982` |
| Git dirty at run start | `true` |
| Regional rows | 674 |
| Common-reference rows | 336 |
| Context timeline rows | 38 |
| Property bridge rows | 1,033,255 |
| Restricted postcode rows | 60,279 |
| Production QA | 4,761 PASS / 635 WARN / 0 FAIL |
| Independent validation | 13 PASS / 0 WARN / 0 FAIL |

The dirty-state flag records five pre-existing, unrelated untracked user
paths that were deliberately preserved during integration. None is listed in
the run source manifest. All 26 accepted source paths resolve beneath the
trusted main-repository root and were independently rehashed after
publication.

The four property sample counts are preserved:

```text
sample_coverage                  1,033,255
sample_valid10                    795,327
sample_strict_uprn              1,014,995
sample_valid10_strict_uprn        780,029
```

## 3. Official-source hierarchy and hash contract

The source hierarchy is:

1. final official Ofgem Default Tariff Cap or Annex 9 workbooks for regional
   gas/electricity values;
2. the official GOV.UK regional Energy Price Guarantee table for S4 unit
   rates, combined with official S3 standing charges;
3. the DESNZ monthly petroleum workbook for heating oil;
4. ONSPD postcode points for local geography;
5. NESO DNO licence-area polygons for primary Ofgem-region assignment;
6. NESO GSP regions as an independent spatial cross-check; and
7. official ONS LSOA/LAD boundaries for statistical-boundary QA.

Consumer-facing rounded web tables are reconciliation context only when a
full-precision official workbook is available. A missing official primary
value is a publication failure; it is not filled by a regional or
payment-method proxy.

The authoritative tracked catalog is
`materials/fuel_price_work/data/processed/six_area_price_source_catalog.csv`
(SHA-256
`3b5088a15303d93974c18e0afac5c61593f2a3db37a2488cdd50e8c4d5df69fe`).
The accepted run independently rehashes all 26 source files and records the
same values in `qa/source_manifest.csv` and `qa/run_manifest.json`.

| Source ID | SHA-256 |
|---|---|
| `desnz_heating_oil` | `6c226e36b5297280ef75d5353337af834b6159b92773d4a0362ed4a781674f6f` |
| `govuk_epg_2022_oct_dec` | `841525f77473e1093c25e19d3afd126ef3631d07294ec1e28b8176e295cb3a63` |
| `neso_dno_20240503` | `871d0b42c05fef95e2f3d4db2393be969489fbca45079bf83d96d160643ca5c2` |
| `neso_gsp_20251204` | `cf83cfe21dd76c0c3eb0f17501f1c368a7a3d51c07b96f2cacc87fff4af89e26` |
| `ofgem_cap_2021-04-01` | `9f31405f4978d5ebf10d8f9f865d8830f4368c97512e28eea95ab9c06d5380c7` |
| `ofgem_cap_2021-10-01` | `d4248a333af5b4a8009d637b30045cb1713e8fa02fd2e5451bca79f774abc3ff` |
| `ofgem_cap_2022-04-01` | `0845704447cb15278f8548220f838e2acbbdbd8d00b56a2db6ab8c489b5a8095` |
| `ofgem_cap_2022-10-01` | `316da7c3b9c49f7481a9e9457c7187b8f6436145402f5f4aa24676cd1b03b18c` |
| `ofgem_cap_2023-01-01` | `6364b4e97a5ab169bcb7a31c8a1167d9b7c0f6958d08f7979ab7eedb5de8b02c` |
| `ofgem_cap_2023-04-01` | `36d62f495e4140a4eb7bc361622ef796e61328d5cd45d7b76c1833426fe91056` |
| `ofgem_cap_2023-07-01` | `709d490583d3e2b6ca58d5e7b25ffc41489411b9a38801316551a0b0b1402201` |
| `ofgem_cap_2023-10-01` | `2bc12e6ef0b1190a305937661c30c27f507be793b871a9225845638f84a74224` |
| `ofgem_cap_2024-01-01` | `1ad60a0ba7b9ff6f54eff7a081b7e53fdea5447f6dcd1c04c0fa781118aff3db` |
| `ofgem_cap_2024-04-01` | `d076aa7a7aa65dd8fbffd8825d0b95d52311fdb9181b8469aa19015a10d63580` |
| `ofgem_cap_2024-07-01` | `0a9c7c4e3d8f7e3488ac34e1880eab60ff3cf775f00ab00bd82184cc2911dbd6` |
| `ofgem_cap_2024-10-01` | `a5c7f68866ca7991aabe6601239f9101141786ef22be79d79321e5d9ecce7b89` |
| `ofgem_cap_2025-01-01` | `766648377e74ca6752d405e301ec2fea23a3fc78bbcc863fd505e33018c1abed` |
| `ofgem_cap_2025-04-01` | `0bcee1c39a73e621852af8b91e7a3a115c7e9310cd6aadcaffef22bc233a626c` |
| `ofgem_cap_2025-07-01` | `41ca941bcc32c709bbc00a319bf4f9043d2d51de39134162bd39aa9c8a3caf66` |
| `ofgem_cap_2025-10-01` | `83da6d10a39dfe41baaf37179bc2b130b0f98f521cf98a3371e8ed1aa5517831` |
| `ofgem_cap_2026-01-01` | `ab227e1039a4f247964982c9e20e0ab7175e7eada6b4e600c28ed16a3b057f77` |
| `ofgem_cap_2026-04-01` | `8a5a60aea2652b19b7cdffd40b50ebbc8b50619a1886c7daeb0eb86b0093aee5` |
| `ofgem_cap_2026-07-01` | `e154e285f8e6e5fbd16a07265ee03a3da97c453a5c9ab305f65cebb3fdea169a` |
| `ons_lad_2024_bgc` | `fec99d401e832abd1cc07ff349004552aa80c5747801879e500ed5930a653a60` |
| `ons_lsoa_2021_bgc_v5` | `d72c25ae686c2fef80d76c9f033ffae8164f3ee37f164c9f26142f9217f0a51b` |
| `onspd_may_2026` | `ed06c2e471854d4decaef34bd266ce60e6027407ad09bd11510a28ded895136b` |

The tracked fuel-carrier crosswalk SHA-256 is
`74bf6d9eb4764980f7cec123ae6674bb1d0c6b908e4c54d846db761b467b2c33`;
the tracked GSP-to-Ofgem crosswalk SHA-256 is
`78b8a44feb4cd3ed0ed3bdf7a009457be26ac331fdb0ec0e5cffc883595dca0c`.

## 4. Regional gas and electricity prices

The regional spine covers all 14 canonical Ofgem domestic regions:

```text
East Midlands
Eastern
London
Midlands
N Wales and Mersey
North West
Northern
Northern Scotland
South East
South Wales
Southern
Southern Scotland
Southern Western
Yorkshire
```

For each applicable scenario it retains:

- Direct Debit;
- Standard Credit; and
- Prepayment.

Payment method is not observed in EPC data. Direct Debit is the central
analytical track; Standard Credit and Prepayment are scenario sensitivities,
not assigned household attributes. Economy 7 is not inferred.

The canonical household-facing basis is nominal GBP, including VAT:

```text
unit_rate_p_per_kwh_inc_vat
standing_p_per_day_inc_vat
```

Unit rates and standing charges remain separate. Early Ofgem source values
and EPG values are converted from their documented ex-VAT basis using the
recorded multiplier. The parser reads period-specific benchmark consumption
from the official workbook contract rather than imposing one benchmark across
all years.

## 5. Price-region geography

The primary spatial assignment is:

```text
canonical EPC postcode
  -> May 2026 ONSPD British National Grid coordinate
  -> point-in-polygon against NESO DNO licence-area polygons
  -> canonical Ofgem region
  -> NESO GSP-region cross-check
```

Postcode points, coordinates, and their region bridge are processed locally.
No private postcode list is submitted to an external API. One row is retained
per unique normalised postcode in the restricted crosswalk.

A postcode is flagged when its point is at or within 100 metres of a DNO
boundary. The accepted run reports:

- 57 boundary-ambiguous postcodes: 30 in Manchester, 2 in Birmingham, and 25
  in Solihull;
- 716 properties attached to those postcodes;
- zero DNO/GSP disagreement properties; and
- zero unmatched region-required gas/electricity properties.

Unexpected region combinations remain visible when supported by geometry:
Manchester contains 212 properties assigned to N Wales and Mersey, while
Solihull contains 1,444 properties assigned to East Midlands. Statistical
boundary QA separately compares foundation, ONSPD, and polygon overlays.
Its 633 WARN checks affect 304 unique LSOAs and four LADs but never rewrite
the accepted foundation codes.

## 6. Fuel-carrier applicability

Every one of the 37 distinct raw EPC `main_fuel` values maps to exactly one
canonical carrier:

```text
mains_gas
electricity
heating_oil
lpg
solid_fuel_or_biomass
heat_network_or_community
no_system
unknown
```

Only mains gas, electricity, and heating oil are supported by this canonical
scenario family. Gas and electricity require an Ofgem region. Heating oil is
a national-price branch and therefore does not require an Ofgem region.

LPG, solid fuel/biomass, heat networks/community systems, no-system records,
and unknown fuels remain in denominators and applicability reports. They are
not assigned a gas or electricity price and are not silently dropped.

## 7. Actual-region and common-reference tracks

Actual-region pricing is primary. Each supported gas/electricity property
uses the price for its postcode-assigned Ofgem region.

The structural counterfactual uses six LAD contributions:

```text
common component =
    sum over the six LADs of (1/6 * LAD applicable-region component)
```

The calculation is repeated by scenario, payment method, fuel, meter type,
unit rate, and standing charge. Birmingham and Solihull each contribute
`1/6`, although both primarily use the Midlands region. The common reference
is therefore not an equal mean across four or five unique region labels.

The 336-row common table contains:

- 288 `lad_contribution` rows; and
- 48 `common_reference` rows.

Actual-region and common-reference downstream analyses must use identical
property and scenario-applicability denominators.

## 8. Scenario semantics

| ID | Period | Role |
|---|---|---|
| S0 | 2021-04-01 to 2021-09-30 | Pre-crisis regulated-retail reference |
| S1 | 2021-10-01 to 2022-03-31 | Post-pandemic gas-price pass-through stress |
| S2 | 2022-04-01 to 2022-09-30 | First major energy-crisis cap stress |
| S3 | 2022-10-01 to 2022-12-31 | Official unmitigated underlying-cap counterfactual |
| S4 | 2022-10-01 to 2022-12-31 | EPG unit-rate buffering with S3 standing charges |
| S0-oil | 2021-04-01 to 2021-09-30 | Heating-oil reference mean |
| S5 | 2022-03-01 to 2022-06-30 | Heating-oil acute-stress mean |
| S6a | 2026-01-01 to 2026-03-31 | Contemporary tariff reference |
| S6b | 2026-04-01 to 2026-06-30 | Policy-cost-adjusted contemporary sensitivity |
| S6c | 2026-07-01 to 2026-09-30 | Renewed wholesale-price sensitivity |

S1, S2, and S3 form a downstream equal-weight diagnostic stress mixture.
The weights are neither probabilities nor observed frequencies. Each scenario
must also remain separately reportable, and a leave-S3-out sensitivity is
required downstream.

S3 is not an observed household tariff. S3 versus S4 is historical
tariff-price buffering, not a causal policy effect or de-risking dividend.
S5 is separate from the gas/electricity mixture. S6a--S6c are contemporary
sensitivities and do not enter the primary mixture. Q2-to-Q3 is not described
as a standing-charge reallocation.

The oil inputs are:

```text
S0-oil mean     40.608833333333337 pence/litre
S5 mean         90.008749999999992 pence/litre
S5 peak month   2022-06-01
S5 peak price   99.302999999999997 pence/litre
```

## 9. Contextual timeline

`contextual_cap_period_timeline` contains 38 rows: Direct Debit,
single-register electricity and gas for 19 published cap periods from
2021-04-01 through 2026-09-30.

It locates the selected scenarios within the wider regulated-price sequence
and supports source/method auditing. It does not enter the property-level
stress mixture and does not turn Paper 1 into a historical panel analysis.

## 10. Publication, QA, and privacy

The build writes first to `.tmp_run_<run_id>`. A final directory and
`canonical_run.json` are published only after production hard QA and
independent pre-publication validation pass. Existing temp or final run IDs
are never overwritten.

The independent validator does not call the production Ofgem parsers, price
assemblers, geography assigner, or hard-QA function for its final comparison.
It independently:

1. rehashes trusted inputs;
2. reconstructs official regional prices;
3. reconstructs S4 and the oil windows;
4. reconstructs equal-LAD common prices;
5. checks the full context timeline;
6. overlays all required postcodes;
7. rebuilds the complete property bridge;
8. compares public CSV and Parquet products;
9. checks scenario semantics and privacy; and
10. validates final-byte hashes and the canonical pointer.

The accepted production WARN set is diagnostic:

```text
statistical_boundary_mismatch              633 checks
boundary_ambiguity_within_100m               1 check / 57 postcodes
unexpected_geometry_supported_lad_region     1 check / 8 rows
```

Canonical `proxy_flag` and `parser_fallback_flag` counts are both zero.

Postcode, coordinate, and direct geography-linkage values appear only in:

```text
restricted/postcode_ofgem_region_crosswalk.parquet
```

Public analytical, QA, and notes products contain no postcode values,
addresses, coordinate values, UPRN values, or certificate numbers. The public
property bridge retains an opaque property ID and sample-membership flags,
including strict-UPRN boolean flags, but never a UPRN value.

## 11. Reproduction

From the repository root in `CES_env`:

```powershell
conda run -n CES_env python -B scripts\build_six_area_price_spine.py `
  --foundation-master outputs\epc_data_foundation_v1\run_20260717_03\analytical\epc_property_master.parquet `
  --source-catalog materials\fuel_price_work\data\processed\six_area_price_source_catalog.csv `
  --carrier-crosswalk materials\fuel_price_work\data\processed\epc_main_fuel_price_carrier_crosswalk.csv `
  --gsp-crosswalk materials\fuel_price_work\data\processed\gsp_ofgem_region_crosswalk.csv `
  --external-root data\external\six_area_price_spine `
  --output-root outputs\six_area_price_spine_v1 `
  --run-id <unused_YYYYMMDD_NN>
```

Validate a published run read-only:

```powershell
conda run -n CES_env python -B scripts\validate_six_area_price_spine.py `
  --run-dir outputs\six_area_price_spine_v1\run_<run_id> `
  --trusted-repo-root .
```

Never reuse an existing `.tmp_run_<run_id>` or `run_<run_id>`. Failed
temporary runs are audit traces, not canonical outputs.

## 12. Downstream handoff

Work Package 3 must start from the accepted property bridge, regional price
spine, common-reference price spine, fuel crosswalk, and scenario registry.
It must add the required-energy and annual-cost contract explicitly rather
than treating the current price input as a bill.

Paper 1 empirical Methods, Results, figures, Discussion findings, Conclusion
findings, and quantitative claims remain frozen until required-cost,
scenario-repricing, risk, comparative, and spatial outputs pass their own QA.
Paper 1 remains diagnostic; intervention evaluation and de-risking dividends
remain Paper 2 work.
