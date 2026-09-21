# Data guide

## Units, geography and missing values

Data are UTF-8 CSV files. Empty cells denote missing or inapplicable values; they are not zero. Booleans use True/False. Counts are integer counts even where CSV readers infer a floating-point column because of missing values.

Burden is required annual energy cost divided by the specified fitted income quantile. `baseline_burden_P90` and mean-P90 columns are dimensionless ratios, with 0.10 corresponding to 10%. `share_*` and probability columns normally use the 0–1 scale; columns explicitly named percent or percentage points use the 0–100 scale. The column schemas and source dictionaries should be consulted before rescaling.

GBP columns denote pounds per year unless the field specifies a unit rate; electricity/gas rates are GBP/kWh in the price tables. Annual standing charges are GBP/year. The dictionaries retain the exact unit definitions. An arithmetic mean of property P90 burdens and the proportion of properties whose P90 burden exceeds 10% describe different quantities.

`lsoa21cd` and `msoa21cd` use 2021 statistical geography; `ladcd` and `ladnm` identify the local authority. All map coordinates use the British National Grid, EPSG:27700, in metres. The locator points identify study areas, not properties.

## Groups and scenarios

- Reference FPaR combines S1–S3 with equal design weights. These are not estimated occurrence probabilities.
- The reference groups comprise 182 hidden, 259 visible, 1,131 below-both comparison and 182 mirror areas; 27 additional LSOAs are not assessable.
- Single-state P90 classification is evaluated independently at each within-LAD upper-quarter threshold. Electricity x3 gives 134 retained, 83 entering, 48 exiting and 1,048 remaining comparison areas.
- The fifteen-state gas/electricity inventory contains eight complete tariffs and seven deterministic stresses. Heating-oil S5 is a separate branch.
- The 50% risk-coverage counts apply the same probability-mass target independently within each LAD, then sum selected LSOAs across the six areas.

## File discovery

[metadata/data_inventory.csv](../metadata/data_inventory.csv) gives each data file's dimensions, checksum and input roles. [metadata/columns.csv](../metadata/columns.csv) records the exact available fields and inferred types. [metadata/reproduction_inputs.json](../metadata/reproduction_inputs.json) maps each original publication function's inputs to a local file. A shared file may have several roles.

The retained original [data dictionaries](data_dictionaries/) explain the model-layer fields. Additional publication fields are defined by the original generators and the table notes in [reference/tables](../reference/tables/). Published Source Data are copied byte-for-byte; the source paths and hashes are in [metadata/file_provenance.json](../metadata/file_provenance.json).

There are 68 supplementary Source Data files and 21 selected main-panel, Table 1 and Figure S4 Source Data files. Uncited historical panel exports and the removed architecture artwork are excluded.


## Income context in Table S41

The three `income_benchmark_*.csv` files compare the fixed 182 reference hidden-exposure LSOAs with GBP 34,500, the ONS FYE 2023 median of MSOA mean equivalised after-housing-cost incomes in England and Wales. The comparison is strictly greater than the benchmark. Fitted LSOA means give 72/182 (39.6%); parent-MSOA means give 67/182 (36.8%). LSOAs receive equal weight. This is area-level income context, not household prevalence, a poverty threshold or a national ranking of LSOAs.

`income_benchmark_lsoa.csv` contains the joined area identities, fitted and parent incomes, benchmark and flags. `income_benchmark_by_city.csv` provides the six city counts and pooled total. `income_benchmark_sensitivity.csv` covers alternative benchmarks, the parent-MSOA definition and six leave-one-city-out comparisons. The exact source, definitions, input/output hashes and original 14-check QA are recorded in [metadata/income_benchmark_manifest.json](../metadata/income_benchmark_manifest.json) and [reference/qa/income_benchmark_qa.csv](../reference/qa/income_benchmark_qa.csv).
