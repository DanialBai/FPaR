# Six-area MQD income and risk rebuild design

## Estimand boundary

The income layer uses the nine published 2018 administrative quantiles to
identify each LSOA distribution's relative position and shape. A common scale
factor within each MSOA aligns the household-weighted LSOA means to the
official FYE 2023 after-housing-cost mean. The distribution is not interpreted
as a 2023 re-observation of LSOA inequality.

## Distribution contract

- Central family: finite-variance Dagum fitted by two-step feasible minimum
  quantile distance.
- Source geography: 2011 LSOA; target geography: 2021 LSOA using the official
  ONS exact-fit lookup.
- Unchanged and split targets use one Dagum component. The twelve merged
  targets retain the exact household-and-coverage-weighted two-component
  mixture; fitted quantiles are never averaged.
- Every active component stores its weight and `a`, `b`, `p` parameters.
  `a > 2` is a finite-variance condition. No pseudo-lognormal `mu` or `sigma`
  is published.
- The mean, upper and lower MSOA anchors rescale `b` only, so location changes
  while relative shape and component weights remain fixed.

## Risk mathematics

Every burden probability evaluates the explicit income CDF. Burden, gap and
signed-uplift quantiles invert the same CDF deterministically. For a merged
LSOA, `F_Y(y)` is the weighted sum of its component Dagum CDFs. Property-level
cost paths, eligibility, price scenarios, aggregation rules and diagnostic
interpretation are otherwise unchanged from the accepted WP4 contract.

## Publication gate

The old v1 runs remain immutable. New v2 income and risk candidates must pass
production QA, a separately implemented full-tree reconstruction, and all
relevant regression tests before any canonical pointer can be created. All
downstream candidates must identify the exact v2 upstream run and manifest.
