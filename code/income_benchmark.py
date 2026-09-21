"""Recompute the published income benchmark using public aggregate inputs."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def verify_income_benchmark(registry, local, check):
    data = {k: pd.read_csv(local(v)) for k, v in registry["income_benchmark"].items()}
    reference = {k: pd.read_csv(local(v)) for k, v in registry["income_benchmark_reference"].items()}
    diagnostics = data["canonical_lsoa_diagnostics"]
    hidden = diagnostics.loc[diagnostics.hidden_fuel_price_exposure_broad.eq(True)]
    published = reference["income_benchmark_lsoa"].set_index("lsoa21cd")
    check("income benchmark reference membership",
          published.index.is_unique and len(published) == 182
          and set(published.index) == set(hidden.lsoa21cd))
    profiles = data["figure5_lsoa_city_mechanisms"].set_index("lsoa21cd").loc[published.index]
    calibration = data["table_income_msoa_mean_calibration"].set_index("msoa21cd")
    parent = profiles.msoa21cd.map(calibration.official_fye2023_msoa_ahc_mean_gbp)
    check("income benchmark geography",
          published.msoa21cd.eq(profiles.msoa21cd).all()
          and published.ladnm.eq(profiles.ladnm).all())
    check("income benchmark public income inputs",
          np.array_equal(published.fitted_lsoa_mean_equivalised_ahc_income_fye2023_gbp, profiles.average_income)
          and np.array_equal(published.parent_msoa_mean_equivalised_ahc_income_fye2023_gbp, parent))
    threshold = 34500
    fitted_flags = profiles.average_income.gt(threshold)
    parent_flags = parent.gt(threshold)
    check("income benchmark strict threshold flags",
          published.ons_median_msoa_mean_equivalised_ahc_income_fye2023_gbp.eq(threshold).all()
          and published.fitted_lsoa_mean_strictly_above_benchmark.eq(fitted_flags).all()
          and published.parent_msoa_mean_strictly_above_benchmark.eq(parent_flags).all())
    check("income benchmark headline counts",
          int(fitted_flags.sum()) == 72 and int(parent_flags.sum()) == 67,
          f"fitted {int(fitted_flags.sum())}/182; parent {int(parent_flags.sum())}/182")
    city_ok = True
    for row in reference["income_benchmark_by_city"].itertuples():
        mask = profiles.ladnm.eq(row.ladnm) if row.ladnm != "All six areas" else profiles.ladnm.notna()
        denominator, numerator = int(mask.sum()), int(fitted_flags[mask].sum())
        city_ok &= (denominator == row.hidden_lsoa_count and numerator == row.above_benchmark_lsoa_count
                    and abs(100 * numerator / denominator - row.above_benchmark_share_percent) <= 0.05000001)
    check("income benchmark city counts", city_ok)
    sensitivity_ok = True
    for row in reference["income_benchmark_sensitivity"].itertuples():
        values = parent if row.income_measure.startswith("parent_") else profiles.average_income
        mask = profiles.ladnm.ne(row.excluded_city) if pd.notna(row.excluded_city) else profiles.ladnm.notna()
        denominator, numerator = int(mask.sum()), int(values[mask].gt(row.benchmark_gbp).sum())
        sensitivity_ok &= (denominator == row.denominator_lsoa_count and numerator == row.numerator_lsoa_count
                           and abs(100 * numerator / denominator - row.share_percent) <= 0.05000001)
    check("income benchmark sensitivities", sensitivity_ok)


def reproduce_income_benchmark(registry, root, out):
    """Run the unchanged author generator on a disposable local input view."""
    import generate_paper1_income_benchmark as benchmark

    si = out / "paper1/supplementary"
    data = si / "source_data"
    data.mkdir(parents=True, exist_ok=True)
    (si / "sections/tables").mkdir(parents=True, exist_ok=True)
    for name, relative in registry["income_benchmark"].items():
        shutil.copyfile(root / relative, data / (name + ".csv"))
    original_globals = benchmark.ROOT, benchmark.SI, benchmark.DATA
    benchmark.ROOT, benchmark.SI, benchmark.DATA = out, si, data
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            benchmark.main()
    finally:
        benchmark.ROOT, benchmark.SI, benchmark.DATA = original_globals
    (out / "income_benchmark_reproduction.txt").write_text(log.getvalue(), encoding="utf-8")
    expected = json.loads((root / "metadata/income_benchmark_manifest.json").read_text(encoding="utf-8-sig"))
    for relative, digest in expected["output_sha256"].items():
        actual = hashlib.sha256((out / relative).read_bytes()).hexdigest()
        if actual != digest:
            reference_table = root / "reference/tables" / Path(relative).name
            text_matches = (Path(relative).suffix == ".tex" and reference_table.is_file()
                            and (out / relative).read_text(encoding="utf-8-sig")
                            == reference_table.read_text(encoding="utf-8-sig"))
            if not text_matches:
                raise AssertionError(f"Income benchmark publication mismatch: {relative}")
    checks = pd.read_csv(si / "income_benchmark_qa.csv")
    if len(checks) != 14 or not checks.status.eq("PASS").all():
        raise AssertionError("Income benchmark QA failed")
    print(log.getvalue().strip(), flush=True)
    return {"status": "PASS", "checks": len(checks), "above_benchmark": 72,
            "reference_hidden": 182, "parent_msoa_above_benchmark": 67,
            "verified_outputs": list(expected["output_sha256"])}
