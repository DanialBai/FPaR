from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from mqd_fit_independent import (
    PROBABILITIES,
    distribution_cdf,
    distribution_mean,
    fit_distribution,
    mqd_objective,
    quantile_and_density,
    encode_parameters,
)


PARAMETERS = {
    "gb2": {"a": 3.1, "b": 24.0, "p": 1.4, "q": 1.7},
    "dagum": {"a": 3.2, "b": 23.0, "p": 1.3, "q": 1.0},
    "singh_maddala": {"a": 2.8, "b": 22.0, "p": 1.0, "q": 1.6},
    "lognormal": {"mu": math.log(24.0), "sigma": 0.55},
}


@pytest.mark.parametrize("family", list(PARAMETERS))
def test_cdf_ppf_round_trip(family: str) -> None:
    quantiles, _ = quantile_and_density(family, PROBABILITIES, PARAMETERS[family])
    recovered = distribution_cdf(family, quantiles, PARAMETERS[family])
    np.testing.assert_allclose(recovered, PROBABILITIES, rtol=0.0, atol=2.0e-11)


@pytest.mark.parametrize("family", list(PARAMETERS))
def test_density_quantile_matches_inverse_derivative(family: str) -> None:
    u = np.array([0.2, 0.5, 0.8])
    _, density = quantile_and_density(family, u, PARAMETERS[family])
    step = 1.0e-6
    upper, _ = quantile_and_density(family, u + step, PARAMETERS[family])
    lower, _ = quantile_and_density(family, u - step, PARAMETERS[family])
    numerical_density = 1.0 / ((upper - lower) / (2.0 * step))
    np.testing.assert_allclose(density, numerical_density, rtol=2.0e-5, atol=1.0e-10)


@pytest.mark.parametrize("family", list(PARAMETERS))
def test_closed_form_mean_matches_integrated_quantile(family: str) -> None:
    expected = distribution_mean(family, PARAMETERS[family])

    def integrand(probability: float) -> float:
        value, _ = quantile_and_density(
            family, np.array([probability]), PARAMETERS[family]
        )
        return float(value[0])

    numerical, _ = quad(integrand, 1.0e-8, 1.0 - 1.0e-8, epsabs=1.0e-7, limit=300)
    assert numerical == pytest.approx(expected, rel=2.0e-4)


@pytest.mark.parametrize("family", list(PARAMETERS))
def test_mqd_objective_is_zero_at_generating_parameters(family: str) -> None:
    quantiles, _ = quantile_and_density(family, PROBABILITIES, PARAMETERS[family])
    encoded = encode_parameters(family, PARAMETERS[family])
    assert mqd_objective(encoded, family, quantiles) < 1.0e-20


@pytest.mark.parametrize("family", ["gb2", "dagum", "singh_maddala", "lognormal"])
def test_fit_recovers_synthetic_deciles(family: str) -> None:
    quantiles, _ = quantile_and_density(family, PROBABILITIES, PARAMETERS[family])
    result = fit_distribution(family, quantiles * 1000.0)
    assert result["fit_usable"]
    assert result["lsoa_mape_pct"] < 0.02
