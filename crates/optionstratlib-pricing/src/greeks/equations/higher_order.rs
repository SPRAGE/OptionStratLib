//! Higher-order sensitivities of a live European Black–Scholes position.

use super::{BlackScholesKernels, gamma_with, signed_quantity, vega_with};
use crate::error::greeks::GreeksError;
use optionstratlib_core::constants::DAYS_IN_A_YEAR;
use optionstratlib_core::model::Options;
use optionstratlib_core::model::decimal::{d_add, d_div, d_mul, d_sub};
use optionstratlib_core::model::types::OptionStyle;
use rust_decimal::Decimal;

/// Spot derivative of gamma: −Γ (1 + d₁ / (σ√τ)) / S.
pub(super) fn speed_with(
    option: &Options,
    k: &BlackScholesKernels,
) -> Result<Decimal, GreeksError> {
    let gamma = gamma_with(option, k)?;
    if gamma.is_zero() {
        return Ok(Decimal::ZERO);
    }
    let vol_time = d_mul(
        k.sigma.to_dec(),
        k.sqrt_t().to_dec(),
        "greeks::speed::vol_time",
    )?;
    let ratio = d_div(k.d1(), vol_time, "greeks::speed::d1_over_vol_time")?;
    let factor = d_add(Decimal::ONE, ratio, "greeks::speed::factor")?;
    let numerator = d_mul(-gamma, factor, "greeks::speed::numerator")?;
    Ok(d_div(
        numerator,
        option.underlying_price.to_dec(),
        "greeks::speed",
    )?)
}

/// Volatility derivative of gamma: Γ (d₁d₂ − 1) / σ for decimal volatility.
pub(super) fn zomma_with(
    option: &Options,
    k: &BlackScholesKernels,
) -> Result<Decimal, GreeksError> {
    let gamma = gamma_with(option, k)?;
    if gamma.is_zero() {
        return Ok(Decimal::ZERO);
    }
    let product = d_mul(k.d1(), k.d2()?, "greeks::zomma::d1_d2")?;
    let factor = d_sub(product, Decimal::ONE, "greeks::zomma::factor")?;
    let numerator = d_mul(gamma, factor, "greeks::zomma::numerator")?;
    Ok(d_div(numerator, k.sigma.to_dec(), "greeks::zomma")?)
}

/// Volatility derivative of vomma, using the position's vega per volatility point.
pub(super) fn ultima_with(
    option: &Options,
    k: &BlackScholesKernels,
) -> Result<Decimal, GreeksError> {
    let vega = vega_with(option, k)?;
    if vega.is_zero() {
        return Ok(Decimal::ZERO);
    }
    let sigma = k.sigma.to_dec();
    let d1 = k.d1();
    let d2 = k.d2()?;
    // −vega [d₁² + d₂² + d₁d₂(1 − d₁d₂)] / σ². Scaling each d first
    // avoids a rounded-zero σ². Apply vega before squaring large ratios.
    let d1_over_sigma = d_div(d1, sigma, "greeks::ultima::d1_over_sigma")?;
    let d2_over_sigma = d_div(d2, sigma, "greeks::ultima::d2_over_sigma")?;
    let product = d_mul(d1, d2, "greeks::ultima::d1_d2")?;
    let cross_factor = d_sub(Decimal::ONE, product, "greeks::ultima::cross_factor")?;
    let weighted_d1 = d_mul(vega, d1_over_sigma, "greeks::ultima::vega_d1_over_sigma")?;
    let weighted_d2 = d_mul(vega, d2_over_sigma, "greeks::ultima::vega_d2_over_sigma")?;
    let mixed = d_mul(weighted_d1, d2_over_sigma, "greeks::ultima::scaled_d1_d2")?;
    let cross = d_mul(mixed, cross_factor, "greeks::ultima::cross_term")?;
    let d1_term = d_mul(
        weighted_d1,
        d1_over_sigma,
        "greeks::ultima::scaled_d1_squared",
    )?;
    let d2_term = d_mul(
        weighted_d2,
        d2_over_sigma,
        "greeks::ultima::scaled_d2_squared",
    )?;
    let squares = d_add(d1_term, d2_term, "greeks::ultima::squares")?;
    Ok(-d_add(squares, cross, "greeks::ultima")?)
}

/// Volatility derivative of rho per rate point: −vega √τ d₁ / σ.
pub(super) fn vera_with(option: &Options, k: &BlackScholesKernels) -> Result<Decimal, GreeksError> {
    let vega = vega_with(option, k)?;
    if vega.is_zero() {
        return Ok(Decimal::ZERO);
    }
    let ratio = d_div(k.d1(), k.sigma.to_dec(), "greeks::vera::d1_over_sigma")?;
    let scaled = d_mul(-vega, ratio, "greeks::vera::vega_d1_over_sigma")?;
    Ok(d_mul(scaled, k.sqrt_t().to_dec(), "greeks::vera")?)
}

/// Second time derivative of delta, per calendar day squared.
pub(super) fn parmicharma_with(
    option: &Options,
    k: &BlackScholesKernels,
) -> Result<Decimal, GreeksError> {
    let days_per_year = DAYS_IN_A_YEAR.to_dec();
    let size = d_mul(
        signed_quantity(option)?,
        k.exp_minus_qt()?,
        "greeks::parmicharma::discounted_size",
    )?;
    let daily_q = d_div(k.q, days_per_year, "greeks::parmicharma::daily_yield")?;
    // The q²Δ term survives in the money when the normal density vanishes.
    let dividend_term = if daily_q.is_zero() {
        Decimal::ZERO
    } else {
        let signed_cdf = match option.option_style {
            OptionStyle::Call => k.big_n_d1()?,
            OptionStyle::Put => -k.big_n_neg_d1()?,
        };
        let delta = d_mul(size, signed_cdf, "greeks::parmicharma::delta")?;
        let first = d_mul(delta, daily_q, "greeks::parmicharma::delta_yield")?;
        d_mul(first, daily_q, "greeks::parmicharma::dividend_term")?
    };
    let density = d_mul(size, k.n_d1()?, "greeks::parmicharma::weighted_density")?;
    if density.is_zero() {
        return Ok(dividend_term);
    }

    // u = τ ∂τd₁ = (r−q)√τ/σ − d₂/2, so τ² ∂²τd₁ = d₁/4 − u.
    // Twice differentiating e^(−qτ) Φ(d₁) gives the common density term
    // [d₁/4 − u(1 + 2qτ + d₁u)] / τ² for calls and puts.
    let t = k.t().to_dec();
    let carry = d_sub(k.r, k.q, "greeks::parmicharma::carry")?;
    let carry_time = d_mul(
        carry,
        k.sqrt_t().to_dec(),
        "greeks::parmicharma::carry_time",
    )?;
    let scaled_carry = d_div(
        carry_time,
        k.sigma.to_dec(),
        "greeks::parmicharma::scaled_carry",
    )?;
    let half_d2 = d_div(k.d2()?, Decimal::TWO, "greeks::parmicharma::half_d2")?;
    let u = d_sub(
        scaled_carry,
        half_d2,
        "greeks::parmicharma::scaled_d1_slope",
    )?;
    let q_tau = d_mul(k.q, t, "greeks::parmicharma::yield_time")?;
    let two_q_tau = d_mul(Decimal::TWO, q_tau, "greeks::parmicharma::two_yield_time")?;
    let drift = d_add(Decimal::ONE, two_q_tau, "greeks::parmicharma::drift")?;
    let d1_u = d_mul(k.d1(), u, "greeks::parmicharma::d1_slope")?;
    let factor = d_add(drift, d1_u, "greeks::parmicharma::factor")?;
    let slope_term = d_mul(u, factor, "greeks::parmicharma::slope_term")?;
    let quarter_d1 = d_div(k.d1(), Decimal::from(4), "greeks::parmicharma::quarter_d1")?;
    let curvature = d_sub(quarter_d1, slope_term, "greeks::parmicharma::curvature")?;
    let numerator = d_mul(
        density,
        curvature,
        "greeks::parmicharma::weighted_curvature",
    )?;
    let days = d_mul(t, days_per_year, "greeks::parmicharma::days")?;
    let first = d_div(numerator, days, "greeks::parmicharma::per_day")?;
    let density_term = d_div(first, days, "greeks::parmicharma::per_day_squared")?;
    Ok(d_add(dividend_term, density_term, "greeks::parmicharma")?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use optionstratlib_core::model::{ExpirationDate, OptionType, Positive, Side};
    use rust_decimal_macros::dec;

    #[test]
    fn vega_vera_and_ultima_keep_the_weighted_density_in_the_tails() -> Result<(), GreeksError> {
        // Reference values from the analytic derivatives at 60-digit precision.
        // The first two contracts swap spot and strike; one normal density is
        // below Decimal's scale. In the third case the smaller PDF is nonzero
        // but has only four significant digits before multiplication by spot.
        for (spot, strike, expected_vega, expected_vera, expected_ultima) in [
            (
                dec!(1e27),
                dec!(0.1),
                dec!(0.00039484412177662648),
                dec!(-0.00038991008575074955),
                dec!(-0.00037227542542498477),
            ),
            (
                dec!(0.1),
                dec!(1e27),
                dec!(0.00039484412177662648),
                dec!(-0.00000493403602587693),
                dec!(-0.00037227542542498477),
            ),
            (
                dec!(1e23),
                dec!(0.1),
                dec!(0.00025536079327155089),
                dec!(-0.00023438556822090191),
                dec!(-0.00000564500969364472),
            ),
        ] {
            let option = Options::new(
                OptionType::European,
                Side::Long,
                "TEST".to_owned(),
                Positive::new_decimal(strike)?,
                ExpirationDate::Days(DAYS_IN_A_YEAR),
                Positive::new_decimal(dec!(11.5))?,
                Positive::ONE,
                Positive::new_decimal(spot)?,
                Decimal::ZERO,
                OptionStyle::Call,
                Positive::ZERO,
                None,
            );
            let k = BlackScholesKernels::new(&option, Positive::ONE)?;
            for (name, actual, expected) in [
                ("vega", vega_with(&option, &k)?, expected_vega),
                ("vera", vera_with(&option, &k)?, expected_vera),
                ("ultima", ultima_with(&option, &k)?, expected_ultima),
            ] {
                assert!(
                    (actual - expected).abs() < dec!(1e-16),
                    "{name} at spot {spot}, strike {strike}: {actual} vs {expected}"
                );
            }
        }
        Ok(())
    }
}
