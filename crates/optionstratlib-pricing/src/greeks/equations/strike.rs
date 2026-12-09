//! Strike derivatives and the cash terms of European option elasticity.

use super::{BlackScholesKernels, signed_quantity};
use crate::error::greeks::GreeksError;
use crate::kernels::discount_factor;
use optionstratlib_core::model::decimal::{d_div, d_mul, d_sub, decimal_to_f64, f64_to_decimal};
use optionstratlib_core::model::types::OptionStyle;
use optionstratlib_core::model::{Options, Positive};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use statrs::function::erf::erfc;
use std::cmp::Ordering;

// Beyond five standard deviations, keep normal tails in f64 until the
// monetary or position-size factors have been applied.
const TAIL: Decimal = dec!(5);
const NARROW_INTERVAL: Decimal = dec!(0.00001);
// At 28 fractional places, smaller intermediates carry fewer than the
// approximately 16 significant digits available in f64.
const DECIMAL_PRECISION_FLOOR: Decimal = dec!(1e-12);

fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

fn normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() * 0.398_942_280_401_432_7 // scan-banned: allow -- finite f64 Gaussian exponent is nonpositive
}

/// The derivative with respect to strike of the signed position value.
pub(super) fn dual_delta_with(
    option: &Options,
    k: &BlackScholesKernels,
) -> Result<Decimal, GreeksError> {
    let units = signed_quantity(option)?;
    let (z, units) = match option.option_style {
        OptionStyle::Call => (k.d2()?, -units),
        OptionStyle::Put => (-k.d2()?, units),
    };
    let discount = k.exp_minus_rt()?;
    if z.abs() > TAIL {
        let small_tail = normal_cdf(-decimal_to_f64(z.abs())?);
        let tail = f64_to_decimal(decimal_to_f64(units)? * decimal_to_f64(discount)? * small_tail)?;
        if z < Decimal::ZERO {
            return Ok(tail);
        }
        let whole = d_mul(units, discount, "greeks::dual_delta::discounted_size")?;
        return Ok(d_sub(whole, tail, "greeks::dual_delta::complement")?);
    }
    let probability = match option.option_style {
        OptionStyle::Call => k.big_n_d2()?,
        OptionStyle::Put => k.big_n_neg_d2()?,
    };
    if let Some(discounted_units) = units.checked_mul(discount) {
        return Ok(d_mul(
            discounted_units,
            probability,
            "greeks::dual_delta::size",
        )?);
    }
    Ok(f64_to_decimal(
        decimal_to_f64(units)? * decimal_to_f64(discount)? * decimal_to_f64(probability)?,
    )?)
}

/// Strike curvature is identical for a long call and a long put.
pub(super) fn dual_gamma_with(
    option: &Options,
    k: &BlackScholesKernels,
) -> Result<Decimal, GreeksError> {
    let discount = k.exp_minus_rt()?;
    let units = signed_quantity(option)?;
    let total_vol = d_mul(
        k.sigma.to_dec(),
        k.sqrt_t().to_dec(),
        "greeks::dual_gamma::vol_time",
    )?;
    let d2 = k.d2()?;
    let strike = option.strike_price.to_dec();
    let density = if d2.abs() > TAIL {
        normal_pdf(decimal_to_f64(d2)?)
    } else {
        let pdf = k.n_d2()?;
        // Size the density before dividing it down to a sub-Decimal unit
        // gamma. Widen an intermediate if it overflows or loses precision.
        let scale = strike
            .checked_mul(total_vol)
            .filter(|width| *width >= DECIMAL_PRECISION_FLOOR)
            .and_then(|width| units.checked_div(width))
            .filter(|ratio| ratio.abs() >= DECIMAL_PRECISION_FLOOR)
            .and_then(|ratio| ratio.checked_mul(discount));
        if let Some(scale) = scale {
            return Ok(d_mul(scale, pdf, "greeks::dual_gamma::position")?);
        }
        decimal_to_f64(pdf)?
    };
    let scaled = decimal_to_f64(units)? * decimal_to_f64(discount)? * density
        / decimal_to_f64(total_vol)?
        / decimal_to_f64(strike)?;
    Ok(f64_to_decimal(scaled)?)
}

/// Cash delta `S ∂V/∂S` and the model value, both signed and sized once.
pub(super) fn elasticity_terms_with(
    option: &Options,
    k: &BlackScholesKernels,
    units: Decimal,
) -> Result<(Decimal, Decimal), GreeksError> {
    match cash_terms(option, k)? {
        CashTerms::Decimal(cash_delta, value) => Ok((
            d_mul(units, cash_delta, "greeks::elasticity::cash_delta")?,
            d_mul(units, value, "greeks::elasticity::value")?,
        )),
        CashTerms::Tail(cash_delta, value) => {
            let units = decimal_to_f64(units)?;
            Ok((
                f64_to_decimal(units * cash_delta)?,
                f64_to_decimal(units * value)?,
            ))
        }
    }
}

/// A single leg's size cancels. Divide before a small premium can round to
/// zero in Decimal. A premium that is zero even in the working precision
/// leaves elasticity undefined.
pub(super) fn unit_lambda_with(
    option: &Options,
    k: &BlackScholesKernels,
) -> Result<Option<Decimal>, GreeksError> {
    match cash_terms(option, k)? {
        CashTerms::Decimal(_, value) if value.is_zero() => Ok(None),
        CashTerms::Decimal(cash_delta, value) => Ok(Some(d_div(
            cash_delta,
            value,
            "greeks::elasticity::unit_ratio",
        )?)),
        CashTerms::Tail(_, 0.0) => Ok(None),
        CashTerms::Tail(cash_delta, value) => Ok(Some(f64_to_decimal(cash_delta / value)?)),
    }
}

enum CashTerms {
    Decimal(Decimal, Decimal),
    Tail(f64, f64),
}

fn cash_terms(option: &Options, k: &BlackScholesKernels) -> Result<CashTerms, GreeksError> {
    let spot = d_mul(
        option.underlying_price.to_dec(),
        k.exp_minus_qt()?,
        "greeks::elasticity::spot_pv",
    )?;
    let strike = d_mul(
        option.strike_price.to_dec(),
        k.exp_minus_rt()?,
        "greeks::elasticity::strike_pv",
    )?;
    let (d1, d2) = match option.option_style {
        OptionStyle::Call => (k.d1(), k.d2()?),
        OptionStyle::Put => (-k.d1(), -k.d2()?),
    };
    let total_vol = d_mul(
        k.sigma.to_dec(),
        k.sqrt_t().to_dec(),
        "greeks::elasticity::vol_time",
    )?;

    // For a very narrow normal interval, the two CDFs can round to the same
    // f64 even when the option has a representable price. Deep in the tail,
    // the CDFs themselves can fall below Decimal's scale before weighting.
    // For a deep ITM option both cached CDFs round to one. The ordinary
    // Decimal subtraction below then preserves every digit of the intrinsic.
    let narrow =
        total_vol < NARROW_INTERVAL && d1 < dec!(9) && !spot.is_zero() && !strike.is_zero();
    if narrow || (d1 < -TAIL && d2 < -TAIL) || spot.min(strike) < DECIMAL_PRECISION_FLOOR {
        return tail_cash_terms(spot, strike, option.option_style, d1, d2, total_vol);
    }

    let (spot_probability, strike_probability) = match option.option_style {
        OptionStyle::Call => (k.big_n_d1()?, k.big_n_d2()?),
        OptionStyle::Put => (k.big_n_neg_d1()?, k.big_n_neg_d2()?),
    };
    let spot_leg = d_mul(spot, spot_probability, "greeks::elasticity::spot_leg")?;
    let strike_leg = d_mul(strike, strike_probability, "greeks::elasticity::strike_leg")?;
    let difference = d_sub(spot_leg, strike_leg, "greeks::elasticity::difference")?;
    Ok(match option.option_style {
        OptionStyle::Call => CashTerms::Decimal(spot_leg, difference),
        OptionStyle::Put => CashTerms::Decimal(-spot_leg, -difference),
    })
}

/// Evaluate small monetary amounts before rounding them to `Decimal`.
fn tail_cash_terms(
    spot: Decimal,
    strike: Decimal,
    style: OptionStyle,
    d1: Decimal,
    d2: Decimal,
    total_vol: Decimal,
) -> Result<CashTerms, GreeksError> {
    let spot_pv = decimal_to_f64(spot)?;
    let strike_pv = decimal_to_f64(strike)?;
    let v = decimal_to_f64(total_vol)?;
    let d1 = decimal_to_f64(d1)?;
    let d2 = decimal_to_f64(d2)?;
    let sign = if style == OptionStyle::Call {
        1.0
    } else {
        -1.0
    };
    let (spot_leg, difference) = if total_vol < NARROW_INTERVAL && spot_pv > 0.0 && strike_pv > 0.0
    {
        // The cached d1 retains near-unity moneyness for a narrow interval.
        // exp_m1 recovers the forward gap even if the two PVs round equal.
        let midpoint = sign * d1 - 0.5 * v;
        let log_moneyness = midpoint * v;
        let gap = if log_moneyness >= 0.0 {
            -spot_pv * (-log_moneyness).exp_m1()
        } else {
            strike_pv * log_moneyness.exp_m1()
        };
        // Φ(d1)−Φ(d2) is the integral of the density across an interval of
        // width v. Its midpoint expansion includes the second derivative.
        let density = normal_pdf(midpoint);
        let interval = v * density * (1.0 + (midpoint * midpoint - 1.0) * v * v / 24.0);
        (
            spot_pv * normal_cdf(d1),
            gap * normal_cdf(d2) + sign * spot_pv * interval,
        )
    } else {
        let spot_leg = spot_pv * normal_cdf(d1);
        (spot_leg, spot_leg - strike_pv * normal_cdf(d2))
    };
    Ok(CashTerms::Tail(sign * spot_leg, sign * difference))
}

/// European payoff and one-sided slopes in the deterministic forward limit.
pub(super) struct Deterministic {
    spot_pv: Decimal,
    exercise_gap: Decimal,
    discount_q: Decimal,
    discount_r: Decimal,
    units: Decimal,
    slope: Decimal,
}

impl Deterministic {
    pub(super) fn new(option: &Options, t: Positive) -> Result<Self, GreeksError> {
        let t = t.to_dec();
        let discount_q = discount_factor(
            option.dividend_yield.to_dec(),
            t,
            "greeks::deterministic::qt",
            "greeks::deterministic::discount_q",
        )?;
        let discount_r = discount_factor(
            option.risk_free_rate,
            t,
            "greeks::deterministic::rt",
            "greeks::deterministic::discount_r",
        )?;
        let spot_pv = d_mul(
            option.underlying_price.to_dec(),
            discount_q,
            "greeks::deterministic::spot_pv",
        )?;
        let strike_pv = d_mul(
            option.strike_price.to_dec(),
            discount_r,
            "greeks::deterministic::strike_pv",
        )?;
        let (exercise_gap, direction) = match option.option_style {
            OptionStyle::Call => (
                d_sub(spot_pv, strike_pv, "greeks::deterministic::call_gap")?,
                Decimal::ONE,
            ),
            OptionStyle::Put => (
                d_sub(strike_pv, spot_pv, "greeks::deterministic::put_gap")?,
                -Decimal::ONE,
            ),
        };
        let slope = match exercise_gap.cmp(&Decimal::ZERO) {
            Ordering::Greater => direction,
            Ordering::Equal => d_div(direction, Decimal::TWO, "greeks::deterministic::midpoint")?,
            Ordering::Less => Decimal::ZERO,
        };
        Ok(Self {
            spot_pv,
            exercise_gap,
            discount_q,
            discount_r,
            units: signed_quantity(option)?,
            slope,
        })
    }

    pub(super) fn has_kink(&self) -> bool {
        !self.units.is_zero() && self.exercise_gap.is_zero()
    }

    fn weighted_slope(&self, leg: Decimal, units: Decimal) -> Result<Decimal, GreeksError> {
        let per_unit = d_mul(self.slope, leg, "greeks::deterministic::slope")?;
        Ok(d_mul(units, per_unit, "greeks::deterministic::size")?)
    }

    pub(super) fn spot_delta(&self) -> Result<Decimal, GreeksError> {
        self.weighted_slope(self.discount_q, self.units)
    }

    pub(super) fn elasticity_terms(
        &self,
        units: Decimal,
    ) -> Result<(Decimal, Decimal), GreeksError> {
        let value = d_mul(
            units,
            self.exercise_gap.max(Decimal::ZERO),
            "greeks::deterministic::value",
        )?;
        Ok((self.weighted_slope(self.spot_pv, units)?, value))
    }

    pub(super) fn dual_delta(&self) -> Result<Decimal, GreeksError> {
        self.weighted_slope(-self.discount_r, self.units)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use optionstratlib_core::assert_decimal_eq;

    fn vanilla(spot: Decimal, strike: Decimal, vol: Decimal) -> Result<Options, GreeksError> {
        Ok(Options {
            underlying_price: Positive::new_decimal(spot)?,
            strike_price: Positive::new_decimal(strike)?,
            implied_volatility: Positive::new_decimal(vol)?,
            quantity: Positive::ONE,
            ..Options::default()
        })
    }

    // References from 100-digit Black prices and normal CDFs at T=1, r=q=0.
    #[test]
    fn narrow_volatility_retains_atm_and_nearby_time_value() -> Result<(), GreeksError> {
        for (strike, expected_cash, expected_value) in [
            (dec!(100), dec!(50), dec!(3.989422804e-19)),
            (
                dec!(100.000000000000000001),
                dec!(15.8655253931457),
                dec!(8.33154706e-20),
            ),
        ] {
            let option = vanilla(dec!(100), strike, dec!(1e-20))?;
            let k = BlackScholesKernels::new(&option, Positive::ONE)?;
            let (cash, value) = elasticity_terms_with(&option, &k, Decimal::ONE)?;
            assert_decimal_eq!(cash, expected_cash, dec!(2e-8));
            assert_decimal_eq!(value, expected_value, dec!(2e-28));
        }
        Ok(())
    }

    #[test]
    fn scaled_tail_retains_cash_terms_and_unit_elasticity() -> Result<(), GreeksError> {
        let option = vanilla(dec!(1e12), dec!(1e13), dec!(0.2))?;
        let k = BlackScholesKernels::new(&option, Positive::ONE)?;
        // Φ(d1) ≈ 1.80e-30 is below Decimal's scale, while both cash terms fit.
        let (cash, value) = elasticity_terms_with(&option, &k, Decimal::ONE)?;
        assert_decimal_eq!(cash, dec!(1.80200277e-18), dec!(2e-28));
        assert_decimal_eq!(value, dec!(3.05867011e-20), dec!(2e-28));
        let small = vanilla(dec!(10), dec!(100), dec!(0.2))?;
        let small_k = BlackScholesKernels::new(&small, Positive::ONE)?;
        // The same moneyness at this scale has a unit premium below 1e-28.
        let lambda = unit_lambda_with(&small, &small_k)?.expect("positive tail premium");
        assert_decimal_eq!(lambda, dec!(58.914583909882), dec!(1e-6));
        Ok(())
    }

    #[test]
    fn position_size_preserves_strike_derivatives_in_the_tail() -> Result<(), GreeksError> {
        let mut call = vanilla(dec!(10), dec!(100), dec!(0.2))?;
        call.quantity = Positive::new_decimal(dec!(1e9))?;
        let k = BlackScholesKernels::new(&call, Positive::ONE)?;
        assert_decimal_eq!(
            dual_delta_with(&call, &k)?,
            dec!(-1.771416e-22),
            dec!(1e-28)
        );
        assert_decimal_eq!(dual_gamma_with(&call, &k)?, dec!(1.036084e-22), dec!(1e-28));
        let put = Options {
            option_style: OptionStyle::Put,
            ..call
        };
        let put_delta = dual_delta_with(&put, &k)?;
        assert_eq!(put_delta, dec!(1e9)); // the complement lies below the precision of 1e9
        Ok(())
    }

    #[test]
    fn large_strike_and_size_cancel_before_quantizing_gamma() -> Result<(), GreeksError> {
        let mut call = vanilla(dec!(1e28), dec!(1e28), dec!(0.5))?;
        call.quantity = Positive::new_decimal(dec!(1e28))?;
        let k = BlackScholesKernels::new(&call, Positive::ONE)?;
        // Position dual gamma is 2φ(0.25), despite a unit gamma below 1e-28.
        assert_decimal_eq!(
            dual_gamma_with(&call, &k)?,
            dec!(0.7733362336056984),
            dec!(1e-14)
        );
        Ok(())
    }
}
