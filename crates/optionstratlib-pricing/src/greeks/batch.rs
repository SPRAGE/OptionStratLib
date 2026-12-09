//! Portable SIMD batches for independent option positions.
//!
//! Each lane represents one contract. Inputs and results use the same types,
//! position sizes and Greek units as the individual pricing methods. SIMD
//! results are floating-point approximations. The final partial vector uses
//! the same kernel as a full one. Expired, zero-volatility, non-European and
//! numerically sensitive rows use the corresponding scalar calculation.

pub(super) mod kernel;

use super::equations::{alpha_from, signed_quantity};
use super::{EuropeanGreeks, Greek, GreekBatchPrecision, Greeks, delta, gamma};
use crate::error::greeks::GreeksError;
use optionstratlib_core::model::decimal::{decimal_to_f64, f64_to_decimal};
use optionstratlib_core::model::{OptionStyle, OptionType, Options};
use optionstratlib_core::utils::time::years_to_expiration;
use rust_decimal::Decimal;

/// Calculates the twelve standard Greeks for each position, in input order.
///
/// Each result carries the position's side, quantity and contract size.
/// Alpha follows the same gamma/theta and zero-theta conventions as
/// [`Greeks::greeks`]. An error belongs only to the position that produced it.
pub fn greeks_batch(
    options: &[Options],
    precision: GreekBatchPrecision,
) -> Vec<Result<Greek, GreeksError>> {
    dispatch(
        options,
        precision,
        kernel::f64x4,
        kernel::f32x8,
        UnitGreeks::finish,
        Greeks::greeks,
    )
}

/// Calculates the eight additional European sensitivities for each position.
///
/// Each row has the conventions and errors of [`Greeks::european_greeks`],
/// including undefined elasticity for a zero model value.
pub fn european_greeks_batch(
    options: &[Options],
    precision: GreekBatchPrecision,
) -> Vec<Result<EuropeanGreeks, GreeksError>> {
    dispatch(
        options,
        precision,
        kernel::european_f64x4,
        kernel::european_f32x8,
        UnitEuropean::finish,
        Greeks::european_greeks,
    )
}

/// Calculates just delta and gamma, in input order.
///
/// The two results for each position are independent. For example, a valid
/// expiry delta can be returned even when a full Greek snapshot is unavailable.
pub fn delta_gamma_batch(
    options: &[Options],
    precision: GreekBatchPrecision,
) -> Vec<(Result<Decimal, GreeksError>, Result<Decimal, GreeksError>)> {
    dispatch(
        options,
        precision,
        kernel::delta_gamma_f64x4,
        kernel::delta_gamma_f32x8,
        UnitDeltaGamma::finish,
        |option| (delta(option), gamma(option)),
    )
}

#[derive(Clone, Copy)]
pub(super) struct Inputs {
    pub(super) spot: f64,
    pub(super) strike: f64,
    pub(super) time: f64,
    pub(super) volatility: f64,
    pub(super) rate: f64,
    pub(super) dividend: f64,
    pub(super) call: bool,
}

impl Inputs {
    // Only used for empty lanes. A live ATM call keeps every denominator finite.
    pub(super) const PADDING: Self = Self {
        spot: 1.0,
        strike: 1.0,
        time: 1.0,
        volatility: 0.2,
        rate: 0.0,
        dividend: 0.0,
        call: true,
    };

    fn from_option(option: &Options, precision: GreekBatchPrecision) -> Option<(Self, Decimal)> {
        if !matches!(option.option_type, OptionType::European) {
            return None;
        }
        let t = years_to_expiration(&option.expiration_date).ok()?;
        let size = signed_quantity(option).ok()?;
        let inputs = Self {
            spot: decimal_to_f64(option.underlying_price.to_dec()).ok()?,
            strike: decimal_to_f64(option.strike_price.to_dec()).ok()?,
            time: decimal_to_f64(t.to_dec()).ok()?,
            volatility: decimal_to_f64(option.implied_volatility.to_dec()).ok()?,
            rate: decimal_to_f64(option.risk_free_rate).ok()?,
            dividend: decimal_to_f64(option.dividend_yield.to_dec()).ok()?,
            call: option.option_style == OptionStyle::Call,
        };
        inputs
            .regular(decimal_to_f64(size.abs()).ok()?, precision)
            .then_some((inputs, size))
    }

    pub(super) fn regular(self, size: f64, precision: GreekBatchPrecision) -> bool {
        // Outside these scales, the order in which Decimal weights a density,
        // discounts cash, or divides by a small width can change whether an
        // intermediate rounds to zero or overflows. Preserve those semantics
        // with the scalar implementation. The narrower float also needs a
        // wider minimum sigma*sqrt(T) to resolve nearby strikes.
        let cash = 1e-6..=1e8;
        let width_squared = self.volatility * self.volatility * self.time;
        let carry_time = (self.rate - self.dividend) * self.time;
        let min_width_squared = match precision {
            GreekBatchPrecision::F64x4 => 1e-10,
            GreekBatchPrecision::F32x8 => 1e-6,
        };
        cash.contains(&self.spot)
            && cash.contains(&self.strike)
            && (1e-8..=1e8).contains(&size.abs())
            && (1e-6..=100.0).contains(&self.time)
            && (1e-4..=10.0).contains(&self.volatility)
            && width_squared >= min_width_squared
            // A large log and offsetting carry can round to the same lane
            // value even if their true difference materially changes d1.
            && carry_time * carry_time <= 64.0 * width_squared
            && self.rate.abs().max(self.dividend.abs()) <= 2.0
            && self.rate.abs().max(self.dividend.abs()) * self.time <= 10.0
    }
}

// The scalar formulas use specialized complementary-probability and
// weighted-density calculations in the wings (including for strike Greeks).
fn central(d1: f64, d2: f64) -> bool {
    d1.abs() <= 5.0 && d2.abs() <= 5.0
}

// Keep position sizes in Decimal through scaling. A failed conversion or a
// checked arithmetic failure sends only this lane back to its scalar method,
// which owns the exact public error and its operation label.
fn weighted(unit: f64, size: Decimal) -> Option<Decimal> {
    f64_to_decimal(unit).ok()?.checked_mul(size)
}

#[derive(Clone, Copy)]
struct UnitGreeks {
    delta: f64,
    gamma: f64,
    theta: f64,
    vega: f64,
    rho: f64,
    rho_d: f64,
    vanna: f64,
    vomma: f64,
    veta: f64,
    charm: f64,
    color: f64,
    d1: f64,
    d2: f64,
}

impl UnitGreeks {
    fn finish(self, size: Decimal) -> Option<Result<Greek, GreeksError>> {
        if !central(self.d1, self.d2) {
            return None;
        }
        let gamma = weighted(self.gamma, size)?;
        let theta = weighted(self.theta, size)?;
        Some(Ok(Greek {
            delta: weighted(self.delta, size)?,
            gamma,
            theta,
            vega: weighted(self.vega, size)?,
            rho: weighted(self.rho, size)?,
            rho_d: weighted(self.rho_d, size)?,
            alpha: alpha_from(gamma, theta).ok()?,
            vanna: weighted(self.vanna, size)?,
            vomma: weighted(self.vomma, size)?,
            veta: weighted(self.veta, size)?,
            charm: weighted(self.charm, size)?,
            color: weighted(self.color, size)?,
        }))
    }
}

#[derive(Clone, Copy)]
struct UnitDeltaGamma {
    delta: f64,
    gamma: f64,
    d1: f64,
    d2: f64,
}

impl UnitDeltaGamma {
    fn finish(
        self,
        size: Decimal,
    ) -> Option<(Result<Decimal, GreeksError>, Result<Decimal, GreeksError>)> {
        if !central(self.d1, self.d2) {
            return None;
        }
        Some((
            Ok(weighted(self.delta, size)?),
            Ok(weighted(self.gamma, size)?),
        ))
    }
}

#[derive(Clone, Copy)]
struct UnitEuropean {
    lambda: f64,
    dual_delta: f64,
    dual_gamma: f64,
    speed: f64,
    zomma: f64,
    ultima: f64,
    vera: f64,
    parmicharma: f64,
    d1: f64,
    d2: f64,
}

impl UnitEuropean {
    fn finish(self, size: Decimal) -> Option<Result<EuropeanGreeks, GreeksError>> {
        if !central(self.d1, self.d2) {
            return None;
        }
        Some(Ok(EuropeanGreeks {
            // A single position's size cancels in S*delta/value.
            lambda: Some(f64_to_decimal(self.lambda).ok()?),
            dual_delta: weighted(self.dual_delta, size)?,
            dual_gamma: weighted(self.dual_gamma, size)?,
            speed: weighted(self.speed, size)?,
            zomma: weighted(self.zomma, size)?,
            ultima: weighted(self.ultima, size)?,
            vera: weighted(self.vera, size)?,
            parmicharma: weighted(self.parmicharma, size)?,
        }))
    }
}

fn dispatch<L, R>(
    options: &[Options],
    precision: GreekBatchPrecision,
    four: fn(&[Inputs; 4]) -> [L; 4],
    eight: fn(&[Inputs; 8]) -> [L; 8],
    finish: fn(L, Decimal) -> Option<R>,
    scalar: fn(&Options) -> R,
) -> Vec<R> {
    match precision {
        GreekBatchPrecision::F64x4 => run(options, precision, four, finish, scalar),
        GreekBatchPrecision::F32x8 => run(options, precision, eight, finish, scalar),
    }
}

fn run<const N: usize, L, R>(
    options: &[Options],
    precision: GreekBatchPrecision,
    kernel: fn(&[Inputs; N]) -> [L; N],
    finish: fn(L, Decimal) -> Option<R>,
    scalar: fn(&Options) -> R,
) -> Vec<R> {
    let mut results = Vec::with_capacity(options.len());
    for chunk in options.chunks(N) {
        let mut inputs = [Inputs::PADDING; N];
        let mut sizes = [None; N];
        for ((input, weight), option) in inputs.iter_mut().zip(&mut sizes).zip(chunk) {
            if let Some((row, size)) = Inputs::from_option(option, precision) {
                *input = row;
                *weight = Some(size);
            }
        }
        if sizes.iter().all(Option::is_none) {
            results.extend(chunk.iter().map(scalar));
            continue;
        }
        for ((option, size), lane) in chunk.iter().zip(sizes).zip(kernel(&inputs)) {
            results.push(
                size.and_then(|s| finish(lane, s))
                    .unwrap_or_else(|| scalar(option)),
            );
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use optionstratlib_core::model::utils::create_sample_option_simplest;
    use optionstratlib_core::model::{ExpirationDate, Positive, Side};
    use rust_decimal_macros::dec;

    #[test]
    fn a_regular_contract_uses_each_vector_kernel() {
        let mut call = create_sample_option_simplest(OptionStyle::Call, Side::Long);
        call.expiration_date = ExpirationDate::Days(Positive::new_decimal(dec!(365)).unwrap());
        call.strike_price = Positive::new_decimal(dec!(95)).unwrap();
        call.implied_volatility = Positive::new_decimal(dec!(0.3)).unwrap();
        for precision in [GreekBatchPrecision::F64x4, GreekBatchPrecision::F32x8] {
            let (input, size) = Inputs::from_option(&call, precision).unwrap();
            let (standard, european, pair) = match precision {
                GreekBatchPrecision::F64x4 => (
                    kernel::f64x4(&[input; 4])[0],
                    kernel::european_f64x4(&[input; 4])[0],
                    kernel::delta_gamma_f64x4(&[input; 4])[0],
                ),
                GreekBatchPrecision::F32x8 => (
                    kernel::f32x8(&[input; 8])[0],
                    kernel::european_f32x8(&[input; 8])[0],
                    kernel::delta_gamma_f32x8(&[input; 8])[0],
                ),
            };
            let packed = standard.finish(size).unwrap().unwrap();
            let option = std::slice::from_ref(&call);
            assert_eq!(
                greeks_batch(option, precision).pop().unwrap().unwrap(),
                packed
            );
            assert_eq!(
                european_greeks_batch(option, precision)
                    .pop()
                    .unwrap()
                    .unwrap(),
                european.finish(size).unwrap().unwrap()
            );
            let (delta, gamma) = pair.finish(size).unwrap();
            assert_eq!(
                (delta.unwrap(), gamma.unwrap()),
                (packed.delta, packed.gamma)
            );
            if precision == GreekBatchPrecision::F32x8 {
                assert_ne!(packed.delta, call.delta().unwrap());
            }
        }
    }
}
