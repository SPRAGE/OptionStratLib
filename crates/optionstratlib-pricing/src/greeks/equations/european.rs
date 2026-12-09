//! Strike, elasticity and higher-order Greeks of European vanilla options.

use super::higher_order::{parmicharma_with, speed_with, ultima_with, vera_with, zomma_with};
use super::strike::{
    Deterministic, dual_delta_with, dual_gamma_with, elasticity_terms_with, unit_lambda_with,
};
use super::{BlackScholesKernels, position_size, signed_quantity};
use crate::error::PricingError;
use crate::error::greeks::{GreeksError, MathErrorKind};
use optionstratlib_core::constants::DAYS_IN_A_YEAR;
use optionstratlib_core::model::decimal::{d_add, d_div, d_mul};
use optionstratlib_core::model::{OptionType, Options, Positive};
use optionstratlib_core::utils::time::years_to_expiration;
use rust_decimal::Decimal;
use serde::Serialize;

/// Additional European sensitivities returned by [`super::Greeks::european_greeks`].
///
/// All derivatives include side, quantity and contract size. Strike and
/// spot bumps are in price units, volatility is an annual decimal fraction,
/// and daily derivatives use 365 days per year. Elasticity uses the ratio of
/// signed exposures and is invariant under a common nonzero position multiplier.
///
/// At expiry, strike delta follows intrinsic value, with the mean of the
/// two slopes at the strike. Higher derivatives are reported as zero at expiry.
/// With time remaining and zero volatility, the discounted deterministic payoff
/// applies. Its kink has no ordinary curvature and produces an error for the
/// higher derivatives. A zero net model value, including a premium that rounds
/// to zero in the calculation, leaves elasticity undefined.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[non_exhaustive]
pub struct EuropeanGreeks {
    /// Percentage value change per percentage spot change, or `None` at zero net value.
    pub lambda: Option<Decimal>,
    /// Price derivative with respect to strike.
    pub dual_delta: Decimal,
    /// Second price derivative with respect to strike.
    pub dual_gamma: Decimal,
    /// Change in gamma per unit of spot.
    pub speed: Decimal,
    /// Change in gamma per unit of decimal volatility.
    pub zomma: Decimal,
    /// Change in the crate's vomma per unit of decimal volatility (raw third derivative / 100).
    pub ultima: Decimal,
    /// Change in rho per unit of decimal volatility, with rho quoted per one rate point.
    pub vera: Decimal,
    /// Change in daily charm per elapsed calendar day (second time derivative of delta / 365²).
    pub parmicharma: Decimal,
}

// Resolve even an absolute expiration only once per evaluation. The live
// branch can then share one set of kernels across all the requested Greeks.
fn evaluate<T>(
    option: &Options,
    live: impl FnOnce(&BlackScholesKernels) -> Result<T, GreeksError>,
    deterministic: impl FnOnce(&Deterministic, Positive) -> Result<T, GreeksError>,
) -> Result<T, GreeksError> {
    if !matches!(option.option_type, OptionType::European) {
        return Err(PricingError::unsupported_option_type(
            &option.option_type.to_string(),
            "European option Greeks",
        )
        .into());
    }
    let time = years_to_expiration(&option.expiration_date)?;
    if time == Positive::ZERO || option.implied_volatility == Positive::ZERO {
        deterministic(&Deterministic::new(option, time)?, time)
    } else {
        live(&BlackScholesKernels::new(option, time)?)
    }
}

fn flat_curvature(payoff: &Deterministic, time: Positive) -> Result<Decimal, GreeksError> {
    if time != Positive::ZERO && payoff.has_kink() {
        return Err(GreeksError::invalid_volatility(
            0.0,
            "higher derivatives are undefined at the zero-volatility forward strike",
        ));
    }
    Ok(Decimal::ZERO)
}

type LiveGreek = fn(&Options, &BlackScholesKernels) -> Result<Decimal, GreeksError>;

fn curvature(option: &Options, live: LiveGreek) -> Result<Decimal, GreeksError> {
    evaluate(option, |k| live(option, k), flat_curvature)
}

fn deterministic_parmicharma(
    option: &Options,
    payoff: &Deterministic,
    time: Positive,
) -> Result<Decimal, GreeksError> {
    flat_curvature(payoff, time)?;
    if time == Positive::ZERO {
        return Ok(Decimal::ZERO);
    }
    // Away from the forward strike, delta is a constant times exp(-qT).
    let daily_yield = d_div(
        option.dividend_yield.to_dec(),
        DAYS_IN_A_YEAR.to_dec(),
        "greeks::parmicharma::daily_yield",
    )?;
    let first = d_mul(
        payoff.spot_delta()?,
        daily_yield,
        "greeks::parmicharma::deterministic_first",
    )?;
    Ok(d_mul(
        first,
        daily_yield,
        "greeks::parmicharma::deterministic_second",
    )?)
}

fn ratio((spot_delta, value): (Decimal, Decimal)) -> Result<Option<Decimal>, GreeksError> {
    if value.is_zero() {
        Ok(None)
    } else {
        Ok(Some(d_div(spot_delta, value, "greeks::lambda")?))
    }
}

fn require_lambda(value: Option<Decimal>) -> Result<Decimal, GreeksError> {
    value.ok_or(GreeksError::MathError(MathErrorKind::DivisionByZero))
}

// Any nonzero common position multiplier cancels from a single option's
// elasticity. Dividing before applying it preserves even a fractional lot.
fn unit_weight(option: &Options) -> Decimal {
    if option.quantity == Positive::ZERO || option.contract_size == Positive::ZERO {
        Decimal::ZERO
    } else {
        Decimal::ONE
    }
}

fn live_lambda(option: &Options, k: &BlackScholesKernels) -> Result<Option<Decimal>, GreeksError> {
    if unit_weight(option).is_zero() {
        Ok(None)
    } else {
        unit_lambda_with(option, k)
    }
}

/// Elasticity of a European option, `S × delta / V`, at its model value.
///
/// # Errors
/// Returns an error for a zero position value, a non-European option or a failed calculation.
pub fn lambda(option: &Options) -> Result<Decimal, GreeksError> {
    require_lambda(evaluate(
        option,
        |k| live_lambda(option, k),
        |payoff, _| ratio(payoff.elasticity_terms(unit_weight(option))?),
    )?)
}

/// Strike derivative of the position price. A long call has negative dual delta
/// and a long put has positive dual delta, discounted at the risk-free rate.
///
/// # Errors
/// Returns an error for a non-European option or a failed calculation.
pub fn dual_delta(option: &Options) -> Result<Decimal, GreeksError> {
    evaluate(
        option,
        |k| dual_delta_with(option, k),
        |payoff, _| payoff.dual_delta(),
    )
}

/// Strike curvature, the risk-free discounted terminal density times signed position size.
///
/// # Errors
/// Returns an error for an unsupported or singular input as described in [`EuropeanGreeks`].
pub fn dual_gamma(option: &Options) -> Result<Decimal, GreeksError> {
    curvature(option, dual_gamma_with)
}

/// Derivative of position gamma with respect to spot.
///
/// # Errors
/// Returns an error for an unsupported or singular input as described in [`EuropeanGreeks`].
pub fn speed(option: &Options) -> Result<Decimal, GreeksError> {
    curvature(option, speed_with)
}

/// Derivative of position gamma with respect to decimal volatility.
///
/// # Errors
/// Returns an error for an unsupported or singular input as described in [`EuropeanGreeks`].
pub fn zomma(option: &Options) -> Result<Decimal, GreeksError> {
    curvature(option, zomma_with)
}

/// Derivative of [`super::vomma`] with respect to decimal volatility.
///
/// # Errors
/// Returns an error for an unsupported or singular input as described in [`EuropeanGreeks`].
pub fn ultima(option: &Options) -> Result<Decimal, GreeksError> {
    curvature(option, ultima_with)
}

/// Derivative of [`super::rho`] (per one rate point) with respect to decimal volatility.
///
/// # Errors
/// Returns an error for an unsupported or singular input as described in [`EuropeanGreeks`].
pub fn vera(option: &Options) -> Result<Decimal, GreeksError> {
    curvature(option, vera_with)
}

/// Second time derivative of signed delta, expressed per calendar day squared.
///
/// # Errors
/// Returns an error for an unsupported or singular input as described in [`EuropeanGreeks`].
pub fn parmicharma(option: &Options) -> Result<Decimal, GreeksError> {
    evaluate(
        option,
        |k| parmicharma_with(option, k),
        |payoff, time| deterministic_parmicharma(option, payoff, time),
    )
}

pub(super) fn sum(
    options: Vec<&Options>,
    greek: fn(&Options) -> Result<Decimal, GreeksError>,
    label: &'static str,
) -> Result<Decimal, GreeksError> {
    options
        .into_iter()
        .try_fold(Decimal::ZERO, |total, option| {
            Ok(d_add(total, greek(option)?, label)?)
        })
}

fn add_terms(
    (spot_delta, value): (Decimal, Decimal),
    (leg_spot_delta, leg_value): (Decimal, Decimal),
) -> Result<(Decimal, Decimal), GreeksError> {
    Ok((
        d_add(
            spot_delta,
            leg_spot_delta,
            "greeks::lambda::aggregate_spot_delta",
        )?,
        d_add(value, leg_value, "greeks::lambda::aggregate_value")?,
    ))
}

// A common multiplier cancels in portfolio elasticity. If all positions are
// fractional, scale them up before computing cash terms so small monetary
// amounts do not round away. Ordinary lots retain their original weights.
fn weight_basis(options: &[&Options]) -> Result<Decimal, GreeksError> {
    let mut largest = Decimal::ZERO;
    for option in options {
        largest = largest.max(position_size(option)?);
        if largest >= Decimal::ONE {
            return Ok(Decimal::ONE);
        }
    }
    Ok(if largest.is_zero() {
        Decimal::ONE
    } else {
        largest
    })
}

fn elasticity_units(option: &Options, basis: Decimal) -> Result<Decimal, GreeksError> {
    Ok(d_div(
        signed_quantity(option)?,
        basis,
        "greeks::lambda::relative_size",
    )?)
}

pub(super) fn portfolio_lambda(options: Vec<&Options>) -> Result<Decimal, GreeksError> {
    if let [option] = options.as_slice() {
        return lambda(option);
    }
    let basis = weight_basis(&options)?;
    let terms = options
        .into_iter()
        .try_fold((Decimal::ZERO, Decimal::ZERO), |terms, option| {
            let units = elasticity_units(option, basis)?;
            let leg_terms = evaluate(
                option,
                |k| elasticity_terms_with(option, k, units),
                |payoff, _| payoff.elasticity_terms(units),
            )?;
            add_terms(terms, leg_terms)
        })?;
    require_lambda(ratio(terms)?)
}

// A single leg uses its unweighted elasticity. A portfolio needs each leg's
// signed cash delta and value. Evaluate whichever is needed on the same
// kernels as the seven additive sensitivities.
fn leg_greeks<T>(
    option: &Options,
    live_elasticity: impl FnOnce(&BlackScholesKernels) -> Result<T, GreeksError>,
    deterministic_elasticity: impl FnOnce(&Deterministic) -> Result<T, GreeksError>,
) -> Result<(T, EuropeanGreeks), GreeksError> {
    evaluate(
        option,
        |k| {
            Ok((
                live_elasticity(k)?,
                EuropeanGreeks {
                    lambda: None,
                    dual_delta: dual_delta_with(option, k)?,
                    dual_gamma: dual_gamma_with(option, k)?,
                    speed: speed_with(option, k)?,
                    zomma: zomma_with(option, k)?,
                    ultima: ultima_with(option, k)?,
                    vera: vera_with(option, k)?,
                    parmicharma: parmicharma_with(option, k)?,
                },
            ))
        },
        |payoff, time| {
            Ok((
                deterministic_elasticity(payoff)?,
                EuropeanGreeks {
                    dual_delta: payoff.dual_delta()?,
                    parmicharma: deterministic_parmicharma(option, payoff, time)?,
                    ..Default::default()
                },
            ))
        },
    )
}

pub(super) fn portfolio(options: Vec<&Options>) -> Result<EuropeanGreeks, GreeksError> {
    if let [option] = options.as_slice() {
        let (lambda, mut result) = leg_greeks(
            option,
            |k| live_lambda(option, k),
            |payoff| ratio(payoff.elasticity_terms(unit_weight(option))?),
        )?;
        result.lambda = lambda;
        return Ok(result);
    }
    let mut total = EuropeanGreeks::default();
    let mut terms = (Decimal::ZERO, Decimal::ZERO);
    let basis = weight_basis(&options)?;
    for option in options {
        let units = elasticity_units(option, basis)?;
        let (leg_terms, leg) = leg_greeks(
            option,
            |k| elasticity_terms_with(option, k, units),
            |payoff| payoff.elasticity_terms(units),
        )?;
        terms = add_terms(terms, leg_terms)?;
        total.dual_delta = d_add(
            total.dual_delta,
            leg.dual_delta,
            "greeks::dual_delta::aggregate",
        )?;
        total.dual_gamma = d_add(
            total.dual_gamma,
            leg.dual_gamma,
            "greeks::dual_gamma::aggregate",
        )?;
        total.speed = d_add(total.speed, leg.speed, "greeks::speed::aggregate")?;
        total.zomma = d_add(total.zomma, leg.zomma, "greeks::zomma::aggregate")?;
        total.ultima = d_add(total.ultima, leg.ultima, "greeks::ultima::aggregate")?;
        total.vera = d_add(total.vera, leg.vera, "greeks::vera::aggregate")?;
        total.parmicharma = d_add(
            total.parmicharma,
            leg.parmicharma,
            "greeks::parmicharma::aggregate",
        )?;
    }
    total.lambda = ratio(terms)?;
    Ok(total)
}
