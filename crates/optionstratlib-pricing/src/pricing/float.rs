//! Checked unit premiums with a caller-supplied time to expiry in years.

#![allow(
    clippy::arithmetic_side_effects,
    reason = "IEEE 754 price bounds and explicitly checked intermediates"
)]

use crate::error::FloatPriceError;
use crate::greeks::float::{EuropeanInput, unit_premium};
use implied_vol::{DefaultSpecialFn, PriceBlackScholes};
use optionstratlib_core::model::OptionStyle;

/// Undiscounted Black call or put premium per unit of the underlying.
///
/// `forward` and `strike` must be finite and positive. Supply time in years
/// and annualized volatility as finite nonnegative values (0.20 means 20%).
/// Zero time or volatility returns intrinsic value. The returned premium has
/// the same units as the forward and can round to zero or its price cap.
///
/// # Errors
///
/// Returns [`FloatPriceError`] for invalid inputs or an unresolved premium.
///
/// ```
/// use optionstratlib_core::model::OptionStyle;
/// use optionstratlib_pricing::pricing::black_forward_price_f64;
/// let call = black_forward_price_f64(100.0, 100.0, 1.0, 0.2, OptionStyle::Call)?;
/// assert!((call - 7.9655674554).abs() < 1e-9);
/// # Ok::<(), optionstratlib_pricing::error::FloatPriceError>(())
/// ```
pub fn black_forward_price_f64(
    forward: f64,
    strike: f64,
    years: f64,
    volatility: f64,
    style: OptionStyle,
) -> Result<f64, FloatPriceError> {
    european_spot_price_f64(forward, strike, years, volatility, 0.0, 0.0, style)
}

/// Discounted European Black–Scholes–Merton premium per unit of the underlying.
///
/// Interest and dividend yield are signed annual, continuously compounded
/// rates. Volatility is an annualized fraction. Supply the remaining time in
/// years using your own day count. Spot and strike must be finite and positive.
/// At expiry the premium equals intrinsic value. Zero volatility gives the
/// discounted deterministic payoff. Live premiums can round to either bound.
///
/// # Errors
///
/// Returns [`FloatPriceError`] for invalid inputs or when a finite premium
/// cannot be resolved, including overflow in the final result.
///
/// ```
/// use optionstratlib_core::model::OptionStyle;
/// use optionstratlib_pricing::pricing::european_spot_price_f64;
/// let put = european_spot_price_f64(95.0, 100.0, 0.0, 0.25, -0.01, 0.02, OptionStyle::Put)?;
/// assert_eq!(put, 5.0);
/// # Ok::<(), optionstratlib_pricing::error::FloatPriceError>(())
/// ```
pub fn european_spot_price_f64(
    spot: f64,
    strike: f64,
    years: f64,
    volatility: f64,
    rate: f64,
    dividend_yield: f64,
    style: OptionStyle,
) -> Result<f64, FloatPriceError> {
    if !spot.is_finite() || spot <= 0.0 {
        return Err(FloatPriceError::InvalidUnderlying);
    }
    if !strike.is_finite() || strike <= 0.0 {
        return Err(FloatPriceError::InvalidStrike);
    }
    if !years.is_finite() || years < 0.0 {
        return Err(FloatPriceError::InvalidMaturity);
    }
    if !volatility.is_finite() || volatility < 0.0 {
        return Err(FloatPriceError::InvalidVolatility);
    }
    if !rate.is_finite() {
        return Err(FloatPriceError::InvalidRate);
    }
    if !dividend_yield.is_finite() {
        return Err(FloatPriceError::InvalidDividendYield);
    }
    let call = style == OptionStyle::Call;
    let intrinsic = |underlying, exercise| {
        let gap: f64 = if call {
            underlying - exercise
        } else {
            exercise - underlying
        };
        gap.max(0.0)
    };
    let carry = rate != 0.0 || dividend_yield != 0.0;
    if years == 0.0 || (!carry && volatility == 0.0) {
        return Ok(intrinsic(spot, strike));
    }

    let (asset_discount, strike_discount) = if carry {
        let dq = (-dividend_yield * years).exp(); // scan-banned: allow -- checked native discount
        let dr = (-rate * years).exp(); // scan-banned: allow -- checked native discount
        (dq, dr)
    } else {
        (1.0, 1.0)
    };
    let asset = spot * asset_discount;
    let exercise = strike * strike_discount;
    let width = volatility * years.sqrt(); // scan-banned: allow -- checked nonnegative native year fraction
    // Independently rounded discounts can coincide while the forward log still
    // has a sign. In a narrow distribution that discrepancy can be the premium.
    let near_kink = carry && width < 1e-3 && (asset - exercise).abs() <= 1e-3 * asset.max(exercise);
    if asset_discount.is_normal()
        && strike_discount.is_normal()
        && asset.is_normal()
        && exercise.is_normal()
        && !near_kink
    {
        let cap = if call { asset } else { exercise };
        if width >= 18.0 {
            let log_m = asset.ln() - exercise.ln(); // scan-banned: allow -- positive normal discounted legs
            // When d1 and -d2 exceed nine, each omitted tail is bounded
            // by its density / 9. Both bounds sum to under half an ulp of
            // either cap because asset*phi(d1) = exercise*phi(d2).
            if 0.5 * width - log_m.abs() / width >= 9.0 {
                return Ok(cap);
            }
        }
        let price = PriceBlackScholes::builder()
            .forward(asset)
            .strike(exercise)
            .expiry(years)
            .volatility(volatility)
            .is_call(call)
            .build()
            .ok_or(FloatPriceError::NumericalFailure)?
            .calculate::<DefaultSpecialFn>();
        // A subnormal normalized time value may contain almost no precision,
        // yet multiplication by a large currency leg can restore its range.
        if price >= intrinsic(asset, exercise)
            && price <= cap
            && price >= f64::MIN_POSITIVE.max(asset.max(exercise) * f64::MIN_POSITIVE)
        {
            return Ok(price);
        }
        if price == 0.0 {
            // |a-b|/max(a,b) bounds |log(a/b)| from below. At 40 standard
            // deviations cap*exp(-40²/2) rounds to zero for caps up to 1e20.
            // At 55 it rounds to zero even for the largest possible f64 cap.
            let distance = if cap <= 1e20 { 40.0 } else { 55.0 };
            let relative_gap = (asset - exercise).abs() / asset.max(exercise);
            if volatility == 0.0 || relative_gap > (distance + 0.5 * width) * width {
                return Ok(0.0);
            }
        }
    }
    let row = EuropeanInput {
        spot,
        strike,
        years,
        volatility,
        rate,
        dividend_yield,
        style,
        position_size: 1.0,
    };
    unit_premium(&row).ok_or(FloatPriceError::NumericalFailure)
}
