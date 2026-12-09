//! European Black implied volatility using Peter Jäckel's *Let's Be Rational*.

mod spot_bounds;

use crate::error::{FloatIvError, VolatilityError};
use crate::pricing::black_scholes_model::discounted_european_legs;
use implied_vol::{DefaultSpecialFn, ImpliedBlackVolatilityNormalised, SpecialFn, solver::Jaeckel};
use optionstratlib_core::model::decimal::{d_sub, decimal_to_f64, finite_decimal};
use optionstratlib_core::model::{OptionStyle, OptionType, Options, Positive};
use rust_decimal::Decimal;

/// Annualized Black-Scholes IV of a European call or put, as a fraction.
///
/// `market_price` is the observed premium of one long unit. The rate and
/// continuous dividend yield come from `option`. Its side, quantity, contract
/// size and current volatility do not enter the inversion. The expiry is read
/// once using the contract's usual year fraction.
///
/// Uses [Jäckel's *Let's Be Rational*](https://doi.org/10.1002/wilm.10395).
/// See [`black_forward_implied_volatility_jaeckel`] for forward quotes and
/// [`super::implied_volatility`] for the bracketed Newton solver.
///
/// # Errors
///
/// Returns [`VolatilityError::OptionError`] for other exercise types.
/// Expiry, discounting, price-bound and numeric errors propagate.
pub fn implied_volatility_jaeckel(
    market_price: Positive,
    option: &Options,
) -> Result<Positive, VolatilityError> {
    if !matches!(option.option_type, OptionType::European) {
        return Err(VolatilityError::OptionError {
            reason: "Let's Be Rational requires a European vanilla option".into(),
        });
    }
    let maturity = option.time_to_expiration()?;
    // Black is homogeneous in price, forward and strike. Using D*F and D*K
    // lets us invert the quoted premium directly in present-value units.
    let (spot_pv, strike_pv) = discounted_european_legs(option, maturity.to_dec())?;
    black_iv(
        market_price,
        spot_pv,
        strike_pv,
        maturity,
        option.option_style,
    )
}

/// Annualized Black IV from an **undiscounted** forward premium and maturity
/// in years. For a discounted premium, divide it by the discount factor first.
/// A return of `0.25` means 25% per year. There is no 500% volatility ceiling.
/// Near the upper bound, the inversion checks the remaining premium directly
/// and refines Jäckel's estimate in that gap if normalization lost precision.
///
/// # Errors
///
/// Requires positive forward, strike and maturity. A call premium must lie
/// strictly between `max(F-K, 0)` and `F`, and a put premium strictly
/// between `max(K-F, 0)` and `K`. At either endpoint there is no strictly
/// positive finite IV. Returns [`VolatilityError::InvalidPrice`] for an
/// out-of-band premium and [`VolatilityError::NumericalFailure`] when the
/// floating-point kernel or the decimal result cannot resolve an interior quote.
///
/// # Examples
///
/// ```rust
/// use optionstratlib_core::model::{OptionStyle, Positive};
/// use optionstratlib_core::pos_or_panic;
/// use optionstratlib_pricing::volatility::black_forward_implied_volatility_jaeckel;
///
/// let iv = black_forward_implied_volatility_jaeckel(
///     pos_or_panic!(121.0), pos_or_panic!(200.0), pos_or_panic!(80.0),
///     Positive::ONE, OptionStyle::Call,
/// )?;
/// assert!((iv.to_dec() - rust_decimal_macros::dec!(0.519393903175)).abs()
///     < rust_decimal_macros::dec!(1e-12));
/// # Ok::<(), optionstratlib_pricing::error::VolatilityError>(())
/// ```
pub fn black_forward_implied_volatility_jaeckel(
    price: Positive,
    forward: Positive,
    strike: Positive,
    maturity: Positive,
    style: OptionStyle,
) -> Result<Positive, VolatilityError> {
    black_iv(price, forward.to_dec(), strike.to_dec(), maturity, style)
}

/// Annualized European Black implied volatility from an undiscounted forward premium.
///
/// `years` is a year fraction. The result is a fraction of one (0.25 means 25%).
/// For a call the price bounds are `max(F - K, 0)` and `F`; for a put they
/// are `max(K - F, 0)` and `K`. Use
/// [`european_spot_implied_volatility_jaeckel_f64`] for a discounted spot quote.
/// [`black_forward_implied_volatility_jaeckel`] preserves Decimal quotes whose
/// time value or distance from a price bound is smaller than one input `f64` step.
///
/// # Errors
///
/// Returns [`FloatIvError`] for non-finite inputs, nonpositive forward, strike
/// or maturity, a premium on or outside the price bounds, or an interior quote
/// whose normalization or positive finite implied volatility cannot be resolved.
///
/// # Examples
///
/// ```
/// use optionstratlib_core::model::OptionStyle;
/// use optionstratlib_pricing::volatility::black_forward_implied_volatility_jaeckel_f64;
///
/// let iv = black_forward_implied_volatility_jaeckel_f64(121.0, 200.0, 80.0, 1.0, OptionStyle::Call)?;
/// assert!((iv - 0.519393903174925).abs() < 1e-12);
/// # Ok::<(), optionstratlib_pricing::error::FloatIvError>(())
/// ```
pub fn black_forward_implied_volatility_jaeckel_f64(
    undiscounted_price: f64,
    forward: f64,
    strike: f64,
    years: f64,
    style: OptionStyle,
) -> Result<f64, FloatIvError> {
    check_legs_and_time(forward, strike, years)?;
    black_iv_f64(undiscounted_price, forward, strike, years, style)
}

/// Annualized European Black-Scholes-Merton IV from today's discounted premium.
///
/// The continuously compounded annual `rate` and `dividend_yield` are signed
/// fractions, and `years` is the time to expiry. The Black price legs in
/// present-value units are `spot * exp(-dividend_yield * years)` and
/// `strike * exp(-rate * years)`. Price and spot refer to one long unit.
/// The returned annual volatility uses 0.25 for 25%.
///
/// # Errors
///
/// Returns [`FloatIvError`] for invalid inputs or a premium outside the strict
/// Black bounds on the discounted legs. Unrepresentable discounted legs or an
/// unresolved interior quote return [`FloatIvError::NumericalFailure`].
///
/// # Examples
///
/// ```
/// use optionstratlib_core::model::OptionStyle;
/// use optionstratlib_pricing::volatility::european_spot_implied_volatility_jaeckel_f64;
///
/// let iv = european_spot_implied_volatility_jaeckel_f64(
///     10.450583572185565, 100.0, 100.0, 1.0, 0.05, 0.0, OptionStyle::Call,
/// )?;
/// assert!((iv - 0.2).abs() < 1e-12);
/// # Ok::<(), optionstratlib_pricing::error::FloatIvError>(())
/// ```
pub fn european_spot_implied_volatility_jaeckel_f64(
    discounted_price: f64,
    spot: f64,
    strike: f64,
    years: f64,
    rate: f64,
    dividend_yield: f64,
    style: OptionStyle,
) -> Result<f64, FloatIvError> {
    check_legs_and_time(spot, strike, years)?;
    if !rate.is_finite() {
        return Err(FloatIvError::InvalidRate);
    }
    if !dividend_yield.is_finite() {
        return Err(FloatIvError::InvalidDividendYield);
    }
    if !positive_finite(discounted_price) {
        return Err(FloatIvError::InvalidPrice);
    }
    if rate == 0.0 && dividend_yield == 0.0 {
        return black_iv_f64(discounted_price, spot, strike, years, style);
    }
    let spot_pv = discounted_leg(spot, -dividend_yield * years)?;
    let strike_pv = discounted_leg(strike, -rate * years)?;
    let (upper, other) = match style {
        OptionStyle::Call => (spot_pv, strike_pv),
        OptionStyle::Put => (strike_pv, spot_pv),
    };
    if spot_bounds::needs_compensation(discounted_price, upper, other) {
        // Near either bound, subtract the premium before rounding the discounted legs.
        let quote = spot_bounds::quote(
            discounted_price,
            spot,
            strike,
            years,
            rate,
            dividend_yield,
            style,
        )?;
        return quote
            .annual_volatility(years)
            .ok_or(FloatIvError::NumericalFailure);
    }
    black_iv_f64(discounted_price, spot_pv, strike_pv, years, style)
}

fn positive_finite(value: f64) -> bool {
    value > 0.0 && value.is_finite()
}

fn check_legs_and_time(underlying: f64, strike: f64, years: f64) -> Result<(), FloatIvError> {
    if !positive_finite(underlying) {
        return Err(FloatIvError::InvalidUnderlying);
    }
    if !positive_finite(strike) {
        return Err(FloatIvError::InvalidStrike);
    }
    if !positive_finite(years) {
        return Err(FloatIvError::InvalidMaturity);
    }
    Ok(())
}

fn discounted_leg(leg: f64, exponent: f64) -> Result<f64, FloatIvError> {
    let factor = exponent.exp(); // scan-banned: allow -- checked below before using the discounted leg
    let pv = if factor.is_normal() {
        leg * factor
    } else {
        // A very large/small factor can still produce a representable discounted leg.
        (leg.ln() + exponent).exp() // scan-banned: allow -- leg is positive finite; the output is checked
    };
    positive_finite(pv)
        .then_some(pv)
        .ok_or(FloatIvError::NumericalFailure)
}

fn black_iv_f64(
    price: f64,
    forward: f64,
    strike: f64,
    years: f64,
    style: OptionStyle,
) -> Result<f64, FloatIvError> {
    let (upper, other) = match style {
        OptionStyle::Call => (forward, strike),
        OptionStyle::Put => (strike, forward),
    };
    if !positive_finite(price) || price >= upper {
        return Err(FloatIvError::InvalidPrice);
    }
    let spread = upper - other;
    let gap = upper - price;
    // The closer-pair subtraction preserves a representable time value even
    // when the rounded intrinsic equals the premium (see the Decimal path).
    let time_value = if upper <= other {
        price
    } else if gap <= price {
        other - gap
    } else {
        price - spread
    };
    if time_value <= 0.0 {
        return Err(FloatIvError::InvalidPrice);
    }
    let quote = OtmQuote {
        small: upper.min(other),
        large: upper.max(other),
        strike_distance: spread.abs(),
        gap,
        time_value,
        near_cap: gap < time_value,
    };
    quote
        .annual_volatility(years)
        .ok_or(FloatIvError::NumericalFailure)
}

fn black_iv(
    price: Positive,
    forward: Decimal,
    strike: Decimal,
    maturity: Positive,
    style: OptionStyle,
) -> Result<Positive, VolatilityError> {
    if maturity.is_zero() {
        return Err(VolatilityError::InvalidTime {
            time: maturity,
            reason: "implied volatility requires positive time to expiry".into(),
        });
    }
    if forward.is_zero() || strike.is_zero() {
        return Err(VolatilityError::OptionError {
            reason: "both Black price legs must be strictly positive".into(),
        });
    }
    let op = "volatility::jaeckel";
    let (upper, other) = match style {
        OptionStyle::Call => (forward, strike),
        OptionStyle::Put => (strike, forward),
    };
    let invalid_price = || VolatilityError::InvalidPrice {
        price,
        reason: "premium must be strictly between intrinsic value and the upper price bound".into(),
    };
    let premium = price.to_dec();
    if premium >= upper || premium.is_zero() {
        return Err(invalid_price());
    }
    let spread = d_sub(upper, other, op)?;
    let gap = d_sub(upper, premium, op)?;
    // Put-call parity, subtracting the closer pair first. Deep ITM,
    // even Decimal may round the intrinsic before it is subtracted from
    // the premium. In that case the OTM price is other - (upper - premium).
    let time_value = if upper <= other {
        premium
    } else if gap <= premium {
        d_sub(other, gap, op)?
    } else {
        d_sub(premium, spread, op)?
    };
    if time_value <= Decimal::ZERO {
        return Err(invalid_price());
    }
    // Subtract and select the tail in Decimal before entering the shared kernel.
    let quote = OtmQuote {
        small: decimal_to_f64(upper.min(other))?,
        large: decimal_to_f64(upper.max(other))?,
        strike_distance: decimal_to_f64(spread.abs())?,
        gap: decimal_to_f64(gap)?,
        time_value: decimal_to_f64(time_value)?,
        near_cap: gap < time_value,
    };
    let sigma = quote
        .annual_volatility(decimal_to_f64(maturity.to_dec())?)
        .and_then(finite_decimal)
        .filter(|vol| *vol > Decimal::ZERO)
        .ok_or_else(precision_error)?;
    Ok(Positive::new_decimal(sigma)?)
}

/// Undiscounted or present-value legs after removing intrinsic in the input precision.
struct OtmQuote {
    small: f64,
    large: f64,
    strike_distance: f64,
    gap: f64,
    time_value: f64,
    near_cap: bool,
}

impl OtmQuote {
    fn annual_volatility(&self, years: f64) -> Option<f64> {
        let sqrt_years = years.sqrt(); // scan-banned: allow -- maturity is positive finite
        if self.strike_distance == 0.0 && self.time_value / self.small < f64::MIN_POSITIVE {
            return tiny_atm_volatility(self.time_value, self.small, sqrt_years);
        }
        let relative_gap = self.gap / self.small;
        let total_vol = if self.strike_distance == 0.0 && self.near_cap {
            // gap/F = 2 Phi(-total_vol/2), even if price/F rounds to 1.
            -2.0 * DefaultSpecialFn::inverse_norm_cdf(0.5 * relative_gap)
        } else {
            let distance = self.strike_distance / self.small;
            let log_moneyness = if distance.is_finite() {
                distance.ln_1p()
            } else {
                self.large.ln() - self.small.ln() // scan-banned: allow -- both legs are positive finite
            };
            let product = self.small * self.large;
            let normalized = if product.is_normal() {
                self.time_value / product.sqrt() // scan-banned: allow -- product is normal and positive
            } else {
                // Splitting the division also avoids rounding a subnormal geometric mean.
                self.time_value / self.small.sqrt() / self.large.sqrt() // scan-banned: allow -- both legs are positive finite
            };
            // Subnormal normalized time value may have only a few significant
            // bits. The upper-tail solve can still use the independent cap gap.
            let estimate = if normalized.is_normal() {
                ImpliedBlackVolatilityNormalised::builder()
                    .log_moneyness(-log_moneyness)
                    .normalised_price(normalized)
                    .build()
                    .and_then(|inputs| inputs.calculate_with::<Jaeckel>())
                    .filter(|vol| positive_finite(*vol))
            } else {
                None
            };
            if self.near_cap {
                upper_tail_volatility(
                    log_moneyness,
                    self.large / self.small,
                    relative_gap,
                    estimate,
                )
            } else {
                estimate?
            }
        };
        let sigma = total_vol / sqrt_years;
        positive_finite(sigma).then_some(sigma)
    }
}

/// At the money the total volatility is sqrt(2π) p/F times (1 + O((p/F)²)).
/// Here p/F is smaller than the minimum normal f64; the correction is below
/// working precision, but the *annual* IV may be normal even when p/F rounded to zero.
fn tiny_atm_volatility(price: f64, forward: f64, sqrt_years: f64) -> Option<f64> {
    const SQRT_TWO_PI: f64 = 2.506_628_274_631_000_7;
    let mut denominator = (forward / SQRT_TWO_PI) * sqrt_years;
    let mut numerator = price;
    // For p > 0 and p/F < MIN_POSITIVE, F >= 2^-52, so this denominator
    // cannot underflow. If it overflows, scale numerator and denominator by
    // the same exact power of two before the final division.
    if denominator.is_infinite() {
        const SCALE: f64 = f64::from_bits(511_u64 << 52); // 2^-512
        numerator *= SCALE;
        denominator = (forward * SCALE / SQRT_TWO_PI) * sqrt_years;
    }
    let sigma = numerator / denominator;
    positive_finite(sigma).then_some(sigma)
}

/// Check the distance to the Black price cap in units of the smaller leg.
/// Subtracting the normalized premium from its cap can lose this entire gap.
fn upper_tail_volatility(x: f64, leg_ratio: f64, gap: f64, estimate: Option<f64>) -> f64 {
    let gap_at = |vol: f64| {
        let h = x / vol;
        let z = h - 0.5 * vol;
        let w = h + 0.5 * vol;
        let tail = DefaultSpecialFn::norm_cdf(-w);
        let weighted_tail = if leg_ratio.is_finite() && tail.is_normal() {
            leg_ratio * tail
        } else {
            // w² - z² = 2x cancels the large exp(x) multiplier before evaluation.
            let density = (-0.5 * z * z).exp(); // scan-banned: allow -- exponent is nonpositive
            0.5 * density * DefaultSpecialFn::erfcx(w * std::f64::consts::FRAC_1_SQRT_2)
        };
        DefaultSpecialFn::norm_cdf(z) + weighted_tail
    };
    if let Some(vol) = estimate
        && (gap_at(vol) - gap).abs() <= 32.0 * f64::EPSILON * gap
    {
        return vol;
    }
    // With z = x/v - v/2 and x >= 0, the second tail is at most Phi(z):
    // the two densities have ratio exp(x) and Phi(z)/phi(z) increases.
    // Hence Phi(z) <= gap <= 2*Phi(z), giving a finite bracket even when
    // the normalized premium rounded all the way to the cap.
    let vol_at = |p| {
        let z = DefaultSpecialFn::inverse_norm_cdf(p);
        (z * z + 2.0 * x).sqrt() - z // scan-banned: allow -- the radicand is nonnegative and finite for the checked price legs
    };
    let (mut low, mut high) = (vol_at(gap), vol_at(0.5 * gap));
    for _ in 0..f64::MANTISSA_DIGITS {
        let mid = low + (high - low) * 0.5;
        if mid == low || mid == high {
            break;
        }
        if gap_at(mid) > gap {
            low = mid;
        } else {
            high = mid;
        }
    }
    low + (high - low) * 0.5
}

#[cold]
fn precision_error() -> VolatilityError {
    VolatilityError::NumericalFailure {
        reason: "the Black quote or its positive implied volatility cannot be resolved at the available precision".into(),
    }
}
