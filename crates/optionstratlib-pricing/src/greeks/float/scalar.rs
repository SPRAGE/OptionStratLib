//! Native double-precision evaluation of European sensitivities.

#![allow(
    clippy::arithmetic_side_effects,
    reason = "IEEE 754 arithmetic and bounded exponents of products of finite f64 inputs"
)]

use super::{EuropeanInput, GreekField, GreekSet, GreekValues};
use optionstratlib_core::model::OptionStyle;
use statrs::function::erf::erfc;
use std::cell::OnceCell;
use std::ops::{Add, Div, Mul, Neg, Sub};

const DAYS: f64 = 365.0;
const VETA_SCALE: f64 = 252.0 * 100.0;
const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
const LN_SQRT_TAU: f64 = 0.918_938_533_204_672_7;

// Every caller has a normal binary64 power of two (-1022..=1023).
// Construct its exponent field exactly; powi uses a general exponentiation.
#[allow(
    clippy::cast_sign_loss,
    reason = "adding the IEEE exponent bias gives 1..=2046"
)]
fn normal_power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// A binary64 significand with a wider exponent. A unit Greek, a normal
/// probability, or a discount can lie outside binary64 even when the final
/// sized derivative fits. Round at the output boundary.
#[derive(Clone, Copy)]
struct Scaled {
    fraction: f64,
    exponent: i32,
}

impl Scaled {
    const ZERO: Self = Self {
        fraction: 0.0,
        exponent: 0,
    };
    const ONE: Self = Self {
        fraction: 1.0,
        exponent: 0,
    };

    fn normalized(fraction: f64, exponent: i32) -> Self {
        let mut value = Self::from(fraction);
        if value.fraction != 0.0 {
            value.exponent += exponent;
        }
        value
    }

    fn value(self) -> f64 {
        match self.exponent {
            _ if self.fraction == 0.0 || !self.fraction.is_finite() => self.fraction,
            1024.. => f64::INFINITY.copysign(self.fraction),
            -1022.. => self.fraction * normal_power_of_two(self.exponent),
            -1075.. => {
                (self.fraction * normal_power_of_two(self.exponent + 1022)) * f64::MIN_POSITIVE
            }
            _ => 0.0f64.copysign(self.fraction),
        }
    }

    fn abs(self) -> Self {
        Self {
            fraction: self.fraction.abs(),
            ..self
        }
    }

    fn log_abs(self) -> f64 {
        self.fraction.abs().ln() + f64::from(self.exponent) * std::f64::consts::LN_2 // scan-banned: allow -- logarithm of a floating magnitude
    }

    fn exponential(self) -> Self {
        let x = self.value();
        if x.is_nan() {
            return Self::from(x);
        }
        if x.abs() < 700.0 {
            return Self::from(x.exp()); // scan-banned: allow -- bounded f64 exponent
        }
        // No polynomial of the finite inputs in these derivatives can offset
        // a million binary exponents. Keep room for scaling like-valued terms.
        const LIMIT: i32 = 1_000_000;
        let power = (x * std::f64::consts::LOG2_E).floor();
        if power.abs() >= f64::from(LIMIT) {
            return Self {
                fraction: 1.0,
                exponent: if x < 0.0 { -LIMIT } else { LIMIT },
            };
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "power is an integer with magnitude below LIMIT"
        )]
        let exponent = power as i32;
        // The second term is ln(2) minus the rounded f64 constant.
        let remainder =
            (-power).mul_add(std::f64::consts::LN_2, x) - power * 2.319_046_813_846_299_6e-17;
        Self::normalized(remainder.exp(), exponent) // scan-banned: allow -- reduced f64 exponent
    }
}

impl From<f64> for Scaled {
    fn from(x: f64) -> Self {
        if x == 0.0 || !x.is_finite() {
            return Self {
                fraction: x,
                exponent: 0,
            };
        }
        if x.is_subnormal() {
            return Self::normalized(x * 18_014_398_509_481_984.0, -54);
        }
        let bits = x.to_bits();
        #[allow(
            clippy::cast_possible_truncation,
            reason = "eleven unbiased exponent bits fit i32"
        )]
        let encoded = ((bits >> 52) & 0x7ff) as i32;
        Self {
            fraction: f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | 1.0f64.to_bits()),
            exponent: encoded - 1023,
        }
    }
}

impl Neg for Scaled {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            fraction: -self.fraction,
            ..self
        }
    }
}

impl Add for Scaled {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        if self.fraction.is_nan() || other.fraction.is_nan() {
            return Self::from(f64::NAN);
        }
        if self.fraction == 0.0 {
            return other;
        }
        if other.fraction == 0.0 {
            return self;
        }
        let (large, small) = if self.exponent >= other.exponent {
            (self, other)
        } else {
            (other, self)
        };
        let difference = small.exponent - large.exponent;
        if difference < -55 {
            return large;
        }
        Self::normalized(
            small
                .fraction
                .mul_add(normal_power_of_two(difference), large.fraction),
            large.exponent,
        )
    }
}

impl Sub for Scaled {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for Scaled {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::normalized(
            self.fraction * other.fraction,
            self.exponent + other.exponent,
        )
    }
}

impl Div for Scaled {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        Self::normalized(
            self.fraction / other.fraction,
            self.exponent - other.exponent,
        )
    }
}

impl Mul<f64> for Scaled {
    type Output = Self;
    fn mul(self, other: f64) -> Self {
        self * Self::from(other)
    }
}

impl Div<f64> for Scaled {
    type Output = Self;
    fn div(self, other: f64) -> Self {
        self / Self::from(other)
    }
}

fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

fn log_moneyness(spot: f64, strike: f64) -> f64 {
    let gap = (spot - strike).abs();
    let relative = gap / spot.min(strike);
    let log = if relative.is_finite() {
        relative.ln_1p()
    } else {
        (spot.ln() - strike.ln()).abs() // scan-banned: allow -- positive checked f64 prices
    };
    log.copysign(spot - strike)
}

/// An f64 plus its rounding residual, used only when a nearly cancelled
/// forward or standardised argument makes the extra digits observable.
#[derive(Clone, Copy)]
struct DoubleDouble(f64, f64);

impl DoubleDouble {
    fn sum(a: f64, b: f64) -> Self {
        let high = a + b;
        let bb = high - a;
        Self(high, (a - (high - bb)) + (b - bb))
    }

    fn add(self, rhs: Self) -> Self {
        let Self(high, error) = Self::sum(self.0, rhs.0);
        Self::sum(high, error + (self.1 + rhs.1))
    }

    fn multiply(self, rhs: Self) -> Self {
        let high = self.0 * rhs.0;
        let error = self.0.mul_add(rhs.0, -high) + (self.0 * rhs.1 + self.1 * rhs.0);
        Self::sum(high, error)
    }

    fn divide(self, rhs: Self) -> Self {
        let quotient = self.0 / rhs.0;
        let remainder = self.add(rhs.multiply(Self(-quotient, 0.0)));
        Self::sum(quotient, (remainder.0 + remainder.1) / rhs.0)
    }
}

/// log(S/K) = n log(2) + 2 atanh((a-b)/(a+b)). Reduction puts a/b
/// between 1/sqrt(2) and sqrt(2), so the omitted series terms are < 1e-37.
fn precise_log_ratio(spot: f64, strike: f64) -> DoubleDouble {
    let s = Scaled::from(spot);
    let k = Scaled::from(strike);
    let (mut a, mut b) = (s.fraction, k.fraction);
    let mut n = s.exponent - k.exponent;
    if a > b * std::f64::consts::SQRT_2 {
        b *= 2.0;
        n += 1;
    } else if b > a * std::f64::consts::SQRT_2 {
        a *= 2.0;
        n -= 1;
    }
    let z = DoubleDouble::sum(a, -b).divide(DoubleDouble::sum(a, b));
    let z2 = z.multiply(z);
    let mut term = z;
    let mut series = z;
    for odd in (3..=49).step_by(2) {
        term = term.multiply(z2);
        series = series.add(term.divide(DoubleDouble(f64::from(odd), 0.0)));
    }
    let log_two = DoubleDouble(std::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);
    log_two
        .multiply(DoubleDouble(f64::from(n), 0.0))
        .add(series.multiply(DoubleDouble(2.0, 0.0)))
}

/// Resolve log_moneyness + (r-q)t plus an optional signed half-variance.
/// For the time derivative the log-moneyness has the opposite sign.
fn precise_numerator(
    row: &EuropeanInput<f64>,
    log_sign: f64,
    variance_sign: f64,
) -> Option<Scaled> {
    let log = precise_log_ratio(row.spot, row.strike).multiply(DoubleDouble(log_sign, 0.0));
    let t = DoubleDouble(row.years, 0.0);
    let carry = DoubleDouble::sum(row.rate, -row.dividend_yield);
    let integrated_carry = if carry.0.is_finite() {
        carry.multiply(t)
    } else {
        // Opposite signed rates can overflow on subtraction while both
        // integrated rates and their sum still fit at a short maturity.
        DoubleDouble(row.rate, 0.0)
            .multiply(t)
            .add(DoubleDouble(-row.dividend_yield, 0.0).multiply(t))
    };
    let mut numerator = log.add(integrated_carry);
    if variance_sign != 0.0 {
        let sigma = DoubleDouble(row.volatility, 0.0);
        let variance = sigma.multiply(sigma).multiply(t);
        if !variance.0.is_normal() {
            return None;
        }
        numerator = numerator.add(variance.multiply(DoubleDouble(variance_sign * 0.5, 0.0)));
    }
    let value = numerator.0 + numerator.1;
    if variance_sign == 0.0 && log.0 != 0.0 {
        // Binary64 rates can deliberately cancel both retained words of a
        // logarithm. A nontrivial log of a rational price ratio is never
        // exactly a binary rational. In particular this is not a payoff kink.
        let uncertainty = 32.0 * f64::EPSILON * f64::EPSILON * log.0.abs();
        let width = Scaled::from(row.volatility) * row.years.sqrt(); // scan-banned: allow -- validated nonnegative f64 time
        if value.abs() <= uncertainty
            && (row.volatility == 0.0 || (Scaled::from(uncertainty) / width).value() > 1e-12)
        {
            return Some(Scaled::from(f64::NAN));
        }
    }
    value.is_finite().then(|| Scaled::from(value))
}

/// (r-q)t + log(S/K), preserving a small carry and the residual of its
/// multiplication in an ordinary f64 cancellation.
fn forward_log(row: &EuropeanInput<f64>, log_spot: f64, log_sign: f64) -> Scaled {
    let carry = row.rate - row.dividend_yield;
    let time = row.years;
    let combined = carry.mul_add(time, log_spot);
    if (!carry.is_finite() || (log_spot != 0.0 && combined.abs() <= 1e-5 * log_spot.abs()))
        && let Some(precise) = precise_numerator(row, log_sign, 0.0)
    {
        return precise;
    }

    if combined.is_finite() && (combined != 0.0 || carry == 0.0 || log_spot != 0.0) {
        // Recover the rounding error of r-q (Knuth's TwoSum).
        let q_round = carry - row.rate;
        let error = (row.rate - (carry - q_round)) - (row.dividend_yield + q_round);
        return Scaled::from(combined) + Scaled::from(error) * time;
    }
    let carry = Scaled::from(row.rate) - Scaled::from(row.dividend_yield);
    carry * time + Scaled::from(log_spot)
}

/// For a >= 4 this continued fraction is 1/R(-a) - a, where
/// R(x) = Phi(x)/phi(x). The separate correction avoids subtracting two
/// almost equal numbers in the far tail.
fn inverse_mills_correction(a: Scaled) -> Scaled {
    let x = a.value();
    if x >= 1e8 {
        return Scaled::ONE / a;
    }
    // Consecutive convergents bracket the correction. Their relative
    // difference at the lower ends of these intervals is <3e-18 and
    // decreases with x (their denominator polynomials have positive terms).
    let terms = if x >= 16.0 {
        12
    } else if x >= 8.0 {
        20
    } else {
        44
    };
    let mut correction = 0.0;
    for i in (1..=terms).rev() {
        correction = f64::from(i) / (x + correction);
    }
    Scaled::from(correction)
}

fn mills_negative(x: Scaled) -> Scaled {
    let z = x.value();
    if z <= -4.0 {
        let a = -x;
        Scaled::ONE / (a + inverse_mills_correction(a))
    } else {
        Scaled::from(normal_cdf(z) / (INV_SQRT_TAU * (-0.5 * z * z).exp())) // scan-banned: allow -- f64 Gaussian with -4 <= z <= 0
    }
}

fn log_mills(x: Scaled) -> Scaled {
    let z = x.value();
    if z <= -4.0 {
        let a = -x;
        Scaled::from(-(a + inverse_mills_correction(a)).log_abs())
    } else {
        let log_cdf = normal_cdf(z).ln(); // scan-banned: allow -- positive probability for z >= -4
        x * x * 0.5 + Scaled::from(log_cdf + LN_SQRT_TAU)
    }
}

fn log_mills_slope(x: Scaled) -> Scaled {
    let z = x.value();
    if z <= -4.0 {
        return inverse_mills_correction(-x);
    }
    if z >= 10.0 {
        return x;
    }
    let density = INV_SQRT_TAU * (-0.5 * z * z).exp(); // scan-banned: allow -- bounded f64 Gaussian
    x + Scaled::from(density / normal_cdf(z))
}

/// |log(R(style*d1)/R(style*d2))|. These are the two cash legs with their
/// common Gaussian factor removed. Cash legs and even premiums can both
/// underflow while their ratio is quite ordinary.
fn elasticity_gap(m: Scaled, width: Scaled, midpoint: Scaled, y1: Scaled, y2: Scaled) -> Scaled {
    let w = width.value();
    // In ordinary wings this exact difference avoids five normal hazards.
    // The minimum interval leaves room for roundoff when differencing the
    // two small Mills corrections; narrower intervals use quadrature below.
    if (0.001..=0.5).contains(&w) {
        let (a, b) = (y1.value(), y2.value());
        // Ordering both arguments together preserves a failed argument.
        let (low, high) = if a <= b { (a, b) } else { (b, a) };
        if low >= -32.0 && high <= -4.0 {
            let near = -high;
            let near_h = inverse_mills_correction(Scaled::from(near)).value();
            let far_h = inverse_mills_correction(Scaled::from(-low)).value();
            // R(-a) = 1/(a+h(a)); take the ratio before either tail rounds away.
            return Scaled::from(((w + (far_h - near_h)) / (near + near_h)).ln_1p());
        }
        if low >= 4.0 && high <= 32.0 {
            // d1²/2 - d2²/2 = log(F/K). The rest is the positive log
            // CDF ratio; its difference is best formed in the smaller tails.
            let low_tail = normal_cdf(-low);
            let interval = low_tail - normal_cdf(-high);
            return m.abs() + Scaled::from((interval / (1.0 - low_tail)).ln_1p());
        }
    }
    let relative_width = (width / (Scaled::ONE + midpoint.abs())).value();
    if relative_width < 0.1 {
        // Five-point Gauss-Legendre on the narrow interval. Differencing
        // endpoints would lose the entire signal when width is below one ulp.
        let half_width = width * 0.5;
        let pair = |node| {
            log_mills_slope(midpoint - half_width * node)
                + log_mills_slope(midpoint + half_width * node)
        };
        let mean = log_mills_slope(midpoint) * (128.0 / 450.0)
            + pair(0.538_469_310_105_683_1) * 0.239_314_335_249_683_2
            + pair(0.906_179_845_938_664) * 0.118_463_442_528_094_54;
        width * mean
    } else if y1.fraction >= 0.0 && y2.fraction >= 0.0 {
        // The squared arguments in log(R) can be huge; their half difference
        // is exactly forward log-moneyness.
        let cdf_ratio = normal_cdf(y1.value()) / normal_cdf(y2.value());
        (m + Scaled::from(cdf_ratio.ln())).abs() // scan-banned: allow -- strictly positive f64 ratio
    } else {
        (log_mills(y1) - log_mills(y2)).abs()
    }
}

fn one_minus_exp_minus(x: Scaled) -> Scaled {
    if x.exponent < -54 {
        x
    } else {
        Scaled::from(-(-x.value()).exp_m1())
    }
}

/// Form a sum of independently approximated terms only when rounding in
/// the normal probabilities and arithmetic leaves its sign and scale resolved.
fn checked_sum(a: Scaled, b: Scaled) -> Scaled {
    let net = a + b;
    let gross = a.abs() + b.abs();
    if gross.fraction != 0.0 && (net.abs() / gross).value() < 2e-12 {
        Scaled::from(f64::NAN)
    } else {
        net
    }
}

struct Live<'a> {
    row: &'a EuropeanInput<f64>,
    sign: f64,
    log_spot: f64,
    log_forward: Scaled,
    root: f64,
    width: Scaled,
    mid: Scaled,
    d1: Scaled,
    d2: Scaled,
    slope: OnceCell<Scaled>,
    time_factor: OnceCell<Scaled>,
    density: OnceCell<Scaled>,
    delta: OnceCell<Scaled>,
    strike_probability: OnceCell<Scaled>,
    gap: OnceCell<Scaled>,
}

impl<'a> Live<'a> {
    fn new(row: &'a EuropeanInput<f64>, log_spot: f64, m: Scaled, sign: f64) -> Self {
        let root = row.years.sqrt(); // scan-banned: allow -- strictly positive f64 time
        let width = Scaled::from(row.volatility) * root;
        let mid = m / width;
        let half = width * 0.5;
        let argument = |candidate: Scaled, variance_sign: f64| {
            if (candidate / half).abs().value() < 1e-5
                && let Some(numerator) = precise_numerator(row, 1.0, variance_sign)
            {
                numerator / width
            } else {
                candidate
            }
        };
        let d1 = argument(mid + half, 1.0);
        let d2 = argument(mid - half, -1.0);
        Self {
            row,
            sign,
            log_spot,
            log_forward: m,
            root,
            width,
            mid,
            d1,
            d2,
            slope: OnceCell::new(),
            time_factor: OnceCell::new(),
            density: OnceCell::new(),
            delta: OnceCell::new(),
            strike_probability: OnceCell::new(),
            gap: OnceCell::new(),
        }
    }

    fn slope(&self) -> Scaled {
        *self.slope.get_or_init(|| {
            // t * dd1/dt = ((r-q)t - log(S/K))/(2*width) + width/4.
            let half = self.width * 0.5;
            let candidate = forward_log(self.row, -self.log_spot, -1.0) / self.width + half;
            if (candidate / half).abs().value() < 1e-5
                && let Some(numerator) = precise_numerator(self.row, -1.0, 1.0)
            {
                numerator / self.width * 0.5
            } else {
                candidate * 0.5
            }
        })
    }

    /// log(discount * phi(d) / phi(0)). For a large negative rate,
    /// -rate*T and -d²/2 can cancel before exponentiation. An unresolved
    /// cancellation invalidates only fields that require this density.
    fn density_exponent(&self, spot_side: bool) -> Scaled {
        let row = self.row;
        let (rate, d) = if spot_side {
            (row.dividend_yield, self.d1)
        } else {
            (row.rate, self.d2)
        };
        let positive_term = Scaled::from(-rate) * row.years;
        let candidate = positive_term - d * d * 0.5;
        if positive_term.value() < 512.0 || (candidate / positive_term).abs().value() > 0.125 {
            return candidate;
        }
        // With equal spot, strike and rates the entire exponent reduces to
        // (-q - sigma²/8)*T. FMA rounds its residual only once.
        let eighth_sigma = row.volatility * 0.125;
        if row.rate == row.dividend_yield && row.spot == row.strike && eighth_sigma.is_normal() {
            let coefficient = (-row.volatility).mul_add(eighth_sigma, -rate);
            if coefficient.is_finite() {
                return Scaled::from(coefficient) * row.years;
            }
        }
        self.precise_density_exponent(spot_side)
            .unwrap_or_else(|| Scaled::from(f64::NAN))
    }

    fn precise_density_exponent(&self, spot_side: bool) -> Option<Scaled> {
        let row = self.row;
        let time = DoubleDouble(row.years, 0.0);
        let sigma = DoubleDouble(row.volatility, 0.0);
        let log = precise_log_ratio(row.spot, row.strike);
        let m = log.add(DoubleDouble::sum(row.rate, -row.dividend_yield).multiply(time));
        // Half the log-moneyness changes sign between spot and strike sides.
        // The other three terms are common to both discounts and densities.
        let eighth_variance = sigma.multiply(DoubleDouble(row.volatility * 0.125, 0.0));
        let rates = DoubleDouble::sum(row.rate * 0.5, row.dividend_yield * 0.5);
        let drift = rates.add(eighth_variance).multiply(time);
        let scaled_m = m.divide(sigma);
        let gaussian = scaled_m
            .divide(time)
            .multiply(scaled_m)
            .multiply(DoubleDouble(0.5, 0.0));
        let log_half = log.multiply(DoubleDouble(if spot_side { -0.5 } else { 0.5 }, 0.0));
        let residual = log_half.add(drift.add(gaussian).multiply(DoubleDouble(-1.0, 0.0)));
        let exponent = residual.0 + residual.1;
        // Cancellation in a double-double expression still has a precision
        // limit. Propagate an unresolved field rather than exponentiating a
        // plausible but unconstrained residual.
        let gross =
            (rates.0.abs() + eighth_variance.0.abs()) * row.years + gaussian.0.abs() + log.0.abs();
        let uncertainty = gross * (64.0 * f64::EPSILON * f64::EPSILON);
        let resolved = uncertainty <= 1e-10
            || (exponent.abs() > 64_000.0 && uncertainty < 0.25 * exponent.abs());
        (exponent.is_finite() && resolved).then(|| Scaled::from(exponent))
    }

    fn density(&self) -> Scaled {
        *self.density.get_or_init(|| {
            let row = self.row;
            // S e^(-qt) phi(d1) = K e^(-rt) phi(d2). Use the smaller
            // normal argument so that spot or size can still rescue the tail.
            let spot_side = self.d1.abs().value() <= self.d2.abs().value();
            let discounted_pdf = self.density_exponent(spot_side).exponential() * INV_SQRT_TAU;
            let density = if spot_side {
                discounted_pdf
            } else {
                discounted_pdf * row.strike / row.spot
            };
            density * row.position_size
        })
    }

    /// qT + d1*T*dd1/dT. Near cancellation use the discounted density
    /// exponent E and the identity qT + d1*u = -E - log(S/K)/2
    /// - log(S/K)*log(F/K)/(sigma²T).
    fn time_factor(&self) -> Scaled {
        *self.time_factor.get_or_init(|| {
            let qt = Scaled::from(self.row.dividend_yield) * self.row.years;
            let product = self.d1 * self.slope();
            let candidate = qt + product;
            let gross = qt.abs() + product.abs();
            if gross.fraction == 0.0 || (candidate.abs() / gross).value() > 1e-5 {
                return candidate;
            }
            let log = Scaled::from(self.log_spot);
            let common = -self.density_exponent(true);
            checked_sum(
                checked_sum(common, -log * 0.5),
                -log * self.mid / self.width,
            )
        })
    }

    fn delta(&self) -> Scaled {
        *self.delta.get_or_init(|| {
            let row = self.row;
            let y = self.d1 * self.sign;
            if y.fraction < 0.0 {
                self.density() * mills_negative(y) * self.sign
            } else {
                (-Scaled::from(row.years) * row.dividend_yield).exponential()
                    * row.position_size
                    * (self.sign * normal_cdf(y.value()))
            }
        })
    }

    fn strike_probability(&self) -> Scaled {
        *self.strike_probability.get_or_init(|| {
            let row = self.row;
            let y = self.d2 * self.sign;
            if y.fraction < 0.0 {
                self.density() * row.spot / row.strike * mills_negative(y) * self.sign
            } else {
                (-Scaled::from(row.years) * row.rate).exponential()
                    * row.position_size
                    * (self.sign * normal_cdf(y.value()))
            }
        })
    }

    fn gamma(&self) -> Scaled {
        self.density() / self.row.spot / self.width
    }

    fn vega(&self) -> Scaled {
        self.density() * self.row.spot * self.root / 100.0
    }

    fn gap(&self) -> Scaled {
        *self.gap.get_or_init(|| {
            elasticity_gap(
                self.log_forward,
                self.width,
                self.mid * self.sign,
                self.d1 * self.sign,
                self.d2 * self.sign,
            )
        })
    }

    // q*A - r*B, writing the close cash-leg difference A-B as the premium.
    // Both arguments may also share a positive normalization.
    fn financing(
        &self,
        spot_leg: impl FnOnce() -> Scaled,
        strike_leg: impl FnOnce() -> Scaled,
    ) -> Scaled {
        let row = self.row;
        if row.rate == 0.0 && row.dividend_yield == 0.0 {
            return Scaled::ZERO;
        }
        if row.rate == 0.0 {
            return spot_leg() * row.dividend_yield;
        }
        if row.dividend_yield == 0.0 {
            return -strike_leg() * row.rate;
        }
        let carry = Scaled::from(row.rate) - Scaled::from(row.dividend_yield);
        let spot = spot_leg();
        let strike = strike_leg();
        let larger_leg = if self.sign > 0.0 { spot } else { -strike };
        let premium = larger_leg * one_minus_exp_minus(self.gap());
        if row.rate.abs() < row.dividend_yield.abs() {
            checked_sum(premium * row.rate, -carry * spot)
        } else {
            checked_sum(premium * row.dividend_yield, -carry * strike)
        }
    }

    fn theta(&self) -> Scaled {
        let row = self.row;
        let financing = self.financing(
            || self.delta() * row.spot,
            || self.strike_probability() * row.strike,
        );
        let decay = self.density() * row.spot * row.volatility / self.root * 0.5;
        checked_sum(financing, -decay) / DAYS
    }

    fn alpha(&self) -> Option<Scaled> {
        let row = self.row;
        // Divide gamma and theta by units*S*exp(-qT)*phi(d1) first. This
        // common Gaussian and discount can be far outside even the extended
        // intermediate range. The cash legs reduce to the two Mills ratios.
        let leg = |d: Scaled| {
            let y = d * self.sign;
            let mills = if y.fraction <= 0.0 {
                mills_negative(y)
            } else {
                log_mills(y).exponential()
            };
            mills * self.sign
        };
        let financing = self.financing(|| leg(self.d1), || leg(self.d2));
        let theta = checked_sum(financing, -Scaled::from(row.volatility) / self.root * 0.5);
        if theta.fraction == 0.0 {
            return None;
        }
        Some(Scaled::from(DAYS) / row.spot / row.spot / self.width / theta)
    }

    fn field(&self, field: GreekField) -> Option<Scaled> {
        use GreekField::*;
        let row = self.row;
        let t = Scaled::from(row.years);
        let sigma = Scaled::from(row.volatility);
        let qt = t * row.dividend_yield;
        let value = match field {
            Delta => self.delta(),
            Gamma => self.gamma(),
            Theta => self.theta(),
            Vega => self.vega(),
            Rho => self.strike_probability() * row.strike * t / 100.0,
            RhoD => -self.delta() * row.spot * t / 100.0,
            Alpha => return self.alpha(),
            Vanna => -self.density() * (self.d2 / sigma),
            Vomma => self.vega() * self.d1 * (self.d2 / sigma),
            Veta => self.vega() * (Scaled::from(0.5) - self.time_factor()) / t / VETA_SCALE,
            Charm => {
                checked_sum(
                    self.delta() * row.dividend_yield,
                    -self.density() * self.slope() / t,
                ) / DAYS
            }
            Color => -self.gamma() * (Scaled::from(0.5) + self.time_factor()) / t / DAYS,
            Lambda => {
                let gap = self.gap();
                let denominator = one_minus_exp_minus(gap);
                if self.sign > 0.0 {
                    Scaled::ONE / denominator
                } else {
                    -(-gap).exponential() / denominator
                }
            }
            DualDelta => -self.strike_probability(),
            DualGamma => self.density() * row.spot / row.strike / row.strike / self.width,
            Speed => -self.gamma() * (Scaled::ONE + self.d1 / self.width) / row.spot,
            Zomma => self.gamma() * (self.d1 * self.d2 - Scaled::ONE) / sigma,
            Ultima => {
                let a = self.d1 / sigma;
                let b = self.d2 / sigma;
                -self.vega() * (a * a + b * b + a * b * (Scaled::ONE - self.d1 * self.d2))
            }
            Vera => -self.vega() * (self.d1 / sigma) * self.root,
            Parmicharma => {
                let u = self.slope();
                let drift = checked_sum(qt, self.time_factor()) + Scaled::ONE;
                let curvature = checked_sum(self.d1 * 0.25, -u * drift);
                let daily_q = Scaled::from(row.dividend_yield) / DAYS;
                checked_sum(
                    self.delta() * daily_q * daily_q,
                    self.density() * curvature / t / t / DAYS / DAYS,
                )
            }
        };
        Some(value)
    }
}

/// At expiry the library assigns zero to time/volatility and higher
/// derivatives and uses the midpoint of the intrinsic spot and strike slopes.
/// At positive time and zero volatility use the discounted deterministic
/// payoff, retaining right-hand volatility derivatives at its forward kink.
fn deterministic(
    row: &EuropeanInput<f64>,
    m: Scaled,
    sign: f64,
    field: GreekField,
) -> Option<Scaled> {
    use GreekField::*;
    let t = Scaled::from(row.years);
    let units = Scaled::from(row.position_size);
    if m.fraction.is_nan() {
        // An unresolved sign between distinct prices still proves an
        // off-kink deterministic contract: all its curvature/vol terms vanish.
        return Some(match field {
            Gamma | Alpha | Vega | Vanna | Vomma | Veta | Color | DualGamma | Speed | Zomma
            | Ultima | Vera => Scaled::ZERO,
            _ => Scaled::from(f64::NAN),
        });
    }
    let discounted_spot_units = (-(t * row.dividend_yield)).exponential() * units;
    let discounted_strike_units = (-(t * row.rate)).exponential() * units;
    let exercised = sign * m.fraction > 0.0;
    let kink = m.fraction == 0.0;
    let slope = if exercised {
        sign
    } else if kink {
        0.5 * sign
    } else {
        0.0
    };
    let delta = discounted_spot_units * slope;
    let strike_probability = discounted_strike_units * slope;
    match field {
        Delta => return Some(delta),
        DualDelta => return Some(-strike_probability),
        Lambda if !exercised => return None,
        Lambda => {
            let gap = one_minus_exp_minus(m.abs());
            return Some(if sign > 0.0 {
                Scaled::ONE / gap
            } else {
                -m.exponential() / gap
            });
        }
        _ => {}
    }
    if row.years == 0.0 || (!exercised && !kink) {
        return Some(Scaled::ZERO);
    }
    let daily_yield = Scaled::from(row.dividend_yield) / DAYS;
    if kink {
        // The Gaussian at the forward has d1=vol*sqrt(t)/2 and d2=-d1.
        // Differentiate from positive volatility before setting vol to zero.
        let root = row.years.sqrt(); // scan-banned: allow -- strictly positive f64 time
        let weighted_pdf = discounted_spot_units * INV_SQRT_TAU;
        let vega = weighted_pdf * row.spot * root / 100.0;
        return match field {
            Vega => Some(vega),
            Vanna => Some(weighted_pdf * root * 0.5),
            Vomma => Some(Scaled::ZERO),
            Ultima => Some(-vega * t * 0.25),
            Vera => Some(-vega * t * 0.5),
            // When carry is zero the forward stays on the strike as time
            // changes. Otherwise the time bump crosses the payoff kink.
            Theta if row.rate == row.dividend_yield => Some(Scaled::ZERO),
            Charm if row.rate == row.dividend_yield => Some(delta * daily_yield),
            Veta if row.rate == row.dividend_yield => {
                Some(vega * (Scaled::from(0.5) / t - Scaled::from(row.dividend_yield)) / VETA_SCALE)
            }
            Parmicharma if row.rate == row.dividend_yield => {
                Some(delta * daily_yield * daily_yield)
            }
            _ => None,
        };
    }
    let spot_cash = delta * row.spot;
    let strike_cash = strike_probability * row.strike;
    let value = match field {
        Theta => {
            let premium =
                if sign > 0.0 { spot_cash } else { -strike_cash } * one_minus_exp_minus(m.abs());
            let carry = Scaled::from(row.rate) - Scaled::from(row.dividend_yield);
            if row.rate.abs() < row.dividend_yield.abs() {
                (premium * row.rate - carry * spot_cash) / DAYS
            } else {
                (premium * row.dividend_yield - carry * strike_cash) / DAYS
            }
        }
        Rho => strike_cash * t / 100.0,
        RhoD => -spot_cash * t / 100.0,
        Charm => delta * daily_yield,
        Parmicharma => delta * daily_yield * daily_yield,
        _ => Scaled::ZERO,
    };
    Some(value)
}

/// Unit premium for validated, positive-time inputs whose discounted legs,
/// total volatility or normalized premium lose precision in binary64.
pub(crate) fn unit_premium(row: &EuropeanInput<f64>) -> Option<f64> {
    debug_assert_eq!(row.position_size, 1.0);
    let call = row.style == OptionStyle::Call;
    let sign = if call { 1.0 } else { -1.0 };
    let log_spot = log_moneyness(row.spot, row.strike);
    let m = forward_log(row, log_spot, 1.0);
    if !m.fraction.is_finite() {
        return None;
    }
    let premium = if row.volatility == 0.0 {
        if sign * m.fraction <= 0.0 {
            return Some(0.0);
        }
        let (leg, rate) = if call {
            (row.spot, row.dividend_yield)
        } else {
            (row.strike, row.rate)
        };
        (-Scaled::from(row.years) * rate).exponential() * leg * one_minus_exp_minus(m.abs())
    } else {
        let live = Live::new(row, log_spot, m, sign);
        let larger_leg = if call {
            live.delta() * row.spot
        } else {
            -live.strike_probability() * row.strike
        };
        larger_leg * one_minus_exp_minus(live.gap())
    };
    let price = premium.value();
    (price.is_finite() && price >= 0.0).then_some(price)
}

pub(super) fn evaluate(row: &EuropeanInput<f64>, fields: GreekSet) -> GreekValues<f64> {
    let mut output = GreekValues::empty(fields);
    if row.position_size == 0.0 {
        for field in fields.iter() {
            if field == GreekField::Lambda {
                output.set_undefined(field);
            } else {
                output.set_value(field, 0.0);
            }
        }
        return output;
    }
    let sign = if row.style == OptionStyle::Call {
        1.0
    } else {
        -1.0
    };
    let log_spot = log_moneyness(row.spot, row.strike);
    let m = forward_log(row, log_spot, 1.0);
    let live = (row.years > 0.0 && row.volatility > 0.0).then(|| Live::new(row, log_spot, m, sign));
    for field in fields.iter() {
        let result = match &live {
            Some(kernels) => kernels.field(field),
            None => deterministic(row, m, sign, field),
        };
        match result.map(Scaled::value) {
            Some(x) if x.is_finite() => output.set_value(field, x),
            Some(_) => output.set_unrepresentable(field),
            None => output.set_undefined(field),
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::super::GreekValue;
    use super::*;
    use GreekField::*;

    fn call() -> EuropeanInput<f64> {
        EuropeanInput {
            spot: 100.0,
            strike: 100.0,
            years: 1.0,
            volatility: 0.2,
            rate: 0.0,
            dividend_yield: 0.0,
            position_size: 1.0,
            style: OptionStyle::Call,
        }
    }

    fn close(result: &GreekValues<f64>, field: GreekField, expected: f64, relative: f64) {
        let GreekValue::Value(actual) = result.get(field) else {
            panic!("{field:?} missing: {:?}", result.get(field));
        };
        assert!(
            (actual - expected).abs() <= expected.abs() * relative,
            "{field:?}: {actual:e} versus {expected:e}"
        );
    }

    #[test]
    fn forward_log_keeps_the_residual_of_rounded_rates() {
        // References use the exact binary64 inputs at 95 decimal digits.
        // In the first row the rate differs from log(2) by -2.319e-17.
        for (spot, strike, rate, vol, expected) in [
            (1.0, 2.0, std::f64::consts::LN_2, 1e-16, 0.4083060242112357),
            (
                1.0,
                2.0,
                std::f64::consts::LN_2,
                1e-18,
                2.841093703877742e-119,
            ),
            (100.0, 110.0, 0.09531017980432487, 1e-16, 0.5216412232548826),
        ] {
            let row = EuropeanInput {
                spot,
                strike,
                rate,
                volatility: vol,
                ..call()
            };
            close(
                &evaluate(&row, GreekSet::DELTA_GAMMA),
                Delta,
                expected,
                1e-12,
            );
        }
        let deterministic = EuropeanInput {
            spot: 1.0,
            strike: 2.0,
            rate: std::f64::consts::LN_2,
            volatility: 0.0,
            ..call()
        };
        close(
            &evaluate(&deterministic, GreekSet::DELTA_GAMMA),
            Delta,
            0.0,
            0.0,
        );
    }

    #[test]
    fn unresolved_sub_double_double_forward_does_not_invent_a_kink() {
        let row = EuropeanInput {
            spot: 1.0,
            strike: 2.0,
            rate: std::f64::consts::LN_2,
            dividend_yield: -2.319_046_813_846_299_6e-17,
            volatility: 0.0,
            ..call()
        };
        let result = evaluate(&row, GreekSet::ALL);
        assert_eq!(result.get(Delta), GreekValue::Unrepresentable);
        assert_eq!(result.get(Lambda), GreekValue::Unrepresentable);
        close(&result, Gamma, 0.0, 0.0);
    }

    #[test]
    fn wing_mills_gaps_match_binary128_on_both_sides_of_the_shortcut() {
        // Binary128 log(erfc(-y1/sqrt(2))/erfc(-y2/sqrt(2))) + (y1²-y2²)/2.
        for (mid, width, expected) in [
            (-4.125, 0.001, 2.1990951087202653e-4),
            (-8.125, 0.01118034, 1.3372008754551322e-3),
            (-16.125, 0.01118034, 6.881210088996629e-4),
            (-31.75, 0.5, 1.571726282827759e-2),
            (4.125, 0.001, 4.125080541995291e-3),
            (4.125, 0.125, 5.156351729680115e-1),
            (8.25, 0.5, 4.125000000000001),
            (-16.125, 0.00099, 6.093_193_701_879_963e-5),
            (-32.5, 0.5, 1.5355921738385408e-2),
        ] {
            let midpoint = Scaled::from(mid);
            let width = Scaled::from(width);
            for style in [-1.0, 1.0] {
                let half = width * (style * 0.5);
                let gap = elasticity_gap(
                    midpoint * width * style,
                    width,
                    midpoint,
                    midpoint + half,
                    midpoint - half,
                )
                .value();
                assert!(
                    (gap - expected).abs() <= 1e-13 * expected,
                    "{gap:e} vs {expected:e}"
                );
            }
        }
    }

    #[test]
    fn binary_exponent_reconstruction_preserves_subnormal_and_extreme_inputs() {
        for x in [
            f64::from_bits(1),
            f64::from_bits(3),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            0.125,
            3.0,
            f64::MAX,
        ] {
            for signed in [-x, x] {
                assert_eq!(Scaled::from(signed).value().to_bits(), signed.to_bits());
            }
        }
    }

    #[test]
    fn elasticity_survives_underflow_of_both_cash_legs() {
        // Reference from a 95-digit asymptotic normal tail expansion.
        for (style, spot, expected) in [
            (OptionStyle::Call, 50.0, 6934.855396647361),
            (OptionStyle::Put, 200.0, -6933.855396647361),
        ] {
            let row = EuropeanInput {
                style,
                spot,
                volatility: 0.01,
                ..call()
            };
            let result = evaluate(&row, GreekSet::ALL);
            close(&result, Delta, 0.0, 0.0);
            close(&result, Lambda, expected, 1e-13);
        }
    }

    #[test]
    fn large_negative_rates_cancel_in_the_discounted_density_exponent() {
        // Exact binary inputs, independently evaluated with 80 decimal digits.
        for (volatility, rate, expected) in [
            (10_000_000_007.0, -1.25000000175e19, 1.3189967671392036e98),
            (
                100_000_001.0,
                -1_250_000_025_000_000.0,
                3.5206532324364624e-9,
            ),
        ] {
            let row = EuropeanInput {
                spot: 1.0,
                strike: 1.0,
                rate,
                dividend_yield: rate,
                volatility,
                ..call()
            };
            let result = evaluate(&row, GreekSet::ALL);
            close(&result, Gamma, expected, 1e-13);
            close(&result, DualGamma, expected, 1e-13);
            let factor = volatility.mul_add(volatility * 0.125, rate);
            close(&result, Color, -expected * (0.5 + factor) / DAYS, 1e-13);
            close(
                &result,
                Veta,
                expected * volatility * (0.5 - factor) / (100.0 * VETA_SCALE),
                1e-13,
            );
            close(&result, Lambda, 1.0, 1e-13);
        }
    }

    #[test]
    fn unresolved_theta_and_alpha_agree_at_a_cancelling_financing_rate() {
        for yield_rate in [0.19407966442898292, 0.19407966442898295, 0.194079664428983] {
            for size in [1.0, -37.0] {
                let row = EuropeanInput {
                    volatility: 0.3,
                    rate: 0.05,
                    dividend_yield: yield_rate,
                    position_size: size,
                    ..call()
                };
                let result = evaluate(&row, GreekSet::ALL);
                assert_eq!(result.get(Theta), GreekValue::Unrepresentable);
                assert_eq!(result.get(Alpha), GreekValue::Unrepresentable);
                assert!(matches!(result.get(Gamma), GreekValue::Value(x) if x != 0.0));
            }
        }
    }

    #[test]
    fn alpha_factors_out_discounts_beyond_the_floating_range() {
        let row = EuropeanInput {
            spot: 1.0,
            strike: 1.0,
            rate: 1e6,
            dividend_yield: 1e6,
            volatility: 10.0,
            ..call()
        };
        let result = evaluate(&row, GreekSet::ALL);
        close(&result, Gamma, 0.0, 0.0);
        close(&result, Theta, 0.0, 0.0);
        close(&result, Alpha, 5.426529339866856e-11, 1e-13);
    }

    #[test]
    fn cash_weight_rescues_a_gaussian_that_underflows_by_itself() {
        let row = EuropeanInput {
            spot: 1e300,
            strike: 2e300,
            volatility: 0.0165,
            ..call()
        };
        let result = evaluate(&row, GreekSet::ALL);
        close(&result, Vega, 3.475003640773459e-86, 1e-12);
    }

    #[test]
    fn narrow_width_preserves_volatility_derivatives_and_elasticity() {
        let row = EuropeanInput {
            volatility: 1e-300,
            ..call()
        };
        let result = evaluate(&row, GreekSet::ALL);
        close(&result, Vera, -0.19947114020071635, 1e-14);
        close(&result, Ultima, -0.09973557010035818, 1e-14);
        close(&result, Lambda, 1.2533141373155003e300, 1e-14);
    }

    #[test]
    fn deterministic_kink_keeps_first_volatility_derivatives_and_rejects_curvature() {
        let row = EuropeanInput {
            volatility: 0.0,
            position_size: -3.0,
            ..call()
        };
        let result = evaluate(&row, GreekSet::ALL);
        close(&result, Delta, -1.5, 0.0);
        close(&result, DualDelta, 1.5, 0.0);
        close(&result, Vega, -3.0 * INV_SQRT_TAU, 1e-15);
        close(&result, Vanna, -1.5 * INV_SQRT_TAU, 1e-15);
        close(&result, Vomma, 0.0, 0.0);
        close(&result, Vera, 1.5 * INV_SQRT_TAU, 1e-15);
        close(&result, Ultima, 0.75 * INV_SQRT_TAU, 1e-15);
        for field in [DualGamma, Gamma, Speed, Lambda, Alpha, Rho, RhoD] {
            assert_eq!(result.get(field), GreekValue::Undefined, "{field:?}");
        }
        let expired = evaluate(&EuropeanInput { years: 0.0, ..row }, GreekSet::ALL);
        close(&expired, Delta, -1.5, 0.0);
        close(&expired, DualDelta, 1.5, 0.0);
        for field in [Vega, Gamma, Speed, Parmicharma] {
            close(&expired, field, 0.0, 0.0);
        }
    }

    #[test]
    fn deterministic_payoff_uses_forward_moneyness_and_position_sign() {
        // The positive carry makes this below-strike call exercise in the
        // deterministic forward. The interest and dividend derivatives differ.
        let row = EuropeanInput {
            spot: 98.0,
            volatility: 0.0,
            rate: 0.08,
            dividend_yield: 0.01,
            position_size: -2.0,
            ..call()
        };
        let result = evaluate(&row, GreekSet::ALL);
        let dq = (-0.01f64).exp();
        let dr = (-0.08f64).exp();
        close(&result, Delta, -2.0 * dq, 1e-14);
        close(&result, Rho, -2.0 * dr, 1e-14);
        close(&result, RhoD, 1.96 * dq, 1e-14);
        close(
            &result,
            Lambda,
            (98.0 * dq) / (98.0 * dq - 100.0 * dr),
            1e-14,
        );
    }
}
