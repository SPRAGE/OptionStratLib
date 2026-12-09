//! Packed Black–Scholes sensitivities for one long unit of each contract.

// These operators act on IEEE floating-point lanes. The batch adapter checks
// each output and retries exceptional contracts with the checked scalar API.
#![allow(
    clippy::arithmetic_side_effects,
    reason = "the only arithmetic operators here are floating-point lane operations"
)]

use super::{Inputs, UnitDeltaGamma, UnitEuropean, UnitGreeks};
use statrs::function::erf::erfc;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The vector operations used by both instantiations of the same formulas.
trait Packed<const N: usize>:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Minimum resolvable difference as a fraction of the gross terms. This
    /// bounds how much rounding in a sum can be amplified by its cancellation.
    const MIN_RELATIVE_GAP: f64;
    fn pack(lanes: [f64; N]) -> Self;
    fn unpack(self) -> [f64; N];
    fn abs(self) -> Self;
    fn root(self) -> Self;
    fn exponential(self) -> Self;
    fn log_one_plus(self) -> Self;
    fn select_greater(self, rhs: Self, yes: Self, no: Self) -> Self;

    fn splat(value: f64) -> Self {
        Self::pack([value; N])
    }

    fn checked_difference(self, gross: Self) -> Self {
        let floor = Self::splat(Self::MIN_RELATIVE_GAP) * gross;
        let checked = self
            .abs()
            .select_greater(floor, self, Self::splat(f64::NAN));
        gross.select_greater(Self::splat(0.0), checked, self)
    }

    fn normal_pdf(self) -> Self {
        let exponent = Self::splat(-0.5) * self * self;
        Self::splat(0.398_942_280_401_432_7) * exponent.exponential()
    }

    fn normal_cdf(self) -> Self {
        // Use the same erfc as scalar big_n. Evaluating the requested tail
        // directly preserves small put and call probabilities. wide has no erfc.
        Self::pack(
            self.unpack()
                .map(|x| 0.5 * erfc(-x / std::f64::consts::SQRT_2)),
        )
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "explicit single-precision batch"
)]
fn narrow(x: f64) -> f32 {
    x as f32
}

macro_rules! impl_packed {
    ($vector:ty, $width:literal, $min_gap:expr, $convert:expr, $widen:expr) => {
        impl Packed<$width> for $vector {
            const MIN_RELATIVE_GAP: f64 = $min_gap;

            fn pack(lanes: [f64; $width]) -> Self {
                Self::new(lanes.map($convert))
            }
            fn unpack(self) -> [f64; $width] {
                self.to_array().map($widen)
            }
            fn abs(self) -> Self {
                <$vector>::abs(self)
            }
            fn root(self) -> Self {
                self.sqrt() // scan-banned: allow -- IEEE vector sqrt on finite positive times
            }
            fn exponential(self) -> Self {
                self.exp() // scan-banned: allow -- IEEE vector exp; the adapter rejects non-finite lanes
            }
            fn log_one_plus(self) -> Self {
                <$vector>::ln_1p(self)
            }
            fn select_greater(self, rhs: Self, yes: Self, no: Self) -> Self {
                self.simd_gt(rhs).select(yes, no)
            }
        }
    };
}

impl_packed!(
    wide::f64x4,
    4,
    1.0 / 512.0,
    std::convert::identity,
    std::convert::identity
);
impl_packed!(wide::f32x8, 8, 1.0 / 64.0, narrow, f64::from);

struct BlackScholes<V, const N: usize> {
    spot: V,
    strike: V,
    time: V,
    volatility: V,
    rate: V,
    dividend: V,
    carry: V,
    style: V,
    sqrt_time: V,
    total_vol: V,
    d1: V,
    d2: V,
    argument_scale: V,
    discounted_pdf: V,
    delta: V,
    gamma: V,
}

// array::from_fn visits precisely the N valid indices of every unpacked column.
macro_rules! rows {
    ($result:ident { $($field:ident),+ $(,)? }) => {{
        $(let $field = $field.unpack();)+
        #[allow(clippy::indexing_slicing, reason = "each column and the result have the same fixed width")]
        let rows = std::array::from_fn(|i| $result { $($field: $field[i]),+ });
        rows
    }};
}

impl<V: Packed<N>, const N: usize> BlackScholes<V, N> {
    fn new(rows: &[Inputs; N]) -> Self {
        let load = |field: fn(&Inputs) -> f64| V::pack(rows.each_ref().map(field));
        let spot = load(|r| r.spot);
        let strike = load(|r| r.strike);
        let time = load(|r| r.time);
        let volatility = load(|r| r.volatility);
        let rate = load(|r| r.rate);
        let dividend = load(|r| r.dividend);
        let carry = load(|r| r.rate - r.dividend);
        let style = load(|r| if r.call { 1.0 } else { -1.0 });
        let sqrt_time = time.root();
        let total_vol = volatility * sqrt_time;

        // Preserve a small spot-strike difference before narrowing to f32.
        // Using the smaller price as divisor also avoids rounding 1+x to zero
        // when spot is far below strike.
        let relative_gap = load(|r| (r.spot - r.strike).abs() / r.spot.min(r.strike));
        let direction = load(|r| if r.spot >= r.strike { 1.0 } else { -1.0 });
        let log_moneyness = direction * relative_gap.log_one_plus();
        let carry_time = carry * time;
        let forward_moneyness = (log_moneyness + carry_time) / total_vol;
        let half_width = V::splat(0.5) * total_vol;
        let d1 = forward_moneyness + half_width;
        let d2 = forward_moneyness - half_width;
        let argument_scale = (log_moneyness.abs() + carry_time.abs()) / total_vol + half_width;
        let dividend_discount = (-dividend * time).exponential();
        let discounted_pdf = dividend_discount * d1.normal_pdf();
        let delta = style * dividend_discount * (style * d1).normal_cdf();
        let gamma = discounted_pdf / (spot * total_vol);
        Self {
            spot,
            strike,
            time,
            volatility,
            rate,
            dividend,
            carry,
            style,
            sqrt_time,
            total_vol,
            d1,
            d2,
            argument_scale,
            discounted_pdf,
            delta,
            gamma,
        }
    }

    fn vega(&self) -> V {
        self.spot * self.discounted_pdf * self.sqrt_time / V::splat(100.0)
    }

    /// Time times the derivative of d1 with respect to time remaining, and
    /// the sum of the two term magnitudes before they cancel.
    fn time_slope(&self) -> (V, V) {
        let drift = self.carry * self.sqrt_time / self.volatility;
        let half_d2 = V::splat(0.5) * self.d2;
        (drift - half_d2, drift.abs() + half_d2.abs())
    }

    fn signed_strike_probability(&self, discount: V) -> V {
        self.style * discount * (self.style * self.d2).normal_cdf()
    }

    fn delta_gamma(&self) -> [UnitDeltaGamma; N] {
        let Self {
            delta,
            gamma,
            d1,
            d2,
            ..
        } = *self;
        rows!(UnitDeltaGamma {
            delta,
            gamma,
            d1,
            d2
        })
    }

    fn standard(&self) -> [UnitGreeks; N] {
        let Self {
            spot,
            strike,
            time,
            volatility,
            rate,
            dividend,
            sqrt_time,
            total_vol,
            discounted_pdf,
            delta,
            gamma,
            ..
        } = *self;
        // Higher derivatives contain d1 and d2 as factors. A small probability
        // error acceptable for delta can otherwise dominate vera or vomma.
        let d1 = self.d1.checked_difference(self.argument_scale);
        let d2 = self.d2.checked_difference(self.argument_scale);
        let one = V::splat(1.0);
        let two = V::splat(2.0);
        let days_per_year = V::splat(365.0);
        let strike_probability = self.signed_strike_probability((-rate * time).exponential());
        let cash_delta = spot * delta;
        let strike_term = strike * strike_probability;
        let decay = spot * discounted_pdf * volatility / (two * sqrt_time);
        let carry_leg = dividend * cash_delta;
        let rate_leg = rate * strike_term;
        let annual_theta = carry_leg - rate_leg - decay;
        // Alpha divides gamma by theta. Re-evaluate a cancellation in scalar
        // precision before deciding if the scalar zero-theta sentinel applies.
        let theta = annual_theta.checked_difference(carry_leg.abs() + rate_leg.abs() + decay)
            / days_per_year;
        let vega = self.vega();
        let rho = time * strike_term / V::splat(100.0);
        let rho_d = -time * cash_delta / V::splat(100.0);
        let vanna = -discounted_pdf * d2 / volatility;
        let d1_d2 = d1 * d2;
        let vomma = vega * d1_d2 / volatility;
        let carry_slope = self.carry * d1 / total_vol;
        let veta_factor = dividend + carry_slope - (one + d1_d2) / (two * time);
        let veta_scale = dividend + carry_slope.abs() + (one + d1_d2.abs()) / (two * time);
        // vega is per volatility point; scalar veta has an additional
        // conversion to trading days and percent.
        let veta = -vega * veta_factor.checked_difference(veta_scale) / V::splat(252.0 * 100.0);
        let (slope, slope_scale) = self.time_slope();
        let dividend_delta = dividend * delta;
        let charm_net = dividend_delta - discounted_pdf * slope / time;
        let charm = charm_net
            .checked_difference(dividend_delta.abs() + discounted_pdf * slope_scale / time)
            / days_per_year;
        let color_factor = one + two * (dividend * time + d1 * slope);
        let color_scale = one + two * (dividend * time + d1.abs() * slope_scale);
        let color =
            -gamma * color_factor.checked_difference(color_scale) / (two * time * days_per_year);
        rows!(UnitGreeks {
            delta,
            gamma,
            theta,
            vega,
            rho,
            rho_d,
            vanna,
            vomma,
            veta,
            charm,
            color,
            d1,
            d2
        })
    }

    fn european(&self) -> [UnitEuropean; N] {
        let Self {
            spot,
            strike,
            time,
            volatility,
            rate,
            dividend,
            sqrt_time,
            total_vol,
            discounted_pdf,
            delta,
            gamma,
            ..
        } = *self;
        let d1 = self.d1.checked_difference(self.argument_scale);
        let d2 = self.d2.checked_difference(self.argument_scale);
        let one = V::splat(1.0);
        let discount = (-rate * time).exponential();
        let dual_delta = -self.signed_strike_probability(discount);
        let dual_gamma = discount * d2.normal_pdf() / (strike * total_vol);
        let cash_delta = spot * delta;
        let cash_strike = strike * dual_delta;
        let premium = cash_delta + cash_strike;
        // In the OTM tail even the individual CDFs have greater relative
        // sensitivity to a rounded argument. Condition the subtraction by
        // both cash leg magnitudes and the larger OTM argument.
        let zero = V::splat(0.0);
        let wing = self.style.select_greater(zero, -d2, d1);
        let tail_square = wing.select_greater(zero, wing * wing, zero);
        let premium_floor = (cash_delta.abs() + cash_strike.abs())
            * (one + tail_square)
            * V::splat(V::MIN_RELATIVE_GAP);
        let lambda =
            premium.select_greater(premium_floor, cash_delta / premium, V::splat(f64::NAN));
        let standardized_d1 = d1 / total_vol;
        let speed_factor = (one + standardized_d1).checked_difference(one + standardized_d1.abs());
        let speed = -gamma * speed_factor / spot;
        let d1_d2 = d1 * d2;
        let zomma_factor = (d1_d2 - one).checked_difference(d1_d2.abs() + one);
        let zomma = gamma * zomma_factor / volatility;
        let vega = self.vega();
        let d1_over_sigma = d1 / volatility;
        let d2_over_sigma = d2 / volatility;
        let squares = vega * d1_over_sigma * d1_over_sigma + vega * d2_over_sigma * d2_over_sigma;
        let cross = vega * d1_over_sigma * d2_over_sigma * (one - d1_d2);
        let ultima = -(squares + cross).checked_difference(squares.abs() + cross.abs());
        let vera = -vega * d1_over_sigma * sqrt_time;
        let (slope, slope_scale) = self.time_slope();
        let quarter_d1 = d1 / V::splat(4.0);
        let drift = one + V::splat(2.0) * dividend * time;
        let curvature = quarter_d1 - slope * (drift + d1 * slope);
        let curvature_scale = quarter_d1.abs() + slope_scale * (drift + d1.abs() * slope_scale);
        let days = time * V::splat(365.0);
        let daily_yield = dividend / V::splat(365.0);
        let yield_term = delta * daily_yield * daily_yield;
        let parmicharma = (yield_term + discounted_pdf * curvature / days / days)
            .checked_difference(yield_term.abs() + discounted_pdf * curvature_scale / days / days);
        rows!(UnitEuropean {
            lambda,
            dual_delta,
            dual_gamma,
            speed,
            zomma,
            ultima,
            vera,
            parmicharma,
            d1,
            d2
        })
    }
}

pub(super) fn f64x4(rows: &[Inputs; 4]) -> [UnitGreeks; 4] {
    BlackScholes::<wide::f64x4, 4>::new(rows).standard()
}

pub(super) fn f32x8(rows: &[Inputs; 8]) -> [UnitGreeks; 8] {
    BlackScholes::<wide::f32x8, 8>::new(rows).standard()
}

pub(super) fn delta_gamma_f64x4(rows: &[Inputs; 4]) -> [UnitDeltaGamma; 4] {
    BlackScholes::<wide::f64x4, 4>::new(rows).delta_gamma()
}

pub(super) fn delta_gamma_f32x8(rows: &[Inputs; 8]) -> [UnitDeltaGamma; 8] {
    BlackScholes::<wide::f32x8, 8>::new(rows).delta_gamma()
}

pub(super) fn european_f64x4(rows: &[Inputs; 4]) -> [UnitEuropean; 4] {
    BlackScholes::<wide::f64x4, 4>::new(rows).european()
}

pub(super) fn european_f32x8(rows: &[Inputs; 8]) -> [UnitEuropean; 8] {
    BlackScholes::<wide::f32x8, 8>::new(rows).european()
}
