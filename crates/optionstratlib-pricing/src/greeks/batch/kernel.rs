//! Packed Black–Scholes sensitivities for one long unit of each contract.

// These operators act on IEEE floating-point lanes. The batch adapter checks
// each output and retries exceptional contracts with the checked scalar API.
#![allow(
    clippy::arithmetic_side_effects,
    reason = "the only arithmetic operators here are floating-point lane operations"
)]

use super::{Inputs, UnitDeltaGamma, UnitEuropean, UnitGreeks};
use statrs::function::erf::erfc;
use std::ops::{Add, BitAnd, Div, Mul, Neg, Sub};

/// The vector operations used by both instantiations of the same formulas.
pub(in crate::greeks) trait Packed<const N: usize>:
    Copy
    + BitAnd<Output = Self>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Minimum resolvable difference as a fraction of the gross terms. This
    /// bounds how much rounding in a sum can be amplified by its cancellation.
    const MIN_RELATIVE_GAP: f64;
    type Lane: Copy + Default + Into<f64>;
    fn pack(lanes: [f64; N]) -> Self;
    fn lanes(self) -> [Self::Lane; N];
    fn all_zero(self) -> bool;
    fn finite_mask(self) -> Self;
    fn bitmask(self) -> u32;
    fn unpack(self) -> [f64; N] {
        self.lanes().map(Into::into)
    }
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

    fn float_cdf(self) -> Self;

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
    ($vector:ty, $lane:ty, $width:literal, $min_gap:expr, $convert:expr, $float_cdf:expr) => {
        impl Packed<$width> for $vector {
            const MIN_RELATIVE_GAP: f64 = $min_gap;

            type Lane = $lane;

            fn pack(lanes: [f64; $width]) -> Self {
                Self::new(lanes.map($convert))
            }
            fn float_cdf(self) -> Self {
                ($float_cdf)(self)
            }
            fn lanes(self) -> [Self::Lane; $width] {
                self.to_array()
            }
            fn all_zero(self) -> bool {
                self.simd_eq(<$vector>::splat(0.0)).all()
            }
            fn finite_mask(self) -> Self {
                self.is_finite()
            }
            fn bitmask(self) -> u32 {
                self.to_bitmask()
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

/// Integrate the normal density's Taylor series on the central interval.
/// For |x| <= 1.125 the first omitted term is below 1.1e-9. The multiply-add
/// sequence runs entirely in f32. Each lane outside this interval uses the
/// signed erfc tail, independently of the other contracts in the batch.
fn central_cdf_f32(x: wide::f32x8) -> wide::f32x8 {
    use wide::f32x8;
    let central = x.abs().simd_le(f32x8::splat(1.125));
    if central.none() {
        return x.normal_cdf();
    }
    let center_x = central.select(x, f32x8::splat(0.0));
    const DENSITY_AT_ZERO: f64 = 0.398_942_280_401_432_7;
    // For n=8..0 the coefficients are phi(0) * (-1)^n / (2^n * n! * (2n+1)).
    let square = center_x * center_x;
    let mut p = f32x8::splat(narrow(DENSITY_AT_ZERO / 175_472_640.0));
    for denominator in [
        -9_676_800.0,
        599_040.0,
        -42_240.0,
        3_456.0,
        -336.0,
        40.0,
        -6.0,
        1.0,
    ] {
        p = p.mul_add(square, f32x8::splat(narrow(DENSITY_AT_ZERO / denominator)));
    }
    let center = p.mul_add(center_x, f32x8::splat(0.5));
    if central.all() {
        return center;
    }
    let mut lanes = center.to_array();
    for (value, argument) in lanes.iter_mut().zip(x.to_array()) {
        if !(-1.125..=1.125).contains(&argument) {
            *value = narrow(0.5 * erfc(-f64::from(argument) / std::f64::consts::SQRT_2));
        }
    }
    f32x8::new(lanes)
}

impl_packed!(
    wide::f64x4,
    f64,
    4,
    1.0 / 512.0,
    std::convert::identity,
    <wide::f64x4 as Packed<4>>::normal_cdf
);
impl_packed!(wide::f32x8, f32, 8, 1.0 / 64.0, narrow, central_cdf_f32);

/// The two normal CDFs and two discount factors can be selected independently.
/// The float dispatcher derives these requirements once for each batch.
#[derive(Clone, Copy, Default)]
pub(in crate::greeks) struct Requirements {
    pub(in crate::greeks) spot_probability: bool,
    pub(in crate::greeks) spot_density: bool,
    pub(in crate::greeks) strike_probability: bool,
    pub(in crate::greeks) strike_discount: bool,
}

impl Requirements {
    const SNAPSHOT: Self = Self {
        spot_probability: true,
        spot_density: true,
        strike_probability: true,
        strike_discount: true,
    };
    const DELTA_GAMMA: Self = Self {
        spot_probability: true,
        spot_density: true,
        strike_probability: false,
        strike_discount: false,
    };
}

pub(in crate::greeks) struct BlackScholes<V, const N: usize> {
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
    checked_d1: V,
    checked_d2: V,
    strike_discount: V,
    strike_probability: V,
    discounted_pdf: V,
    delta: V,
    gamma: V,
    vega: V,
    slope: V,
    slope_scale: V,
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
    pub(in crate::greeks) fn new<const FLOAT_API: bool>(
        rows: &[Inputs; N],
        needs: Requirements,
    ) -> Self {
        let cdf = |x: V| {
            if FLOAT_API {
                x.float_cdf()
            } else {
                x.normal_cdf()
            }
        };
        let load = |field: fn(&Inputs) -> f64| V::pack(rows.each_ref().map(field));
        let spot = load(|r| r.spot);
        let strike = load(|r| r.strike);
        let time = load(|r| r.time);
        let discount = |annual_rate: V| {
            if FLOAT_API && annual_rate.all_zero() {
                V::splat(1.0)
            } else {
                (-annual_rate * time).exponential()
            }
        };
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
        let zero = V::splat(0.0);
        let dividend_discount = if needs.spot_density || needs.spot_probability {
            discount(dividend)
        } else {
            zero
        };
        let discounted_pdf = if needs.spot_density {
            dividend_discount * d1.normal_pdf()
        } else {
            zero
        };
        let delta = if needs.spot_probability {
            style * dividend_discount * cdf(style * d1)
        } else {
            zero
        };
        let strike_discount = if needs.strike_discount {
            discount(rate)
        } else {
            zero
        };
        let strike_probability = if needs.strike_probability {
            style * strike_discount * cdf(style * d2)
        } else {
            zero
        };
        let gamma = discounted_pdf / (spot * total_vol);
        let vega = spot * discounted_pdf * sqrt_time / V::splat(100.0);
        let drift = carry * sqrt_time / volatility;
        let half_d2 = V::splat(0.5) * d2;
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
            checked_d1: d1.checked_difference(argument_scale),
            checked_d2: d2.checked_difference(argument_scale),
            strike_discount,
            strike_probability,
            discounted_pdf,
            delta,
            gamma,
            vega,
            slope: drift - half_d2,
            slope_scale: drift.abs() + half_d2.abs(),
        }
    }

    /// Returns the unguarded normal arguments. Each formula applies the
    /// cancellation checks for the actual factors of that Greek.
    pub(in crate::greeks) fn arguments(&self) -> (V, V) {
        (self.d1, self.d2)
    }

    pub(in crate::greeks) fn delta(&self) -> V {
        self.delta
    }
    pub(in crate::greeks) fn gamma(&self) -> V {
        self.gamma
    }
    pub(in crate::greeks) fn vega(&self) -> V {
        self.vega
    }

    pub(in crate::greeks) fn theta(&self) -> V {
        let carry_leg = self.dividend * (self.spot * self.delta);
        let rate_leg = self.rate * (self.strike * self.strike_probability);
        let decay =
            self.spot * self.discounted_pdf * self.volatility / (V::splat(2.0) * self.sqrt_time);
        let annual = carry_leg - rate_leg - decay;
        annual.checked_difference(carry_leg.abs() + rate_leg.abs() + decay) / V::splat(365.0)
    }

    pub(in crate::greeks) fn rho(&self) -> V {
        self.time * (self.strike * self.strike_probability) / V::splat(100.0)
    }

    pub(in crate::greeks) fn rho_d(&self) -> V {
        -self.time * (self.spot * self.delta) / V::splat(100.0)
    }

    pub(in crate::greeks) fn vanna(&self) -> V {
        -self.discounted_pdf * self.checked_d2 / self.volatility
    }

    pub(in crate::greeks) fn vomma(&self) -> V {
        self.vega * (self.checked_d1 * self.checked_d2) / self.volatility
    }

    pub(in crate::greeks) fn veta(&self) -> V {
        let one = V::splat(1.0);
        let two_t = V::splat(2.0) * self.time;
        let product = self.checked_d1 * self.checked_d2;
        let carry_slope = self.carry * self.checked_d1 / self.total_vol;
        let net = self.dividend + carry_slope - (one + product) / two_t;
        let gross = self.dividend.abs() + carry_slope.abs() + (one + product.abs()) / two_t;
        -self.vega * net.checked_difference(gross) / V::splat(252.0 * 100.0)
    }

    pub(in crate::greeks) fn charm(&self) -> V {
        let dividend_delta = self.dividend * self.delta;
        let net = dividend_delta - self.discounted_pdf * self.slope / self.time;
        net.checked_difference(
            dividend_delta.abs() + self.discounted_pdf * self.slope_scale / self.time,
        ) / V::splat(365.0)
    }

    pub(in crate::greeks) fn color(&self) -> V {
        let one = V::splat(1.0);
        let two = V::splat(2.0);
        let net = one + two * (self.dividend * self.time + self.checked_d1 * self.slope);
        let gross = one
            + two * (self.dividend.abs() * self.time + self.checked_d1.abs() * self.slope_scale);
        -self.gamma * net.checked_difference(gross) / (two * self.time * V::splat(365.0))
    }

    pub(in crate::greeks) fn dual_delta(&self) -> V {
        -self.strike_probability
    }

    pub(in crate::greeks) fn dual_gamma(&self) -> V {
        self.strike_discount * self.d2.normal_pdf() / (self.strike * self.total_vol)
    }

    pub(in crate::greeks) fn lambda(&self) -> V {
        self.lambda_with_gap(V::MIN_RELATIVE_GAP)
    }

    pub(in crate::greeks) fn lambda_with_gap(&self, minimum_gap: f64) -> V {
        let cash_delta = self.spot * self.delta;
        let cash_strike = self.strike * self.dual_delta();
        let premium = cash_delta + cash_strike;
        // Relative error in the OTM tail increases with the squared argument.
        let zero = V::splat(0.0);
        let wing = self.style.select_greater(zero, -self.d2, self.d1);
        let tail_square = wing.select_greater(zero, wing * wing, zero);
        let floor = (cash_delta.abs() + cash_strike.abs())
            * (V::splat(1.0) + tail_square)
            * V::splat(minimum_gap);
        premium.select_greater(floor, cash_delta / premium, V::splat(f64::NAN))
    }

    pub(in crate::greeks) fn speed(&self) -> V {
        let one = V::splat(1.0);
        let x = self.checked_d1 / self.total_vol;
        -self.gamma * (one + x).checked_difference(one + x.abs()) / self.spot
    }

    pub(in crate::greeks) fn zomma(&self) -> V {
        let one = V::splat(1.0);
        let product = self.checked_d1 * self.checked_d2;
        self.gamma * (product - one).checked_difference(product.abs() + one) / self.volatility
    }

    pub(in crate::greeks) fn ultima(&self) -> V {
        let x = self.checked_d1 / self.volatility;
        let y = self.checked_d2 / self.volatility;
        let squares = self.vega * x * x + self.vega * y * y;
        let cross = self.vega * x * y * (V::splat(1.0) - self.checked_d1 * self.checked_d2);
        -(squares + cross).checked_difference(squares.abs() + cross.abs())
    }

    pub(in crate::greeks) fn vera(&self) -> V {
        -self.vega * (self.checked_d1 / self.volatility) * self.sqrt_time
    }

    pub(in crate::greeks) fn parmicharma(&self) -> V {
        let d1 = self.checked_d1;
        let drift_yield = V::splat(2.0) * self.dividend * self.time;
        let quarter_d1 = d1 / V::splat(4.0);
        let curvature = quarter_d1 - self.slope * (V::splat(1.0) + drift_yield + d1 * self.slope);
        let gross = quarter_d1.abs()
            + self.slope_scale * (V::splat(1.0) + drift_yield.abs() + d1.abs() * self.slope_scale);
        let days = self.time * V::splat(365.0);
        let daily_yield = self.dividend / V::splat(365.0);
        let yield_term = self.delta * daily_yield * daily_yield;
        (yield_term + self.discounted_pdf * curvature / days / days)
            .checked_difference(yield_term.abs() + self.discounted_pdf * gross / days / days)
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
        let delta = self.delta();
        let gamma = self.gamma();
        let theta = self.theta();
        let vega = self.vega();
        let rho = self.rho();
        let rho_d = self.rho_d();
        let vanna = self.vanna();
        let vomma = self.vomma();
        let veta = self.veta();
        let charm = self.charm();
        let color = self.color();
        let d1 = self.checked_d1;
        let d2 = self.checked_d2;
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
        let lambda = self.lambda();
        let dual_delta = self.dual_delta();
        let dual_gamma = self.dual_gamma();
        let speed = self.speed();
        let zomma = self.zomma();
        let ultima = self.ultima();
        let vera = self.vera();
        let parmicharma = self.parmicharma();
        let d1 = self.checked_d1;
        let d2 = self.checked_d2;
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
    BlackScholes::<wide::f64x4, 4>::new::<false>(rows, Requirements::SNAPSHOT).standard()
}

pub(super) fn f32x8(rows: &[Inputs; 8]) -> [UnitGreeks; 8] {
    BlackScholes::<wide::f32x8, 8>::new::<false>(rows, Requirements::SNAPSHOT).standard()
}

pub(super) fn delta_gamma_f64x4(rows: &[Inputs; 4]) -> [UnitDeltaGamma; 4] {
    BlackScholes::<wide::f64x4, 4>::new::<false>(rows, Requirements::DELTA_GAMMA).delta_gamma()
}

pub(super) fn delta_gamma_f32x8(rows: &[Inputs; 8]) -> [UnitDeltaGamma; 8] {
    BlackScholes::<wide::f32x8, 8>::new::<false>(rows, Requirements::DELTA_GAMMA).delta_gamma()
}

pub(super) fn european_f64x4(rows: &[Inputs; 4]) -> [UnitEuropean; 4] {
    BlackScholes::<wide::f64x4, 4>::new::<false>(rows, Requirements::SNAPSHOT).european()
}

pub(super) fn european_f32x8(rows: &[Inputs; 8]) -> [UnitEuropean; 8] {
    BlackScholes::<wide::f32x8, 8>::new::<false>(rows, Requirements::SNAPSHOT).european()
}

#[cfg(test)]
mod central_cdf_tests {
    use super::*;

    #[test]
    fn central_f32_cdf_tracks_rounded_erfc_and_preserves_mixed_wings() {
        let reference = |x: f32| narrow(0.5 * erfc(-f64::from(x) / std::f64::consts::SQRT_2));
        const STEPS: u32 = 262_144;
        let mut previous = 0.0;
        for base in (0..STEPS).step_by(8) {
            let args =
                std::array::from_fn(|i| -1.125 + 2.25 * (base as f32 + i as f32) / STEPS as f32);
            let result = central_cdf_f32(wide::f32x8::new(args)).to_array();
            for (x, actual) in args.into_iter().zip(result) {
                assert!(actual >= previous);
                assert!(
                    actual.to_bits().abs_diff(reference(x).to_bits()) <= 4,
                    "x={x}"
                );
                previous = actual;
            }
        }
        let mixed = [
            -12.,
            -1.125_f32.next_up(),
            -1.125,
            -0.,
            0.,
            1.125,
            1.125_f32.next_up(),
            12.,
        ];
        assert_eq!(
            central_cdf_f32(wide::f32x8::new(mixed)).to_array(),
            mixed.map(|x| if x.abs() <= 1.125 {
                central_cdf_f32(wide::f32x8::splat(x)).to_array()[0]
            } else {
                reference(x)
            })
        );
    }
}
