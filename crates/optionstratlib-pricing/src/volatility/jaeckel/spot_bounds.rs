//! Compensated discounted price bounds for binary64 spot premiums.
//!
//! Even accurately rounded spot and strike present values can lose the entire
//! time value when subtracted from each other and the observed premium. For
//! example, for S=100, K=99 and equal carry the intrinsic is exp(-rT), while
//! independently rounding 100 exp(-rT) and 99 exp(-rT) introduces spot-sized
//! rounding errors. Retain low parts of the discounts until after subtraction.

use super::{FloatIvError, OptionStyle, OtmQuote, positive_finite};

pub(super) fn needs_compensation(price: f64, upper: f64, other: f64) -> bool {
    // sqrt(f64::EPSILON): ordinary spot quotes use the direct arithmetic;
    // recompute when subtraction can lose half the significant bits or more.
    const BAND: f64 = 1.490_116_119_384_765_6e-8;
    (upper - price).abs() <= BAND * upper
        || (price - (upper - other)).abs() <= BAND * upper.max(other)
}

pub(super) fn quote(
    price: f64,
    spot: f64,
    strike: f64,
    years: f64,
    rate: f64,
    dividend_yield: f64,
    style: OptionStyle,
) -> Result<OtmQuote, FloatIvError> {
    let spot_pv = discounted(spot, dividend_yield, years);
    let strike_pv = discounted(strike, rate, years);
    let (upper, other) = match style {
        OptionStyle::Call => (spot_pv, strike_pv),
        OptionStyle::Put => (strike_pv, spot_pv),
    };
    if !positive_finite(upper.hi) || !positive_finite(other.hi) {
        return Err(FloatIvError::NumericalFailure);
    }
    let spread = upper.sub(other);
    let premium = Pair::from(price);
    let gap = upper.sub(premium);
    let time_value = if spread.hi <= 0.0 {
        price
    } else if gap.hi <= price {
        other.sub(gap).hi
    } else {
        premium.sub(spread).hi
    };
    if gap.hi <= 0.0 || time_value <= 0.0 {
        return Err(FloatIvError::InvalidPrice);
    }
    Ok(OtmQuote {
        small: upper.hi.min(other.hi),
        large: upper.hi.max(other.hi),
        strike_distance: spread.hi.abs(),
        gap: gap.hi,
        time_value,
        near_cap: gap.hi < time_value,
    })
}

/// A rounded number and its rounding residual. Error-free sums and fused
/// products preserve about twice the ordinary precision for normal operands.
#[derive(Clone, Copy)]
struct Pair {
    hi: f64,
    lo: f64,
}

impl From<f64> for Pair {
    fn from(hi: f64) -> Self {
        Self { hi, lo: 0.0 }
    }
}

impl Pair {
    fn sum(a: f64, b: f64) -> Self {
        let hi = a + b;
        let v = hi - a;
        Self {
            hi,
            lo: (a - (hi - v)) + (b - v),
        }
    }

    fn add(self, b: Self) -> Self {
        let sum = Self::sum(self.hi, b.hi);
        Self::sum(sum.hi, (self.lo + b.lo) + sum.lo)
    }

    fn sub(self, b: Self) -> Self {
        self.add(Self {
            hi: -b.hi,
            lo: -b.lo,
        })
    }

    fn mul(self, b: Self) -> Self {
        let hi = self.hi * b.hi;
        let error = self.hi.mul_add(b.hi, -hi) + (self.hi * b.lo + self.lo * b.hi);
        Self::sum(hi, error)
    }

    fn div_by_integer(self, denominator: u32) -> Self {
        let d = f64::from(denominator);
        let hi = self.hi / d;
        Self::sum(hi, ((-hi).mul_add(d, self.hi) + self.lo) / d)
    }
}

/// Range reduction by exact powers of two brings |x| <= 1/8. The Taylor
/// remainder after 20 terms is below 1e-38 there. Keeping the low parts
/// through repeated squaring avoids the error of a rounded exp(x).
fn discounted(leg: f64, rate: f64, years: f64) -> Pair {
    if rate == 0.0 {
        return Pair::from(leg);
    }
    let mut x = Pair::from(-rate).mul(Pair::from(years));
    let mut halves = 0u32;
    // A representable positive leg discounted to another occupies an exponent
    // interval shorter than 1500 (ln(f64::MAX) - ln(the smallest subnormal)).
    for count in 1..=14 {
        if x.hi.abs() <= 0.125 {
            break;
        }
        x = x.mul(Pair::from(0.5));
        halves = count;
    }
    let mut term = Pair::from(1.0);
    let mut factor = term;
    for n in 1..=20 {
        term = term.mul(x).div_by_integer(n);
        factor = factor.add(term);
        if term.hi.abs() < f64::EPSILON * f64::EPSILON {
            break;
        }
    }
    // Apply at most four finite factors directly to the leg. The full
    // discount may overflow or underflow even when the final product fits.
    for _ in 2..halves {
        factor = factor.mul(factor);
    }
    let mut pv = Pair::from(leg);
    for _ in 0..(1 << halves.min(2)) {
        pv = pv.mul(factor);
    }
    pv
}
