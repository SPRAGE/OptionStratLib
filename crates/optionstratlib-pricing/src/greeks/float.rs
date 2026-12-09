//! Checked floating-point Greeks for European vanilla contracts.
//!
//! Inputs use caller-supplied year fractions and continuously compounded signed
//! rates and yields. Choose the fields once for a batch. With the `simd` feature,
//! ordinary contracts share a packed evaluation. An `f32` row that loses precision
//! can retry in `f64x4` when its normal arguments, cash-leg cancellation, and
//! selected outputs are within range. Deeper wings and ill-conditioned rows use
//! the extended-range scalar calculation. Each row keeps its precision choice
//! across batch sizes and neighboring contracts. Results use the requested output
//! precision. The portable scalar path uses the same field definitions.
//!
//! At expiry the spot and strike deltas use the midpoint of the two payoff
//! slopes at the strike. With time remaining and zero volatility, the same
//! convention applies at the discounted forward kink. For example, with zero
//! rates a unit ATM call has delta 0.5 and a put has delta −0.5. The legacy
//! Decimal spot delta uses zero for both at expiry and the exercised slope
//! at zero volatility for a live ATM option. The float API reports individual
//! undefined ratios and derivatives through [`GreekValue::Undefined`].
//!
//! ```
//! use optionstratlib_core::model::OptionStyle;
//! use optionstratlib_pricing::greeks::float::{
//!     EuropeanInput, GreekField, GreekSet, GreekValue, european_greeks_f32_into,
//! };
//!
//! let call = EuropeanInput {
//!     spot: 100.0, strike: 105.0, years: 0.125, volatility: 0.24,
//!     rate: 0.03, dividend_yield: -0.005, position_size: 1.0,
//!     style: OptionStyle::Call,
//! };
//! let fields = GreekSet::DELTA_GAMMA.with(GreekField::Vega);
//! let mut output = Vec::new();
//! european_greeks_f32_into(&[call], fields, &mut output);
//! let row = output[0]?;
//! assert!(matches!(row.get(GreekField::Delta), GreekValue::Value(x) if x > 0.0));
//! assert_eq!(row.get(GreekField::Rho), GreekValue::NotRequested);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

/// A row validation error from the [pricing error module](crate::error::FloatGreeksError).
pub type FloatGreeksError = crate::error::FloatGreeksError;
use optionstratlib_core::error::DecimalError;
use optionstratlib_core::model::{OptionStyle, decimal::f64_to_decimal};
use rust_decimal::Decimal;

mod scalar;
pub(crate) use scalar::unit_premium;
#[cfg(feature = "simd")]
mod simd;

/// An independent European position. All numeric fields use the chosen input precision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EuropeanInput<T> {
    /// Positive spot price in currency per underlying unit.
    pub spot: T,
    /// Positive strike in the same currency units.
    pub strike: T,
    /// Time remaining in years, including fractional days. Zero denotes expiry.
    pub years: T,
    /// Annualized volatility as a fraction, e.g. `0.20` for 20%. Zero is supported.
    pub volatility: T,
    /// Signed annual continuously compounded interest rate.
    pub rate: T,
    /// Signed annual continuously compounded dividend yield. The carry is rate minus yield.
    pub dividend_yield: T,
    /// Signed quantity times contract size. Use one for a unit long option.
    pub position_size: T,
    /// Call or put.
    pub style: OptionStyle,
}

/// A named sensitivity. Units match OptionStratLib's European scalar calculations.
/// Strike derivatives hold spot and carry parameters fixed.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum GreekField {
    /// Price change per spot unit.
    Delta,
    /// Change in delta per spot unit.
    Gamma,
    /// Price change per elapsed calendar day (365 days per year).
    Theta,
    /// Price change per one percentage point of annual volatility.
    Vega,
    /// Price change per one percentage point of interest rate with spot and yield fixed.
    Rho,
    /// Price change per one percentage point of dividend yield with spot and rate fixed.
    RhoD,
    /// Gamma divided by daily theta. Zero for zero gamma, undefined for nonzero gamma and zero theta.
    Alpha,
    /// Change in delta per unit of decimal volatility.
    Vanna,
    /// Change in the crate's vega per unit of decimal volatility.
    Vomma,
    /// Time sensitivity of the crate's vega, scaled by 1/(252 × 100).
    Veta,
    /// Change in delta per elapsed calendar day.
    Charm,
    /// Change in gamma per calendar day of increasing time remaining.
    Color,
    /// Percentage price change per percentage spot change, undefined for zero position value.
    Lambda,
    /// Price change per strike unit.
    DualDelta,
    /// Second price derivative with respect to strike.
    DualGamma,
    /// Change in gamma per spot unit.
    Speed,
    /// Change in gamma per unit of decimal volatility.
    Zomma,
    /// Change in vomma per unit of decimal volatility.
    Ultima,
    /// Change in the crate's rho per unit of decimal volatility.
    Vera,
    /// Change in daily charm per elapsed calendar day.
    Parmicharma,
}

impl GreekField {
    const FIELDS: [Self; 20] = [
        Self::Delta,
        Self::Gamma,
        Self::Theta,
        Self::Vega,
        Self::Rho,
        Self::RhoD,
        Self::Alpha,
        Self::Vanna,
        Self::Vomma,
        Self::Veta,
        Self::Charm,
        Self::Color,
        Self::Lambda,
        Self::DualDelta,
        Self::DualGamma,
        Self::Speed,
        Self::Zomma,
        Self::Ultima,
        Self::Vera,
        Self::Parmicharma,
    ];

    const fn bit(self) -> u32 {
        1 << self as u8
    }
}

/// A set of fields shared by every row in a batch. The default is the empty set.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GreekSet(u32);

impl GreekSet {
    /// Select no fields.
    pub const EMPTY: Self = Self(0);
    /// The spot delta and gamma pair.
    pub const DELTA_GAMMA: Self = Self::EMPTY.with(GreekField::Delta).with(GreekField::Gamma);
    /// The twelve fields in [`super::Greek`].
    pub const STANDARD: Self = Self(GreekField::Lambda.bit() - 1);
    /// The eight fields in [`super::EuropeanGreeks`].
    pub const ADDITIONAL: Self = Self(Self::ALL.0 & !Self::STANDARD.0);
    /// All twenty European sensitivities.
    pub const ALL: Self = Self((1 << GreekField::FIELDS.len()) - 1);

    /// Return the set with this field included.
    #[must_use]
    pub const fn with(self, field: GreekField) -> Self {
        Self(self.0 | field.bit())
    }

    /// Return the set with this field excluded.
    #[must_use]
    pub const fn without(self, field: GreekField) -> Self {
        Self(self.0 & !field.bit())
    }

    /// Whether this field was selected.
    #[must_use]
    pub const fn contains(self, field: GreekField) -> bool {
        self.0 & field.bit() != 0
    }

    /// Iterate over the selected fields in declaration order.
    pub fn iter(self) -> impl Iterator<Item = GreekField> {
        GreekField::FIELDS
            .into_iter()
            .filter(move |&field| self.contains(field))
    }
}

impl FromIterator<GreekField> for GreekSet {
    fn from_iter<I: IntoIterator<Item = GreekField>>(fields: I) -> Self {
        fields.into_iter().fold(Self::EMPTY, Self::with)
    }
}

/// Value or availability of one field, independent of the other selected fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GreekValue<T> {
    /// The caller did not request this field.
    NotRequested,
    /// The sensitivity has no defined finite derivative or ratio at the input.
    Undefined,
    /// The numerical value could not be represented or resolved in this precision.
    Unrepresentable,
    /// A finite value, including an actual zero.
    Value(T),
}

/// The selected fields of one valid input. Use [`Self::get`] to read a sensitivity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreekValues<T> {
    requested: GreekSet,
    valued: GreekSet,
    failed: GreekSet,
    values: [T; GreekField::FIELDS.len()],
}

impl<T: Copy> GreekValues<T> {
    /// The selection used to compute this row.
    pub const fn fields(&self) -> GreekSet {
        self.requested
    }

    /// Read the value or its field-specific status.
    #[allow(
        clippy::indexing_slicing,
        reason = "GreekField discriminants index the fixed field array"
    )]
    pub fn get(&self, field: GreekField) -> GreekValue<T> {
        if !self.requested.contains(field) {
            GreekValue::NotRequested
        } else if self.valued.contains(field) {
            GreekValue::Value(self.values[field as usize])
        } else if self.failed.contains(field) {
            GreekValue::Unrepresentable
        } else {
            GreekValue::Undefined
        }
    }
}

impl<T: Copy + Default> GreekValues<T> {
    fn empty(fields: GreekSet) -> Self {
        Self {
            requested: fields,
            valued: GreekSet::EMPTY,
            failed: GreekSet::EMPTY,
            values: [T::default(); GreekField::FIELDS.len()],
        }
    }

    #[allow(
        clippy::indexing_slicing,
        reason = "all GreekField discriminants fit the fixed array"
    )]
    fn set_value(&mut self, field: GreekField, value: T) {
        self.values[field as usize] = value;
        self.valued = self.valued.with(field);
        self.failed = self.failed.without(field);
    }

    fn set_undefined(&mut self, field: GreekField) {
        self.valued = self.valued.without(field);
        self.failed = self.failed.without(field);
    }

    fn set_unrepresentable(&mut self, field: GreekField) {
        self.valued = self.valued.without(field);
        self.failed = self.failed.with(field);
    }
}

impl<T: Into<f64> + Copy> GreekValues<T> {
    /// Convert the finite selected results to Decimal, preserving all field statuses.
    /// Decimal conversion rounds the computed floating-point values.
    ///
    /// # Errors
    /// Returns a conversion error if a finite value lies outside the Decimal range.
    pub fn try_to_decimal(&self) -> Result<GreekValues<Decimal>, DecimalError> {
        let mut output = GreekValues::empty(self.requested);
        output.failed = self.failed;
        for field in self.valued.iter() {
            if let GreekValue::Value(value) = self.get(field) {
                output.set_value(field, f64_to_decimal(value.into())?);
            }
        }
        Ok(output)
    }
}

impl EuropeanInput<f64> {
    fn validate(&self) -> Result<(), FloatGreeksError> {
        if !self.spot.is_finite() || self.spot <= 0.0 {
            return Err(FloatGreeksError::InvalidSpot);
        }
        if !self.strike.is_finite() || self.strike <= 0.0 {
            return Err(FloatGreeksError::InvalidStrike);
        }
        if !self.years.is_finite() || self.years < 0.0 {
            return Err(FloatGreeksError::InvalidYears);
        }
        if !self.volatility.is_finite() || self.volatility < 0.0 {
            return Err(FloatGreeksError::InvalidVolatility);
        }
        if !self.rate.is_finite() {
            return Err(FloatGreeksError::NonFiniteRate);
        }
        if !self.dividend_yield.is_finite() {
            return Err(FloatGreeksError::NonFiniteDividendYield);
        }
        if !self.position_size.is_finite() {
            return Err(FloatGreeksError::NonFinitePositionSize);
        }
        Ok(())
    }
}

impl EuropeanInput<f32> {
    fn widen(&self) -> EuropeanInput<f64> {
        EuropeanInput {
            spot: self.spot.into(),
            strike: self.strike.into(),
            years: self.years.into(),
            volatility: self.volatility.into(),
            rate: self.rate.into(),
            dividend_yield: self.dividend_yield.into(),
            position_size: self.position_size.into(),
            style: self.style,
        }
    }
}

fn scalar_f64(
    row: &EuropeanInput<f64>,
    fields: GreekSet,
) -> Result<GreekValues<f64>, FloatGreeksError> {
    row.validate()?;
    if fields == GreekSet::EMPTY {
        return Ok(GreekValues::empty(fields));
    }
    Ok(scalar::evaluate(row, fields))
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the f32 return precision is explicit and overflow is checked"
)]
fn scalar_f32(
    row: &EuropeanInput<f32>,
    fields: GreekSet,
) -> Result<GreekValues<f32>, FloatGreeksError> {
    let wide = scalar_f64(&row.widen(), fields)?;
    let mut out = GreekValues::empty(fields);
    out.failed = wide.failed;
    for field in wide.valued.iter() {
        if let GreekValue::Value(value) = wide.get(field) {
            let value = value as f32;
            if value.is_finite() {
                out.set_value(field, value);
            } else {
                out.set_unrepresentable(field);
            }
        }
    }
    Ok(out)
}

/// Evaluate a batch in single precision; one result per input in the original order.
pub fn european_greeks_f32(
    input: &[EuropeanInput<f32>],
    fields: GreekSet,
) -> Vec<Result<GreekValues<f32>, FloatGreeksError>> {
    let mut output = Vec::new();
    european_greeks_f32_into(input, fields, &mut output);
    output
}

/// Evaluate a batch in double precision; one result per input in the original order.
pub fn european_greeks_f64(
    input: &[EuropeanInput<f64>],
    fields: GreekSet,
) -> Vec<Result<GreekValues<f64>, FloatGreeksError>> {
    let mut output = Vec::new();
    european_greeks_f64_into(input, fields, &mut output);
    output
}

/// Replace the contents of `output` with the checked single-precision batch.
/// Existing capacity is reused. An invalid row leaves other positions available.
pub fn european_greeks_f32_into(
    input: &[EuropeanInput<f32>],
    fields: GreekSet,
    output: &mut Vec<Result<GreekValues<f32>, FloatGreeksError>>,
) {
    output.clear();
    output.reserve(input.len());
    #[cfg(feature = "simd")]
    simd::batch_f32(input, fields, output);
    #[cfg(not(feature = "simd"))]
    output.extend(input.iter().map(|row| scalar_f32(row, fields)));
}

/// Replace the contents of `output` with the checked double-precision batch.
/// Existing capacity is reused. An invalid row leaves other positions available.
pub fn european_greeks_f64_into(
    input: &[EuropeanInput<f64>],
    fields: GreekSet,
    output: &mut Vec<Result<GreekValues<f64>, FloatGreeksError>>,
) {
    output.clear();
    output.reserve(input.len());
    #[cfg(feature = "simd")]
    simd::batch_f64(input, fields, output);
    #[cfg(not(feature = "simd"))]
    output.extend(input.iter().map(|row| scalar_f64(row, fields)));
}
