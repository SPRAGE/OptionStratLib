//! Field-selective packed evaluation for the checked floating-point API.

use super::{
    EuropeanInput, FloatGreeksError, GreekField, GreekSet, GreekValues, scalar_f32, scalar_f64,
};
use crate::greeks::GreekBatchPrecision;
use crate::greeks::batch::{
    Inputs,
    kernel::{BlackScholes, Packed, Requirements},
};
use optionstratlib_core::model::OptionStyle;

type RowResult<T> = Result<GreekValues<T>, FloatGreeksError>;
type ScalarRetry<T> = fn(&EuropeanInput<T>, GreekSet) -> RowResult<T>;

/// Dependencies and tail checks are derived from the selection once per batch.
/// Only the selected equations can invalidate a packed row.
struct Plan {
    fields: GreekSet,
    needs: Requirements,
    check_d1: bool,
    check_d2: bool,
}

impl Plan {
    fn new(fields: GreekSet) -> Self {
        use GreekField::{
            Alpha, Charm, Delta, DualDelta, DualGamma, Gamma, Lambda, Parmicharma, Rho, RhoD,
            Speed, Theta, Vega, Vera,
        };
        let mut plan = Self {
            fields,
            needs: Requirements::default(),
            check_d1: false,
            check_d2: false,
        };
        for field in fields.iter() {
            plan.needs.spot_probability |= matches!(
                field,
                Delta | Theta | RhoD | Alpha | Charm | Lambda | Parmicharma
            );
            plan.needs.spot_density |=
                !matches!(field, Delta | Rho | RhoD | Lambda | DualDelta | DualGamma);
            plan.needs.strike_probability |=
                matches!(field, Theta | Rho | Alpha | Lambda | DualDelta);
            plan.needs.strike_discount |= plan.needs.strike_probability || field == DualGamma;
            plan.check_d1 |= !matches!(field, Rho | DualDelta | DualGamma);
            plan.check_d2 |= !matches!(field, Delta | Gamma | Vega | RhoD | Speed | Vera);
        }
        plan
    }

    // Each formula is a direct call so the compiler can inline its packed arithmetic.
    // Accumulate the finite predicate across every selected column before unpacking rows.
    #[allow(
        clippy::arithmetic_side_effects,
        reason = "all arithmetic here acts on checked IEEE floating-point lanes"
    )]
    fn evaluate<V: Packed<N>, const N: usize>(
        &self,
        common: &BlackScholes<V, N>,
        weight: V,
    ) -> ([[V::Lane; N]; GreekField::FIELDS.len()], u32) {
        let mut columns = [[V::Lane::default(); N]; GreekField::FIELDS.len()];
        let mut finite = V::splat(0.0).finite_mask();
        macro_rules! save {
            ($field:ident, $value:expr) => {{
                let value = $value;
                finite = finite & value.finite_mask();
                // The enum discriminant is a constant for each macro expansion.
                const { assert!((GreekField::$field as usize) < GreekField::FIELDS.len()) }; // scan-banned: allow -- compile-time proof of index bounds
                #[allow(
                    clippy::indexing_slicing,
                    reason = "the field index is statically bounds-checked above"
                )]
                {
                    columns[GreekField::$field as usize] = value.lanes();
                }
            }};
        }
        macro_rules! weighted {
            ($($field:ident => $formula:ident),+ $(,)?) => {$(
                if self.fields.contains(GreekField::$field) {
                    save!($field, common.$formula() * weight);
                }
            )+};
        }
        weighted!(
            Delta => delta,
            Gamma => gamma,
            Vega => vega,
            Rho => rho,
            RhoD => rho_d,
            Vanna => vanna,
            Vomma => vomma,
            Veta => veta,
            Charm => charm,
            Color => color,
            DualDelta => dual_delta,
            DualGamma => dual_gamma,
            Speed => speed,
            Zomma => zomma,
            Ultima => ultima,
            Vera => vera,
            Parmicharma => parmicharma,
        );
        if self.fields.contains(GreekField::Theta) || self.fields.contains(GreekField::Alpha) {
            let theta = common.theta();
            if self.fields.contains(GreekField::Theta) {
                save!(Theta, theta * weight);
            }
            if self.fields.contains(GreekField::Alpha) {
                save!(Alpha, common.gamma() / theta);
            }
        }
        if self.fields.contains(GreekField::Lambda) {
            save!(Lambda, common.lambda());
        }
        (columns, finite.bitmask())
    }
}

pub(super) fn batch_f32(
    input: &[EuropeanInput<f32>],
    fields: GreekSet,
    out: &mut Vec<RowResult<f32>>,
) {
    run::<wide::f32x8, 8>(input, fields, out, GreekBatchPrecision::F32x8, scalar_f32);
}

pub(super) fn batch_f64(
    input: &[EuropeanInput<f64>],
    fields: GreekSet,
    out: &mut Vec<RowResult<f64>>,
) {
    run::<wide::f64x4, 4>(input, fields, out, GreekBatchPrecision::F64x4, scalar_f64);
}

fn run<V: Packed<N>, const N: usize>(
    input: &[EuropeanInput<V::Lane>],
    fields: GreekSet,
    out: &mut Vec<RowResult<V::Lane>>,
    precision: GreekBatchPrecision,
    scalar: ScalarRetry<V::Lane>,
) {
    if fields == GreekSet::EMPTY {
        out.extend(input.iter().map(|row| scalar(row, fields)));
        return;
    }
    let plan = Plan::new(fields);
    for chunk in input.chunks(N) {
        let mut inputs = [Inputs::PADDING; N];
        let mut sizes = [0.0; N];
        let mut accepted = [false; N];
        for (((slot, size), usable), row) in inputs
            .iter_mut()
            .zip(&mut sizes)
            .zip(&mut accepted)
            .zip(chunk)
        {
            let values = Inputs {
                spot: row.spot.into(),
                strike: row.strike.into(),
                time: row.years.into(),
                volatility: row.volatility.into(),
                rate: row.rate.into(),
                dividend: row.dividend_yield.into(),
                call: row.style == OptionStyle::Call,
            };
            let signed_size = row.position_size.into();
            if values.regular(signed_size, precision) {
                *slot = values;
                *size = signed_size;
                *usable = true;
            }
        }
        if !accepted.iter().any(|&ok| ok) {
            out.extend(chunk.iter().map(|row| scalar(row, fields)));
            continue;
        }
        let common = BlackScholes::<V, N>::new::<true>(&inputs, plan.needs);
        let (d1, d2) = common.arguments();
        let (columns, mut finite) = plan.evaluate(&common, V::pack(sizes));
        for (lane, (((row, usable), x), y)) in chunk
            .iter()
            .zip(accepted)
            .zip(d1.unpack())
            .zip(d2.unpack())
            .enumerate()
        {
            let regular = usable
                && finite & 1 != 0
                && (!plan.check_d1 || x.abs() <= 5.0)
                && (!plan.check_d2 || y.abs() <= 5.0);
            finite >>= 1;
            if regular {
                #[allow(
                    clippy::indexing_slicing,
                    reason = "from_fn covers exactly the column count; this input chunk has at most N lanes"
                )]
                let values = std::array::from_fn(|field| columns[field][lane]);
                out.push(Ok(GreekValues {
                    requested: fields,
                    valued: fields,
                    failed: GreekSet::EMPTY,
                    values,
                }));
            } else {
                out.push(scalar(row, fields));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_requested_cancellations_retry_the_individual_lane() {
        let ordinary = EuropeanInput {
            spot: 100.0_f32,
            strike: 95.0,
            years: 1.0,
            volatility: 0.2,
            rate: 0.0,
            dividend_yield: 0.0,
            position_size: 1.0,
            style: OptionStyle::Call,
        };
        // At this strike the two terms of speed cancel while delta is well conditioned.
        let speed_root = EuropeanInput {
            strike: 106.183_655,
            ..ordinary
        };
        let input = [ordinary, speed_root, ordinary];
        let mut output = Vec::new();
        let mut probe = |fields| {
            output.clear();
            run::<wide::f32x8, 8>(
                &input,
                fields,
                &mut output,
                GreekBatchPrecision::F32x8,
                |_, _| Err(FloatGreeksError::InvalidStrike),
            );
            output.iter().map(Result::is_ok).collect::<Vec<_>>()
        };
        assert_eq!(probe(GreekSet::DELTA_GAMMA), [true, true, true]);
        assert_eq!(
            probe(GreekSet::DELTA_GAMMA.with(GreekField::Speed)),
            [true, false, true]
        );
    }
}
