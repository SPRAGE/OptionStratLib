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
        lambda_gap: f64,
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
            save!(Lambda, common.lambda_with_gap(lambda_gap));
        }
        (columns, finite.bitmask())
    }
}

// At |d| <= 16 both tail probabilities and densities are normal in f64.
// Inputs::regular also bounds discount exponents, notionals and total width.
const WIDENED_MAX_D: f64 = 16.0;

// The relative gap in the cash legs must exceed this fraction times
// (1 + OTM argument squared). This bounds error amplification before
// rounding elasticity to f32. Native f64 callers retain the stricter guard.
const WIDENED_LAMBDA_GAP: f64 = 1e-6;

type WiderRetry<T, const N: usize> =
    fn(&Plan, &[Inputs; N], &[f64; N]) -> [Option<GreekValues<T>>; N];

#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "each source column has four lanes; the destination is explicitly f32 and checked after narrowing"
)]
fn widened_f32(
    plan: &Plan,
    inputs: &[Inputs; 8],
    sizes: &[f64; 8],
) -> [Option<GreekValues<f32>>; 8] {
    let mut results = [None; 8];
    for ((part, weights), output) in inputs
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sizes.as_chunks::<4>().0)
        .zip(results.as_chunks_mut::<4>().0)
    {
        let common = BlackScholes::<wide::f64x4, 4>::new::<true>(part, plan.needs);
        let (d1, d2) = common.arguments();
        let (columns, mut finite) =
            plan.evaluate(&common, wide::f64x4::new(*weights), WIDENED_LAMBDA_GAP);
        for (lane, ((slot, d1), d2)) in output
            .iter_mut()
            .zip(d1.to_array())
            .zip(d2.to_array())
            .enumerate()
        {
            if finite & 1 != 0 && d1.abs() <= WIDENED_MAX_D && d2.abs() <= WIDENED_MAX_D {
                let values = std::array::from_fn(|field| columns[field][lane] as f32);
                if values.iter().all(|x| x.is_finite()) {
                    *slot = Some(GreekValues {
                        requested: plan.fields,
                        valued: plan.fields,
                        failed: GreekSet::EMPTY,
                        values,
                    });
                }
            }
            finite >>= 1;
        }
    }
    results
}

pub(super) fn batch_f32(
    input: &[EuropeanInput<f32>],
    fields: GreekSet,
    out: &mut Vec<RowResult<f32>>,
) {
    run::<wide::f32x8, 8>(
        input,
        fields,
        out,
        GreekBatchPrecision::F32x8,
        scalar_f32,
        Some(widened_f32),
    );
}

pub(super) fn batch_f64(
    input: &[EuropeanInput<f64>],
    fields: GreekSet,
    out: &mut Vec<RowResult<f64>>,
) {
    run::<wide::f64x4, 4>(
        input,
        fields,
        out,
        GreekBatchPrecision::F64x4,
        scalar_f64,
        None,
    );
}

fn run<V: Packed<N>, const N: usize>(
    input: &[EuropeanInput<V::Lane>],
    fields: GreekSet,
    out: &mut Vec<RowResult<V::Lane>>,
    precision: GreekBatchPrecision,
    scalar: ScalarRetry<V::Lane>,
    wider: Option<WiderRetry<V::Lane, N>>,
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
        let (columns, mut finite) = plan.evaluate(&common, V::pack(sizes), V::MIN_RELATIVE_GAP);
        let mut widened = None;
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
            } else if let Some(retry) = wider
                && usable
                && x.abs() <= WIDENED_MAX_D
                && y.abs() <= WIDENED_MAX_D
            {
                // Only the failed row consumes the retry. Good neighbors keep their
                // original f32 values, including at the end of a partial pack.
                let wide = widened.get_or_insert_with(|| retry(&plan, &inputs, &sizes));
                let recovered = wide.get(lane).copied().flatten();
                out.push(recovered.map_or_else(|| scalar(row, fields), Ok));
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
    fn moderate_wings_widen_and_ill_conditioned_elasticity_retries() {
        use GreekField::Lambda;
        let wing = EuropeanInput {
            spot: 100.0_f32,
            strike: 116.0,
            years: 0.05,
            volatility: 0.05,
            rate: 0.0,
            dividend_yield: 0.0,
            position_size: 1.0,
            style: OptionStyle::Call,
        };
        let outer = EuropeanInput {
            strike: 122.0,
            ..wing
        };
        let narrow = EuropeanInput {
            years: 1.0,
            volatility: 0.0011,
            strike: 101.65,
            ..wing
        };
        let failure = FloatGreeksError::InvalidStrike;
        let fields = GreekSet::EMPTY.with(Lambda);
        let mut output = Vec::new();
        run::<wide::f32x8, 8>(
            &[wing, outer, narrow],
            fields,
            &mut output,
            GreekBatchPrecision::F32x8,
            |_, _| Err(FloatGreeksError::InvalidStrike),
            Some(widened_f32),
        );
        // Independent binary128 price and delta give 1201.114502386854 for the
        // exact binary32 inputs. The other rows exceed the argument or gap limit.
        assert_eq!(
            output[0].unwrap().get(Lambda),
            super::super::GreekValue::Value(1201.1145)
        );
        assert_eq!(output[1], Err(failure));
        assert_eq!(output[2], Err(failure));

        // The unit density rounds to zero in f32. Position weighting in the
        // widened pack preserves the binary128 reference rounded to f32.
        let sized = EuropeanInput {
            strike: 85.0,
            position_size: 1e8,
            ..wing
        };
        let fields = GreekSet::EMPTY.with(GreekField::Gamma);
        output.clear();
        run::<wide::f32x8, 8>(
            &[sized],
            fields,
            &mut output,
            GreekBatchPrecision::F32x8,
            |_, _| Err(FloatGreeksError::InvalidStrike),
            Some(widened_f32),
        );
        assert_eq!(
            output[0].unwrap().get(GreekField::Gamma),
            super::super::GreekValue::Value(f32::from_bits(0x002e_e492))
        );
    }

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
                Some(widened_f32),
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
