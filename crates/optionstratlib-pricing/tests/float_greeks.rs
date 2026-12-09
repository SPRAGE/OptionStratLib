//! Public checked-float API contracts, used with and without SIMD.

use optionstratlib_core::model::{
    ExpirationDate, OptionStyle, OptionType, Options, Positive, Side,
};
use optionstratlib_pricing::greeks::Greeks;
use optionstratlib_pricing::greeks::float::{
    EuropeanInput, FloatGreeksError, GreekField, GreekSet, GreekValue, GreekValues,
    european_greeks_f32, european_greeks_f32_into, european_greeks_f64, european_greeks_f64_into,
};
use rust_decimal::prelude::ToPrimitive;
use rust_decimal_macros::dec;

fn sample() -> EuropeanInput<f64> {
    EuropeanInput {
        spot: 111.0,
        strike: 105.0,
        years: 0.15,
        volatility: 0.27,
        rate: -0.01,
        dividend_yield: 0.03,
        position_size: -25.0,
        style: OptionStyle::Put,
    }
}

fn single(x: EuropeanInput<f64>) -> EuropeanInput<f32> {
    EuropeanInput {
        spot: x.spot as f32,
        strike: x.strike as f32,
        years: x.years as f32,
        volatility: x.volatility as f32,
        rate: x.rate as f32,
        dividend_yield: x.dividend_yield as f32,
        position_size: x.position_size as f32,
        style: x.style,
    }
}

fn value<T: Copy + std::fmt::Debug>(row: &GreekValues<T>, field: GreekField) -> T {
    match row.get(field) {
        GreekValue::Value(v) => v,
        other => panic!("expected finite {field:?}, got {other:?}"),
    }
}

fn close(x: f64, expected: f64, rel: f64, abs: f64) {
    assert!(
        (x - expected).abs() <= abs + rel * expected.abs(),
        "got {x:e}, expected {expected:e}"
    );
}

#[test]
fn every_field_agrees_with_the_decimal_position_contract() {
    use GreekField::*;
    let p = |v| Positive::new_decimal(v).unwrap();
    let mut option = Options::new(
        OptionType::European,
        Side::Short,
        "sample".into(),
        p(dec!(105)),
        ExpirationDate::Days(p(dec!(54.75))),
        p(dec!(0.27)),
        p(dec!(2.5)),
        p(dec!(111)),
        dec!(-0.01),
        OptionStyle::Put,
        p(dec!(0.03)),
        None,
    );
    option.contract_size = p(dec!(10));
    let g = option.greeks().unwrap();
    let e = option.european_greeks().unwrap();
    let reference = [
        (Delta, g.delta),
        (Gamma, g.gamma),
        (Theta, g.theta),
        (Vega, g.vega),
        (Rho, g.rho),
        (RhoD, g.rho_d),
        (Alpha, g.alpha),
        (Vanna, g.vanna),
        (Vomma, g.vomma),
        (Veta, g.veta),
        (Charm, g.charm),
        (Color, g.color),
        (Lambda, e.lambda.unwrap()),
        (DualDelta, e.dual_delta),
        (DualGamma, e.dual_gamma),
        (Speed, e.speed),
        (Zomma, e.zomma),
        (Ultima, e.ultima),
        (Vera, e.vera),
        (Parmicharma, e.parmicharma),
    ];
    let inputs = [sample(); 9];
    let doubles = european_greeks_f64(&inputs, GreekSet::ALL);
    let singles = european_greeks_f32(&inputs.map(single), GreekSet::ALL);
    for (a, b) in doubles.iter().zip(&singles) {
        for (field, expected) in reference {
            let expected = expected.to_f64().unwrap();
            close(value(a.as_ref().unwrap(), field), expected, 2e-11, 3e-14);
            close(
                f64::from(value(b.as_ref().unwrap(), field)),
                expected,
                1e-5,
                2e-8,
            );
        }
    }
}

#[test]
fn selection_validity_reuse_and_short_vectors() {
    use GreekField::*;
    assert_eq!(GreekSet::STANDARD.iter().count(), 12);
    assert_eq!(GreekSet::ADDITIONAL.iter().count(), 8);
    assert_eq!(GreekSet::ALL.iter().count(), 20);
    let selected: GreekSet = [Delta, Gamma, Lambda, Delta].into_iter().collect();
    assert_eq!(selected, GreekSet::DELTA_GAMMA.with(Lambda));
    let good = sample();
    let zero_position = EuropeanInput {
        position_size: 0.0,
        ..good
    };
    let mut inputs = [good; 11];
    inputs[1].strike = 0.0;
    inputs[8] = zero_position;
    inputs[9].rate = f64::NAN;
    let mut buffer = Vec::with_capacity(20);
    let before = buffer.as_ptr();
    european_greeks_f64_into(&inputs, selected, &mut buffer);
    assert_eq!(buffer.as_ptr(), before);
    assert_eq!(buffer.len(), 11);
    assert_eq!(buffer[1], Err(FloatGreeksError::InvalidStrike));
    assert_eq!(buffer[9], Err(FloatGreeksError::NonFiniteRate));
    assert_eq!(buffer[0], buffer[10]);
    let zero = buffer[8].as_ref().unwrap();
    assert_eq!(zero.get(Delta), GreekValue::Value(0.0));
    assert_eq!(zero.get(Lambda), GreekValue::Undefined);
    assert_eq!(zero.get(Theta), GreekValue::NotRequested);
    let dec = zero.try_to_decimal().unwrap();
    assert_eq!(dec.get(Delta), GreekValue::Value(dec!(0)));
    assert_eq!(dec.get(Lambda), GreekValue::Undefined);
    assert_eq!(dec.get(Theta), GreekValue::NotRequested);
    european_greeks_f64_into(&inputs[..1], GreekSet::EMPTY, &mut buffer);
    assert_eq!(buffer.len(), 1);
    assert_eq!(buffer[0].as_ref().unwrap().fields(), GreekSet::EMPTY);
    european_greeks_f64_into(&[], selected, &mut buffer);
    assert!(buffer.is_empty());
    assert_eq!(buffer.as_ptr(), before);
    let mut floats = Vec::with_capacity(11);
    european_greeks_f32_into(&inputs.map(single), selected, &mut floats);
    assert_eq!(floats[0], floats[10]);
    assert_eq!(floats[1], Err(FloatGreeksError::InvalidStrike));
    assert_eq!(floats[9], Err(FloatGreeksError::NonFiniteRate));
}

#[test]
fn signed_yield_and_strike_greeks_follow_discounted_price() {
    use GreekField::*;
    let row = EuropeanInput {
        spot: 102.0,
        strike: 100.0,
        years: 0.4375,
        rate: 0.06,
        dividend_yield: -0.025,
        position_size: 1.0,
        style: OptionStyle::Call,
        ..sample()
    };
    let cdf = |x: f64| 0.5 * statrs::function::erf::erfc(-x / std::f64::consts::SQRT_2);
    let price = |strike: f64| {
        let width = row.volatility * row.years.sqrt();
        let d1 = ((row.spot / strike).ln() + (row.rate - row.dividend_yield) * row.years) / width
            + width / 2.;
        row.spot * (-row.dividend_yield * row.years).exp() * cdf(d1)
            - strike * (-row.rate * row.years).exp() * cdf(d1 - width)
    };
    let h = 0.005;
    let (left, mid, right) = (
        price(row.strike - h),
        price(row.strike),
        price(row.strike + h),
    );
    let result = european_greeks_f64(&[row], GreekSet::ALL)[0].unwrap();
    close(
        value(&result, DualDelta),
        (right - left) / (2. * h),
        2e-6,
        1e-10,
    );
    close(
        value(&result, DualGamma),
        (right - 2. * mid + left) / (h * h),
        2e-6,
        1e-10,
    );

    let deep = EuropeanInput {
        spot: 300.,
        strike: 10.,
        years: 1.,
        rate: 0.,
        dividend_yield: -0.10,
        ..row
    };
    let result = european_greeks_f64(&[deep], GreekSet::DELTA_GAMMA)[0].unwrap();
    close(value(&result, Delta), 0.1_f64.exp(), 1e-13, 1e-15);
}

#[test]
fn expiry_and_zero_volatility_keep_unrelated_fields_available() {
    use GreekField::*;
    let input = EuropeanInput {
        spot: 100.,
        strike: 100.,
        years: 0.,
        volatility: 0.2,
        rate: 0.,
        dividend_yield: 0.,
        position_size: 1.,
        style: OptionStyle::Call,
    };
    let expiry = european_greeks_f64(&[input], GreekSet::ALL)[0].unwrap();
    assert_eq!(expiry.get(Delta), GreekValue::Value(0.5));
    assert_eq!(expiry.get(DualDelta), GreekValue::Value(-0.5));
    assert_eq!(expiry.get(Gamma), GreekValue::Value(0.));
    assert_eq!(expiry.get(Lambda), GreekValue::Undefined);
    let kink = EuropeanInput {
        volatility: 0.,
        years: 1.,
        ..input
    };
    let kink = european_greeks_f64(&[kink], GreekSet::ALL)[0].unwrap();
    assert_eq!(kink.get(DualGamma), GreekValue::Undefined);
    assert_eq!(kink.get(Delta), GreekValue::Value(0.5));
    close(
        value(&kink, Vega),
        1.0 / (2. * std::f64::consts::PI).sqrt(),
        1e-14,
        0.,
    );
}

#[test]
fn overflow_is_reported_per_field_and_decimal_conversion_is_optional() {
    use GreekField::*;
    let row = EuropeanInput {
        spot: 1e30,
        strike: 1e30,
        position_size: 1e20,
        style: OptionStyle::Call,
        ..sample()
    };
    let selected = GreekSet::DELTA_GAMMA.with(Vega);
    let wide = european_greeks_f64(&[row], selected)[0].unwrap();
    assert!(wide.try_to_decimal().is_err());
    let narrow = european_greeks_f32(&[single(row)], selected)[0].unwrap();
    assert!(matches!(narrow.get(Delta),GreekValue::Value(v) if v.is_finite()));
    assert_eq!(narrow.get(Vega), GreekValue::Unrepresentable);
}

#[test]
fn payoff_kink_explicitly_uses_midpoint_spot_delta_in_float_api() {
    let input = EuropeanInput {
        spot: 100.0,
        strike: 100.0,
        years: 0.,
        volatility: 0.2,
        rate: 0.,
        dividend_yield: 0.,
        position_size: 1.,
        style: OptionStyle::Call,
    };
    for (style, sign) in [(OptionStyle::Call, 1.), (OptionStyle::Put, -1.)] {
        for (years, vol, legacy_delta) in [(0., 0.2, 0.), (1., 0., sign)] {
            let row = EuropeanInput {
                style,
                years,
                volatility: vol,
                ..input
            };
            let output = european_greeks_f64(&[row], GreekSet::DELTA_GAMMA);
            assert_eq!(
                value(output[0].as_ref().unwrap(), GreekField::Delta),
                sign / 2.
            );
            let p = |v| Positive::new(v).unwrap();
            let option = Options::new(
                OptionType::European,
                Side::Long,
                "kink".into(),
                p(100.),
                ExpirationDate::Days(p(years * 365.)),
                p(vol),
                p(1.),
                p(100.),
                dec!(0),
                style,
                p(0.),
                None,
            );
            assert_eq!(option.delta().unwrap().to_f64().unwrap(), legacy_delta);
        }
    }
}

#[test]
fn rows_have_identical_values_and_status_in_full_mixed_and_partial_packs() {
    let base = EuropeanInput {
        spot: 100.0_f32,
        strike: 100.,
        years: 0.5,
        volatility: 0.25,
        rate: 0.,
        dividend_yield: 0.,
        position_size: 1.,
        style: OptionStyle::Call,
    };
    let wing = EuropeanInput {
        strike: 205.,
        rate: 0.037,
        dividend_yield: -0.015,
        ..base
    };
    for strike in 94..108 {
        let row = EuropeanInput {
            strike: strike as f32,
            ..base
        };
        for fields in [GreekSet::DELTA_GAMMA, GreekSet::ALL] {
            let alone = european_greeks_f32(&[row], fields)[0];
            let full = european_greeks_f32(&[row; 8], fields);
            assert!(full.into_iter().all(|v| v == alone));
            for index in [0, 3, 7, 8] {
                let mut mixed = [wing; 9];
                mixed[index] = row;
                assert_eq!(
                    european_greeks_f32(&mixed, fields)[index],
                    alone,
                    "strike {strike} index {index}"
                );
            }
        }
    }
}

#[test]
fn moderate_wings_preserve_each_field_across_mixed_and_ragged_packs() {
    let call = EuropeanInput {
        spot: 100.0_f32,
        strike: 116.0,
        years: 0.05,
        volatility: 0.05,
        rate: -0.013,
        dividend_yield: 0.017,
        position_size: -3.,
        style: OptionStyle::Call,
    };
    let ordinary = EuropeanInput {
        strike: 100.,
        volatility: 0.25,
        years: 0.5,
        ..call
    };
    let outer = EuropeanInput {
        strike: 145.,
        ..call
    };
    let bad = EuropeanInput {
        years: -0.1,
        ..call
    };
    let put = EuropeanInput {
        strike: 86.,
        style: OptionStyle::Put,
        ..call
    };
    let mixed = [
        ordinary, outer, call, bad, put, call, ordinary, put, outer, call, bad,
    ];
    for fields in [GreekSet::ALL, GreekSet::EMPTY.with(GreekField::Lambda)] {
        let singles: Vec<_> = mixed
            .iter()
            .map(|row| european_greeks_f32(std::slice::from_ref(row), fields)[0])
            .collect();
        for width in [1, 3, 4, 5, 7, 8, 9, mixed.len()] {
            let batched: Vec<_> = mixed
                .chunks(width)
                .flat_map(|chunk| european_greeks_f32(chunk, fields))
                .collect();
            assert_eq!(batched, singles);
        }
    }
}
