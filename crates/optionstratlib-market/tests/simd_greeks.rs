#![cfg(feature = "simd")]

//! SIMD refreshes of both option styles across complete vectors and a remainder.

use optionstratlib_core::model::{ExpirationDate, Positive};
use optionstratlib_core::pos_or_panic;
use optionstratlib_market::chains::{OptionChain, OptionData};
use optionstratlib_pricing::greeks::GreekBatchPrecision;
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use std::ops::RangeInclusive;

fn chain(strikes: RangeInclusive<u32>) -> OptionChain {
    let mut chain = OptionChain::new(
        "TEST",
        Positive::HUNDRED,
        "2027-06-30".into(),
        Some(dec!(0.05)),
        Some(pos_or_panic!(0.02)),
    );
    for strike in strikes {
        chain.options.insert(OptionData {
            strike_price: Positive::new_decimal(strike.into()).unwrap(),
            implied_volatility: pos_or_panic!(0.25),
            call_bid: Some(Positive::ONE),
            call_ask: Some(Positive::TWO),
            put_bid: Some(Positive::ONE),
            put_ask: Some(Positive::TWO),
            symbol: Some(chain.symbol.clone()),
            expiration_date: Some(ExpirationDate::Days(pos_or_panic!(90.0))),
            underlying_price: Some(Box::new(chain.underlying_price)),
            risk_free_rate: chain.risk_free_rate,
            dividend_yield: chain.dividend_yield,
            ..Default::default()
        });
    }
    chain
}

fn assert_close(actual: Option<Decimal>, expected: Option<Decimal>, tolerance: Decimal) {
    match (actual, expected) {
        (Some(a), Some(b)) => assert!(
            (a - b).abs() <= tolerance * b.abs().max(Decimal::ONE),
            "{a} differs from {b}"
        ),
        _ => assert_eq!(actual, expected),
    }
}

#[test]
fn simd_refresh_preserves_style_mirrors_missing_inputs_and_expiry() {
    let mut original = chain(95..=105);
    original.try_update_greek_snapshots().unwrap();
    original.mutate_single_options(|row| {
        match row.strike_price.to_dec() {
            k if k == dec!(96) => {
                // An incomplete broker row can carry valid feed-supplied mirrors.
                row.symbol = None;
                row.delta_call = Some(dec!(0.71));
                row.gamma = Some(dec!(0.031));
            }
            k if k == dec!(99) => row.implied_volatility = Positive::ZERO,
            k if k == dec!(103) => row.expiration_date = Some(ExpirationDate::Days(Positive::ZERO)),
            _ => {}
        }
    });
    assert_eq!(original.options.len(), 11);
    let mut scalar = original.clone();
    scalar.try_update_greek_snapshots().unwrap();

    for (precision, tolerance) in [
        (GreekBatchPrecision::F64x4, dec!(1e-12)),
        (GreekBatchPrecision::F32x8, dec!(1e-5)),
    ] {
        let mut batch = original.clone();
        batch.try_update_greeks_simd(precision).unwrap();
        for ((data, reference), previous) in batch
            .options
            .iter()
            .zip(&scalar.options)
            .zip(&original.options)
        {
            assert_eq!(data.strike_price, reference.strike_price);
            assert_eq!(data.greeks_call, previous.greeks_call);
            assert_eq!(data.greeks_put, previous.greeks_put);
            assert_close(data.delta_call, reference.delta_call, tolerance);
            assert_close(data.delta_put, reference.delta_put, tolerance);
            assert_close(data.gamma, reference.gamma, tolerance);
        }

        batch.try_update_greek_snapshots_simd(precision).unwrap();
        assert_eq!(batch.options.len(), scalar.options.len());
        for (data, reference) in batch.options.iter().zip(&scalar.options) {
            assert_eq!(data.strike_price, reference.strike_price);
            assert_close(data.delta_call, reference.delta_call, tolerance);
            assert_close(data.delta_put, reference.delta_put, tolerance);
            assert_close(data.gamma, reference.gamma, tolerance);
            for (actual, expected, mirror) in [
                (&data.greeks_call, &reference.greeks_call, data.delta_call),
                (&data.greeks_put, &reference.greeks_put, data.delta_put),
            ] {
                assert_eq!(actual.is_some(), expected.is_some());
                if let (Some(actual), Some(expected)) = (actual, expected) {
                    assert_eq!(Some(actual.delta), mirror);
                    assert_eq!(Some(actual.gamma), data.gamma);
                    assert_close(Some(actual.charm), Some(expected.charm), tolerance);
                    assert_close(actual.alpha, expected.alpha, tolerance);
                }
            }
        }
    }
}

#[cfg(not(feature = "clock"))]
#[test]
fn missing_clock_leaves_chain_intact() {
    use chrono::{TimeZone, Utc};
    use optionstratlib_market::error::ChainError;

    let mut chain = chain(95..=105);
    chain.try_update_greek_snapshots().unwrap();
    let date = Utc.with_ymd_and_hms(2027, 6, 30, 9, 0, 0).unwrap();
    chain.mutate_single_options(|row| row.expiration_date = Some(ExpirationDate::DateTime(date)));
    assert_eq!(chain.options.len(), 11);
    let before = serde_json::to_value(&chain).unwrap();
    for precision in [GreekBatchPrecision::F64x4, GreekBatchPrecision::F32x8] {
        assert!(matches!(
            chain.try_update_greeks_simd(precision),
            Err(ChainError::ExpirationDate(_))
        ));
        assert!(matches!(
            chain.try_update_greek_snapshots_simd(precision),
            Err(ChainError::ExpirationDate(_))
        ));
        assert_eq!(serde_json::to_value(&chain).unwrap(), before);
    }
}

#[test]
fn one_style_with_nearly_zero_theta_keeps_the_whole_strike_coherent() {
    // At this ATM strike the call needs the scalar alpha calculation for the
    // first pair of rates. Swapping the rates makes the put need it instead.
    for (rate, dividend) in [
        (dec!(0.05), dec!(0.194069664428983)),
        (dec!(0.194069664428983), dec!(0.05)),
    ] {
        let mut fixture = chain(96..=104);
        fixture.mutate_single_options(|row| {
            row.risk_free_rate = Some(rate);
            row.dividend_yield = Some(Positive::new_decimal(dividend).unwrap());
            row.implied_volatility = pos_or_panic!(0.3);
            row.expiration_date = Some(ExpirationDate::Days(pos_or_panic!(365.0)));
        });
        let mut scalar = fixture.clone();
        scalar.try_update_greek_snapshots().unwrap();
        let at_spot = |row: &&OptionData| row.strike_price == Positive::HUNDRED;
        let reference = scalar.options.iter().find(at_spot).unwrap();
        for precision in [GreekBatchPrecision::F64x4, GreekBatchPrecision::F32x8] {
            let mut batch = fixture.clone();
            batch.try_update_greek_snapshots_simd(precision).unwrap();
            let row = batch.options.iter().find(at_spot).unwrap();
            let call = row.greeks_call.as_ref().unwrap();
            let put = row.greeks_put.as_ref().unwrap();
            assert_eq!(Some(call.gamma), row.gamma);
            assert_eq!(Some(put.gamma), row.gamma);
            assert_eq!(Some(call.delta), row.delta_call);
            assert_eq!(Some(put.delta), row.delta_put);
            assert_eq!(row.greeks_call, reference.greeks_call);
            assert_eq!(row.greeks_put, reference.greeks_put);
        }
    }
}

#[test]
fn successful_put_matches_standalone_gamma_when_call_alpha_overflows() {
    use optionstratlib_core::model::{OptionStyle, Side};
    use optionstratlib_pricing::greeks::alpha;

    // At this scale the call's nonzero theta is small enough for gamma/theta
    // to overflow Decimal, while the put has a regular, finite alpha.
    let mut fixture = chain(100..=100);
    let price = pos_or_panic!(0.000001);
    fixture.mutate_single_options(|row| {
        row.strike_price = price;
        row.underlying_price = Some(Box::new(price));
        row.risk_free_rate = Some(dec!(0.05));
        row.dividend_yield = Some(pos_or_panic!(0.194079664428983));
        row.implied_volatility = pos_or_panic!(0.3);
        row.expiration_date = Some(ExpirationDate::Days(pos_or_panic!(365.0)));
    });
    let mut scalar = fixture.clone();
    scalar.try_update_greek_snapshots().unwrap();
    let reference = scalar.options.first().unwrap();
    let call = reference.get_option(Side::Long, OptionStyle::Call).unwrap();
    assert!(alpha(&call).is_err());
    assert!(reference.greeks_call.is_none());
    assert!(reference.gamma.is_some());
    assert!(reference.greeks_put.is_some());
    for precision in [GreekBatchPrecision::F64x4, GreekBatchPrecision::F32x8] {
        let mut batch = fixture.clone();
        batch.try_update_greek_snapshots_simd(precision).unwrap();
        let row = batch.options.first().unwrap();
        assert_eq!(row.greeks_call, reference.greeks_call);
        assert_eq!(row.greeks_put, reference.greeks_put);
        assert_eq!(row.gamma, reference.gamma);
        assert_eq!(Some(row.greeks_put.as_ref().unwrap().gamma), row.gamma);
    }
}

#[cfg(not(feature = "clock"))]
#[test]
fn parallel_blocks_match_in_worker_refresh_with_a_reference_datetime() {
    use chrono::{Duration, TimeZone, Utc};
    use optionstratlib_core::utils::time::ReferenceCarrier;
    use rayon::ThreadPoolBuilder;

    let base = Utc.with_ymd_and_hms(2027, 1, 1, 9, 0, 0).unwrap();
    let previous = ExpirationDate::get_reference_datetime();
    ExpirationDate::set_reference_datetime(Some(base));
    let carrier = ReferenceCarrier::capture();
    ExpirationDate::set_reference_datetime(previous);

    let mut fixture = chain(84..=116);
    fixture.mutate_single_options(|row| {
        let time_left = if row.strike_price == Positive::HUNDRED {
            Duration::hours(23)
        } else {
            Duration::days(90) + Duration::hours(12)
        };
        row.expiration_date = Some(ExpirationDate::DateTime(base + time_left));
    });
    assert_eq!(fixture.options.len(), 33);
    let mut scalar = fixture.clone();
    carrier.run(|| scalar.try_update_greek_snapshots()).unwrap();
    let worker = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for (precision, tolerance) in [
        (GreekBatchPrecision::F64x4, dec!(1e-12)),
        (GreekBatchPrecision::F32x8, dec!(1e-5)),
    ] {
        for snapshots in [false, true] {
            let refresh = || {
                let mut chain = fixture.clone();
                if snapshots {
                    chain.try_update_greek_snapshots_simd(precision).unwrap();
                } else {
                    chain.try_update_greeks_simd(precision).unwrap();
                }
                chain
            };
            let parallel = carrier.run(refresh);
            let serial = worker.install(|| carrier.run(refresh));
            assert!(parallel.options.iter().all(|row| {
                row.delta_call.is_some()
                    && row.delta_put.is_some()
                    && row.gamma.is_some()
                    && (!snapshots || (row.greeks_call.is_some() && row.greeks_put.is_some()))
            }));
            for (row, reference) in parallel.options.iter().zip(&scalar.options) {
                assert_close(row.delta_call, reference.delta_call, tolerance);
                assert_close(row.delta_put, reference.delta_put, tolerance);
                assert_close(row.gamma, reference.gamma, tolerance);
            }
            assert_eq!(
                serde_json::to_value(parallel).unwrap(),
                serde_json::to_value(serial).unwrap()
            );
        }
    }
}
