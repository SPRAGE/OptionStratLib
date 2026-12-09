//! Differential checks of the optional European SIMD batch calculations.

#![cfg(feature = "simd")]

use optionstratlib_core::model::{
    ExpirationDate, OptionStyle, OptionType, Options, Positive, Side,
};
use optionstratlib_pricing::error::greeks::GreeksError;
use optionstratlib_pricing::greeks::{
    EuropeanGreeks, Greek, GreekBatchPrecision, Greeks, delta, delta_gamma_batch,
    european_greeks_batch, gamma, greeks_batch,
};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;

const MODES: [(GreekBatchPrecision, usize); 2] = [
    (GreekBatchPrecision::F64x4, 4),
    (GreekBatchPrecision::F32x8, 8),
];

fn pos(value: Decimal) -> Positive {
    Positive::new_decimal(value).unwrap()
}

fn high_yield_call() -> Options {
    Options::new(
        OptionType::European,
        Side::Long,
        "HIQ".to_owned(),
        Positive::HUNDRED,
        ExpirationDate::Days(pos(dec!(365))),
        pos(dec!(0.3)),
        Positive::ONE,
        Positive::HUNDRED,
        dec!(0.05),
        OptionStyle::Call,
        pos(dec!(0.08)),
        None,
    )
}

fn mixed_row(i: usize) -> Options {
    Options {
        strike_price: pos(dec!(90) + Decimal::from((i * 7) % 26)),
        implied_volatility: pos(dec!(0.14) + Decimal::from(i % 8) / dec!(40)),
        expiration_date: ExpirationDate::Days(pos(dec!(35) + Decimal::from((i * 23) % 310))),
        risk_free_rate: if i.is_multiple_of(3) {
            dec!(-0.013)
        } else {
            dec!(0.047)
        },
        quantity: pos(dec!(0.5) + Decimal::from(i % 5)),
        contract_size: pos(dec!(1) + Decimal::from((i * 7) % 20)),
        side: if i % 4 < 2 { Side::Long } else { Side::Short },
        option_style: if i.is_multiple_of(2) {
            OptionStyle::Call
        } else {
            OptionStyle::Put
        },
        ..high_yield_call()
    }
}

fn greek_fields(g: &Greek) -> [(&str, Decimal); 12] {
    [
        ("delta", g.delta),
        ("gamma", g.gamma),
        ("theta", g.theta),
        ("vega", g.vega),
        ("rho", g.rho),
        ("rho_d", g.rho_d),
        ("alpha", g.alpha),
        ("vanna", g.vanna),
        ("vomma", g.vomma),
        ("veta", g.veta),
        ("charm", g.charm),
        ("color", g.color),
    ]
}

fn european_fields(g: &EuropeanGreeks) -> [(&str, Decimal); 7] {
    [
        ("dual_delta", g.dual_delta),
        ("dual_gamma", g.dual_gamma),
        ("speed", g.speed),
        ("zomma", g.zomma),
        ("ultima", g.ultima),
        ("vera", g.vera),
        ("parmicharma", g.parmicharma),
    ]
}

#[track_caller]
fn compare_result<T>(
    batch: &Result<T, GreeksError>,
    reference: Result<T, GreeksError>,
    compare: impl FnOnce(&T, T),
) {
    match (batch, reference) {
        (Ok(a), Ok(b)) => compare(a, b),
        (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
        (Ok(_), Err(e)) => panic!("batch succeeded where scalar failed with {e}"),
        (Err(e), Ok(_)) => panic!("batch failed with {e} where scalar succeeded"),
    }
}

fn compare_batches(options: &[Options], mode: GreekBatchPrecision) {
    let standard = greeks_batch(options, mode);
    let european = european_greeks_batch(options, mode);
    let pairs = delta_gamma_batch(options, mode);
    assert_eq!(standard.len(), options.len());
    assert_eq!(european.len(), options.len());
    assert_eq!(pairs.len(), options.len());
    let relative = if matches!(mode, GreekBatchPrecision::F64x4) {
        dec!(1e-11)
    } else {
        dec!(2e-5)
    };
    for (i, option) in options.iter().enumerate() {
        let check = |field: &str, actual: Decimal, expected: Decimal| {
            if actual == expected {
                return;
            }
            assert_ne!(
                expected,
                Decimal::MAX,
                "{mode:?} row {i} {field} lost the sentinel"
            );
            // A small absolute floor accommodates cancellation near zero, while
            // fields in very different units are otherwise checked relatively.
            let tolerance = relative * expected.abs().max(dec!(0.001));
            assert!(
                (actual - expected).abs() <= tolerance,
                "{mode:?} row {i} {field}: {actual} vs {expected}, tolerance {tolerance}"
            );
        };
        compare_result(&standard[i], option.greeks(), |a, b| {
            for ((field, actual), (_, expected)) in
                greek_fields(a).into_iter().zip(greek_fields(&b))
            {
                check(field, actual, expected);
            }
        });
        compare_result(&european[i], option.european_greeks(), |a, b| {
            for ((field, actual), (_, expected)) in
                european_fields(a).into_iter().zip(european_fields(&b))
            {
                check(field, actual, expected);
            }
            match (a.lambda, b.lambda) {
                (Some(actual), Some(expected)) => check("lambda", actual, expected),
                (actual, expected) => assert_eq!(actual, expected, "{mode:?} row {i} lambda"),
            }
        });
        let (d, g) = &pairs[i];
        compare_result(d, delta(option), |a, b| check("delta alone", *a, b));
        compare_result(g, gamma(option), |a, b| check("gamma alone", *a, b));
    }
}

#[test]
fn ordered_signed_greeks_across_vector_and_tail_boundaries() {
    for (mode, width) in MODES {
        let rows: Vec<_> = (0..2 * width + 1).map(mixed_row).collect();
        for size in [0, 1, width - 1, width, width + 1, 2 * width, rows.len()] {
            compare_batches(&rows[..size], mode);
        }
    }
}

#[test]
fn dividend_adjusted_delta_matches_independent_reference_in_every_lane() {
    // Merton call: S = K = 100, T = 1, r = 5%, q = 8%, vol = 30%.
    // Delta = exp(-0.08) Phi(0.05). This catches an inaccurate vector CDF.
    let expected = dec!(0.4799640107901480920925461492);
    for (mode, width) in MODES {
        let options = vec![high_yield_call(); width + 1];
        let tolerance = if matches!(mode, GreekBatchPrecision::F64x4) {
            dec!(1e-12)
        } else {
            dec!(2e-7)
        };
        for (all, (d, _)) in greeks_batch(&options, mode)
            .into_iter()
            .zip(delta_gamma_batch(&options, mode))
        {
            assert!((all.unwrap().delta - expected).abs() <= tolerance);
            assert!((d.unwrap() - expected).abs() <= tolerance);
        }
    }
}

#[test]
fn carry_cancelling_log_moneyness_retains_central_greeks() {
    // Carry almost offsets ln(S/K). A small rounding error in that sum is
    // amplified by division by the 0.0011 total volatility.
    let contracts = [
        (dec!(100), dec!(130), dec!(0.2629056644674911)),
        (dec!(1.23456789), dec!(100), dec!(4.394971163772439)),
    ]
    .map(|(spot, strike, rate)| Options {
        underlying_price: pos(spot),
        strike_price: pos(strike),
        risk_free_rate: rate,
        dividend_yield: Positive::ZERO,
        implied_volatility: pos(dec!(0.0011)),
        ..high_yield_call()
    });
    for (mode, width) in MODES {
        let mut rows: Vec<_> = (0..=width).map(mixed_row).collect();
        rows[0] = contracts[0].clone();
        rows[width - 1] = contracts[1].clone();
        rows[width] = contracts[1].clone();
        compare_batches(&rows, mode);
    }
}

#[test]
fn nearly_cancelling_theta_preserves_large_finite_alpha() {
    // For this ATM call theta crosses zero at q ~= 0.194079664428983.
    // These two representable yields approach it from below. Daily theta is
    // about -5.33e-7 and -5.33e-10, and alpha grows in magnitude accordingly.
    let rows = [dec!(0.194069664428983), dec!(0.194079654428983)].map(|yield_| Options {
        dividend_yield: pos(yield_),
        ..high_yield_call()
    });
    for row in &rows {
        let reference = row.greeks().unwrap();
        assert!(reference.theta < Decimal::ZERO && reference.alpha < dec!(-10000));
    }
    for (mode, _) in MODES {
        compare_batches(&rows, mode);
    }
}

#[test]
fn large_positions_preserve_near_zero_higher_derivatives() {
    // At zero carry, zomma and color cross zero when d1*d2 = 1.
    // Speed crosses at d1 = -sigma*sqrt(T). A 1e8 position magnifies
    // rounding in these factors, even at ordinary expiries and volatility.
    let rows = [
        (dec!(81.79144481013128143), dec!(0), dec!(0)),
        (dec!(81.79144661770190794), dec!(0), dec!(0)),
        (dec!(106.18365465453596), dec!(0), dec!(0)),
        (dec!(97.04455335485082), dec!(0.01), dec!(0)), // charm
        (dec!(105.4429645119356), dec!(0.203), dec!(0.02)), // veta
        (dec!(70.19970285875497), dec!(0), dec!(0)),    // parmicharma
    ]
    .map(|(strike, rate, dividend)| Options {
        strike_price: pos(strike),
        quantity: pos(dec!(100000000)),
        implied_volatility: pos(dec!(0.2)),
        risk_free_rate: rate,
        dividend_yield: pos(dividend),
        ..high_yield_call()
    });
    for (mode, _) in MODES {
        compare_batches(&rows, mode);
    }
}

#[test]
fn color_overflow_keeps_its_error_and_independent_delta_gamma() {
    use optionstratlib_core::error::DecimalError;
    use optionstratlib_pricing::error::greeks::CalculationErrorKind;

    // The scalar color numerator overflows before its division by 365.
    // The same position's delta and gamma both fit in a Decimal.
    let option = Options {
        underlying_price: pos(dec!(0.000001)),
        strike_price: pos(dec!(0.0000027180100138671553)),
        implied_volatility: Positive::ONE,
        risk_free_rate: dec!(100000000),
        dividend_yield: Positive::ZERO,
        expiration_date: ExpirationDate::Days(pos(dec!(0.00000365))),
        quantity: pos(dec!(100000000)),
        ..high_yield_call()
    };
    assert!(matches!(
        option.greeks().unwrap_err(),
        GreeksError::CalculationError(CalculationErrorKind::DecimalError(DecimalError::Overflow {
            operation, ..
        })) if operation.starts_with("greeks::color::")
    ));
    assert!(delta(&option).is_ok() && gamma(&option).is_ok());
    for (mode, width) in MODES {
        let mut rows: Vec<_> = (0..=width).map(mixed_row).collect();
        rows[0] = option.clone();
        rows[width] = option.clone();
        compare_batches(&rows, mode);
    }
}

#[test]
fn fallback_and_invalid_rows_keep_their_own_values_or_errors() {
    let base = high_yield_call();
    let special = [
        Options {
            expiration_date: ExpirationDate::Days(Positive::ZERO),
            ..base.clone()
        },
        Options {
            implied_volatility: Positive::ZERO,
            ..base.clone()
        },
        Options {
            strike_price: Positive::ZERO,
            ..base.clone()
        },
        Options {
            underlying_price: Positive::ZERO,
            ..base.clone()
        },
        Options {
            option_type: OptionType::American,
            ..base.clone()
        },
        Options {
            quantity: Positive::ZERO,
            ..base.clone()
        },
        Options {
            quantity: Positive::MAX,
            contract_size: Positive::TWO,
            ..base.clone()
        },
        // At this quantity Decimal rounds daily theta to zero but keeps gamma.
        Options {
            quantity: pos(dec!(1e-27)),
            expiration_date: ExpirationDate::Days(pos(dec!(30))),
            dividend_yield: Positive::ZERO,
            implied_volatility: pos(dec!(0.2)),
            ..base.clone()
        },
        // These distinct spot and strike prices narrow to the same f32.
        Options {
            underlying_price: pos(dec!(100.000003)),
            implied_volatility: pos(dec!(0.000003)),
            dividend_yield: Positive::ZERO,
            risk_free_rate: Decimal::ZERO,
            ..base.clone()
        },
        Options {
            underlying_price: pos(dec!(200)),
            implied_volatility: pos(dec!(0.08)),
            option_style: OptionStyle::Put,
            ..base.clone()
        },
        Options {
            strike_price: pos(dec!(77)),
            implied_volatility: pos(dec!(0.05)),
            dividend_yield: Positive::ZERO,
            risk_free_rate: Decimal::ZERO,
            option_style: OptionStyle::Put,
            ..base
        },
    ];
    for (mode, width) in MODES {
        for option in &special {
            let mut rows: Vec<_> = (0..2 * width + 1).map(mixed_row).collect();
            rows[0] = option.clone();
            rows[width - 1] = option.clone();
            rows[2 * width] = option.clone();
            compare_batches(&rows, mode);
        }
    }
}
