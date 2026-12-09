//! The 672-quote grid and edge cases use independent Black reference values
//! calculated with at least 85 digits of working precision. Inverse references
//! use bisection on the price or its tail probability. The 50-strike test uses
//! this crate's `black_scholes` premiums to reproduce the Criterion benchmark.

use optionstratlib_core::model::decimal::decimal_to_f64;
use optionstratlib_core::model::types::{OptionStyle, OptionType, Side};
use optionstratlib_core::model::{ExpirationDate, Options, Positive};
use optionstratlib_pricing::error::{PricingError, VolatilityError};
use optionstratlib_pricing::pricing::{
    OptionPricing, black_forward_implied_volatility, black_scholes,
};
use optionstratlib_pricing::volatility::{
    FloatIvError, black_forward_implied_volatility_jaeckel,
    black_forward_implied_volatility_jaeckel_f64 as forward_f64, calculate_iv,
    european_spot_implied_volatility_jaeckel_f64 as spot_f64, implied_volatility,
    implied_volatility_jaeckel,
};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use std::fmt::{Debug, Display};

fn pos(value: Decimal) -> Positive {
    Positive::new_decimal(value).unwrap()
}

fn european(style: OptionStyle, spot: Decimal, strike: Decimal) -> Options {
    Options::new(
        OptionType::European,
        Side::Long,
        "IV".to_string(),
        pos(strike),
        ExpirationDate::Days(pos(dec!(365))),
        Positive::ZERO,
        Positive::ONE,
        pos(spot),
        Decimal::ZERO,
        style,
        Positive::ZERO,
        None,
    )
}

fn assert_volatility(result: Result<Positive, VolatilityError>, expected: Decimal) {
    assert_iv_within(result, expected, dec!(1e-12), "Jäckel");
}

fn assert_iv_within(
    result: Result<Positive, impl Debug>,
    expected: Decimal,
    tolerance: Decimal,
    case: impl Display,
) {
    let actual = result
        .unwrap_or_else(|e| panic!("{case} returned {e:?}"))
        .to_dec();
    assert!(
        (actual - expected).abs() <= tolerance,
        "{case}: expected {expected} within {tolerance}, recovered {actual}"
    );
}

fn compare_solvers(
    option: &Options,
    spot_price: Positive,
    forward: Positive,
    forward_price: Positive,
    expected: Decimal,
    spot_jaeckel_tolerance: Decimal,
    forward_jaeckel_tolerance: Decimal,
) {
    let maturity = option.time_to_expiration().unwrap();
    let ExpirationDate::Days(days) = &option.expiration_date else {
        panic!("comparison fixtures require an explicit day count")
    };
    let strike = option.strike_price;
    let style = option.option_style;
    let case = format!("{style:?} F={forward} K={strike} T={maturity} premium={forward_price}");
    // The 672 independent quotes gave a maximum absolute error of about 2.76e-10
    // for the bracketed Newton and forward bisection APIs.
    let legacy_tolerance = dec!(3e-10);
    assert_iv_within(
        option.calculate_implied_volatility(spot_price.to_dec()),
        expected,
        legacy_tolerance,
        format_args!("option Newton {case}"),
    );
    assert_iv_within(
        implied_volatility(spot_price, &mut option.clone(), 100),
        expected,
        legacy_tolerance,
        format_args!("spot Newton {case}"),
    );
    // calculate_iv takes zero carry; an undiscounted forward quote has those units.
    assert_iv_within(
        calculate_iv(
            forward_price,
            strike,
            style,
            forward,
            *days,
            option.underlying_symbol.clone(),
        ),
        expected,
        legacy_tolerance,
        format_args!("zero-rate Newton {case}"),
    );
    assert_iv_within(
        black_forward_implied_volatility(forward_price, forward, strike, maturity, style),
        expected,
        legacy_tolerance,
        format_args!("forward bisection {case}"),
    );
    assert_iv_within(
        implied_volatility_jaeckel(spot_price, option),
        expected,
        spot_jaeckel_tolerance,
        format_args!("spot Jäckel {case}"),
    );
    assert_iv_within(
        black_forward_implied_volatility_jaeckel(forward_price, forward, strike, maturity, style),
        expected,
        forward_jaeckel_tolerance,
        format_args!("forward Jäckel {case}"),
    );
    // Converting a deep-ITM spot or forward quote to f64 can move its time
    // value by a spot/strike ULP. On this grid one ULP implies up to 2.4e-12 IV.
    let float = |value| decimal_to_f64(value).unwrap();
    let expected_f64 = float(expected);
    let forward_iv = forward_f64(
        float(forward_price.to_dec()),
        float(forward.to_dec()),
        float(strike.to_dec()),
        float(maturity.to_dec()),
        style,
    )
    .unwrap();
    let spot_iv = spot_f64(
        float(spot_price.to_dec()),
        float(option.underlying_price.to_dec()),
        float(strike.to_dec()),
        float(maturity.to_dec()),
        float(option.risk_free_rate),
        float(option.dividend_yield.to_dec()),
        style,
    )
    .unwrap();
    assert!(
        (forward_iv - expected_f64).abs() < float(forward_jaeckel_tolerance).max(5e-12),
        "f64 forward {case}: {forward_iv}"
    );
    assert!(
        (spot_iv - expected_f64).abs() < float(spot_jaeckel_tolerance).max(5e-12),
        "f64 spot {case}: {spot_iv}"
    );
}

#[test]
fn ordinary_spot_and_forward_solvers_recover_672_independent_quotes() {
    let mut cases = 0;
    // One OTM premium supplies both styles by parity, and multiplying by D
    // supplies the spot premium. The fixture records its generation formula.
    for row in include_str!("fixtures/jaeckel_iv_grid.txt")
        .lines()
        .filter(|r| !r.starts_with('#'))
    {
        let values: Vec<_> = row
            .split_ascii_whitespace()
            .map(|v| Decimal::from_str_exact(v).unwrap())
            .collect();
        let [
            strike,
            days,
            rate,
            dividend,
            forward,
            discount,
            v15,
            v25,
            v50,
            v100,
        ]: [Decimal; 10] = values.try_into().expect("ten decimal fields per grid row");
        for (sigma, time_value) in [
            (dec!(0.15), v15),
            (dec!(0.25), v25),
            (dec!(0.5), v50),
            (dec!(1), v100),
        ] {
            for style in [OptionStyle::Call, OptionStyle::Put] {
                let intrinsic = match style {
                    OptionStyle::Call => forward - strike,
                    OptionStyle::Put => strike - forward,
                }
                .max(Decimal::ZERO);
                let forward_price = time_value + intrinsic;
                let mut option = european(style, dec!(100), strike);
                option.expiration_date = ExpirationDate::Days(pos(days));
                option.risk_free_rate = rate;
                option.dividend_yield = pos(dividend);
                compare_solvers(
                    &option,
                    pos(forward_price * discount),
                    pos(forward),
                    pos(forward_price),
                    sigma,
                    dec!(1e-14),
                    dec!(2e-15),
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 672);
}

#[test]
fn the_fifty_strike_benchmark_chain_recovers_twenty_five_percent() {
    // Same calls and black_scholes premiums as benches/volatility.rs.
    // Growth = exp(0.05 * 30/365) from the independent Decimal calculation.
    let growth = dec!(1.0041180449816514194442536);
    for strike in 80..130 {
        let mut option = european(OptionStyle::Call, dec!(100), strike.into());
        option.expiration_date = ExpirationDate::Days(pos(dec!(30)));
        option.risk_free_rate = dec!(0.05);
        option.implied_volatility = pos(dec!(0.25));
        let price = black_scholes(&option).unwrap();
        // 5e-9 annual IV is half the final digit of 25.000000 percent.
        compare_solvers(
            &option,
            pos(price),
            pos(dec!(100) * growth),
            pos(price * growth),
            dec!(0.25),
            dec!(5e-9),
            dec!(5e-9),
        );
    }
}

#[test]
fn spot_iv_respects_negative_rates_dividend_yield_and_per_unit_premiums() {
    for (style, premium) in [
        (OptionStyle::Call, dec!(8.04545037726001122040)),
        (OptionStyle::Put, dec!(13.59711265776226072853)),
    ] {
        let mut option = european(style, dec!(100), dec!(103));
        option.expiration_date = ExpirationDate::Days(pos(dec!(182.5)));
        option.risk_free_rate = dec!(-0.03);
        option.dividend_yield = pos(dec!(0.02));

        assert_volatility(
            implied_volatility_jaeckel(pos(premium), &option),
            dec!(0.37),
        );

        option.side = Side::Short;
        option.quantity = pos(dec!(7));
        option.contract_size = Positive::HUNDRED;
        option.implied_volatility = pos(dec!(1.5));
        assert_volatility(
            implied_volatility_jaeckel(pos(premium), &option),
            dec!(0.37),
        );
    }
}

#[test]
fn valid_deep_itm_quotes_recover_the_reference_iv_for_calls_and_puts() {
    // Intrinsic is 120 and the upper bound is 200 for both contracts.
    // The original blackscholes-rust port swapped the call and put upper
    // bounds and returned its finite f64::MAX error sentinel for both quotes.
    for (style, forward, strike) in [
        (OptionStyle::Call, dec!(200), dec!(80)),
        (OptionStyle::Put, dec!(80), dec!(200)),
    ] {
        let premium = pos(dec!(121));
        let expected = dec!(0.519393903174924724);
        let option = european(style, forward, strike);
        compare_solvers(
            &option,
            premium,
            pos(forward),
            premium,
            expected,
            dec!(1e-12),
            dec!(1e-12),
        );
    }
}

#[test]
fn six_hundred_percent_iv_is_recoverable() {
    // For F = K = 100, sigma = 6 and T = 1/4, C = P = 100 * (2 * N(1.5) - 1).
    let premium = pos(dec!(86.63855974622838679910));
    let atm = Positive::HUNDRED;
    let maturity = pos(dec!(0.25));
    for style in [OptionStyle::Call, OptionStyle::Put] {
        let mut option = european(style, dec!(100), dec!(100));
        option.expiration_date = ExpirationDate::Days(pos(dec!(91.25)));
        assert_volatility(implied_volatility_jaeckel(premium, &option), dec!(6));
        assert_volatility(
            black_forward_implied_volatility_jaeckel(premium, atm, atm, maturity, style),
            dec!(6),
        );
        assert_iv_within(
            black_forward_implied_volatility(premium, atm, atm, maturity, style),
            dec!(6),
            dec!(1e-9),
            "forward bisection",
        );
        // The spot Newton APIs bracket sigma at 5 today. A wider bracket that
        // recovers the correct IV also meets the comparison.
        match option.calculate_implied_volatility(premium.to_dec()) {
            Err(VolatilityError::NoConvergence {
                last_volatility, ..
            }) if last_volatility == pos(dec!(5)) => {}
            result => assert_iv_within(result, dec!(6), dec!(1e-9), "option Newton"),
        }
        match implied_volatility(premium, &mut option, 100) {
            Err(VolatilityError::IvNotFound) => {}
            result => assert_iv_within(result, dec!(6), dec!(1e-9), "spot Newton"),
        }
    }
}

#[test]
fn decimal_itm_time_value_below_one_f64_ulp_is_preserved() {
    // At zero carry this call equals intrinsic plus an OTM put worth 1e-16.
    // Casting the full call premium to f64 first would round it to exactly 20.
    let premium = pos(dec!(20.0000000000000001));
    let expected = dec!(0.02257725504569196125);
    let raw = black_forward_implied_volatility_jaeckel(
        premium,
        pos(dec!(120)),
        Positive::HUNDRED,
        Positive::ONE,
        OptionStyle::Call,
    );
    assert_volatility(raw, expected);
    let mut option = european(OptionStyle::Call, dec!(120), dec!(100));
    assert_volatility(implied_volatility_jaeckel(premium, &option), expected);
    // Spot Newton returned 0.0247332230293 on this quote. Keep an absolute
    // error ceiling while allowing the estimate to approach the reference.
    assert_iv_within(
        option.calculate_implied_volatility(premium.to_dec()),
        expected,
        dec!(0.0022),
        "option Newton",
    );
    assert_iv_within(
        implied_volatility(premium, &mut option, 100),
        expected,
        dec!(0.0022),
        "spot Newton",
    );
    // Forward bisection currently rounds the premium to intrinsic in f64.
    match black_forward_implied_volatility(
        premium,
        pos(dec!(120)),
        Positive::HUNDRED,
        Positive::ONE,
        OptionStyle::Call,
    ) {
        Err(PricingError::InvalidParameter {
            parameter: "price", ..
        }) => {}
        result => assert_iv_within(result, expected, dec!(3e-10), "forward bisection"),
    }
}

#[test]
fn put_call_parity_preserves_time_value_below_the_intrinsic_values_decimal_precision() {
    // F - K rounds to 99 in Decimal; the exact put premium is K - (F - C).
    let strike = pos(dec!(1.0000000000000000000000000001));
    for (style, premium) in [
        (OptionStyle::Call, dec!(99)),
        (OptionStyle::Put, dec!(1e-28)),
    ] {
        let result = black_forward_implied_volatility_jaeckel(
            pos(premium),
            Positive::HUNDRED,
            strike,
            Positive::ONE,
            style,
        );
        assert_volatility(result, dec!(0.41986029654987145));
    }
}

#[test]
fn atm_iv_uses_the_exact_decimal_gap_to_the_upper_bound() {
    // At T=4 the upper gap is 6 * N(-sigma), exactly 4e-16 for this quote.
    let result = black_forward_implied_volatility_jaeckel(
        pos(dec!(2.9999999999999996)),
        pos(dec!(3)),
        pos(dec!(3)),
        pos(dec!(4)),
        OptionStyle::Call,
    );
    assert_volatility(result, dec!(8.270558141165736682));
}

#[test]
fn non_atm_iv_recovers_the_reference_from_a_tiny_gap_to_the_upper_bound() {
    // The call's exact gap is F*N(-d1) + K*N(d2), a sum of two positive tails.
    for (forward, strike, premium, expected) in [
        (
            dec!(100),
            dec!(101),
            dec!(99.99999999999999999),
            dec!(18.178982112579677847),
        ),
        (
            dec!(1),
            dec!(110),
            dec!(0.9999999999999996),
            dec!(16.828066571276004542),
        ),
    ] {
        let result = black_forward_implied_volatility_jaeckel(
            pos(premium),
            pos(forward),
            pos(strike),
            Positive::ONE,
            OptionStyle::Call,
        );
        assert_volatility(result, expected);
    }
}

#[test]
fn the_smallest_decimal_premium_can_imply_a_representable_or_an_unrepresentable_iv() {
    let solve = |strike| {
        black_forward_implied_volatility_jaeckel(
            pos(dec!(1e-28)),
            Positive::HUNDRED,
            strike,
            Positive::ONE,
            OptionStyle::Call,
        )
    };
    assert_volatility(solve(pos(dec!(400))), dec!(0.124568956214636332));
    // At the money sigma is about sqrt(2*pi) * 1e-30, below Decimal's range.
    let result = solve(Positive::HUNDRED);
    assert!(
        matches!(result, Err(VolatilityError::NumericalFailure { .. })),
        "{result:?}"
    );
}

#[test]
fn finite_positive_iv_requires_a_premium_strictly_inside_the_price_bounds() {
    for (style, forward, strike) in [
        (OptionStyle::Call, dec!(200), dec!(80)),
        (OptionStyle::Put, dec!(80), dec!(200)),
    ] {
        let option = european(style, forward, strike);
        for premium in [dec!(119), dec!(120), dec!(200), dec!(201)] {
            let raw = black_forward_implied_volatility_jaeckel(
                pos(premium),
                pos(forward),
                pos(strike),
                Positive::ONE,
                style,
            );
            assert!(raw.is_err(), "{style:?} forward quote {premium}: {raw:?}");
            let spot = implied_volatility_jaeckel(pos(premium), &option);
            assert!(spot.is_err(), "{style:?} spot quote {premium}: {spot:?}");
        }
    }
    let atm = european(OptionStyle::Call, dec!(100), dec!(100));
    assert!(implied_volatility_jaeckel(Positive::ZERO, &atm).is_err());

    let mut call = european(OptionStyle::Call, dec!(100), dec!(100));
    call.dividend_yield = pos(dec!(0.05));
    // A one-year call is bounded above by 100 * exp(-0.05), about 95.12.
    assert!(implied_volatility_jaeckel(pos(dec!(96)), &call).is_err());
}

#[test]
fn zero_model_inputs_and_early_exercise_are_rejected() {
    let one = Positive::ONE;
    let zero = Positive::ZERO;
    for (forward, strike, time) in [(zero, one, one), (one, zero, one), (one, one, zero)] {
        assert!(
            black_forward_implied_volatility_jaeckel(
                pos(dec!(0.1)),
                forward,
                strike,
                time,
                OptionStyle::Call
            )
            .is_err()
        );
    }
    for (spot, strike, days) in [(0, 100, 365), (100, 0, 365), (100, 100, 0)] {
        let mut option = european(OptionStyle::Call, spot.into(), strike.into());
        option.expiration_date = ExpirationDate::Days(pos(days.into()));
        assert!(implied_volatility_jaeckel(one, &option).is_err());
    }
    let mut american = european(OptionStyle::Put, dec!(100), dec!(100));
    american.option_type = OptionType::American;
    assert!(implied_volatility_jaeckel(one, &american).is_err());
}

#[test]
fn float_quotes_preserve_representable_neighbours_of_intrinsic_and_cap() {
    use OptionStyle::{Call, Put};
    // Independent binary128 Black/erfc inversion, bisected on the time value
    // above intrinsic or the complementary price gap below the cap.
    for (style, forward, strike, premium, years, expected) in [
        (
            Call,
            200.0,
            80.0,
            120.0_f64.next_up(),
            1.0,
            0.11918998818759162,
        ),
        (
            Put,
            80.0,
            200.0,
            120.0_f64.next_up(),
            1.0,
            0.11918998818759162,
        ),
        (
            Call,
            100.0,
            100.0,
            100.0_f64.next_down(),
            1.0,
            16.525_912_143_873_09,
        ),
        (Put, 3.0, 3.0, 3.0_f64.next_down(), 4.0, 8.25808370321511),
        (
            Call,
            1.0,
            110.0,
            1.0_f64.next_down(),
            1.0,
            17.126325636723455,
        ),
        (
            Put,
            1.0,
            110.0,
            110.0_f64.next_down(),
            1.0,
            15.968611210013055,
        ),
        (
            Call,
            100.0,
            100.0_f64.next_up(),
            100.0_f64.next_down(),
            0.25,
            33.051_824_287_746_17,
        ),
    ] {
        let actual = forward_f64(premium, forward, strike, years, style).unwrap();
        assert!(
            (actual - expected).abs() <= 2e-15 * expected,
            "{style:?} {premium}: {actual}"
        );
    }
}

#[test]
fn float_bound_uses_only_the_precision_present_in_its_inputs() {
    let price = dec!(20.0000000000000001);
    let binary = decimal_to_f64(price).unwrap();
    assert_eq!(binary, 20.0);
    assert_eq!(
        forward_f64(binary, 120.0, 100.0, 1.0, OptionStyle::Call),
        Err(FloatIvError::InvalidPrice)
    );
    assert_volatility(
        black_forward_implied_volatility_jaeckel(
            pos(price),
            pos(dec!(120)),
            Positive::HUNDRED,
            Positive::ONE,
            OptionStyle::Call,
        ),
        dec!(0.02257725504569196125),
    );

    // Here the exact f64 time value survives in K - (F - P), although (F - K)
    // has itself rounded to P. Compare the equivalent OTM put.
    let strike = 1.0_f64.next_up();
    assert_eq!(100.0 - strike, 99.0);
    let call = forward_f64(99.0, 100.0, strike, 1.0, OptionStyle::Call).unwrap();
    let put = forward_f64(strike - 1.0, 100.0, strike, 1.0, OptionStyle::Put).unwrap();
    assert_eq!(call, put);
}

#[test]
fn float_spot_uses_signed_rates_and_handles_extreme_discount_factors() {
    for (style, premium) in [
        (OptionStyle::Call, 9.014069217859806),
        (OptionStyle::Put, 12.565698164862063),
    ] {
        let actual = spot_f64(premium, 100.0, 103.0, 0.5, -0.03, -0.02, style).unwrap();
        assert!((actual - 0.37).abs() < 2e-15);
    }
    let expected = 1.3489795003921635;
    for (leg, rate) in [(1e-300_f64, -750.0_f64), (1e300, 750.0)] {
        let present_value = (leg.ln() - rate).exp();
        let actual = spot_f64(
            present_value * 0.5,
            leg,
            leg,
            1.0,
            rate,
            rate,
            OptionStyle::Call,
        )
        .unwrap();
        assert!((actual - expected).abs() < 1e-13);
    }
}

#[test]
fn float_inputs_report_domain_and_numerical_errors() {
    use FloatIvError::*;
    let call = OptionStyle::Call;
    for value in [0.0, -0.0, -1.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(forward_f64(value, 100., 100., 1., call), Err(InvalidPrice));
        assert_eq!(
            forward_f64(10., value, 100., 1., call),
            Err(InvalidUnderlying)
        );
        assert_eq!(forward_f64(10., 100., value, 1., call), Err(InvalidStrike));
        assert_eq!(
            forward_f64(10., 100., 100., value, call),
            Err(InvalidMaturity)
        );
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            spot_f64(10., 100., 100., 1., value, 0., call),
            Err(InvalidRate)
        );
        assert_eq!(
            spot_f64(10., 100., 100., 1., 0., value, call),
            Err(InvalidDividendYield)
        );
    }
    for (style, forward, strike) in [(call, 200., 80.), (OptionStyle::Put, 80., 200.)] {
        for p in [120_f64.next_down(), 120., 200., 200_f64.next_up()] {
            assert_eq!(
                forward_f64(p, forward, strike, 1., style),
                Err(InvalidPrice)
            );
        }
    }
    assert_eq!(
        spot_f64(10., 100., 100., 1., 2000., 0., call),
        Err(NumericalFailure)
    );
    assert_eq!(
        forward_f64(f64::from_bits(1), 1e100, 1e100, 1., call),
        Err(NumericalFailure)
    );
}

#[test]
fn float_normalization_handles_leg_products_outside_the_float_range() {
    // The direct leg ratio overflows and the second Gaussian tail underflows.
    // The reference is binary128 Black inversion on the exact f64 inputs.
    let near_cap = forward_f64(
        1e-250_f64.next_down(),
        1e-250,
        1e250,
        1.0,
        OptionStyle::Call,
    )
    .unwrap();
    assert!((near_cap - 56.86718211757126).abs() < 2e-13);
    for leg in [1e-250, 1e250] {
        let sigma = forward_f64(0.5 * leg, leg, leg, 1., OptionStyle::Call).unwrap();
        assert!((sigma - 1.3489795003921635).abs() < 1e-14);
    }
}

#[test]
fn spot_premium_bounds_preserve_time_value_below_a_discounted_leg_ulp() {
    use OptionStyle::{Call, Put};
    // Independent binary128 inversion using the exact binary64 market inputs.
    // Each invalid premium is immediately outside the true discounted boundary.
    for (style, spot, strike, rate, dividend_yield, valid, invalid, expected) in [
        (
            Call,
            100.0,
            99.0,
            0.05,
            0.05,
            0.95122942450072,
            0.9512294245007139,
            0.0013989326248496454,
        ),
        (
            Put,
            99.0,
            100.0,
            0.05,
            0.05,
            0.95122942450072,
            0.9512294245007139,
            0.0013989326248496454,
        ),
        (
            Call,
            100.0,
            99.0,
            0.05,
            0.03,
            2.872840329280131,
            2.8728403292801308,
            0.0038012386749917616,
        ),
        (
            Put,
            99.0,
            100.0,
            -0.05,
            -0.03,
            3.112110776204236,
            3.1121107762042355,
            0.0038848100697671445,
        ),
        (
            Call,
            100.0,
            99.0,
            0.03,
            0.05,
            95.12294245007139,
            95.1229424500714,
            16.628_489_034_601_47,
        ),
    ] {
        let iv = spot_f64(valid, spot, strike, 1.0, rate, dividend_yield, style).unwrap();
        assert!(
            (iv - expected).abs() < 5e-13 * expected,
            "{style:?} r={rate} q={dividend_yield}: got {iv}, wanted {expected}"
        );
        assert_eq!(
            spot_f64(invalid, spot, strike, 1.0, rate, dividend_yield, style),
            Err(FloatIvError::InvalidPrice)
        );
    }
}

#[test]
fn float_atm_annualizes_before_a_tiny_normalized_premium_loses_precision() {
    // Binary128 references on the exact binary64 inputs. p/F is subnormal
    // or rounds to zero, while the annual IV is still a normal f64.
    for (p, expected) in [
        (1.304e-23, 3.2686432701188244e-208),
        (1e-23, 2.506628274631e-208),
        (1e-30, 2.5066282746310005e-215),
    ] {
        let sigma = forward_f64(p, 1e300, 1e300, 1e-230, OptionStyle::Call).unwrap();
        assert!((sigma / expected - 1.0).abs() < 2e-14, "{p}: {sigma}");
    }
    // The intermediate monetary denominator overflows, but this IV is
    // subnormal and representable. The last bit is an f64 output rounding.
    let sigma = forward_f64(1.0, 1e308, 1e308, 1e20, OptionStyle::Put).unwrap();
    assert!((sigma - 2.506627e-318).abs() <= f64::from_bits(1));
    // A few quantized bits of normalized time value cannot safely resolve
    // an off-ATM point in the ordinary-price branch.
    assert_eq!(
        forward_f64(1e-23, 1e300, 1.1e300, 1e-230, OptionStyle::Call),
        Err(FloatIvError::NumericalFailure)
    );
    // The exact IV is about 0.01060199943041765. Solving the rounded
    // normalized premium instead underprices this quote by over 30%.
    assert_eq!(
        forward_f64(8.8e-24, 1e300, 1.5e300, 1.0, OptionStyle::Call),
        Err(FloatIvError::NumericalFailure)
    );
}
