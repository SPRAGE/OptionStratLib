//! European prices from independent binary128 evaluations at the exact f64 inputs.
use optionstratlib_core::model::OptionStyle::{Call, Put};
use optionstratlib_pricing::pricing::{
    FloatPriceError, black_forward_price_f64 as forward, european_spot_price_f64 as spot,
};

fn near(actual: f64, expected: f64, relative: f64) {
    assert!(
        ((actual - expected) / expected).abs() <= relative,
        "price {actual:e}, expected {expected:e}, relative tolerance {relative:e}"
    );
}

#[test]
fn forward_and_signed_spot_prices() {
    for style in [Call, Put] {
        near(
            forward(100.0, 100.0, 1.0, 0.2, style).unwrap(),
            7.965_567_455_405_796,
            2e-14,
        );
        assert_eq!(
            forward(95.0, 105.0, 0.42, 0.63, style),
            spot(95.0, 105.0, 0.42, 0.63, 0.0, 0.0, style)
        );
    }
    near(
        spot(96.0, 105.0, 0.75, 0.3125, 0.0625, -0.03125, Call).unwrap(),
        9.750_817_153_882_764,
        2e-14,
    );
    near(
        spot(96.0, 105.0, 0.75, 0.3125, -0.0625, 0.03125, Put).unwrap(),
        20.945_730_799_424_18,
        2e-14,
    );
    near(
        spot(
            25_000.0,
            13_750.000_000_000_002,
            0.75,
            0.06,
            -0.03,
            0.02,
            Put,
        )
        .unwrap(),
        1.812_023_271_485_295_7e-25,
        2e-12,
    );
}

#[test]
fn deterministic_and_saturated_prices_reach_their_bounds() {
    assert_eq!(spot(95.0, 105.0, 0.0, 0.2, 0.07, -0.03, Put), Ok(10.0));
    assert_eq!(spot(95.0, 105.0, 0.0, 0.2, 0.07, -0.03, Call), Ok(0.0));
    assert_eq!(forward(95.0, 105.0, 1.0, 0.0, Put), Ok(10.0));
    assert_eq!(forward(95.0, 105.0, 1.0, 0.0, Call), Ok(0.0));
    near(
        spot(100.0, 110.0, 0.25, 0.0, -0.12, 0.07, Put).unwrap(),
        15.084_775_168_379_538,
        2e-14,
    );
    assert_eq!(forward(95.0, 105.0, 1.0, 100.0, Call), Ok(95.0));
    assert_eq!(forward(95.0, 105.0, 1.0, 100.0, Put), Ok(105.0));
    assert_eq!(forward(100.0, 150.0, 1.0, 0.001, Call), Ok(0.0));
}

#[test]
fn small_volatility_retains_discounted_forward_information() {
    // With r = the nearest binary64 approximation to ln(2), exp(-r) rounds
    // to 0.5. The true discounted strike still exceeds the spot by 2.32e-17.
    let rate = std::f64::consts::LN_2;
    assert_eq!(spot(1.0, 2.0, 1.0, 0.0, rate, 0.0, Call), Ok(0.0));
    near(
        spot(1.0, 2.0, 1.0, 0.0, rate, 0.0, Put).unwrap(),
        2.319_046_813_846_299_6e-17,
        2e-12,
    );
    near(
        spot(1.0, 2.0, 1.0, 1e-17, rate, 0.0, Call).unwrap(),
        3.462_388_453_292_4e-20,
        2e-9,
    );
    near(
        spot(1.0, 2.0, 1.0, 1e-17, rate, 0.0, Put).unwrap(),
        2.322_509_202_299_592e-17,
        2e-9,
    );
    near(
        spot(1.0, 2.0, 1.0, 1e-18, rate, 0.0, Call).unwrap(),
        1.220_598_451_151_182_8e-138,
        2e-9,
    );
}

#[test]
fn currency_scaling_recovers_representable_premiums() {
    // Both the total volatility and the normalized ATM premium underflow.
    near(
        forward(1e300, 1e300, 1e-200, 1e-300, Call).unwrap(),
        3.989_422_804_014_327e-101,
        2e-12,
    );
    // The native normalized tail is below the smallest subnormal binary64.
    near(
        forward(1e200, 1.5e200, 1.0, 0.01, Call).unwrap(),
        3.005_699_303_008_840_5e-163,
        2e-10,
    );
    // The native normalized tail is subnormal and loses significant digits.
    near(
        forward(1e200, 1.47e200, 1.0, 0.01, Call).unwrap(),
        1.609_844_510_512_656e-128,
        2e-10,
    );
    assert_eq!(
        forward(f64::from_bits(1), f64::from_bits(1), 1.0, 100.0, Call),
        Ok(f64::from_bits(1))
    );
}

#[test]
fn subnormal_discount_still_gives_a_precise_currency_premium() {
    // exp(-745) rounds to the smallest f64. The large cash legs restore range.
    near(
        spot(1e300, 1.1e300, 1.0, 0.3, 745.0, 745.0, Call).unwrap(),
        2.297_679_130_317_497_3e-25,
        2e-10,
    );
    near(
        spot(1e300, 1.1e300, 1.0, 0.0, 745.0, 745.0, Put).unwrap(),
        2.822_350_730_471_937_3e-25,
        2e-12,
    );
}

#[test]
fn finite_integrated_carry_with_overflowing_rate_difference() {
    // The exact rate difference is outside f64, while both integrated
    // rates are about 0.01. Independent MPFR prices at these f64 inputs.
    near(
        spot(
            1.0,
            0.980_198_673_306_755_4,
            1e-310,
            0.0,
            -1e308,
            1e308,
            Put,
        )
        .unwrap(),
        1.775_098_817_839_901e-18,
        2e-12,
    );
    near(
        spot(
            1.0,
            1.020_201_340_026_755_8,
            1e-310,
            1.000_000_000_000_001_5e137,
            1e308,
            -1e308,
            Call,
        )
        .unwrap(),
        5.985_450_494_108_684e-189,
        2e-9,
    );
}

#[test]
fn rejects_invalid_inputs_and_unrepresentable_results() {
    use FloatPriceError::*;
    for x in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(forward(x, 100.0, 1.0, 0.2, Call), Err(InvalidUnderlying));
        assert_eq!(forward(100.0, x, 1.0, 0.2, Call), Err(InvalidStrike));
    }
    for x in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(forward(100.0, 100.0, x, 0.2, Call), Err(InvalidMaturity));
        assert_eq!(forward(100.0, 100.0, 1.0, x, Call), Err(InvalidVolatility));
    }
    assert_eq!(
        spot(100.0, 100.0, 1.0, 0.2, f64::NAN, 0.0, Call),
        Err(InvalidRate)
    );
    assert_eq!(
        spot(100.0, 100.0, 1.0, 0.2, 0.0, f64::INFINITY, Call),
        Err(InvalidDividendYield)
    );
    assert_eq!(
        spot(100.0, 100.0, 1.0, 0.0, 0.0, -1000.0, Call),
        Err(NumericalFailure)
    );
}
