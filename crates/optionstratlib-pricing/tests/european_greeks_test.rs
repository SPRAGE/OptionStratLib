//! Derivative and position-scaling identities for the European vanilla Greeks.

use optionstratlib_core::model::{
    ExpirationDate, OptionStyle, OptionType, Options, Positive, Side,
};
use optionstratlib_pricing::error::greeks::GreeksError;
use optionstratlib_pricing::greeks::{
    delta, dual_delta, dual_gamma, gamma, lambda, parmicharma, rho, speed, ultima, vera, vomma,
    zomma,
};
use optionstratlib_pricing::pricing::black_scholes;
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use std::error::Error;

const SPOT: Decimal = dec!(103);
const STRIKE: Decimal = dec!(97);
const VOL: Decimal = dec!(0.28);
const DAYS: Decimal = dec!(219);

fn positive(value: Decimal) -> Positive {
    Positive::new_decimal(value).expect("nonnegative fixture input")
}

fn european(style: OptionStyle) -> Options {
    Options::new(
        OptionType::European,
        Side::Long,
        "TEST".to_owned(),
        positive(STRIKE),
        ExpirationDate::Days(positive(DAYS)),
        positive(VOL),
        Positive::ONE,
        positive(SPOT),
        dec!(0.061),
        style,
        positive(dec!(0.018)),
        None,
    )
}

fn slope(up: Decimal, down: Decimal, step: Decimal) -> Decimal {
    (up - down) / (Decimal::TWO * step)
}

fn curvature(up: Decimal, mid: Decimal, down: Decimal, step: Decimal) -> Decimal {
    (up - Decimal::TWO * mid + down) / (step * step)
}

#[track_caller]
fn assert_close(name: &str, actual: Decimal, expected: Decimal, tolerance: Decimal) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{name}: got {actual}, expected {expected} within {tolerance}"
    );
}

#[test]
fn spot_and_strike_sensitivities_match_bumped_prices_and_gamma() -> Result<(), Box<dyn Error>> {
    let step = dec!(0.01);
    for style in [OptionStyle::Call, OptionStyle::Put] {
        let option = european(style);
        let spot_bump = |change| Options {
            underlying_price: positive(SPOT + change),
            ..option.clone()
        };
        let strike_bump = |change| Options {
            strike_price: positive(STRIKE + change),
            ..option.clone()
        };
        let (spot_up, spot_down) = (spot_bump(step), spot_bump(-step));
        let price = black_scholes(&option)?;
        let spot_slope = slope(black_scholes(&spot_up)?, black_scholes(&spot_down)?, step);
        assert_close(
            "lambda",
            lambda(&option)?,
            SPOT * spot_slope / price,
            dec!(3e-7),
        );
        assert_close(
            "speed",
            speed(&option)?,
            slope(gamma(&spot_up)?, gamma(&spot_down)?, step),
            dec!(1e-10),
        );

        let strike_up = black_scholes(&strike_bump(step))?;
        let strike_down = black_scholes(&strike_bump(-step))?;
        assert_close(
            "dual delta",
            dual_delta(&option)?,
            slope(strike_up, strike_down, step),
            dec!(5e-9),
        );
        assert_close(
            "dual gamma",
            dual_gamma(&option)?,
            curvature(strike_up, price, strike_down, step),
            dec!(5e-9),
        );
    }
    Ok(())
}

#[test]
fn volatility_sensitivities_match_bumped_gamma_vomma_and_rho() -> Result<(), GreeksError> {
    // Sigma is a decimal fraction. The published vomma and rho already carry
    // the factor 1/100 that their volatility derivatives must preserve.
    let step = dec!(0.00002);
    for style in [OptionStyle::Call, OptionStyle::Put] {
        let option = european(style);
        let vol_bump = |change| Options {
            implied_volatility: positive(VOL + change),
            ..option.clone()
        };
        let (up, down) = (vol_bump(step), vol_bump(-step));
        assert_close(
            "zomma",
            zomma(&option)?,
            slope(gamma(&up)?, gamma(&down)?, step),
            dec!(1e-9),
        );
        assert_close(
            "ultima",
            ultima(&option)?,
            slope(vomma(&up)?, vomma(&down)?, step),
            dec!(5e-8),
        );
        assert_close(
            "vera",
            vera(&option)?,
            slope(rho(&up)?, rho(&down)?, step),
            dec!(5e-9),
        );
    }
    Ok(())
}

#[test]
fn parmicharma_matches_second_day_derivative_of_delta() -> Result<(), GreeksError> {
    let step_days = dec!(0.05);
    for style in [OptionStyle::Call, OptionStyle::Put] {
        let option = european(style);
        let day_bump = |change| Options {
            expiration_date: ExpirationDate::Days(positive(DAYS + change)),
            ..option.clone()
        };
        let expected = curvature(
            delta(&day_bump(step_days))?,
            delta(&option)?,
            delta(&day_bump(-step_days))?,
            step_days,
        );
        assert_close(
            "parmicharma per day squared",
            parmicharma(&option)?,
            expected,
            dec!(8e-13),
        );
    }
    Ok(())
}

#[test]
fn atm_parmicharma_matches_twice_differentiated_delta_at_zero_carry() -> Result<(), GreeksError> {
    // At S = K, r = q = 0 and sigma = 0.2, call delta is Phi(0.1 sqrt(T))
    // and put delta differs by a constant. At T = 1 their second derivatives
    // in years are both -0.02525 * phi(0.1).
    let days_per_year = dec!(365);
    for style in [OptionStyle::Call, OptionStyle::Put] {
        let option = Options {
            strike_price: Positive::HUNDRED,
            underlying_price: Positive::HUNDRED,
            risk_free_rate: Decimal::ZERO,
            dividend_yield: Positive::ZERO,
            expiration_date: ExpirationDate::Days(positive(days_per_year)),
            implied_volatility: positive(dec!(0.2)),
            ..european(style)
        };
        let annual = parmicharma(&option)? * days_per_year * days_per_year;
        assert_close(
            "annual ATM parmicharma",
            annual,
            dec!(-0.010023051823794548),
            dec!(1e-13),
        );
    }
    Ok(())
}

#[test]
fn tiny_volatility_retains_the_atm_limits_of_vera_and_ultima() -> Result<(), GreeksError> {
    // T = 1 and zero carry give d1 = sigma/2 and d2 = -sigma/2.
    // As sigma tends to zero, vera -> -S*phi(0)/200 and ultima -> -S*phi(0)/400.
    let option = Options {
        underlying_price: Positive::HUNDRED,
        strike_price: Positive::HUNDRED,
        expiration_date: ExpirationDate::Days(positive(dec!(365))),
        risk_free_rate: Decimal::ZERO,
        dividend_yield: Positive::ZERO,
        implied_volatility: positive(dec!(1e-15)),
        ..european(OptionStyle::Call)
    };
    assert_close(
        "ATM vera",
        vera(&option)?,
        dec!(-0.1994711402007163),
        dec!(1e-14),
    );
    assert_close(
        "ATM ultima",
        ultima(&option)?,
        dec!(-0.0997355701003582),
        dec!(1e-14),
    );
    Ok(())
}

#[test]
fn a_subscale_spot_strike_ratio_still_changes_strike_delta() -> Result<(), GreeksError> {
    // A one-unit spot bump is +/-2.5e-29 of strike. The raw ratio rounds to
    // one; divided by the volatility it puts d2 at +/-0.25.
    let strike = dec!(4e28);
    for (change, expected) in [
        (Decimal::ONE, dec!(-0.5987063256829237)),
        (Decimal::NEGATIVE_ONE, dec!(-0.4012936743170763)),
    ] {
        let option = Options {
            underlying_price: positive(strike + change),
            strike_price: positive(strike),
            expiration_date: ExpirationDate::Days(positive(dec!(365))),
            risk_free_rate: Decimal::ZERO,
            dividend_yield: Positive::ZERO,
            implied_volatility: positive(dec!(1e-28)),
            ..european(OptionStyle::Call)
        };
        assert_close(
            "near-strike dual delta",
            dual_delta(&option)?,
            expected,
            dec!(1e-13),
        );
    }
    Ok(())
}

#[test]
fn narrow_volatility_preserves_cancellation_at_the_forward_strike() -> Result<(), GreeksError> {
    let option = Options {
        underlying_price: Positive::HUNDRED,
        strike_price: positive(dec!(110)),
        expiration_date: ExpirationDate::Days(positive(dec!(365))),
        risk_free_rate: dec!(0.0953101798043248600439521233), // ln(1.1)
        dividend_yield: Positive::ZERO,
        implied_volatility: positive(dec!(1e-15)),
        ..european(OptionStyle::Call)
    };
    // F = K at this rate, to the precision of the rate literal. Dual delta
    // therefore tends to -exp(-r)/2 = -5/11.
    assert_close(
        "forward ATM dual delta",
        dual_delta(&option)?,
        dec!(-5) / dec!(11),
        dec!(1e-12),
    );

    // ln(1 + 1e-15) - 1e-15 is about -5e-31. With a 1e-28 volatility
    // this puts d2 at -0.005 even though both terms agree to 15 digits.
    let cancelling = Options {
        underlying_price: positive(dec!(100.0000000000001)),
        strike_price: Positive::HUNDRED,
        risk_free_rate: Decimal::ZERO,
        dividend_yield: positive(dec!(1e-15)),
        implied_volatility: positive(dec!(1e-28)),
        ..option
    };
    assert_close(
        "near-spot carry cancellation",
        dual_delta(&cancelling)?,
        dec!(-0.4980052969092592),
        dec!(1e-13),
    );
    Ok(())
}

#[test]
fn position_scaling_preserves_elasticity_and_scales_the_other_greeks() -> Result<(), GreeksError> {
    type Greek = fn(&Options) -> Result<Decimal, GreeksError>;
    let additive: [(&str, Greek); 7] = [
        ("speed", speed),
        ("zomma", zomma),
        ("ultima", ultima),
        ("dual delta", dual_delta),
        ("dual gamma", dual_gamma),
        ("vera", vera),
        ("parmicharma", parmicharma),
    ];
    for style in [OptionStyle::Call, OptionStyle::Put] {
        let unit = european(style);
        let elasticity = lambda(&unit)?;
        if style == OptionStyle::Call {
            assert!(elasticity > Decimal::ZERO);
        } else {
            assert!(elasticity < Decimal::ZERO);
        }
        for (side, weight) in [(Side::Long, dec!(21)), (Side::Short, dec!(-21))] {
            let position = Options {
                side,
                quantity: positive(dec!(3)),
                contract_size: positive(dec!(7)),
                ..unit.clone()
            };
            assert_close(
                "position elasticity",
                lambda(&position)?,
                elasticity,
                dec!(1e-20),
            );
            for (name, greek) in additive {
                assert_close(name, greek(&position)?, weight * greek(&unit)?, dec!(1e-20));
            }
        }
    }
    Ok(())
}
