//! Portfolio aggregation, deterministic limits and the tails of European Greeks.

use optionstratlib_core::model::{
    ExpirationDate, OptionStyle, OptionType, Options, Positive, Side,
};
use optionstratlib_core::pos_or_panic;
use optionstratlib_pricing::error::greeks::{GreeksError, MathErrorKind};
use optionstratlib_pricing::greeks::{EuropeanGreeks, Greeks};
use optionstratlib_pricing::pricing::black_scholes;
use rust_decimal::{Decimal, MathematicalOps};
use rust_decimal_macros::dec;

struct Book(Vec<Options>);

impl Greeks for Book {
    fn get_options(&self) -> Result<Vec<&Options>, GreeksError> {
        Ok(self.0.iter().collect())
    }
}

fn option(style: OptionStyle, side: Side) -> Options {
    Options::new(
        OptionType::European,
        side,
        "A".into(),
        Positive::HUNDRED,
        ExpirationDate::Days(pos_or_panic!(365.0)),
        pos_or_panic!(0.25),
        Positive::ONE,
        pos_or_panic!(98.0),
        dec!(0.07),
        style,
        pos_or_panic!(0.015),
        None,
    )
}

#[test]
fn aggregate_elasticity_uses_net_value_and_all_other_greeks_add()
-> Result<(), Box<dyn std::error::Error>> {
    let a = Options {
        quantity: Positive::TWO,
        contract_size: pos_or_panic!(10.0),
        ..option(OptionStyle::Call, Side::Long)
    };
    let b = Options {
        underlying_symbol: "B".into(),
        underlying_price: pos_or_panic!(105.0),
        quantity: pos_or_panic!(3.0),
        ..option(OptionStyle::Put, Side::Short)
    };
    let net_value = black_scholes(&a)? * dec!(20) + black_scholes(&b)? * dec!(3);
    let spot_delta =
        a.underlying_price.to_dec() * a.delta()? + b.underlying_price.to_dec() * b.delta()?;
    let book = Book(vec![a.clone(), b.clone()]);
    let bundle = book.european_greeks()?;
    assert_eq!(bundle.lambda, Some(book.lambda()?));
    assert!((book.lambda()? - spot_delta / net_value).abs() < dec!(1e-12));
    for (bundled, individual, sum) in [
        (
            bundle.dual_delta,
            book.dual_delta()?,
            a.dual_delta()? + b.dual_delta()?,
        ),
        (
            bundle.dual_gamma,
            book.dual_gamma()?,
            a.dual_gamma()? + b.dual_gamma()?,
        ),
        (bundle.speed, book.speed()?, a.speed()? + b.speed()?),
        (bundle.zomma, book.zomma()?, a.zomma()? + b.zomma()?),
        (bundle.ultima, book.ultima()?, a.ultima()? + b.ultima()?),
        (bundle.vera, book.vera()?, a.vera()? + b.vera()?),
        (
            bundle.parmicharma,
            book.parmicharma()?,
            a.parmicharma()? + b.parmicharma()?,
        ),
    ] {
        assert_eq!(bundled, individual);
        assert_eq!(individual, sum);
    }
    Ok(())
}

#[test]
fn offsetting_positions_and_empty_books_have_undefined_elasticity() -> Result<(), GreeksError> {
    for book in [
        Book(vec![]),
        Book(vec![
            option(OptionStyle::Call, Side::Long),
            option(OptionStyle::Call, Side::Short),
        ]),
    ] {
        assert_eq!(book.european_greeks()?, EuropeanGreeks::default());
        assert!(matches!(
            book.lambda(),
            Err(GreeksError::MathError(MathErrorKind::DivisionByZero))
        ));
    }
    Ok(())
}

#[test]
fn zero_value_portfolio_retains_its_strike_exposure() -> Result<(), GreeksError> {
    let call = Options {
        expiration_date: ExpirationDate::Days(Positive::ZERO),
        underlying_price: pos_or_panic!(110.0),
        ..option(OptionStyle::Call, Side::Long)
    };
    let put = Options {
        underlying_price: pos_or_panic!(90.0),
        underlying_symbol: "B".into(),
        option_style: OptionStyle::Put,
        side: Side::Short,
        ..call.clone()
    };
    let result = Book(vec![call, put]).european_greeks()?;
    assert_eq!(result.lambda, None);
    assert_eq!(result.dual_delta, dec!(-2));
    Ok(())
}

#[test]
fn fractional_position_retains_unit_elasticity_and_zero_size_has_none() -> Result<(), GreeksError> {
    let unit = Options {
        strike_price: Positive::ONE,
        underlying_price: Positive::ONE,
        ..option(OptionStyle::Call, Side::Long)
    };
    let tiny = Options {
        quantity: Positive::new_decimal(dec!(1e-28))?,
        side: Side::Short,
        ..unit.clone()
    };
    assert_eq!(tiny.lambda()?, unit.lambda()?);
    assert_eq!(tiny.european_greeks()?.lambda, Some(unit.lambda()?));
    let put = Options {
        option_style: OptionStyle::Put,
        ..unit.clone()
    };
    let reference = Book(vec![unit.clone(), put.clone()]).lambda()?;
    let tiny_put = Options {
        quantity: tiny.quantity,
        side: Side::Short,
        ..put
    };
    let tiny_book = Book(vec![tiny, tiny_put]);
    assert_eq!(tiny_book.lambda()?, reference);
    assert_eq!(tiny_book.european_greeks()?.lambda, Some(reference));
    let empty = Options {
        contract_size: Positive::ZERO,
        ..unit
    };
    assert_eq!(empty.european_greeks()?, EuropeanGreeks::default());
    assert!(empty.lambda().is_err());
    Ok(())
}

#[test]
fn deep_otm_put_elasticity_agrees_with_its_small_signed_delta()
-> Result<(), Box<dyn std::error::Error>> {
    let put = Options {
        underlying_price: pos_or_panic!(6.0),
        strike_price: Positive::ONE,
        risk_free_rate: Decimal::ZERO,
        dividend_yield: Positive::ZERO,
        implied_volatility: pos_or_panic!(0.2),
        ..option(OptionStyle::Put, Side::Long)
    };
    assert!(put.delta()? < Decimal::ZERO);
    assert!((put.lambda()? - dec!(-45.37185376)).abs() < dec!(1e-6));
    // Absolute prices this small have only a few significant Decimal digits.
    let from_price = dec!(6) * put.delta()? / black_scholes(&put)?;
    assert!((put.lambda()? - from_price).abs() < dec!(1e-4));
    Ok(())
}

#[test]
fn at_expiry_strike_delta_uses_intrinsic_and_lambda_can_be_absent() -> Result<(), GreeksError> {
    for (style, spot, dual_delta, lambda) in [
        (OptionStyle::Call, 125, dec!(-1), Some(dec!(5))),
        (OptionStyle::Put, 80, dec!(1), Some(dec!(-4))),
        (OptionStyle::Call, 100, dec!(-0.5), None),
        (OptionStyle::Put, 100, dec!(0.5), None),
        (OptionStyle::Call, 80, dec!(0), None),
    ] {
        let leg = Options {
            underlying_price: Positive::new_decimal(Decimal::from(spot))?,
            expiration_date: ExpirationDate::Days(Positive::ZERO),
            ..option(style, Side::Long)
        };
        let result = leg.european_greeks()?;
        assert_eq!(result.lambda, lambda);
        assert_eq!(result.dual_delta, dual_delta);
        assert_eq!(result.dual_gamma, Decimal::ZERO);
        assert_eq!(result.parmicharma, Decimal::ZERO);
    }
    Ok(())
}

#[test]
fn zero_volatility_uses_forward_moneyness_and_dividend_carry() -> Result<(), GreeksError> {
    // Spot is below strike but the one-year forward exceeds the strike.
    let call = Options {
        implied_volatility: Positive::ZERO,
        ..option(OptionStyle::Call, Side::Long)
    };
    let df = (-dec!(0.07)).exp();
    let dq = (-dec!(0.015)).exp();
    let value = dec!(98) * dq - dec!(100) * df;
    let out = call.european_greeks()?;
    assert!((out.dual_delta + df).abs() < dec!(1e-14));
    assert!((call.lambda()? - dec!(98) * dq / value).abs() < dec!(1e-12));
    assert!((out.parmicharma - dq * (dec!(0.015) / dec!(365)).powi(2)).abs() < dec!(1e-20));
    assert_eq!(out.dual_gamma, Decimal::ZERO);
    let kink = Options {
        underlying_price: Positive::HUNDRED,
        risk_free_rate: dec!(0.015),
        ..call
    };
    assert!((kink.dual_delta()? + dq / Decimal::TWO).abs() < dec!(1e-14));
    assert!(kink.dual_gamma().is_err());
    assert!(kink.parmicharma().is_err());
    let closed = Options {
        quantity: Positive::ZERO,
        ..kink
    };
    assert_eq!(closed.european_greeks()?, EuropeanGreeks::default());
    Ok(())
}

#[test]
fn strike_greeks_keep_representable_tails_and_discount_negative_rates() -> Result<(), GreeksError> {
    let call = Options {
        underlying_price: pos_or_panic!(175.0),
        risk_free_rate: dec!(-0.012),
        dividend_yield: Positive::ZERO,
        implied_volatility: pos_or_panic!(0.1),
        ..option(OptionStyle::Call, Side::Long)
    };
    let put = Options {
        option_style: OptionStyle::Put,
        ..call.clone()
    };
    let df = dec!(0.012).exp();
    let d2 = ((dec!(1.75)).ln() - dec!(0.012) - dec!(0.005)) / dec!(0.1);
    let density = dec!(0.398942280401432678) * (-d2 * d2 / Decimal::TWO).exp();
    let expected = df * density / dec!(10);
    assert!((call.dual_gamma()? / expected - Decimal::ONE).abs() < dec!(1e-10));
    assert_eq!(call.dual_gamma()?, put.dual_gamma()?);
    assert!((call.dual_delta()? - put.dual_delta()? + df).abs() < dec!(1e-13));
    Ok(())
}

#[test]
fn non_european_legs_cannot_silently_enter_the_european_aggregate() {
    let vanilla = option(OptionStyle::Call, Side::Long);
    let american = Options {
        option_type: OptionType::American,
        ..vanilla.clone()
    };
    assert!(matches!(american.speed(), Err(GreeksError::Pricing(_))));
    assert!(Book(vec![vanilla, american]).european_greeks().is_err());
}
