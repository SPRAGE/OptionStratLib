//! Benchmarks of the `optionstratlib-pricing` Greeks (#789).
//!
//! Every analytic Greek one at a time, the full snapshot that shares the
//! Black-Scholes kernels, the finite-difference Greeks, the Black-76 and
//! Garman-Kohlhagen variants, the `d1` / `N(x)` kernels, and the per-chain
//! sweep that multiplies all of it by the strike count.
//!
//! Run with `cargo bench -p optionstratlib-pricing --bench greeks`.
//! Add `--features simd -- greeks/batch` to compare the two SIMD widths and scalar.

use chrono::Utc;
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main};
use optionstratlib_core::model::option::ExoticParams;
use optionstratlib_core::model::{
    ExpirationDate, OptionStyle, OptionType, Options, Position, Positive, Side,
};
use optionstratlib_core::pos_or_panic;
use optionstratlib_pricing::greeks::numerical::{
    numerical_delta, numerical_gamma, numerical_rho, numerical_theta, numerical_vega,
};
use optionstratlib_pricing::greeks::{
    Greeks, big_n, d1, delta_b76, delta_gk, gamma_b76, gamma_gk, n, vega_b76, vega_gk,
};
use rust_decimal_macros::dec;
use std::fmt::Debug;
use std::hint::black_box;

/// Strike counts of the chain sweep: a weekly, a monthly, a full chain.
const CHAIN_SIZES: [usize; 3] = [10, 50, 200];

/// Checks that `f` succeeds on the fixture, then measures it.
///
/// A path that fails fast would otherwise be timed as its error branch and
/// report a misleadingly cheap number.
fn bench_ok<T, E: Debug>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    mut f: impl FnMut() -> Result<T, E>,
) {
    if let Err(e) = f() {
        panic!("bench `{name}`: the fixture returned an error: {e:?}");
    }
    group.bench_function(name, |bench| bench.iter(|| black_box(f())));
}

/// Strike `strike` on a spot of 100, 30 days, 20% volatility, 5% rate, 1%
/// yield. Well before expiry, so no Greek takes its `T == 0` early return.
fn option_at(strike: Positive) -> Options {
    Options::new(
        OptionType::European,
        Side::Long,
        "BENCH".to_string(),
        strike,
        ExpirationDate::Days(pos_or_panic!(30.0)),
        pos_or_panic!(0.2),
        Positive::ONE,
        Positive::HUNDRED,
        dec!(0.05),
        OptionStyle::Call,
        pos_or_panic!(0.01),
        None,
    )
}

/// The same contract as an FX option: Garman-Kohlhagen reads the foreign
/// rate from the exotic parameters.
fn fx_option_at(strike: Positive) -> Options {
    let mut option = option_at(strike);
    option.exotic_params = Some(ExoticParams {
        foreign_rate: Some(dec!(0.03)),
        ..ExoticParams::default()
    });
    option
}

fn bench_single_greeks(c: &mut Criterion) {
    let mut group = c.benchmark_group("greeks/analytic");
    let option = option_at(pos_or_panic!(105.0));

    bench_ok(&mut group, "delta", || black_box(&option).delta());
    bench_ok(&mut group, "gamma", || black_box(&option).gamma());
    bench_ok(&mut group, "theta", || black_box(&option).theta());
    bench_ok(&mut group, "vega", || black_box(&option).vega());
    bench_ok(&mut group, "rho", || black_box(&option).rho());
    bench_ok(&mut group, "rho_d", || black_box(&option).rho_d());
    bench_ok(&mut group, "alpha", || black_box(&option).alpha());
    bench_ok(&mut group, "vanna", || black_box(&option).vanna());
    bench_ok(&mut group, "vomma", || black_box(&option).vomma());
    bench_ok(&mut group, "veta", || black_box(&option).veta());
    bench_ok(&mut group, "charm", || black_box(&option).charm());
    bench_ok(&mut group, "color", || black_box(&option).color());
    // All twelve through the shared kernels: compare with the sum of the
    // single Greeks above to see what the memoisation saves.
    bench_ok(&mut group, "greeks_snapshot", || {
        black_box(&option).greeks()
    });

    let position = Position::new(
        option.clone(),
        pos_or_panic!(1.2),
        Utc::now(),
        Positive::ZERO,
        Positive::ZERO,
        None,
        None,
    );
    bench_ok(&mut group, "position_greeks_snapshot", || {
        black_box(&position).greeks()
    });
    group.finish();
}

fn bench_model_variants(c: &mut Criterion) {
    let mut group = c.benchmark_group("greeks/variants");
    let option = option_at(pos_or_panic!(105.0));

    bench_ok(&mut group, "numerical_delta", || {
        numerical_delta(black_box(&option))
    });
    bench_ok(&mut group, "numerical_gamma", || {
        numerical_gamma(black_box(&option))
    });
    bench_ok(&mut group, "numerical_vega", || {
        numerical_vega(black_box(&option))
    });
    bench_ok(&mut group, "numerical_theta", || {
        numerical_theta(black_box(&option))
    });
    bench_ok(&mut group, "numerical_rho", || {
        numerical_rho(black_box(&option))
    });
    bench_ok(&mut group, "delta_b76", || delta_b76(black_box(&option)));
    bench_ok(&mut group, "gamma_b76", || gamma_b76(black_box(&option)));
    bench_ok(&mut group, "vega_b76", || vega_b76(black_box(&option)));
    let fx = fx_option_at(pos_or_panic!(105.0));
    bench_ok(&mut group, "delta_gk", || delta_gk(black_box(&fx)));
    bench_ok(&mut group, "gamma_gk", || gamma_gk(black_box(&fx)));
    bench_ok(&mut group, "vega_gk", || vega_gk(black_box(&fx)));
    group.finish();
}

fn bench_kernels(c: &mut Criterion) {
    let mut group = c.benchmark_group("greeks/kernels");
    let x = dec!(0.3172);
    bench_ok(&mut group, "d1", || {
        d1(
            black_box(Positive::HUNDRED),
            pos_or_panic!(105.0),
            dec!(0.04),
            pos_or_panic!(0.0822),
            pos_or_panic!(0.2),
        )
    });
    bench_ok(&mut group, "n_pdf", || n(black_box(x)));
    bench_ok(&mut group, "big_n_cdf", || big_n(black_box(x)));
    group.finish();
}

fn bench_chain_sweep(c: &mut Criterion) {
    let mut group = c.benchmark_group("greeks/chain");
    for size in CHAIN_SIZES {
        // Strikes from 70% to 130% of the spot.
        let options: Vec<Options> = (0..size)
            .map(|i| option_at(pos_or_panic!(70.0 + 60.0 * (i as f64) / (size as f64))))
            .collect();
        group.throughput(Throughput::Elements(size as u64));
        bench_ok(&mut group, &format!("delta/{size}"), || {
            options
                .iter()
                .map(|o| black_box(o).delta())
                .collect::<Result<Vec<_>, _>>()
        });
        bench_ok(&mut group, &format!("greeks_snapshot/{size}"), || {
            options
                .iter()
                .map(|o| black_box(o).greeks())
                .collect::<Result<Vec<_>, _>>()
        });
    }
    group.finish();
    #[cfg(feature = "simd")]
    bench_greek_batches(c);
}

#[cfg(feature = "simd")]
fn bench_greek_batches(c: &mut Criterion) {
    use optionstratlib_pricing::greeks::{
        GreekBatchPrecision, delta, delta_gamma_batch, european_greeks_batch, gamma, greeks_batch,
    };

    let mut group = c.benchmark_group("greeks/batch");
    for size in CHAIN_SIZES {
        let options: Vec<_> = (0..size)
            .map(|i| {
                let mut option = option_at(pos_or_panic!(85.0 + 30.0 * i as f64 / size as f64));
                if i % 2 == 1 {
                    option.option_style = OptionStyle::Put;
                }
                option
            })
            .collect();
        group.throughput(Throughput::Elements(size as u64));
        for (name, mode) in [
            ("scalar", None),
            ("f64x4", Some(GreekBatchPrecision::F64x4)),
            ("f32x8", Some(GreekBatchPrecision::F32x8)),
        ] {
            // Every timed call starts from the same Options slice and returns
            // a newly collected, ordered vector including per-contract status.
            let snapshot = || {
                let rows = black_box(options.as_slice());
                match mode {
                    Some(p) => greeks_batch(rows, p),
                    None => rows.iter().map(Greeks::greeks).collect(),
                }
            };
            let european = || {
                let rows = black_box(options.as_slice());
                match mode {
                    Some(p) => european_greeks_batch(rows, p),
                    None => rows.iter().map(Greeks::european_greeks).collect(),
                }
            };
            let delta_gamma = || {
                let rows = black_box(options.as_slice());
                match mode {
                    Some(p) => delta_gamma_batch(rows, p),
                    None => rows.iter().map(|row| (delta(row), gamma(row))).collect(),
                }
            };
            assert!(snapshot().iter().all(Result::is_ok), "{name} snapshot");
            assert!(
                european().iter().all(Result::is_ok),
                "{name} European Greeks"
            );
            assert!(
                delta_gamma().iter().all(|(d, g)| d.is_ok() && g.is_ok()),
                "{name} delta/gamma"
            );
            group.bench_function(format!("snapshot/{name}/{size}"), |b| b.iter(&snapshot));
            group.bench_function(format!("european/{name}/{size}"), |b| b.iter(&european));
            group.bench_function(format!("delta_gamma/{name}/{size}"), |b| {
                b.iter(&delta_gamma)
            });
        }
    }
    group.finish();
}

/// Prepared native-float inputs and reusable outputs for both public precisions.
fn bench_selected_float_greeks(c: &mut Criterion) {
    use optionstratlib_pricing::greeks::float::{
        EuropeanInput, GreekField, GreekSet, european_greeks_f32_into, european_greeks_f64_into,
    };

    fn rows<T: From<f32>>(years: f32, volatility: f32) -> Vec<EuropeanInput<T>> {
        (85_u16..117)
            .flat_map(|strike| {
                [OptionStyle::Call, OptionStyle::Put].map(|style| EuropeanInput {
                    spot: 100.0.into(),
                    strike: f32::from(strike).into(),
                    years: years.into(),
                    volatility: volatility.into(),
                    rate: 0.0.into(),
                    dividend_yield: 0.0.into(),
                    position_size: 1.0.into(),
                    style,
                })
            })
            .collect()
    }

    let single = rows::<f32>(0.5, 0.25);
    let double = rows::<f64>(0.5, 0.25);
    let mut out32 = Vec::with_capacity(single.len());
    let mut out64 = Vec::with_capacity(double.len());
    let mut group = c.benchmark_group("greeks/selected_float_64");
    group.throughput(Throughput::Elements(single.len() as u64));
    let seventeen = GreekSet::ALL
        .without(GreekField::Alpha)
        .without(GreekField::Vera)
        .without(GreekField::Parmicharma);
    for (name, fields) in [
        ("delta_gamma", GreekSet::DELTA_GAMMA),
        ("selected_17", seventeen),
        ("all", GreekSet::ALL),
    ] {
        european_greeks_f32_into(&single, fields, &mut out32);
        european_greeks_f64_into(&double, fields, &mut out64);
        assert!(out32.iter().all(Result::is_ok) && out64.iter().all(Result::is_ok));
        group.bench_function(format!("f32/{name}"), |b| {
            b.iter(|| {
                european_greeks_f32_into(black_box(&single), fields, &mut out32);
                black_box(&out32);
            })
        });
        group.bench_function(format!("f64/{name}"), |b| {
            b.iter(|| {
                european_greeks_f64_into(black_box(&double), fields, &mut out64);
                black_box(&out64);
            })
        });
    }
    let wings = rows::<f32>(0.05, 0.05);
    european_greeks_f32_into(&wings, seventeen, &mut out32);
    assert!(out32.iter().all(Result::is_ok));
    group.bench_function("f32/selected_17_wings", |b| {
        b.iter(|| {
            european_greeks_f32_into(black_box(&wings), seventeen, &mut out32);
            black_box(&out32);
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_single_greeks,
    bench_model_variants,
    bench_kernels,
    bench_chain_sweep,
    bench_selected_float_greeks
);
criterion_main!(benches);
