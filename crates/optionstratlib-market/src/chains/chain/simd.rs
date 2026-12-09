//! SIMD refreshes of the two long contracts represented by each chain strike.

use super::{OptionChain, price_in_parallel};
use crate::chains::OptionData;
use crate::error::ChainError;
use chrono::{DateTime, Utc};
use optionstratlib_core::model::{ExpirationDate, ExpirationDateError, OptionStyle, Options, Side};
use optionstratlib_core::utils::time::{ReferenceCarrier, evaluation_time};
use optionstratlib_pricing::error::GreeksError;
use optionstratlib_pricing::greeks::{
    Greek, GreekBatchPrecision, Greeks, delta, delta_gamma_batch, gamma, greeks_batch,
};
use rayon::prelude::*;
use rust_decimal::Decimal;
use tracing::debug;

// Each full block fills one f32 vector or two f64 vectors per option style.
const STRIKES_PER_BLOCK: usize = 8;

impl OptionChain {
    /// Refreshes call delta, put delta and gamma with the selected batch precision.
    /// Use [`Self::try_update_greek_snapshots_simd`] to refresh the full snapshots.
    ///
    /// # Errors
    ///
    /// Returns the error from [`Self::require_time_to_expiry`] before updating any strike.
    pub fn try_update_greeks_simd(
        &mut self,
        precision: GreekBatchPrecision,
    ) -> Result<(), ChainError> {
        self.refresh_simd(precision, false)
    }

    /// Refreshes both twelve-Greek snapshots per strike and their delta/gamma
    /// mirrors with the selected batch precision. A failed snapshot still permits
    /// computing the individual delta and gamma, as in [`Self::try_update_greek_snapshots`].
    ///
    /// # Errors
    ///
    /// Returns the error from [`Self::require_time_to_expiry`] before updating any strike.
    pub fn try_update_greek_snapshots_simd(
        &mut self,
        precision: GreekBatchPrecision,
    ) -> Result<(), ChainError> {
        self.refresh_simd(precision, true)
    }

    fn refresh_simd(
        &mut self,
        precision: GreekBatchPrecision,
        snapshots: bool,
    ) -> Result<(), ChainError> {
        self.require_time_to_expiry()?;
        let valuation = self
            .options
            .iter()
            .any(|r| matches!(r.expiration_date, Some(ExpirationDate::DateTime(_))))
            .then(evaluation_time)
            .transpose()
            .map_err(ExpirationDateError::from)?;
        let mut strikes: Vec<_> = std::mem::take(&mut self.options).into_iter().collect();
        if strikes.len() > STRIKES_PER_BLOCK && price_in_parallel(strikes.len()) {
            let carrier = ReferenceCarrier::capture();
            strikes.par_chunks_mut(STRIKES_PER_BLOCK).for_each(|block| {
                carrier.run(|| refresh_strikes(block, precision, snapshots, valuation));
            });
        } else {
            refresh_strikes(&mut strikes, precision, snapshots, valuation);
        }
        self.options = strikes.into_iter().collect();
        Ok(())
    }
}

fn refresh_contract(
    row: &OptionData,
    valuation: Option<DateTime<Utc>>,
) -> Result<Options, ChainError> {
    let mut option = row.get_option(Side::Long, OptionStyle::Call)?;
    if let (ExpirationDate::DateTime(_), Some(at)) = (option.expiration_date, valuation) {
        // get_years_at uses Actual/365 Fixed with whole elapsed days for a
        // DateTime. Both styles and any scalar retries see that same maturity.
        let days = option.expiration_date.get_days_at(at)?.checked_floor()?;
        option.expiration_date = ExpirationDate::Days(days);
    }
    Ok(option)
}

fn refresh_strikes(
    strikes: &mut [OptionData],
    precision: GreekBatchPrecision,
    snapshots: bool,
    valuation: Option<DateTime<Utc>>,
) {
    let mut contracts = Vec::with_capacity(strikes.len());
    let mut rows = Vec::with_capacity(strikes.len());
    for row in strikes {
        match refresh_contract(row, valuation) {
            Ok(option) => {
                contracts.push(option);
                rows.push(row);
            }
            Err(error) => {
                // A feed can supply delta/gamma even if the inputs needed
                // to build a contract are missing. Preserve those mirrors.
                debug!(strike = %row.strike_price, %error, "Cannot build option for Greek refresh");
                if snapshots {
                    row.invalidate_greek_snapshots();
                }
            }
        }
    }

    for style in [OptionStyle::Call, OptionStyle::Put] {
        for option in &mut contracts {
            option.option_style = style;
        }
        let entries = rows.iter_mut().zip(&contracts);
        if snapshots {
            for ((row, option), result) in entries.zip(greeks_batch(&contracts, precision)) {
                // Theta cancellation can send just one style to the scalar
                // backend. Reprice both together before publishing different
                // gamma values for the same strike, including through alpha.
                if style == OptionStyle::Put
                    && result
                        .as_ref()
                        .is_ok_and(|put| Some(put.gamma) != row.gamma)
                {
                    let call = Options {
                        option_style: OptionStyle::Call,
                        ..option.clone()
                    };
                    store_snapshot(row, &call, call.greeks());
                    store_snapshot(row, option, option.greeks());
                } else {
                    store_snapshot(row, option, result);
                }
            }
        } else {
            for ((row, option), (delta, gamma)) in
                entries.zip(delta_gamma_batch(&contracts, precision))
            {
                store_mirrors(row, option, delta, gamma);
            }
        }
    }
}

fn store_snapshot(row: &mut OptionData, option: &Options, result: Result<Greek, GreeksError>) {
    let snapshot = row.snapshot_from_greeks(option.option_style, result);
    let (delta, gamma) = snapshot.as_ref().map_or_else(
        || (delta(option), gamma(option)),
        |s| (Ok(s.delta), Ok(s.gamma)),
    );
    store_mirrors(row, option, delta, gamma);
    match option.option_style {
        OptionStyle::Call => row.greeks_call = snapshot,
        OptionStyle::Put => row.greeks_put = snapshot,
    }
}

fn store_mirrors(
    row: &mut OptionData,
    option: &Options,
    delta: Result<Decimal, GreeksError>,
    gamma: Result<Decimal, GreeksError>,
) {
    let value = |name: &str, result: Result<Decimal, GreeksError>| {
        result.inspect_err(|error| {
            debug!(strike = %row.strike_price, style = ?option.option_style, greek = name, %error, "Greek calculation failed");
        }).ok()
    };
    match option.option_style {
        OptionStyle::Call => {
            row.delta_call = value("delta", delta);
            row.gamma = value("gamma", gamma);
        }
        OptionStyle::Put => row.delta_put = value("delta", delta),
    }
}
