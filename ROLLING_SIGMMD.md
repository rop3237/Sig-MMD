# Rolling Sig-MMD notebook

The entry point remains `main_sigformation.ipynb`. Shared implementation lives in
`rolling_sigmmd.py`; importing it does not start training or generation.

| Fold | Train | Valid | Test |
|---|---|---|---|
| 1 | 2013 Jan–Oct | 2013 Nov–Dec | 2014 |
| 2 | 2014 Jan–Oct | 2014 Nov–Dec | 2015 |
| 3 | 2015 Jan–Oct | 2015 Nov–Dec | 2016 |

## Execution

1. Cell 1 loads settings and the corresponding completed GGWP rolling manifest.
2. Cell 2 reuses existing daily feature CSVs. Set `RUN_FEATURE_EXPORT=True` only
   when rebuilding log return / log rolling MedRV files is needed.
3. Cell 3 audits data and writes a new `formation_sig/rolling_*` experiment.
   Copy the printed `ROLLING_RUN` path into Cell 1 when reopening that experiment.
4. Cell 4 trains three independent models, selecting each checkpoint using its
   own fixed-noise validation loss. It also plots Train/Valid loss.
5. Cell 5 generates 200 paths for each eligible Test Date-Pair. Re-running it
   reuses matching completed files, with reproducible noise per fold/date/pair.
6. Cell 6 chooses the active Test year; Cell 7 plots examples. Cell 8 evaluates
   all folds, exports the two Excel reports per fold, and plots conditional SD.
7. Cells 9–12 are optional diagnostic plots for the selected Test year.
8. Cells 13–14 join the correct GGWP rolling records, show coverage/exclusions,
   and plot one cumulative profit line per probability cutoff (0–100%).

An interrupted training fold is not silently treated as completed or resumed
with a new optimizer. A new experiment starts fresh. To deliberately restart an
interrupted fold from scratch, set its `config.json` status back to `prepared`;
the existing best checkpoint will be replaced only when the restarted run finds
an improvement relative to its own initial infinite best loss. This is a restart,
not continuation of the old training trajectory. Completed folds are reused.

## Eligibility and identity

Candidates come from each day's `formation_table/BIC_based_model_selection` CSV.
This uses the existing residual-test/cointegration selection results, rather than
rerunning Johansen inside the notebook. No fixed 25-pair or 15-pair restriction
remains. Stocks have a canonical ascending order; weights follow that same order.
Daily formation must have finite valid parameters and `Del_min=16`.

Both stocks need a complete positive price window and finite four-dimensional
features over the selected 250 minutes. Missing data is never filled. This
retrospective evaluation excludes incomplete true-future data as well as missing
history; future values never establish the Train pair vocabulary or scaler.

The pair embedding vocabulary is built separately for each fold from Train only.
The same-pair MMD estimator requires at least two Train dates. Train pairs with
fewer dates are explicitly excluded. Valid/Test unknown identities are exported
to `unseen_pair_ids.csv` and are not mapped to a fallback embedding. They do not
generate predictions or enter model performance metrics.

Known Valid pairs with fewer than two dates cannot contribute an MMD estimate;
they are reported separately. A trained pair is not removed from Train just
because it lacks validation dates. Its lack of pair-specific validation is
reported in `train_pairs_without_validation`.

## Model and loss

The original feature order is retained:
`[stock1_log_return, stock1_log_medrv, stock2_log_return, stock2_log_medrv]`.
The 8-dimensional pair embedding enters the Gaussian ARFNN generator only.
Each step draws `mu + L @ epsilon` and appends that draw to its own history.
All 100 steps retain their recursive gradient graph. No NLL, true-future feedback,
or detach is used during generation for training.

Joint paths are `history150 + future100`. A batch contains dates of one pair,
uses AddLags(3), LeadLag, signature levels 2 and RBF sigma 1, and has at least two
rows. A trailing singleton is merged into that pair's preceding batch.
Every epoch visits all eligible Train rows once, without cross-pair MMD terms.

For a pair with N dates, batch loss contributions are weighted by batch_size/N.
Gradients accumulate over that pair's batches, then one optimizer update is made.
Every pair receives one update per epoch; pair order is shuffled. Reported Train
and Valid losses average within pair and then give each eligible pair equal weight.
This is a batch-distribution estimate across dates. It does not assume multiple
observed futures for the identical history.

Scalers use only eligible Train Date-Pair histories (first 150 minutes). Each
fold has a fresh model and optimizer; the old fixed25 checkpoint is incompatible.
Defaults remain lr=5e-4, batch_size=8, early-stopping patience=3, no epoch cap.
Test values are not evaluated during training or used to select the checkpoint.

## Outputs

Each fold stores its settings, identity mapping, scaler, Train/Valid/Test metadata,
excluded cases, checkpoint, loss history, and Test predictions separately.
Stock-level arrays are shared within a run to avoid duplicating every pair's
input history. Predictions are stored one Date-Pair at a time, with 200x100x4
features and exact pre-draw conditional-parameter summary statistics. Prices are
reconstructed from the saved returns and minute-150 prices. Full covariance
samples can be reproduced using `replay_conditional_parameters` with the saved
identity/checkpoint and deterministic noise.

`conditional_correlations.xlsx` reports the six correlations from `LL^T`, pooled
over the generated paths, minutes and dates for each pair. The stock interval
Excel has one summary row per Date-Pair-stock, not one per simulation. Monthly
`minute_bounds_YYYYMM.csv` files contain the separate 2.5/97.5 percentiles at every
future minute. These are pointwise prediction intervals, not simultaneous bands.

Spread plots and reversion probabilities use each day's own formation weights
and `intercept + slope * (minute-1)` equilibrium line. A return event means touching
or crossing that line in minutes 151–250, relative to the deviation at minute 150.
This is not an entry/exit strategy or a probability of positive GGWP profit.

Profit comparisons use the same evaluable GGWP trades for both baseline and
filtered curves. Unknown pair IDs, missing data, generation failures and other
unevaluable cases are explicitly excluded from both sides. Their counts and
profits are reported separately and reconcile to the complete GGWP trade total.
Threshold equality is retained (`p >= threshold`); p=1 trades survive cutoff 100%.
All 101 curves use a date axis; identical retained trade sets may overlap.

## Verification

From `backtest`, run:

```powershell
python -m unittest discover -s tests -p test_rolling_sigmmd.py -v
```

Tests cover identity leakage/exclusion, uneven-date sampler coverage, Train-only
scaling, full recursive gradients using the real signature kernel, finite nonzero
embedding gradients, fixed-noise checkpoint reproducibility and 200-path shapes,
fixed validation noise and equal-pair weighting, minute-wise intervals, profit
reconciliation, and a tiny synthetic end-to-end run in a temporary directory.
They do not train the production three-fold experiment.
