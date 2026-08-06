"""Feature engineering.

To be implemented in Milestone 4, after the validation strategy (Milestone 3)
is locked in — feature engineering must be designed with the split in mind
to avoid leakage.

Constraints established in Milestone 2 (EDA). These are findings, not opinions;
see notebooks/01_eda.ipynb for the evidence behind each one.

1. Coordinates are approximate and must not be trusted at short range.
   Cities are placed a degree or two away from their real positions
   (Philadelphia sits at lon -72.97 vs. the true -75.16), and `distance` is
   floored at exactly 70 miles. On short lanes the two disagree wildly —
   Shreveport -> New Orleans reports 70 miles against a 7.3 mile great-circle
   distance, a circuity factor of 9.6. Median circuity is a realistic 1.18, so
   the columns agree in aggregate and only break down at the short end.

   Consequence: `distance` is the trustworthy geography column. lat/lon may be
   used as coarse regional identifiers (rough clusters, broad direction) but
   NOT for derived geometry — no great-circle features, no bearing, no
   circuity ratio, no "detour" signals. Anything that assumes the coordinates
   are metrically accurate will encode noise on exactly the short-haul lanes
   where rate-per-mile is most volatile.

2. `weight` carries sign corruption and synthetic bounds.
   292 training rows are negative; their |weight| distribution is
   indistinguishable from the positive rows, so `abs(weight)` recovers the
   true value and the rows should be kept, not dropped. Preserve the raw sign
   as a binary `was_weight_negative` feature so the information is not lost.
   The column is clipped to [5,000, 47,500] by the data generator, so values
   above the 45,000 lb legal payload are an artifact of that cap and must not
   be filtered as invalid.

3. Any city- or lane-level encoding needs an explicit unseen-category path.
   Eight of the 72 cities appear in validation but never in training.

4. Features must be derivable for the December scenario, or a second model is
   required. `december-chart-inputs.csv` supplies only pickup, delivery,
   distance, equipment, weight and date. lat/lon are recoverable by city
   lookup; `market_index` and `quote_signal` are not available at all.
"""
