-- Mean pinball loss by model, target month, and quantile.
-- The CASE is the pinball score; quantile stays a row so any level aggregates
-- without a schema change. See model/metrics.py pinball_loss for the same formula.
SELECT
    f.model_version_id,
    date_trunc('month', f.target_time) AS month,
    f.quantile,
    AVG(
        CASE
            WHEN o.value >= f.value THEN f.quantile * (o.value - f.value)
            ELSE (1 - f.quantile) * (f.value - o.value)
        END
    ) AS pinball,
    COUNT(*) AS n
FROM forecasts AS f
INNER JOIN observations AS o
    ON o.series_id = f.series_id
    AND o.obs_time = f.target_time
WHERE f.backtest_run_id IS NULL
GROUP BY f.model_version_id, date_trunc('month', f.target_time), f.quantile
ORDER BY f.model_version_id, month, f.quantile;
