-- Latest issued forecast for each series, target hour, and quantile.
-- DISTINCT ON keeps the row with the greatest issue_time (the newest vintage).
SELECT DISTINCT ON (f.series_id, f.target_time, f.quantile)
    f.series_id,
    s.plant_id,
    f.model_version_id,
    f.issue_time,
    f.target_time,
    f.quantile,
    f.value,
    f.horizon_h
FROM forecasts AS f
INNER JOIN series AS s ON s.series_id = f.series_id
WHERE f.backtest_run_id IS NULL
  AND s.variable = 'power_mw'
ORDER BY f.series_id, f.target_time, f.quantile, f.issue_time DESC;
