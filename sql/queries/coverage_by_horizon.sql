-- Empirical P10–P90 coverage and mean interval width by forecast horizon.
-- Live forecasts only (backtest rows are excluded).
WITH pivoted AS (
    SELECT
        f.model_version_id,
        f.series_id,
        f.issue_time,
        f.target_time,
        f.horizon_h,
        MAX(f.value) FILTER (WHERE f.quantile = 0.1) AS q10,
        MAX(f.value) FILTER (WHERE f.quantile = 0.5) AS q50,
        MAX(f.value) FILTER (WHERE f.quantile = 0.9) AS q90
    FROM forecasts AS f
    WHERE f.backtest_run_id IS NULL
    GROUP BY f.model_version_id, f.series_id, f.issue_time, f.target_time, f.horizon_h
)
SELECT
    p.model_version_id,
    p.horizon_h,
    AVG(CASE WHEN o.value BETWEEN p.q10 AND p.q90 THEN 1.0 ELSE 0.0 END) AS coverage,
    AVG(p.q90 - p.q10) AS mean_width,
    COUNT(*) AS n
FROM pivoted AS p
INNER JOIN observations AS o
    ON o.series_id = p.series_id
    AND o.obs_time = p.target_time
WHERE p.q10 IS NOT NULL
  AND p.q90 IS NOT NULL
GROUP BY p.model_version_id, p.horizon_h
ORDER BY p.model_version_id, p.horizon_h;
