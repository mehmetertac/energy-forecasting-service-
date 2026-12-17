# How much of a renewable forecast is actually weather?

**Short article draft** — replace placeholder metrics with your `artifacts/reports/ablation_weather.csv` after running `scripts/ablation_weather.py` on Neon.

Solar day-ahead models look like weather models with extra steps. The honest question for hiring managers is not “do you use TFT?” but **which information actually moves the needle** once calendar and capacity are free.

## Three feature bundles

This repo scores the same LightGBM quantile heads (P10/P50/P90) on identical holdout days with:

1. **Calendar + lags** — hour-of-week encodings and 24h/168h power lags only.
2. **+ Solar geometry** — apparent zenith and clear-sky GHI from pvlib (deterministic from clock and lat/lon).
3. **+ Archive weather** — Open-Meteo GHI, temperature, and cloud cover at the target hour (perfect forecast in replay; see `sql/README.md`).

Run locally:

```powershell
python scripts/ablation_weather.py --train-until 2019-12-31
```

## How to read the result

- If **CRPS** barely moves from calendar → solar, your plants are strongly diurnal and weather adds little beyond geometry.
- If **weather** beats **solar** by a wide margin, cloud/temperature effects dominate — typical for hilly or coastal portfolios.
- If all three are close, check **coverage**: a tighter pinball score with collapsed P10–P90 band is not a win for dispatch.

## Interview line

“We ablate calendar, deterministic solar, and NWP-style weather on the same quantile heads. Geometry is cheap and always available; weather is where model risk and monitoring spend usually go.”