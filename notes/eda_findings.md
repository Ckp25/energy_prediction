Data Quality:

Weather data: 17,544 rows, no nulls, clean hourly UTC spacing
SMARD load data: 46 missing timestamps, all at chunk boundaries (first 23 hours of 2023-01-01 and last 23 hours of 2024-12-31) — not a data quality issue, just API chunk alignment
After trimming both to clean common range and joining: 17,475 rows, 7 columns, zero nulls, perfect one-to-one timestamp alignment

Annual Pattern:

Load is heating-dominated — winter (Jan/Feb) has highest consumption, summer (July) has lowest
Clear Christmas/New Year dip visible — industry and commercial activity drops sharply during holiday season
This confirms is_holiday and days_until_holiday will be strong features

Temperature Relationship:

Negative correlation between temperature and load — colder = more demand
Germany is a heating-dominated grid, not cooling-dominated
Solar radiation shows positive correlation with load but this is a confounding effect — high solar radiation correlates with daytime hours which naturally have higher activity, not a causal relationship

Seasonal Distributions (KDE):

All four seasons show bimodal distributions — caused by daily cycle (day/night demand difference)
Summer has sharpest, most concentrated peaks — lowest variance, most predictable season for modelling
Autumn and Spring are similar in distribution — both are transition seasons with mild temperatures and no strong weather forcing
Autumn has greater peak, Spring has sharper modes
Winter distribution is shifted significantly rightward — entire demand level elevated due to heating, even overnight minimums are higher than other seasons

Daily Cycle:

Two consistent peaks across all seasons: morning (~hour 10 UTC) and evening (~hour 15-20 UTC)
In Spring, Summer, Autumn: morning peak (hour 10) > evening peak
In Winter: morning peak ~ evening peak — evening catches up due to early darkness driving lighting demand plus return-home heating
This confirms temp × hour interaction feature is important — the hour-load relationship is not constant across seasons

Modelling Implications:

Strongest expected features: hour_of_day, temperature_2m, is_holiday, season indicators
temp × hour interaction is empirically justified from EDA
Summer will likely have lowest forecast error, winter highest due to weather sensitivity
Fourier features (hour_sin, hour_cos) are justified — daily cycle is consistent and smooth across all seasons

Baseline Model:

Naive lag_168h baseline: MAE = 2941 MW, MAPE = 5.60%
Baseline is equivalent to "same hour last week" — captures weekly seasonality but nothing else

LightGBM Model (first untuned run):

MAE = 1322 MW, MAPE = 2.46%
55% improvement over baseline on both metrics
Default hyperparameters, no tuning — significant headroom remaining
2.46% MAPE puts model inside range of commercial day-ahead forecasters (2-4% typical for Germany)

Feature Importance (SHAP):

Top features in order: load_lag_168h, load_lag_336h, load_lag_24h, rolling_max_24h, hour_cos, day_of_week
Lag features dominate — autoregressive signal is strongest predictor
Temperature not in top 5 — partially because temperature history is implicitly encoded in lag features, and signal gets diluted across all seasons
hour_cos confirms Fourier encoding is being used over raw hour

SHAP Direction Findings:

load_lag_168h: high lag → high prediction, low lag → low prediction. Clean monotonic relationship, widest spread confirming dominance
rolling_max_24h: low recent max (weekends/holidays) pushes predictions strongly negative
days_until_holiday: imminent holidays push predictions strongly negative — model learned Christmas demand suppression explicitly
days_after_holiday: post holiday period also suppresses demand — model learned gradual ramp-back-up
wind_speed has modest but real effect — likely wind chill driving heating demand in winter
temp_x_is_weekend interaction has small effect — LightGBM already captures most interactions via tree splits