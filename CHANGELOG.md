## v0.43.0 (2026-12-15)

### BREAKING CHANGE

- ForecastWatcher.watch() and check_once() log callback errors instead of raising them. Call stop() to end watch().

### Fix

- **weather**: callback errors no longer propagate from ForecastWatcher
- **weather**: stop ForecastWatcher.watch right after the last cycle
- **weather**: log ForecastWatcher callback errors and retry instead of raising

## v0.42.0 (2026-09-29)

### Feat

- **weather**: add include_ensemble_members to get_forecasts

### Fix

- **errors**: show the server's reason on 403 and a clear error for members on deterministic models

## v0.41.2 (2026-08-28)

### Fix

- **weather**: preserve sub-hourly lead times in the lazy cache

## v0.41.1 (2026-08-21)

### Fix

- **settings**: update frontend hostname to platform.jua.ai

## v0.41.0 (2026-08-20)

### Feat

- **RunDefinition**: add dissemination_day_offset + availability helper

## v0.40.0 (2026-08-19)

### Feat

- **power_forecast**: add serving regime selection

## v0.39.0 (2026-08-18)

### Feat

- **weather**: normalize forecast datetimes to milliseconds

## v0.38.0 (2026-08-14)

### Feat

- **power**: expose opt-in MW debiasing

## v0.37.0 (2026-07-20)

### Feat

- **power_forecast**: support exact minute-level day-ahead init times

## v0.36.0 (2026-07-20)

### BREAKING CHANGE

- Models.ECMWF_AIFS_ENSEMBLE is removed. Use Models.AIFS_ENS
(hosted, grid access) instead. Note aifs_ens does not serve 500hPa geopotential.

### Feat

- **models**: remove retired ecmwf_aifs025_ensemble

## v0.35.0 (2026-07-17)

### Feat

- **power_forecast**: expose stable/latest serving version selection

## v0.34.0 (2026-07-10)

### Feat

- **models**: enable ensemble statistics for EPT2_HRRR and EPT2_EUROPA

## v0.33.0 (2026-06-26)

### Feat

- **models**: replace ecmwf_aifs025_ensemble with hosted aifs_ens

### Refactor

- **models**: keep ecmwf_aifs025_ensemble; add aifs_ens additively

## v0.32.0 (2026-06-17)

### Feat

- **power_forecast**: validate PSR types with actionable demand hint
- **market_aggregates**: add demand (load) MW output
- **market_data**: add GB transmission/embedded wind split

### Fix

- **market_aggregates**: support multi-zone MW output

## v0.31.0 (2026-06-05)

### Feat

- **market_data**: add zone-addressed market data (ENTSOE + UK power)

### Fix

- **market_data**: correct imbalance prices and unavailable-variable handling
- **power_forecast**: handle DST mixed-offset timestamps in day-ahead stitching

## v0.30.0 (2026-06-05)

### Feat

- **models**: support sub-hourly temporal resolution for Helios
- add example for helios
- **models**: add EPT2_HELIOS and EPT2_EUROPA with meta; feat(variables): add 30min ssrd/fdir variables; docs: note 30min resolution for Helios in meta

### Fix

- **models**: correct Helios/Europa forecast hours and update frequency
- **models**: simplify Helios/Europa meta to match HRRR pattern
- **tests**: exclude solar-only Helios from generic forecast tests
- **ci**: handle force push in commit message check
- resolve merge conflict in CHANGELOG.md
- fix models name

### Refactor

- **examples**: replace Helios grid example with point comparison

## v0.29.0 (2026-06-04)

### Feat

- **power_forecast**: add time-window mode to get_init_times

## v0.28.0 (2026-06-03)

### Feat

- **power_forecast**: add date range to get_day_ahead_timeseries
- **power_forecast**: add get_day_ahead_timeseries() to stitch day-ahead window by init-hour; include unit test covering 09:00 -> 15..39h selection

### Refactor

- **power_forecast**: drop redundant UTC conversions in day-ahead clip

## v0.27.0 (2026-06-02)

### Feat

- **api**: size connection pool for concurrent shared-session requests
- **api**: add permissive HTTP retry policy for transient failures

### Fix

- **api**: ignore missing requests.adapters stubs for mypy lint hook

## v0.26.0 (2026-05-28)

### Feat

- **variables**: add WIND_SPEED_OF_GUST_AT_HEIGHT_LEVEL_10M_MAX
- **models**: add ECMWF_IFS_ENSEMBLE

### Fix

- **variables**: drop emcwf_code for wind gust 10m max

## v0.25.0 (2026-05-08)

### Feat

- add ForecastWatcher for polling new forecast availability

### Fix

- delegate multi-zone init_time resolution to server

## v0.24.2 (2026-05-08)

### Fix

- delegate multi-zone init_time resolution to server

## v0.24.1 (2026-05-08)

### Fix

- correctly set group by

## v0.24.0 (2026-03-30)

### Feat

- add temporal aggregation for market aggregates (daily, weekly)

## v0.23.2 (2026-03-27)

### Fix

- remove deprecated OpenMeteo AIFS single and IFS ensemble models
- update CLI auth frontend URL to athena.jua.ai

## v0.23.1 (2026-03-26)

### Fix

- validate unique LatLon point keys before querying

## v0.23.0 (2026-03-26)

### Feat

- **weather**: add precipitation_amount_sum_6h to Variables enum

## v0.22.0 (2026-03-18)

### Feat

- Add plot example for power forecast
- Add tests for MA and power forecast
- Add Jua power forecast support
- Support MW output for market aggregates

## v0.21.3 (2026-03-12)

### Fix

- **Fix-lazy-loading-issue-related-to-tolerance-for-lat-and-lon**: Change tolerance from 1e-8 to 1e-4 for lazy laoding

## v0.21.2 (2026-03-10)

### Fix

- prevent crashes when fetched dimensions and returned data do not match

### Refactor

- remove outdated data.jua.ai references

## v0.21.1 (2026-02-25)

### Fix

- **models-support-new-variables-and-enum-for-variables-must-be-adjusted**: Add wind speed at 20m steps and air density to enum

## v0.21.0 (2026-02-19)

### Feat

- **Add-Icon-Global**: Add Icon Global to SDK

### Fix

- **fix-small-test**: increase credits in request

## v0.20.2 (2026-02-10)

### Fix

- **ICON-EU-test-was-failing-because-the-data-is-available-only-since-2026.02.06**: Fix ICON EU date for testing

### Refactor

- **ICON_EU-is-hosted-by-Jua**: Update metadata for ICON_EU

## v0.20.1 (2025-11-28)

### Fix

- handle timezone aware strings

## v0.20.0 (2025-11-24)

### Feat

- add ept2 reasoning model

### Fix

- set date for ept2 reasoning test
- correct test date for ept2 reasoning

## v0.19.3 (2025-11-13)

### Fix

- adds a default chunk size for the init_time dimension when lazy loading, and a max number of init_times to pull in a single query

### Refactor

- remove default chunk size

## v0.19.2 (2025-11-12)

### Fix

- improve error message for broken connections when pulling data

## v0.19.1 (2025-11-11)

### Fix

- fixes the passing of variables to xr when lazy-loading and adds a test for it

## v0.19.0 (2025-11-10)

### Feat

- add noaa_gfs_single model
- adds the core code for lazy-loading using the new api

### Fix

- fix lazy loading xarray creation

### Refactor

- clear the lazy loaded cache on close
- linting, comments and cleaning code
- clean unused var
- clean lazy-loading indexing
- clean code and improve lazy-loading logic and tests

## v0.18.0 (2025-11-05)

### Feat

- allow to query if a model is a third party model
- add additional fields to meta response

### Fix

- naming convention

## v0.17.1 (2025-11-03)

### Fix

- makes small fixes to statistics access

## v0.17.0 (2025-10-31)

### Feat

- implement statistics in get_forecasts

### Fix

- better error messages when users make malformed queries, and improvements to docstrings

## v0.16.0 (2025-10-30)

### Feat

- add model.is_ready method

## v0.15.6 (2025-10-30)

### Fix

- improve the progress logging to the console, flush the output and close the progress
- set stream to false and log a warning when bilinear interpolation is used for point queries

## v0.15.5 (2025-10-30)

### Fix

- typo and unit
- no need to print progress when not streaming
- replacing all utf8 characters causing issues sometimes

## v0.15.4 (2025-10-30)

### Fix

- use max_prediction_timdelta in legacy function

## v0.15.3 (2025-10-29)

### Fix

- use returned lat and lon instead of requested

## v0.15.2 (2025-10-29)

### Fix

- correctly match point indices

### Refactor

- remove debug print
- remove unused code

## v0.15.1 (2025-10-29)

### Fix

- make sdk compatible with updated api

## v0.15.0 (2025-10-24)

### Feat

- add methods to obtain model metadata (available runs, available variables, latest run)
- add models missing from the sdk
- set the timedelta_unit in requests
- add ept2-hrrr
- adds the possibility to set the credit limit in the jua client
- enable access to market aggregates in the sdk
- add ecmwf ifs support
- updated get_forecasts method allowing to grids for continuous times

### Fix

- use hours for the market aggregates, as updated in the qe
- fix market aggregates and add docs
- fix how point coordinates are added to returned xarray datasets, update examples
- fix tests
- fix xarray patches for init_time
- update the cloud area variable names
- fix multi-point queries and improve returned dataset for point queries
- fix ept2e access through the new sdk method
- better handling when no data is returned

### Refactor

- merge main

## v0.14.5 (2025-10-17)

### Fix

- update model names to use underscores

## v0.14.4 (2025-09-24)

### Fix

- makes ept2 forecasts available back to 2024-04-01

## v0.14.3 (2025-09-24)

### Fix

- fixes access to fdir and dew point variables through the sdk

## v0.14.2 (2025-09-06)

### Fix

- comparing offset-naive and offset-aware datetimes
- dispatching points to api for past data

## v0.14.1 (2025-09-01)

### Fix

- patched latitude selection when a single latitude is returned fails as no len()

## v0.14.0 (2025-08-22)

### Feat

- add auth cli logic

### Fix

- move auth frontend to developer dashboard

## v0.13.1 (2025-08-22)

### Fix

- ssrd is 1-hourly

## v0.13.0 (2025-08-21)

### Feat

- adds dew_point_temperature_at_height_level_2m, relative_humidity_at_height_level_2m and precipitation_amount_sum_1h variables

### Perf

- allow querying up to 1000 points in a single api call

## v0.12.0 (2025-08-20)

### Feat

- allow setting the log level of jua. loggers

### Fix

- improve warning message and show only when eagerly loaded

## v0.11.0 (2025-08-18)

### Feat

- convert pandas timedelta objects to_timedelta

## v0.10.0 (2025-08-15)

### Feat

- optional lazy loading
- support lazy loading

### Fix

- statistics might not be none but empty

## v0.9.1 (2025-08-12)

### Fix

- querying slices with ept2-rr
- in the .sel(_) patch, only swap the (start, end) for latitude slices if they are incorrect

## v0.9.0 (2025-08-12)

### Feat

- add ept2-rr and ecmwf_aifs025_ensemble models to the sdk

## v0.8.6 (2025-08-11)

### Fix

- update the `forecast_name_mapping` for ept-1.5 and ept-1.5 early and use the v3 adapter

## v0.8.5 (2025-08-07)

### Fix

- resolves bug where zarr and xarray interfere with each other

## v0.8.4 (2025-08-04)

### Fix

- fix the type annotation for ForecastMetadataResponse.available_ensemble_stats
- set a more verbose error message when the number of values for a variable does not match the number of lead times

## v0.8.3 (2025-07-14)

### Refactor

- **_api.py**: send user-agent header with every request

## v0.8.2 (2025-07-02)

### Fix

- remove trailing slash causing troubles opening dataset

## v0.8.1 (2025-07-01)

### Refactor

- use the jua production domain names

## v0.8.0 (2025-06-30)

### Feat

- Add support to pull statistics from ensemble forecasts through the Jua Client

## v0.7.2 (2025-06-25)

### Fix

- better support for points when requesting forecast

## v0.7.1 (2025-06-25)

### Fix

- missing support for time slices and lists

## v0.7.0 (2025-06-24)

### Feat

- add new models
- add ept2 ensemble
- add new models

### Fix

- model name

## v0.6.0 (2025-05-22)

### Feat

- retrieve hindcast files from api to be always up to date
- get chunk recommendations from api
- get latest hindcast files from api and drop metadata

### Fix

- adjust variable emcwf names
- add warning filter
- rename endpoint and remove debug pring

## v0.5.6 (2025-05-20)

### Fix

- trigger bumping and release

## v0.5.5 (2025-05-20)

### BREAKING CHANGE

- pe of change you are committing docs: Documentation only changes

### Feat

- **Added-commitizen-for-automated-versioning**: added the necessary dependencies

### Fix

- clean up ci testing
- **authentication.py**: remove support to load settings from .env (#3)
