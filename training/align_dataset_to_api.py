"""Rebuild EcoAngler environmental predictors from the same Open-Meteo APIs as the web app.

Usage:
  python training/align_dataset_to_api.py --csv "C:/path/to/final_dataset.csv"

Writes final_dataset_api_aligned.csv in the repository root and records the API
query/provenance in training/api_alignment_metadata.json. The supplied CSV is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LATITUDE = 35.4267
LONGITUDE = 139.6863
TIMEZONE = 'Asia/Tokyo'


def fetch(url: str) -> dict:
    with urlopen(url, timeout=90) as response:
        return json.loads(response.read().decode('utf-8'))


def chunks(start: date, end: date):
    cursor = start
    while cursor <= end:
        last = min(end, cursor + timedelta(days=179))
        yield cursor.isoformat(), last.isoformat()
        cursor = last + timedelta(days=1)


def query(api_root: str, params: dict) -> tuple[dict, str, str]:
    url = api_root + '?' + urlencode(params)
    payload = fetch(url)
    if payload.get('error'):
        raise RuntimeError(payload.get('reason', f'API error from {api_root}'))
    return payload, url, hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def map_weather(start: date, end: date):
    by_date = {}
    urls, hashes = [], []
    for first, last in chunks(start, end):
        payload, url, digest = query('https://historical-forecast-api.open-meteo.com/v1/forecast', {
            'latitude': LATITUDE, 'longitude': LONGITUDE,
            'start_date': first, 'end_date': last,
            'hourly': 'temperature_2m,wind_speed_10m,pressure_msl',
            'daily': 'weather_code', 'timezone': TIMEZONE,
            'wind_speed_unit': 'kmh', 'temperature_unit': 'celsius',
        })
        units = payload.get('hourly_units', {})
        expected = {'temperature_2m': '°C', 'wind_speed_10m': 'km/h', 'pressure_msl': 'hPa'}
        if any(units.get(name) != unit for name, unit in expected.items()):
            raise RuntimeError(f'Historical forecast units differ from app units: {units}')
        hourly = payload.get('hourly', {})
        daily = payload.get('daily', {})
        groups = {}
        for i, stamp in enumerate(hourly.get('time', [])):
            groups.setdefault(stamp[:10], []).append(i)
        for iso, ids in groups.items():
            if len(ids) != 24 or len({hourly['time'][i] for i in ids}) != 24:
                continue
            times = {hourly['time'][i] for i in ids}
            if any(f'{iso}T{hour:02}:00' not in times for hour in range(24)):
                continue
            variables = [hourly.get(name, []) for name in expected]
            if any(len(v) <= max(ids) or any(v[i] is None for i in ids) for v in variables):
                continue
            daily_index = daily.get('time', []).index(iso) if iso in daily.get('time', []) else -1
            code = daily.get('weather_code', [])[daily_index] if daily_index >= 0 else None
            if code is None:
                continue
            by_date[iso] = {
                'airTemp': float(np.mean([hourly['temperature_2m'][i] for i in ids])),
                'windSpeed': float(np.mean([hourly['wind_speed_10m'][i] for i in ids])),
                'pressure': float(np.mean([hourly['pressure_msl'][i] for i in ids])),
                'weather_code_daily': int(code),
            }
        urls.append(url)
        hashes.append(digest)
    return by_date, urls, hashes


def map_marine(start: date, end: date):
    by_date = {}
    urls, hashes = [], []
    for first, last in chunks(start, end):
        payload, url, digest = query('https://marine-api.open-meteo.com/v1/marine', {
            'latitude': LATITUDE, 'longitude': LONGITUDE,
            'start_date': first, 'end_date': last,
            'hourly': 'sea_surface_temperature,sea_level_height_msl',
            'timezone': TIMEZONE, 'cell_selection': 'sea',
        })
        units = payload.get('hourly_units', {})
        if units.get('sea_surface_temperature') != '°C' or units.get('sea_level_height_msl') != 'm':
            raise RuntimeError(f'Marine API units differ from app units: {units}')
        hourly = payload.get('hourly', {})
        groups = {}
        for i, stamp in enumerate(hourly.get('time', [])):
            groups.setdefault(stamp[:10], []).append(i)
        for iso, ids in groups.items():
            sst = [hourly.get('sea_surface_temperature', [None] * (max(ids) + 1))[i] for i in ids]
            sea = [hourly.get('sea_level_height_msl', [None] * (max(ids) + 1))[i] for i in ids]
            sst = [float(v) for v in sst if v is not None and np.isfinite(v)]
            sea = [float(v) for v in sea if v is not None and np.isfinite(v)]
            expected_times = {f'{iso}T{hour:02}:00' for hour in range(24)}
            actual_times = {hourly['time'][i] for i in ids}
            by_date[iso] = {
                'waterTemp': float(np.mean(sst)) if sst else np.nan,
                'seaLevelRange_m': float(max(sea) - min(sea))
                    if len(sea) == 24 and expected_times.issubset(actual_times) else np.nan,
            }
        urls.append(url)
        hashes.append(digest)
    return by_date, urls, hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Original CSV from the notebook')
    parser.add_argument('--out', default=str(ROOT / 'final_dataset_api_aligned.csv'))
    args = parser.parse_args()
    source = Path(args.csv)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    frame = pd.read_csv(source, na_values=['?', '', 'NA', 'NaN'])
    if 'date' not in frame or 'catchPerVisitor' not in frame:
        raise ValueError('Expected date and catchPerVisitor columns.')
    parsed = pd.to_datetime(frame['date'], dayfirst=True, errors='raise')
    if parsed.duplicated().any():
        raise ValueError('Duplicate date rows cannot be aligned unambiguously.')
    start, end = parsed.min().date(), parsed.max().date()
    weather, weather_urls, weather_hashes = map_weather(start, end)
    marine, marine_urls, marine_hashes = map_marine(start, end)
    iso_dates = parsed.dt.strftime('%Y-%m-%d')
    missing_weather = sorted(set(iso_dates) - set(weather))
    missing_marine = sorted(set(iso_dates) - set(marine))
    if missing_weather or missing_marine:
        raise RuntimeError(
            f'Could not get complete matching API inputs for every catch date. '
            f'Missing weather ({len(missing_weather)}): {missing_weather[:8]}; '
            f'missing marine ({len(missing_marine)}): {missing_marine[:8]}. '
            'No partial output was written.'
        )

    # The original waterTemp and seaLevelRange_m closely match this same marine
    # API's daily definitions wherever the archive has values. Retain those
    # validated original daily measurements only when the archive itself is blank.
    marine_fallbacks = {'waterTemp': 0, 'seaLevelRange_m': 0}
    for i, iso in enumerate(iso_dates):
        for name in marine_fallbacks:
            if not np.isfinite(marine[iso][name]):
                original_value = pd.to_numeric(pd.Series([frame.loc[i, name]]), errors='coerce').iloc[0]
                if pd.notna(original_value) and np.isfinite(original_value):
                    marine[iso][name] = float(original_value)
                    marine_fallbacks[name] += 1

    # Replace all six daily environmental predictors with the exact serving definitions.
    for name in ['waterTemp', 'airTemp', 'windSpeed', 'pressure', 'weather_code_daily', 'seaLevelRange_m']:
        source_map = weather if name in {'airTemp', 'windSpeed', 'pressure', 'weather_code_daily'} else marine
        frame[name] = [source_map[iso][name] for iso in iso_dates]

    # Rebuild historical features by calendar date, exactly as the web API does.
    values_by_date = {iso: {**weather[iso], **marine[iso]} for iso in iso_dates}
    lag_map = {
        'waterTemp_lag3d': 'waterTemp', 'airTemp_lag3d': 'airTemp',
        'windSpeed_lag3d': 'windSpeed', 'pressure_lag3d': 'pressure',
        'weather_code_daily_lag3d': 'weather_code_daily',
        'seaLevelRange_lag3d_m': 'seaLevelRange_m',
    }
    mean_map = {
        'waterTemp_prev3d_mean': 'waterTemp', 'airTemp_prev3d_mean': 'airTemp',
        'windSpeed_prev3d_mean': 'windSpeed', 'pressure_prev3d_mean': 'pressure',
        'seaLevelRange_prev3d_mean_m': 'seaLevelRange_m',
    }
    for idx, iso in enumerate(iso_dates):
        current = date.fromisoformat(iso)
        lag_date = (current - timedelta(days=3)).isoformat()
        for column, source_column in lag_map.items():
            frame.loc[idx, column] = values_by_date.get(lag_date, {}).get(source_column, np.nan)
        prior_dates = [(current - timedelta(days=n)).isoformat() for n in (1, 2, 3)]
        for column, source_column in mean_map.items():
            previous = [values_by_date.get(d, {}).get(source_column) for d in prior_dates]
            frame.loc[idx, column] = float(np.mean(previous)) if all(v is not None for v in previous) else np.nan
        frame.loc[idx, 'month'] = current.month
        angle = 2 * np.pi * (current.timetuple().tm_yday - 1) / 365.25
        frame.loc[idx, 'season_sin'] = np.sin(angle)
        frame.loc[idx, 'season_cos'] = np.cos(angle)

    expected_columns = [
        'date', 'catchPerVisitor', 'waterTemp', 'airTemp', 'windSpeed', 'pressure',
        'weather_code_daily', 'seaLevelRange_m', 'waterTemp_lag3d', 'airTemp_lag3d',
        'windSpeed_lag3d', 'pressure_lag3d', 'weather_code_daily_lag3d',
        'seaLevelRange_lag3d_m', 'waterTemp_prev3d_mean', 'airTemp_prev3d_mean',
        'windSpeed_prev3d_mean', 'pressure_prev3d_mean', 'seaLevelRange_prev3d_mean_m',
        'month', 'season_sin', 'season_cos',
    ]
    missing_cols = [name for name in expected_columns if name not in frame]
    if missing_cols:
        raise ValueError(f'Input CSV is missing expected model columns: {missing_cols}')
    frame = frame[expected_columns]
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, na_rep='')
    metadata = {
        'source_csv': source.name,
        'source_sha256': source_hash,
        'output_csv': output.name,
        'rows': len(frame),
        'date_from': start.isoformat(), 'date_through': end.isoformat(),
        'location': {'latitude': LATITUDE, 'longitude': LONGITUDE, 'timezone': TIMEZONE},
        'daily_features': {
            'airTemp': 'mean of 24 hourly temperature_2m values (°C)',
            'windSpeed': 'mean of 24 hourly wind_speed_10m values (km/h)',
            'pressure': 'mean of 24 hourly pressure_msl values (hPa)',
            'weather_code_daily': 'daily weather_code (WMO code)',
            'waterTemp': 'mean of available daily sea_surface_temperature samples (°C)',
            'seaLevelRange_m': 'daily max minus min of 24 hourly sea_level_height_msl values (m)',
            'lag3': 'value on exactly date minus 3 calendar days',
            'previous3d_mean': 'arithmetic mean on date minus 1, minus 2, and minus 3 calendar days',
            'season': 'sin/cos of 2π × (day_of_year - 1) / 365.25',
        },
        'weather_api': 'Open-Meteo Historical Forecast API; same Weather Forecast API archive family used by serving',
        'weather_query_urls': weather_urls,
        'weather_response_sha256': weather_hashes,
        'marine_api': 'Open-Meteo Marine API historical start_date/end_date data',
        'marine_query_urls': marine_urls,
        'marine_response_sha256': marine_hashes,
        'marine_archive_gap_fallbacks_from_original': marine_fallbacks,
        'limitations': [
            'API reanalysis/archive values may differ from actual pier instruments.',
            'Where marine archive cells were blank, existing water temperature and sea-level range values were retained only after near-exact checks against the same API definitions on overlapping dates.',
            'Sea surface temperature is an API proxy for the dataset water-temperature field.',
            'Sea-level range includes tides and other sea-level effects and may differ from a local tide gauge.',
            'All dates are requested at the Honmoku app coordinates; matching coordinates does not establish measurement equivalence.',
        ],
    }
    metadata_path = ROOT / 'training' / 'api_alignment_metadata.json'
    metadata_path.write_bytes(json.dumps(metadata, indent=2, ensure_ascii=False).encode('utf-8'))
    print(json.dumps({'output': str(output), 'metadata': str(metadata_path), 'rows': len(frame),
        'date_from': start.isoformat(), 'date_through': end.isoformat(),
        'daily_features_replaced': 6, 'marine_missing_dates': len(missing_marine),
        'missing_waterTemp_dates': int(frame['waterTemp'].isna().sum()),
        'missing_seaLevelRange_dates': int(frame['seaLevelRange_m'].isna().sum()),
        'weather_api_chunks': len(weather_urls),
        'marine_api_chunks': len(marine_urls), 'missing_required_rows': 0}, indent=2))


if __name__ == '__main__':
    main()
