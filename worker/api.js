// Open-Meteo hourly responses are aggregated to local calendar days before inference.
const memoryCache = new Map();
const TTL = 15 * 60 * 1000;
const finite = value => typeof value === 'number' && Number.isFinite(value);
const validValues = values => values.filter(finite);
const mean = values => {
  const valid = validValues(values);
  return valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : null;
};
const round = (value, digits = 1) => finite(value) ? Number(value.toFixed(digits)) : null;
const weatherLabel = code => {
  if (code === 0) return 'Clear sky';
  if ([1, 2].includes(code)) return 'Partly cloudy';
  if (code === 3) return 'Overcast';
  if ([45, 48].includes(code)) return 'Fog';
  if (code >= 51 && code <= 57) return 'Drizzle';
  if (code >= 61 && code <= 67) return 'Rain';
  if (code >= 71 && code <= 77) return 'Snow';
  if (code >= 80 && code <= 82) return 'Rain showers';
  if (code >= 85 && code <= 86) return 'Snow showers';
  if (code >= 95) return 'Thunderstorms';
  return 'Weather forecast';
};

async function upstream(url) {
  const key = url.toString();
  const old = memoryCache.get(key);
  if (old && Date.now() - old.time < TTL) return old.data;
  const response = await fetch(key, {
    headers: {Accept: 'application/json'},
    signal: AbortSignal.timeout(18000),
    cf: {cacheTtl: 900, cacheEverything: true}
  });
  if (!response.ok) throw new Error(`Forecast service returned ${response.status}. Please try again shortly.`);
  const data = await response.json();
  if (data.error) throw new Error('The forecast service could not supply this location.');
  if (memoryCache.size > 100) memoryCache.delete(memoryCache.keys().next().value);
  memoryCache.set(key, {time: Date.now(), data});
  return data;
}

export function coordinates(search) {
  const rawLat = search.get('lat');
  const rawLon = search.get('lon');
  const lat = Number(rawLat), lon = Number(rawLon);
  if (rawLat === null || rawLon === null || rawLat.trim() === '' || rawLon.trim() === '' ||
      !finite(lat) || !finite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) {
    throw new Error('Choose a valid fishing location first.');
  }
  return {lat, lon};
}

export async function searchPlaces(query) {
  const q = query.trim();
  if (q.length < 2) return {results: []};
  if (q.length > 100) throw new Error('Please use a shorter place name.');
  const url = new URL('https://geocoding-api.open-meteo.com/v1/search');
  url.search = new URLSearchParams({name: q, count: '10', language: 'en', format: 'json'});
  const data = await upstream(url);
  return {results: (data.results || []).filter(p => finite(p.latitude) && finite(p.longitude)).map(p => ({
    id: p.id, name: p.name, admin1: p.admin1 || '', country: p.country,
    latitude: p.latitude, longitude: p.longitude, timezone: p.timezone
  }))};
}

function dateOffset(isoDate, offset) {
  const date = new Date(`${isoDate}T12:00:00Z`);
  date.setUTCDate(date.getUTCDate() + offset);
  return date.toISOString().slice(0, 10);
}

export function dailyWeather(data) {
  if (!data.hourly?.time?.length) throw new Error('Weather data is currently unavailable for this location.');
  const units = data.hourly_units || {};
  if (units.temperature_2m !== '°C' || units.wind_speed_10m !== 'km/h' || units.pressure_msl !== 'hPa') {
    throw new Error('Weather units do not match the trained model.');
  }
  const days = new Map();
  data.hourly.time.forEach((time, i) => {
    const date = time.slice(0, 10);
    if (!days.has(date)) days.set(date, []);
    days.get(date).push(i);
  });
  return [...days.entries()].map(([date, ids]) => {
    const temperatures = ids.map(i => data.hourly.temperature_2m?.[i]);
    const wind = ids.map(i => data.hourly.wind_speed_10m?.[i]);
    const pressure = ids.map(i => data.hourly.pressure_msl?.[i]);
    const index = data.daily?.time?.indexOf(date) ?? -1;
    const code = index >= 0 ? data.daily.weather_code?.[index] : null;
    const complete = ids.length === 24 && new Set(ids.map(i => data.hourly.time[i])).size === 24 &&
      ids.every((i, hour) => data.hourly.time[i] === date + 'T' + String(hour).padStart(2, '0') + ':00') &&
      [temperatures, wind, pressure].every(v => v.length === 24 && v.every(finite)) && finite(code);
    return {date, air_temperature: mean(temperatures), wind_speed: mean(wind), pressure: mean(pressure),
      weather_code: code, label: weatherLabel(code), valid: complete};
  }).filter(day => day.valid);
}

function dailyMarine(data) {
  if (!data?.hourly?.time?.length) return new Map();
  const units = data.hourly_units || {};
  if (units.sea_surface_temperature !== '°C' || units.sea_level_height_msl !== 'm') {
    throw new Error('Marine units do not match the trained model.');
  }
  const groups = new Map();
  data.hourly.time.forEach((time, i) => {
    const date = time.slice(0, 10);
    if (!groups.has(date)) groups.set(date, []);
    groups.get(date).push(i);
  });
  return new Map([...groups.entries()].map(([date, ids]) => {
    const temps = validValues(ids.map(i => data.hourly.sea_surface_temperature?.[i]));
    const waves = validValues(ids.map(i => data.hourly.wave_height?.[i]));
    const heights = validValues(ids.map(i => data.hourly.sea_level_height_msl?.[i]));
    const expectedTimes = Array.from({length: 24}, (_, hour) => `${date}T${String(hour).padStart(2, '0')}:00`);
    const hourlyHeights = ids.filter(i => finite(data.hourly.sea_level_height_msl?.[i]));
    const completeSeaLevel = expectedTimes.every(t => data.hourly.time.includes(t)) && hourlyHeights.length === 24;
    const range = completeSeaLevel && heights.length === 24 ? Math.max(...heights) - Math.min(...heights) : null;
    const hourly = hourlyHeights.map(i => ({time: data.hourly.time[i], height: data.hourly.sea_level_height_msl[i]}));
    return [date, {water_temperature: temps.length ? mean(temps) : null, wave_height: mean(waves),
      water_temperature_samples: temps.length, sea_level_range: range,
      sea_level_mean: mean(heights), hourly, completeSeaLevel}];
  }));
}

function distanceKm(lat, lon) {
  const radians = n => n * Math.PI / 180;
  const dlat = radians(lat - 35.4267), dlon = radians(lon - 139.6863);
  const a = Math.sin(dlat / 2) ** 2 + Math.cos(radians(lat)) * Math.cos(radians(35.4267)) * Math.sin(dlon / 2) ** 2;
  return 6371 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function completeFeatureDay(date, weatherByDate, marineByDate) {
  const weather = weatherByDate.get(date);
  const marine = marineByDate.get(date);
  if (!weather || !finite(marine?.water_temperature) || !finite(marine?.sea_level_range)) {
    throw new Error(`Complete weather and marine data are unavailable for ${date}, which is needed to build the model's lag features.`);
  }
  return {date, weather_code_daily: weather.weather_code, waterTemp: marine.water_temperature,
    airTemp: weather.air_temperature, windSpeed: weather.wind_speed, pressure: weather.pressure,
    seaLevelRange_m: marine.sea_level_range};
}

function predictionFeatures(date, weatherByDate, marineByDate, calendar) {
  const current = completeFeatureDay(date, weatherByDate, marineByDate);
  const lag3 = completeFeatureDay(dateOffset(date, -3), weatherByDate, marineByDate);
  const previous = [-1, -2, -3].map(offset => completeFeatureDay(dateOffset(date, offset), weatherByDate, marineByDate));
  const average = key => previous.reduce((sum, day) => sum + day[key], 0) / previous.length;
  return {
    waterTemp: current.waterTemp,
    airTemp: current.airTemp,
    windSpeed: current.windSpeed,
    pressure: current.pressure,
    weather_code_daily: current.weather_code_daily,
    seaLevelRange_m: current.seaLevelRange_m,
    waterTemp_lag3d: lag3.waterTemp,
    airTemp_lag3d: lag3.airTemp,
    windSpeed_lag3d: lag3.windSpeed,
    pressure_lag3d: lag3.pressure,
    weather_code_daily_lag3d: lag3.weather_code_daily,
    seaLevelRange_lag3d_m: lag3.seaLevelRange_m,
    waterTemp_prev3d_mean: average('waterTemp'),
    airTemp_prev3d_mean: average('airTemp'),
    windSpeed_prev3d_mean: average('windSpeed'),
    pressure_prev3d_mean: average('pressure'),
    seaLevelRange_prev3d_mean_m: average('seaLevelRange_m'),
    ...calendar(date),
  };
}

function marineSummary(marine, date) {
  const day = marine.get(date);
  if (!day) return {available: false, sea_temperature: null, tide_height: null, hourly: [],
    message: 'Marine data unavailable for this date.'};
  return {available: true, sea_temperature: round(day.water_temperature), wave_height: round(day.wave_height, 2),
    tide_height: round(day.sea_level_mean, 2),
    tide_range: round(day.sea_level_range, 2), tide_source: 'Open-Meteo Marine API · sea-level height including tides',
    hourly: day.hourly, message: 'Daily sea-level range is used by the model. Open-Meteo notes that coastal sea-level estimates have limited accuracy and are not for navigation.'};
}

export async function makeForecast(lat, lon, date, model, infer, calendar, summary) {
  const params = {latitude: lat.toFixed(4), longitude: lon.toFixed(4), timezone: 'auto', past_days: '5', forecast_days: '8'};
  const weatherUrl = new URL('https://api.open-meteo.com/v1/forecast');
  weatherUrl.search = new URLSearchParams({...params, hourly: 'temperature_2m,wind_speed_10m,pressure_msl',
    daily: 'weather_code,precipitation_probability_max,sunrise,sunset',
    wind_speed_unit: 'kmh', temperature_unit: 'celsius'});
  const marineUrl = new URL('https://marine-api.open-meteo.com/v1/marine');
  marineUrl.search = new URLSearchParams({...params, cell_selection: 'sea', hourly: 'sea_surface_temperature,wave_height,sea_level_height_msl'});
  const [weatherResult, marineResult] = await Promise.allSettled([upstream(weatherUrl), upstream(marineUrl)]);
  if (weatherResult.status !== 'fulfilled') throw new Error('Live weather is unavailable. Please try again shortly.');
  if (marineResult.status !== 'fulfilled') throw new Error('Live marine data is required by this model and is unavailable. Please try again shortly.');
  const weather = weatherResult.value;
  const weatherDays = dailyWeather(weather);
  const marineDays = dailyMarine(marineResult.value);
  const weatherByDate = new Map(weatherDays.map(day => [day.date, day]));
  const localToday = new Intl.DateTimeFormat('en-CA', {timeZone: weather.timezone}).format(new Date());
  const selectedDate = date || weatherDays.find(day => day.date >= localToday)?.date;
  if (!selectedDate) throw new Error('No forecast date is available. Please try again shortly.');
  const chosenWeather = weatherByDate.get(selectedDate);
  if (!chosenWeather) throw new Error('Choose a date within the available forecast window.');
  const outside = distanceKm(lat, lon) > 50;
  const warnings = [];
  if (outside) warnings.push('Experimental estimate: this model learned from catches at Honmoku, Japan. Fishing productivity has not been validated for other locations, including Malaysia.');
  warnings.push('The prediction uses forecast values and derived marine features; forecast performance has not been separately validated. Check local marine advisories before fishing.');
  const features = predictionFeatures(selectedDate, weatherByDate, marineDays, calendar);
  const p = infer(model, features);
  warnings.push(...p.warnings);
  const view = day => {
    const dailyFeatures = predictionFeatures(day.date, weatherByDate, marineDays, calendar);
    const result = infer(model, dailyFeatures);
    return {date: day.date, category: result.label, probabilities: result.probabilities,
      model_name: 'Random Forest', feature_values: dailyFeatures,
      probabilities_calibrated: false, warnings: result.warnings,
      air_temperature: round(day.air_temperature), wind_speed: round(day.wind_speed),
      weather_code: day.weather_code, label: day.label};
  };
  const modelInfo = summary(model);
  return {location: {latitude: lat, longitude: lon, timezone: weather.timezone}, date: selectedDate,
    updated_at: new Date().toISOString(), weather: {
      air_temperature: round(chosenWeather.air_temperature), wind_speed: round(chosenWeather.wind_speed),
      pressure: round(chosenWeather.pressure), weather_code: chosenWeather.weather_code, label: chosenWeather.label},
    marine: marineSummary(marineDays, selectedDate),
    prediction: {category: p.label, probabilities: p.probabilities, model_name: 'Random Forest',
      feature_values: features, probabilities_calibrated: false, warnings: p.warnings},
    // Keep the outlook anchored to local today. If it started at selectedDate,
    // picking a later day would remove today and leave no way back in the UI.
    outlook: weatherDays.filter(day => day.date >= localToday && marineDays.has(day.date)).slice(0, 3).map(view),
    model: {...modelInfo, training_location: 'Honmoku, Japan', features: modelInfo.features,
      trained_through: modelInfo.trainingThrough, limitations: modelInfo.limitations || []}, warnings,
    attribution: {weather: 'Weather data by Open-Meteo (CC BY 4.0)',
      marine: 'Marine data by Open-Meteo and DWD',
      urls: ['https://open-meteo.com/', 'https://open-meteo.com/en/docs/marine-weather-api']}};
}
