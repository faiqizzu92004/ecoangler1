/** Browser/Worker inference matching the binary Random Forest notebook pipeline. */
function normalizeCategory(value) {
  if (value === null || value === undefined || value === '') return null;
  const number = Number(value);
  return Number.isFinite(number) && Number.isInteger(number) ? String(number) : String(value);
}

export function validateFeatures(model, record) {
  if (model?.formatVersion !== 2) throw new Error('Unsupported EcoAngler model format.');
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new Error('Weather inputs must be an object.');
  }
  const numeric = new Set(model.preprocessing.numericFeatures);
  const categorical = new Set(model.preprocessing.categoricalFeatures);
  const raw = model.metadata.features.map((name) => {
    const value = record[name];
    if (numeric.has(name)) {
      if (value === null || value === undefined || value === '') return null;
      if (typeof value !== 'number' || !Number.isFinite(value)) {
        throw new Error(`A valid ${name} value is required for prediction.`);
      }
      return Math.fround(value);
    }
    if (categorical.has(name)) return normalizeCategory(value);
    throw new Error(`The model does not recognize feature ${name}.`);
  });

  const numericValues = Object.fromEntries(model.preprocessing.numericFeatures.map((name) => [name, record[name]]));
  for (const [name, [low, high]] of Object.entries(model.metadata.validRanges || {})) {
    const value = numericValues[name];
    if (value !== null && value !== undefined && (value < low || value > high)) {
      throw new Error(`The ${name} input is outside its valid range.`);
    }
  }
  return raw;
}

function transform(model, raw) {
  const {metadata, preprocessing} = model;
  const rawIndex = Object.fromEntries(metadata.features.map((name, i) => [name, i]));
  const values = [];
  for (let i = 0; i < preprocessing.numericFeatures.length; i += 1) {
    const name = preprocessing.numericFeatures[i];
    const rawValue = raw[rawIndex[name]];
    values.push(Math.fround(rawValue === null ? preprocessing.numericMedians[i] : rawValue));
  }
  for (const name of preprocessing.indicatorFeatures) {
    values.push(raw[rawIndex[name]] === null ? 1 : 0);
  }
  for (let i = 0; i < preprocessing.categoricalFeatures.length; i += 1) {
    const name = preprocessing.categoricalFeatures[i];
    const value = raw[rawIndex[name]] ?? preprocessing.categoricalModes[i];
    const categories = preprocessing.categories[i];
    for (const category of categories) values.push(value === category ? 1 : 0);
  }
  return values;
}

function rfProbabilities(forest, values) {
  const totals = [0, 0];
  for (const nodes of forest.trees) {
    let node = nodes[0];
    while (node.length === 4) {
      node = nodes[values[node[0]] <= Math.fround(node[1]) ? node[2] : node[3]];
    }
    totals[0] += node[0];
    totals[1] += node[1];
  }
  return totals.map((total) => total / forest.trees.length);
}

function classResult(classes, probabilities) {
  const classIndex = probabilities.indexOf(Math.max(...probabilities));
  return {classIndex, label: classes[classIndex],
    probabilities: Object.fromEntries(classes.map((name, k) => [name, probabilities[k]]))};
}

export function predictProductivity(model, record) {
  const raw = validateFeatures(model, record);
  const values = transform(model, raw);
  const probabilities = rfProbabilities(model.rf, values);
  const warnings = [];
  for (const name of model.metadata.features) {
    if (model.metadata.trainingRanges[name] && typeof record[name] === 'number') {
      const bounds = model.metadata.trainingRanges[name];
      if (record[name] < bounds.min || record[name] > bounds.max) {
        warnings.push(`${name} is outside the range observed during training.`);
      }
    }
  }
  return {
    ...classResult(model.metadata.classes, probabilities),
    modelId: model.metadata.id,
    inputs: Object.fromEntries(model.metadata.features.map((name) => [name, record[name]])),
    warnings,
    probabilitiesCalibrated: false,
    status: 'research-prototype',
    trainingThrough: model.metadata.trainingThrough,
  };
}

export function calendarFeatures(isoDate) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(isoDate)) throw new Error('Use a date in YYYY-MM-DD format.');
  const date = new Date(`${isoDate}T12:00:00Z`);
  if (!Number.isFinite(date.getTime()) || date.toISOString().slice(0, 10) !== isoDate) {
    throw new Error('The selected date is invalid.');
  }
  const yearStart = Date.UTC(date.getUTCFullYear(), 0, 1);
  const dayOfYearZeroBased = Math.floor((date.getTime() - yearStart) / 86400000);
  const angle = 2 * Math.PI * dayOfYearZeroBased / 365.25;
  return {month: date.getUTCMonth() + 1, season_sin: Math.sin(angle), season_cos: Math.cos(angle)};
}

export function modelSummary(model) {
  return model.metadata;
}
