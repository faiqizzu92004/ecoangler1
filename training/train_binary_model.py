"""Train/export the binary EcoAngler notebook model for Cloudflare Worker inference.

Usage:
  python training/train_binary_model.py --csv "C:/path/to/final_dataset.csv"

This evaluates a chronological 80/20 split using the split-training median, then
fits the selected Random Forest on all rows using the full-data median cutoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import xgboost

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'worker'
LABELS = ['Poor Day', 'Good Day']
RANDOM_STATE = 42
RF_PARAMS = {'n_estimators': 400, 'min_samples_leaf': 2,
             'class_weight': 'balanced_subsample', 'random_state': RANDOM_STATE, 'n_jobs': -1}
XGB_PARAMS = {'n_estimators': 400, 'max_depth': 3, 'learning_rate': 0.04,
              'subsample': 0.85, 'colsample_bytree': 0.85,
              'objective': 'binary:logistic', 'eval_metric': 'logloss',
              'random_state': RANDOM_STATE, 'n_jobs': -1}


def metric_record(y_true, pred):
    return {
        'accuracy': float(accuracy_score(y_true, pred)),
        'balancedAccuracy': float(balanced_accuracy_score(y_true, pred)),
        'macroF1': float(f1_score(y_true, pred, average='macro', zero_division=0)),
        'goodPrecision': float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
        'goodRecall': float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
        'confusionMatrix': confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        'classificationReport': classification_report(y_true, pred, labels=[0, 1],
            target_names=LABELS, output_dict=True, zero_division=0),
    }


def build_preprocessor(numeric_features, categorical_features):
    parts = [('numeric', SimpleImputer(strategy='median', add_indicator=True), numeric_features)]
    if categorical_features:
        parts.append(('categorical', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]), categorical_features))
    return ColumnTransformer(parts, remainder='drop')


def build_features(df, feature_names, numeric_features, categorical_features):
    frame = df[feature_names].copy()
    for name in categorical_features:
        values = pd.to_numeric(frame[name], errors='coerce')
        frame[name] = values.map(lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer()
                                 else (str(v) if pd.notna(v) else np.nan))
    for name in numeric_features:
        frame[name] = pd.to_numeric(frame[name], errors='coerce')
    return frame


def export_forest(pipeline):
    forest = pipeline.named_steps['model']
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        nodes = []
        for i in range(tree.node_count):
            left = int(tree.children_left[i])
            if left < 0:
                values = tree.value[i, 0, :].astype(float)
                values = values / values.sum()
                probabilities = [0.0, 0.0]
                for class_index, class_value in enumerate(forest.classes_):
                    probabilities[int(class_value)] = float(values[class_index])
                nodes.append(probabilities)
            else:
                nodes.append([int(tree.feature[i]), float(tree.threshold[i]), left,
                              int(tree.children_right[i])])
        trees.append(nodes)
    return {'trees': trees}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Notebook dataset CSV')
    args = parser.parse_args()
    source = Path(args.csv)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    df = pd.read_csv(source, na_values=['?', '', 'NA', 'NaN'])
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    df['catchPerVisitor'] = pd.to_numeric(df['catchPerVisitor'], errors='coerce')
    df = df.dropna(subset=['date', 'catchPerVisitor']).sort_values('date').reset_index(drop=True)
    target = 'catchPerVisitor'
    feature_names = [name for name in df.columns if name not in ['date', target]]
    categorical_features = [name for name in feature_names if 'weather_code' in name.lower()]
    numeric_features = [name for name in feature_names if name not in categorical_features]
    if len(feature_names) != 20 or len(categorical_features) != 2:
        raise ValueError(f'Expected the notebook 20 predictors and 2 weather-code categoricals; found {len(feature_names)} and {len(categorical_features)}.')
    x = build_features(df, feature_names, numeric_features, categorical_features)
    split = int(len(df) * 0.80)
    if split < 2 or len(df) - split < 1:
        raise ValueError('Dataset is too small for the chronological 80/20 evaluation.')
    y_cont = df[target].astype(float)
    y_train = (y_cont.iloc[:split] > y_cont.iloc[:split].median()).astype(int)
    y_test = (y_cont.iloc[split:] > y_cont.iloc[:split].median()).astype(int)
    cutoff = float(y_cont.iloc[:split].median())
    numeric = numeric_features
    categorical = categorical_features
    fitted = {}
    for name, estimator in [
        ('Random Forest', RandomForestClassifier(**RF_PARAMS)),
        ('XGBoost', XGBClassifier(**XGB_PARAMS,
            scale_pos_weight=float((y_train == 0).sum() / max((y_train == 1).sum(), 1)))),
    ]:
        pipeline = Pipeline([('preprocess', build_preprocessor(numeric, categorical)), ('model', estimator)])
        pipeline.fit(x.iloc[:split], y_train)
        fitted[name] = pipeline
    holdout = {name: metric_record(y_test, pipeline.predict(x.iloc[split:]))
               for name, pipeline in fitted.items()}
    majority_baseline = float(y_test.value_counts(normalize=True).max())

    # For serving, refit using all available historical rows and a fixed median cutoff.
    final_cutoff = float(y_cont.median())
    y_all = (y_cont > final_cutoff).astype(int)
    final_pipeline = Pipeline([('preprocess', build_preprocessor(numeric, categorical)),
        ('model', RandomForestClassifier(**RF_PARAMS))])
    final_pipeline.fit(x, y_all)
    preprocessor = final_pipeline.named_steps['preprocess']
    numeric_imputer = preprocessor.named_transformers_['numeric']
    cat_pipeline = preprocessor.named_transformers_.get('categorical')
    if cat_pipeline is None:
        categories, modes = [], []
    else:
        cat_imputer = cat_pipeline.named_steps['imputer']
        onehot = cat_pipeline.named_steps['onehot']
        categories = [[str(value) for value in row] for row in onehot.categories_]
        modes = [str(value) for value in cat_imputer.statistics_]
    model = final_pipeline.named_steps['model']
    train_from = df['date'].iloc[0].date().isoformat()
    train_through = df['date'].iloc[-1].date().isoformat()
    ranges = {}
    for name in numeric_features:
        values = pd.to_numeric(df[name], errors='coerce').dropna()
        ranges[name] = {'min': float(values.min()), 'max': float(values.max())} if len(values) else None
    metadata = {
        'id': 'ecoangler-binary-rf-v2',
        'displayName': 'EcoAngler · Good Day / Poor Day',
        'version': '2026-12-09',
        'features': feature_names,
        'classes': LABELS,
        'target': 'catchPerVisitor > median cutoff: Good Day; otherwise Poor Day',
        'classCutoff': final_cutoff,
        'classCutoffRule': 'Full-dataset median for the final refit. Chronological holdout evaluation used only the first 80% training median.',
        'trainingRows': int(len(df)),
        'trainingFrom': train_from,
        'trainingThrough': train_through,
        'trainingLocation': 'Honmoku, Japan',
        'sourceFile': source.name,
        'sourceSha256': source_hash,
        'featureUnits': {
            'waterTemp': '°C', 'airTemp': '°C', 'windSpeed': 'km/h', 'pressure': 'hPa',
            'weather_code_daily': 'WMO weather code (categorical)', 'seaLevelRange_m': 'm',
            'waterTemp_lag3d': '°C', 'airTemp_lag3d': '°C', 'windSpeed_lag3d': 'km/h',
            'pressure_lag3d': 'hPa', 'weather_code_daily_lag3d': 'WMO weather code (categorical)',
            'seaLevelRange_lag3d_m': 'm', 'waterTemp_prev3d_mean': '°C',
            'airTemp_prev3d_mean': '°C', 'windSpeed_prev3d_mean': 'km/h',
            'pressure_prev3d_mean': 'hPa', 'seaLevelRange_prev3d_mean_m': 'm',
            'month': '1–12', 'season_sin': 'unitless', 'season_cos': 'unitless',
        },
        'trainingRanges': ranges,
        'evaluation': {
            'protocol': 'Chronological 80/20 split; split cutoff fitted on training median only.',
            'trainingRows': split,
            'testRows': len(df) - split,
            'trainingFrom': train_from,
            'trainingThrough': df['date'].iloc[split - 1].date().isoformat(),
            'testFrom': df['date'].iloc[split].date().isoformat(),
            'testThrough': train_through,
            'trainingMedianCutoff': cutoff,
            'testClassCounts': {'Poor Day': int((y_test == 0).sum()), 'Good Day': int((y_test == 1).sum())},
            'majorityBaselineAccuracy': majority_baseline,
            'models': holdout,
            'selectedForServing': 'Random Forest',
        },
        'parameters': {'randomForest': RF_PARAMS, 'xgboostComparison': XGB_PARAMS},
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
                     'xgboost': xgboost.__version__},
        'status': 'research-prototype',
        'probabilitiesCalibrated': False,
        'limitations': [
            'The model was trained on Honmoku, Japan daily records; its fishing-productivity estimates have not been validated in Malaysia or at other piers.',
            'Good Day means catchPerVisitor above the training median; Poor Day means at or below it. This is a relative historical class, not a catch guarantee.',
            'For serving, the selected-day features are assembled from Open-Meteo daily/hourly forecast values and derived 3-day statistics.',
            'Historical training and future forecast values come from different data products; forecast-time accuracy has not been validated.',
            'Sea surface temperature from the Marine API is a modelled sea-surface proxy and may not equal the training dataset water-temperature source.',
            'seaLevelRange_m is derived as the daily max minus min of Open-Meteo sea_level_height_msl; the API includes tides and other sea-level effects, and coastal accuracy is limited.',
            'Forecast features may be unavailable if complete hourly weather or marine values are missing; the app will return an error rather than silently invent values.',
            'Probability scores are not calibrated probabilities.',
        ],
        'sources': ['https://open-meteo.com/en/docs', 'https://open-meteo.com/en/docs/marine-weather-api'],
    }
    preprocessing = {
        'numericFeatures': numeric_features,
        'numericMedians': [float(v) for v in numeric_imputer.statistics_],
        'indicatorFeatures': [numeric_features[int(i)] for i in numeric_imputer.indicator_.features_],
        'categoricalFeatures': categorical_features,
        'categoricalModes': modes,
        'categories': categories,
    }
    exported = {'formatVersion': 2, 'metadata': metadata, 'preprocessing': preprocessing,
                'rf': export_forest(final_pipeline)}
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / 'website_model.json'
    destination.write_bytes(json.dumps(exported, separators=(',', ':'), ensure_ascii=False).encode('utf-8'))
    (ROOT / 'training' / 'binary_model_evaluation.json').write_bytes(
        json.dumps(metadata['evaluation'], indent=2, ensure_ascii=False).encode('utf-8'))
    (ROOT / 'training' / 'model_card.json').write_bytes(
        json.dumps(metadata, indent=2, ensure_ascii=False).encode('utf-8'))
    print(json.dumps({'model': metadata['id'], 'rows': len(df), 'cutoff': final_cutoff,
        'selectedForServing': 'Random Forest', 'evaluation': metadata['evaluation'],
        'artifact': str(destination), 'bytes': destination.stat().st_size}, indent=2))
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError('Input CSV changed while training.')


if __name__ == '__main__':
    main()
