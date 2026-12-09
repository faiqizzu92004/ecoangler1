# EcoAngler

Live weather and marine conditions with an experimental binary Random Forest trained on daily Honmoku fishing records.



## Local use

Node.js 22 or later: `npm run build`, then `npm run dev`. Open http://127.0.0.1:8787 and keep the terminal open. On Windows you can double-click Start EcoAngler.cmd. No npm installation is required for local preview.

The `/api/forecast` endpoint builds the same 20 model inputs as the notebook: daily weather and marine fields, weather codes, the exact 3-day lag, previous-3-day means, month and seasonal sine/cosine. It predicts **Good Day** when catch per visitor is above the fitted median and **Poor Day** otherwise. At prediction time the app does not need catch-per-visitor input.

To retrain and export the model, install Python dependencies (`pandas`, `numpy`, `scikit-learn`, and `xgboost`), first run `python training/align_dataset_to_api.py --csv "PATH/TO/final_dataset.csv"`, then train from `final_dataset_api_aligned.csv` with `python training/train_binary_model.py --csv final_dataset_api_aligned.csv`. This rewrites the Worker model and model card. Run `npm run build` after regenerating the model.

## Checks

Run `npm test` and `npm run validate` after building. For manual Cloudflare CLI deployment, run `npm install`, authenticate your Cloudflare account and run `npm run deploy`. The dashboard/GitHub path in the guide performs these steps remotely.

Weather/marine data: Open-Meteo and DWD. The app derives the model's sea-level-range feature from daily max minus min of sea-level height; the API says coastal accuracy is limited and the data is not for navigation. The dataset/model are from Honmoku, Japan; use in Malaysia is experimental and not locally validated. After API alignment, chronological holdout accuracy is 68.99% (macro F1 0.651); this does not establish accuracy on live forecasts. See `training/README_model.md` for feature mappings and limitations.
