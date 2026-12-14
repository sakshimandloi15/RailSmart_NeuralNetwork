RailSmart — Train Delay Prediction with Neural Networks
=======================================================

FILES
- RailSmart_NeuralNetwork.ipynb   the project notebook (already run, outputs saved)
- railways_delays_sample.csv       data: random sample of the Hugging Face delays dataset
- station_zone.csv                 station_code -> railway zone lookup

RUN
1. Keep all three files in the same folder.
2. pip install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter
3. Open the notebook and choose "Run All".

ABOUT THE DATA
railways_delays_sample.csv is a ~192k-row random sample of the full
indian_railways_delays.csv (2.3 GB). Whole train-runs were kept intact so the
"previous-stop delay" feature works correctly. To run on the full dataset, just
change the filename in the first load cell to indian_railways_delays.csv.

WHAT IT DOES (notebook flow)
1. Load the dataset
2. Basic checks  - shape, info, describe, isna().sum(), duplicated().sum()
3. EDA           - incl. a polar "Delay Clock" (mean delay by scheduled hour)
4. Baseline      - Linear Regression
5. Neural nets   - ANN-Baseline, ANN-Regularised (L2 + BatchNorm + Dropout),
                   ANN-Deep (all via Keras)
6. Evaluation    - R2 / MAE / RMSE table + actual-vs-predicted plot per model
7. Best model    - auto-selected by test MAE, with a note on complexity choice

TARGET: arrival_delay_min (actual arrival delay in minutes).
