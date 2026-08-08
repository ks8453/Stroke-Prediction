## Stroke Prediction (Kaggle) — C:/PROJECT

Models: Logistic Regression, Random Forest, and XGBoost. The best by ROC AUC is saved and used for interactive predictions. All data and artifacts are stored under `C:/PROJECT`.

### Prerequisites
- Python 3.10+
- Kaggle account with API credentials

### Install
```powershell
pip install -r C:/PROJECT/requirements.txt
```

### Configure Kaggle API (PowerShell)
```powershell
$env:KAGGLE_USERNAME="your_username"
$env:KAGGLE_KEY="your_key"
```

### Train
```powershell
python C:/PROJECT/stroke_app.py train
```
This downloads `fedesoriano/stroke-prediction-dataset` into `C:/PROJECT/data`, trains all three models, prints metrics, and saves artifacts to `C:/PROJECT/artifacts`:
- `preprocessor.joblib`
- `best_model.joblib`
- `neighbors.joblib`
- `train_features.parquet`

### Web App (Streamlit)
Install Streamlit (already in requirements) and run:
```powershell
streamlit run C:/PROJECT/streamlit_app.py
```
Open the local URL Streamlit prints (e.g., http://localhost:8501), enter patient data, and click Predict to see probability and nearest training cases.

### Predict (interactive)
```powershell
python C:/PROJECT/stroke_app.py predict
```
Answer the prompts. You'll see the stroke probability, predicted class, and 5 most similar training cases for context.

### Notes
- If the Kaggle CLI isn't found, ensure it is installed via `pip install kaggle` and that credentials are set as above.
- Class imbalance is handled through `class_weight` and XGBoost's `scale_pos_weight`.

