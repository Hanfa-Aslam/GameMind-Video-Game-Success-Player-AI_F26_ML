This project predicts whether a PC game on steam is likely to become hit using the details a developer decides before launch ( price, genre, platform, features). It also predicts the game's popularity and explains each prediction with SHAP.

Dataset: Steam Store Games (Clean dataset) by Nik Davis, Kaggle: https://www.kaggle.com/datasets/nikdavis/steam-store-games. 

About 27,000 Steam games up to 2019 (about 26,800 after cleaning). A game is labelled a **hit** if it has at least 20,000 owners and at least 75% positive ratings (about 17% of games).

## Project Structure

```
├── data/                            dataset files and cleaned_data.csv
├── notebooks/
│   ├── Data Preprocessing.ipynb
│   ├── EDA.ipynb
│   ├── models.ipynb                 regression, classification, SHAP
│   └── comparative analysis.ipynb   model comparison, saves final models
├── models/                          trained models (.pkl)
├── app/                             Flask web app
│   ├── app.py
│   ├── templates/index.html
│   └── static/style.css
├── GameMind Final Project Report.docx
├── gamemind_dataset.zip
└── ML Project Proposal.docx
```
## Models and Results

| Task | Model | Main result |
|---|---|---|
| Regression (popularity) | Linear Regression (gradient descent from scratch) | Test R² 0.392 |
| Regression (popularity) | **Ridge** (alpha = 100) | Test R² 0.392 |
| Classification (hit/flop) | Logistic Regression | F1 0.464, ROC-AUC 0.797 |
| Classification (hit/flop) | **Random Forest** | F1 0.499, ROC-AUC 0.820 |
| Classification (hit/flop) | XGBoost | F1 0.436, ROC-AUC 0.813 |

Random Forest and Ridge were selected as the final models. SMOTE was used inside a pipeline to handle class imbalance, and F1-score was used instead of accuracy.

**Most important features (SHAP):** trading cards, Steam Cloud, number of genres, Mac support, number of tags, price and achievements.

## How to Run the Web App

```
pip install flask pandas numpy scikit-learn imbalanced-learn xgboost shap joblib
cd app
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Scope Changes from Proposal
- Clustering, CNN, LSTM, Transformer and Q-learning were removed to focus on the core prediction task, since the final dataset contains only tabular data.
- SHAP was used for explainability; LIME and the bias check were not included, as SHAP already covers model explanation and the dataset has no sensitive attributes.
- The app runs locally with Flask instead of Docker.
- Release year was removed as a feature so the model can be used for upcoming games, not just games up to 2019.

## Limitations
- Only Steam (PC) games up to 2019.
- Marketing and game quality are not in the dataset.
- Number of tags is partly set by players after release.
