import os
import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, '..', 'models')

classifier = joblib.load(os.path.join(MODEL_DIR, 'hit_classifier.pkl'))
regressor = joblib.load(os.path.join(MODEL_DIR, 'popularity_regressor.pkl'))
features = joblib.load(os.path.join(MODEL_DIR, 'features.pkl'))
explainer = shap.TreeExplainer(classifier.named_steps['model'])

genre_cols = [f for f in features if f.startswith('genre_')]
genres = {g: g.replace('genre_', '').replace('_', ' ').title().replace('Rpg', 'RPG').replace(' To ', ' to ')
          for g in genre_cols}

flags = {'english': 'English', 'single_player': 'Single-player', 'multi_player': 'Multi-player',
         'co_op': 'Co-op', 'controller_support': 'Controller support', 'steam_cloud': 'Steam Cloud',
         'trading_cards': 'Trading cards', 'mac': 'Mac', 'linux': 'Linux'}

labels = {'price': 'Price', 'is_free': 'Free game', 'required_age': 'Age rating',
          'achievements': 'Achievements', 'has_achievements': 'Has achievements',
          'release_month': 'Release month',
          'num_genres': 'Number of genres', 'num_tags': 'Number of tags', **flags, **genres}

default_form = {'price': '9.99', 'required_age': '0', 'achievements': '20',
                'release_month': '6', 'num_tags': '10', 'english': '1', 'single_player': '1',
                'steam_cloud': '1', 'genre_indie': '1'}

app = Flask(__name__)


def build_row(form):
    price = float(form.get('price') or 0)
    achievements = int(form.get('achievements') or 0)
    selected = [g for g in genre_cols if g in form]

    row = dict.fromkeys(features, 0)
    row.update({'price': price, 'is_free': int(price == 0),
                'required_age': int(form.get('required_age') or 0),
                'achievements': achievements, 'has_achievements': int(achievements > 0),
                'release_month': int(form.get('release_month') or 1),
                'num_genres': max(len(selected), 1),
                'num_tags': int(form.get('num_tags') or 0)})
    for f in flags:
        row[f] = int(f in form)
    for g in selected:
        row[g] = 1
    return pd.DataFrame([row])[features]


def explain(X):
    X_scaled = pd.DataFrame(classifier.named_steps['scaler'].transform(X), columns=features)
    values = explainer(X_scaled).values[0]
    if values.ndim == 2:
        values = values[:, 1]

    top = np.argsort(np.abs(values))[::-1][:6]
    biggest = np.abs(values[top]).max() or 1
    return [{'name': labels.get(features[i], features[i]), 'value': float(values[i]),
             'width': abs(values[i]) / biggest * 50} for i in top]


@app.route('/', methods=['GET', 'POST'])
def index():
    form, result = default_form, None
    if request.method == 'POST':
        form = request.form
        X = build_row(form)
        prob = classifier.predict_proba(X)[0, 1]
        result = {'hit': prob >= 0.5,
                  'prob': round(prob * 100),
                  'ratings': int(np.expm1(regressor.predict(X)[0])),
                  'factors': explain(X)}
    return render_template('index.html', form=form, result=result, flags=flags, genres=genres)


if __name__ == '__main__':
    app.run(debug=True)