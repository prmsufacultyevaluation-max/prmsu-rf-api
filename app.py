#!/usr/bin/env python3
"""
RF Predict API
--------------
Maliit na Flask API na nagpapalit sa dating shell_exec-based na
pagtawag ng predict.py mula sa PHP. I-deploy ito sa isang hosting
na may Python support (Render.com free web service, PythonAnywhere
free tier, Railway, Fly.io, atbp.) - HINDI ito ilalagay sa InfinityFree.

Kapag na-deploy na, may makukuha kang public URL, hal:
    https://prmsu-rf-api.onrender.com/predict

Ang rf_predict.php sa InfinityFree ay tatawag na lang dito via cURL
sa halip na mag-shell_exec ng local python.exe.
"""
import os
import json
import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'rf_model.pkl')

app = Flask(__name__)
CORS(app)  # payagan ang PHP site mo (ibang domain) na tumawag dito

# I-load lang ang model isang beses, hindi paulit-ulit tulad ng dati
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f'rf_model.pkl not found at {MODEL_PATH}')
        _model = joblib.load(MODEL_PATH)
    return _model


FIELDS = ['a1', 'a2', 'a3', 'a4', 'a5',
          'b1', 'b2', 'b3', 'b4', 'b5',
          'c1', 'c2', 'c3', 'c4', 'c5',
          'd1', 'd2', 'd3', 'd4', 'd5']


@app.route('/', methods=['GET'])
def health():
    # Simpleng health check para malaman mong live ang API
    return jsonify({'status': 'ok', 'message': 'RF Predict API is running'})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True)
        if data is None:
            data = request.form

        scores = []
        for f in FIELDS:
            raw = data.get(f)
            if raw is None:
                return jsonify({'success': False, 'error': f'Missing field: {f}'}), 400
            try:
                v = int(raw)
            except (TypeError, ValueError):
                return jsonify({'success': False, 'error': f'Invalid value for {f}'}), 400
            if v < 1 or v > 5:
                return jsonify({'success': False, 'error': f'Invalid value for {f}'}), 400
            scores.append(v)

        model = get_model()
        X = np.array(scores).reshape(1, -1)
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        classes = model.classes_

        prob_dict = {}
        for cls, prob in zip(classes, probabilities):
            prob_dict[str(cls)] = round(float(prob) * 100, 1)

        a = scores[0:5]
        b = scores[5:10]
        c = scores[10:15]
        d = scores[15:20]
        a_pct = (sum(a) / 25) * 100
        b_pct = (sum(b) / 25) * 100
        c_pct = (sum(c) / 25) * 100
        d_pct = (sum(d) / 25) * 100
        overall = ((a_pct * 0.20) + (b_pct * 0.20) + (c_pct * 0.30) + (d_pct * 0.30)) / 100 * 5

        return jsonify({
            'success': True,
            'prediction': str(prediction),
            'overall_score': round(overall, 4),
            'confidence': round(float(max(probabilities)) * 100, 1),
            'probabilities': prob_dict
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    # Local testing lang; sa Render/PythonAnywhere, gagamit sila ng
    # gunicorn o katulad, hindi nito app.run() diretso.
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
