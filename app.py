import pandas as pd
import numpy as np
import warnings
from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

warnings.filterwarnings('ignore')
app = Flask(__name__)

FEATURE_META = {
    'age':      {'label': 'Age',                         'unit': 'years',  'range': '29 – 77'},
    'sex':      {'label': 'Sex (1=Male, 0=Female)',      'unit': '0/1',    'range': '0 – 1'},
    'cp':       {'label': 'Chest Pain Type',             'unit': 'type',   'range': '0 – 3'},
    'trestbps': {'label': 'Resting Blood Pressure',      'unit': 'mm Hg',  'range': '94 – 200'},
    'chol':     {'label': 'Serum Cholesterol',           'unit': 'mg/dl',  'range': '126 – 564'},
    'fbs':      {'label': 'Fasting Blood Sugar',    'unit': '0/1',    'range': '0 – 1'},
    'restecg':  {'label': 'Resting ECG Results',         'unit': 'code',   'range': '0 – 2'},
    'thalach':  {'label': 'Max Heart Rate Achieved',     'unit': 'bpm',    'range': '71 – 202'},
    'exang':    {'label': 'Exercise Induced Angina',     'unit': '0/1',    'range': '0 – 1'},
    'oldpeak':  {'label': 'ST Depression',               'unit': 'mm',     'range': '0 – 6.2'},
    'slope':    {'label': 'Slope of ST Segment',         'unit': 'code',   'range': '0 – 2'},
    'ca':       {'label': 'Major Vessels (Fluoroscopy)', 'unit': 'count',  'range': '0 – 3'},
    'thal':     {'label': 'Thalassemia Type',            'unit': 'code',   'range': '0 – 3'},
}

NORMAL_RANGES = [
    ('Age',                       '29 – 77 years',   'fa-calendar'),
    ('Resting Blood Pressure',    '≤ 120 mm Hg',     'fa-heart-pulse'),
    ('Serum Cholesterol',         '< 200 mg/dl',     'fa-droplet'),
    ('Max Heart Rate',            '71 – 202 bpm',    'fa-heart'),
    ('ST Depression (oldpeak)',   '0 – 6.2 mm',      'fa-wave-square'),
    ('Fasting Blood Sugar',       '≤ 120 mg/dl',     'fa-syringe'),
('Chest Pain Type (cp)',      'Values: 0-3', 'fa-heart-crack'),
('Fluoroscopy Vessels (ca)',  'Values: 0-3', 'fa-microscope'),
('Thalassemia (thal)',        'Values: 1-3', 'fa-dna'),
]

def initialize_models():
    default = {
        'total_samples': 0, 'disease': 0, 'no_disease': 0,
        'dt_accuracy': 0, 'rf_accuracy': 0, 'nn_accuracy': 0,
        'dt_train_acc': 0, 'rf_train_acc': 0, 'nn_train_acc': 0,
        'features': list(FEATURE_META.keys()),
        'feature_names': [], 'importance': [],
        'corr_matrix': [[0]*13 for _ in range(13)],
        'dist_labels': [], 'dist_data': [],
        'age_labels': [], 'age_data': [],
        'dt_metrics': {'accuracy':0,'precision':0,'recall':0,'f1':0},
        'rf_metrics': {'accuracy':0,'precision':0,'recall':0,'f1':0},
        'nn_metrics': {'accuracy':0,'precision':0,'recall':0,'f1':0},
        'cm_dt': [0,0,0,0], 'cm_rf': [0,0,0,0], 'cm_nn': [0,0,0,0],
        '_dt': None, '_rf': None, '_nn': None, '_sc': None,
    }
    try:
        df = pd.read_csv('data/heart.csv')
        df = df.apply(pd.to_numeric, errors='coerce').fillna(df.median(numeric_only=True))
        target_col = 'target' if 'target' in df.columns else df.columns[-1]
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        features = [c for c in FEATURE_META if c in X.columns]
        X = X[features]

        corr = X.corr().fillna(0).round(4).values.tolist()

        age_bins = pd.cut(df['age'], bins=10)
        ag = df.groupby(age_bins, observed=True)['age'].count()
        age_labels = [str(int(iv.mid)) for iv in ag.index]
        age_data   = ag.tolist()

        chol_bins = pd.cut(df['chol'], bins=15)
        ch = df.groupby(chol_bins, observed=True)['chol'].count()
        chol_labels = [str(int(iv.mid)) for iv in ch.index]
        chol_data   = ch.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_train)
        Xte_s = scaler.transform(X_test)

        dt = DecisionTreeClassifier(max_depth=5, criterion='gini', random_state=42)
        dt.fit(X_train, y_train)

        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        rf.fit(X_train, y_train)

        nn = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500,
                           random_state=42, activation='relu', solver='adam')
        nn.fit(Xtr_s, y_train)

        def met(yt, yp):
            return {
                'accuracy':  round(accuracy_score(yt,yp)*100,2),
                'precision': round(precision_score(yt,yp,zero_division=0)*100,2),
                'recall':    round(recall_score(yt,yp,zero_division=0)*100,2),
                'f1':        round(f1_score(yt,yp,zero_division=0)*100,2),
            }

        imp_pairs = sorted(zip(features, rf.feature_importances_), key=lambda x:x[1], reverse=True)
        sorted_names = [p[0] for p in imp_pairs]
        sorted_imp   = [round(float(p[1]),4) for p in imp_pairs]

        stats = {
            'total_samples': int(len(df)),
            'disease':    int(sum(y==1)),
            'no_disease': int(sum(y==0)),
            'dt_accuracy':  round(accuracy_score(y_test, dt.predict(X_test))*100,2),
            'rf_accuracy':  round(accuracy_score(y_test, rf.predict(X_test))*100,2),
            'nn_accuracy':  round(accuracy_score(y_test, nn.predict(Xte_s))*100,2),
            'dt_train_acc': round(accuracy_score(y_train, dt.predict(X_train))*100,2),
            'rf_train_acc': round(accuracy_score(y_train, rf.predict(X_train))*100,2),
            'nn_train_acc': round(accuracy_score(y_train, nn.predict(Xtr_s))*100,2),
            'features':      features,
            'feature_names': sorted_names,
            'importance':    sorted_imp,
            'corr_matrix':   corr,
            'dist_labels':   chol_labels,
            'dist_data':     chol_data,
            'age_labels':    age_labels,
            'age_data':      age_data,
            'dt_metrics':    met(y_test, dt.predict(X_test)),
            'rf_metrics':    met(y_test, rf.predict(X_test)),
            'nn_metrics':    met(y_test, nn.predict(Xte_s)),
            'cm_dt': confusion_matrix(y_test, dt.predict(X_test)).ravel().tolist(),
            'cm_rf': confusion_matrix(y_test, rf.predict(X_test)).ravel().tolist(),
            'cm_nn': confusion_matrix(y_test, nn.predict(Xte_s)).ravel().tolist(),
            '_dt': dt, '_rf': rf, '_nn': nn, '_sc': scaler,
        }
        print("Models trained OK")
        return stats
    except Exception as e:
        print(f"INIT ERROR: {e}")
        return default

system_stats = initialize_models()

@app.route('/')
def index():
    return render_template('index.html', stats=system_stats)

@app.route('/analysis')
def analysis():
    try:
        df = pd.read_csv('data/heart.csv')
        df = df.apply(pd.to_numeric, errors='coerce').fillna(df.median(numeric_only=True))
        age_bins = pd.cut(df['age'], bins=10)
        ag = df.groupby(age_bins, observed=True)['age'].count()
        age_labels = [str(int(iv.mid)) for iv in ag.index]
        age_data   = ag.tolist()
        chol_bins = pd.cut(df['chol'], bins=15)
        ch = df.groupby(chol_bins, observed=True)['chol'].count()
        chol_labels = [str(int(iv.mid)) for iv in ch.index]
        chol_data   = ch.tolist()
        num_df = df.select_dtypes(include=['number'])
        corr   = num_df.corr().fillna(0).round(3).values.tolist()
        stats = {
            'corr_matrix':   corr,
            'dist_labels':   chol_labels,
            'dist_data':     chol_data,
            'age_labels':    age_labels,
            'age_data':      age_data,
            'normal_ranges': NORMAL_RANGES,
        }
        return render_template('analysis.html', stats=stats)
    except Exception as e:
        return f"Error: {e}"

@app.route('/input')
def input_page():
    return render_template('input.html', stats=system_stats, meta=FEATURE_META)

@app.route('/result', methods=['POST'])
def result():
    try:
        features   = system_stats['features']
        input_vals = [float(request.form.get(f, 0)) for f in features]
        arr   = np.array([input_vals])
        arr_s = system_stats['_sc'].transform(arr)
        dt = system_stats['_dt']
        rf = system_stats['_rf']
        nn = system_stats['_nn']

        def pred(model, data):
            p  = int(model.predict(data)[0])
            pr = model.predict_proba(data)[0]
            return {
                'prediction':  p,
                'probability': round(float(pr[1])*100, 2),
                'result_text': 'Heart Disease Detected' if p==1 else 'No Heart Disease',
            }

        results = {
            'dt': pred(dt, arr),
            'rf': pred(rf, arr),
            'nn': pred(nn, arr_s),
        }
        values = {FEATURE_META[f]['label']: request.form.get(f,'–') for f in features}
        return render_template('result.html', results=results, values=values, stats=system_stats)
    except Exception as e:
        return f"Prediction error: {e}"

@app.route('/model_info')
def model_info():
    return render_template('model_info.html', stats=system_stats)

if __name__ == '__main__':
    app.run(debug=True, port=5000)