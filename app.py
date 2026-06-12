from flask import Flask, request, jsonify, send_from_directory, session
import hashlib
import os
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
import database

app = Flask(__name__)
app.secret_key = 'oralsense_secret_key_2024'
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_HTTPONLY'] = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORS(app)

DOCTORS_FILE = os.path.join(BASE_DIR, 'doctors.json')


def load_doctors():
    if os.path.exists(DOCTORS_FILE):
        with open(DOCTORS_FILE, 'r') as f:
            import json
            return json.load(f)
    return {
        'admin': {
            'password': hashlib.sha256('admin123'.encode()).hexdigest(),
            'name': 'Administrator',
            'role': 'admin',
            'email': ''
        }
    }


def save_doctors(doctors):
    import json
    with open(DOCTORS_FILE, 'w') as f:
        json.dump(doctors, f, indent=2)


# ------------------- CLINICAL MODELS -------------------
IMAGE_MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.h5")

MULTI_MODEL_PATH = os.path.join(BASE_DIR, "models", "multimodal_model.h5")

print("Loading clinical models...")
image_model = tf.keras.models.load_model(IMAGE_MODEL_PATH, compile=False)
image_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

multi_model = tf.keras.models.load_model(MULTI_MODEL_PATH, compile=False)
multi_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Clinical models loaded!")


# ------------------- HISTOPATH MODELS -------------------
@tf.keras.utils.register_keras_serializable()
class MCDropout(tf.keras.layers.Dropout):
    def call(self, inputs, training=None):
        return super().call(inputs, training=True)

HISTO_MODEL_FILES = [
    ("histo_custom_1.keras", "CustomCNN_1"),
    ("histo_custom_2.keras", "CustomCNN_2"),
    ("histo_custom_3.keras", "CustomCNN_3"),
    ("histo_custom_4.keras", "CustomCNN_4"),
]

histo_models = []
for fname, mname in HISTO_MODEL_FILES:
    p = os.path.join(BASE_DIR, "models", fname)
    if os.path.exists(p):
        m = tf.keras.models.load_model(
            p,
            compile=False,
            custom_objects={"MCDropout": MCDropout}
        )
        histo_models.append((mname, m))
        print(f"Loaded histopath model: {mname}")
    else:
        print(f"Missing histopath model file: {fname}")

print(f"Total histopath models loaded: {len(histo_models)}")


# ------------------- CONSTANTS -------------------
IMG_CLASS_NAMES = ['Normal', 'OC', 'OPMD', 'Variations']
MULTI_CLASS_NAMES = ['Normal', 'Variations', 'OPMD', 'OC']

CLASS_INFO = {
    'Normal':     {'color': '#22c55e', 'risk': 'Low',     'risk_order': 0, 'desc': 'No signs of malignancy detected.',                      'risk_key': 'normal'},
    'Variations': {'color': '#f59e0b', 'risk': 'Low-Med', 'risk_order': 1, 'desc': 'Minor variations from normal tissue.',                  'risk_key': 'low'},
    'OPMD':       {'color': '#f97316', 'risk': 'Medium',  'risk_order': 2, 'desc': 'Oral Potentially Malignant Disorder detected.',         'risk_key': 'medium'},
    'OC':         {'color': '#ef4444', 'risk': 'High',    'risk_order': 3, 'desc': 'Oral Cancer indicators detected. Seek immediate care.', 'risk_key': 'high'}
}

RISK_ORDER = {'normal': 0, 'low': 1, 'medium': 2, 'high': 3}
IMG_SIZE_IMG = 224
IMG_SIZE_MULTI = 224
MC_RUNS = 20


# ------------------- HELPERS -------------------
def preprocess_image(image_bytes, size):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def preprocess_histo_pair(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (96, 96))
    arr = img.astype(np.float32) / 255.0
    return np.expand_dims(arr, axis=0), img


def mc_predict_image(img_array, n_runs=MC_RUNS):
    preds = np.array([image_model(img_array, training=True).numpy() for _ in range(n_runs)])
    return np.mean(preds, axis=0)[0], np.std(preds, axis=0)[0]


def mc_predict_multi(img_array, meta, n_runs=MC_RUNS):
    preds = np.array([
        multi_model({'image_input': img_array, 'meta_input': meta}, training=True).numpy()
        for _ in range(n_runs)
    ])
    return np.mean(preds, axis=0)[0], np.std(preds, axis=0)[0]


def mc_predict_binary(model, img_array, n_runs=20):
    preds = np.array([float(model(img_array, training=True).numpy()[0][0]) for _ in range(n_runs)], dtype=np.float32)
    return float(np.mean(preds)), float(np.std(preds))


def uncertainty_label(std):
    if std < 2.0:
        return "Very Low"
    elif std < 5.0:
        return "Low"
    elif std < 10.0:
        return "Moderate"
    else:
        return "High"


def get_img_class(mean_pred):
    oc_p = float(mean_pred[1])
    opmd_p = float(mean_pred[2])
    var_p = float(mean_pred[3])
    if oc_p >= 0.22:
        return 1
    if opmd_p >= 0.32:
        return 2
    if var_p >= 0.32:
        return 3
    return 0


def get_multi_class(mean_pred):
    oc_p = float(mean_pred[3])
    opmd_p = float(mean_pred[2])
    var_p = float(mean_pred[1])
    if oc_p >= 0.22:
        return 3
    if opmd_p >= 0.32:
        return 2
    if var_p >= 0.32:
        return 1
    return 0


def get_gradcam(img_array):
    try:
        grad_model = tf.keras.models.Model(
            inputs=image_model.input,
            outputs=[image_model.get_layer('Conv_1').output, image_model.output]
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            tape.watch(conv_out)
            pred_idx = tf.argmax(preds[0])
            class_channel = preds[:, pred_idx]
        grads = tape.gradient(class_channel, conv_out)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(tf.multiply(weights, conv_out[0]), axis=-1)
        cam = tf.maximum(cam, 0).numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = cam ** 2
        cam = cv2.resize(cam, (IMG_SIZE_IMG, IMG_SIZE_IMG))
        cam = cv2.GaussianBlur(cam, (7, 7), 0)
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        orig = (img_array[0] * 255).astype(np.uint8)
        orig_bgr = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(orig_bgr, 0.45, heatmap, 0.55, 0)
        _, buffer = cv2.imencode('.jpg', overlay)
        return base64.b64encode(buffer).decode('utf-8')
    except Exception:
        return None


# ------------------- ROUTES -------------------
@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')


@app.route('/history')
def history_page():
    return send_from_directory(BASE_DIR, 'patient_history.html')


@app.route('/reminders')
def reminders_page():
    return send_from_directory(BASE_DIR, 'reminders.html')


@app.route('/habit-tracker')
def habit_tracker_page():
    return send_from_directory(BASE_DIR, 'habit_tracker.html')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['image']
        img_bytes = file.read()

        img_array = preprocess_image(img_bytes, IMG_SIZE_IMG)
        img_array_multi = preprocess_image(img_bytes, IMG_SIZE_MULTI)

        age = float(request.form.get('age', 40))
        sex = float(request.form.get('sex', 0.5))
        smoking = float(request.form.get('smoking', 0.0))
        chewing = float(request.form.get('chewing', 0.0))
        arecanut = float(request.form.get('arecanut', 0.0))
        alcohol = float(request.form.get('alcohol', 0.0))

        age_norm = min(max((age - 10) / 80, 0), 1)
        meta = np.array([[age_norm, sex, smoking, chewing, arecanut, alcohol]], dtype=np.float32)

        img_mean, img_std = mc_predict_image(img_array)
        multi_mean, multi_std = mc_predict_multi(img_array_multi, meta)

        img_cls = get_img_class(img_mean)
        img_name = IMG_CLASS_NAMES[img_cls]
        img_conf = float(img_mean[img_cls]) * 100
        img_unc = float(img_std[img_cls]) * 100

        multi_cls = get_multi_class(multi_mean)
        multi_name = MULTI_CLASS_NAMES[multi_cls]
        multi_conf = float(multi_mean[multi_cls]) * 100
        multi_unc = float(multi_std[multi_cls]) * 100

        if CLASS_INFO[img_name]['risk_order'] >= CLASS_INFO[multi_name]['risk_order']:
            final_name, final_conf, final_unc = img_name, img_conf, img_unc
        else:
            final_name, final_conf, final_unc = multi_name, multi_conf, multi_unc

        gradcam_b64 = get_gradcam(img_array)

        return jsonify({
            'image_only': {
                'class': img_name,
                'confidence': round(img_conf, 1),
                'uncertainty': round(img_unc, 1),
                'uncertainty_label': uncertainty_label(img_unc),
                'color': CLASS_INFO[img_name]['color'],
                'risk': CLASS_INFO[img_name]['risk'],
                'risk_key': CLASS_INFO[img_name]['risk_key'],
                'desc': CLASS_INFO[img_name]['desc'],
                'probs': {IMG_CLASS_NAMES[i]: round(float(img_mean[i]) * 100, 1) for i in range(4)}
            },
            'multimodal': {
                'class': final_name,
                'confidence': round(final_conf, 1),
                'uncertainty': round(final_unc, 1),
                'uncertainty_label': uncertainty_label(final_unc),
                'color': CLASS_INFO[final_name]['color'],
                'risk': CLASS_INFO[final_name]['risk'],
                'risk_key': CLASS_INFO[final_name]['risk_key'],
                'desc': CLASS_INFO[final_name]['desc'],
                'probs': {MULTI_CLASS_NAMES[i]: round(float(multi_mean[i]) * 100, 1) for i in range(4)}
            },
            'gradcam': gradcam_b64,
            'mc_runs': MC_RUNS
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_histo_ensemble', methods=['POST'])
def predict_histo_ensemble():
    try:
        if not histo_models:
            return jsonify({'error': 'No histopath models loaded'}), 500

        file = request.files['image']
        img_bytes = file.read()
        img_array, _ = preprocess_histo_pair(img_bytes)

        means, stds, votes = [], [], []
        for name, model in histo_models:
            m, s = mc_predict_binary(model, img_array, n_runs=20)
            means.append(m)
            stds.append(s)
            votes.append({
                'name': name,
                'oscc_prob': round(m * 100, 2),
                'uncertainty': round(s * 100, 2)
            })

        ens_mean = float(np.mean(means))
        ens_std = float(np.mean(stds))
        pred_class = 'OC' if ens_mean >= 0.35 else 'Normal'
        confidence = ens_mean * 100 if pred_class == 'OC' else (1 - ens_mean) * 100
        unc_pct = ens_std * 100

        return jsonify({
            'class': pred_class,
            'confidence': round(confidence, 2),
            'oscc_probability': round(ens_mean * 100, 2),
            'uncertainty': round(unc_pct, 2),
            'uncertainty_label': uncertainty_label(unc_pct),
            'model_votes': votes,
            'models_used': len(histo_models),
            'desc': 'Screening output only. Pathologist review is recommended.' if pred_class == 'OC' else 'Low-risk screening output. Pathologist review advised if clinical suspicion persists.'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/shap_explain', methods=['POST'])
def shap_explain():
    try:
        import shap
        data = request.json
        age = float(data.get('age', 40))
        sex = float(data.get('sex', 0.5))
        smoking = float(data.get('smoking', 0.0))
        chewing = float(data.get('chewing', 0.0))
        arecanut = float(data.get('arecanut', 0.0))
        alcohol = float(data.get('alcohol', 0.0))

        age_norm = min(max((age - 10) / 80, 0), 1)
        patient = np.array([[age_norm, sex, smoking, chewing, arecanut, alcohol]], dtype=np.float32)
        dummy_img = np.zeros((1, IMG_SIZE_MULTI, IMG_SIZE_MULTI, 3), dtype=np.float32)

        background = np.array([
            [0.3, 1, 0, 0, 0, 0],
            [0.4, 0, 0, 0, 0, 0],
            [0.5, 1, 1, 0, 0, 0],
            [0.6, 1, 0, 1, 1, 0],
            [0.7, 1, 1, 1, 1, 1],
            [0.4, 0, 0, 0, 1, 0],
            [0.5, 1, 0, 0, 1, 1],
            [0.3, 0, 0, 0, 0, 0],
        ], dtype=np.float32)

        def predict_meta(meta_batch):
            results = []
            for row in meta_batch:
                meta = row.reshape(1, -1).astype(np.float32)
                pred = multi_model({'image_input': dummy_img, 'meta_input': meta}, training=False).numpy()[0]
                results.append(pred)
            return np.array(results)

        explainer = shap.KernelExplainer(predict_meta, background)
        shap_values = explainer.shap_values(patient, nsamples=50)
        pred = predict_meta(patient)[0]
        top_cls = int(np.argmax(pred))
        sv = [float(v) for v in shap_values[top_cls][0]]

        return jsonify({
            'shap_values': sv,
            'feature_names': ['Age', 'Sex', 'Smoking', 'Chewing', 'Areca Nut', 'Alcohol'],
            'predicted_class': MULTI_CLASS_NAMES[top_cls],
            'probabilities': [float(v) for v in pred]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/save_scan', methods=['POST'])
def save_scan():
    try:
        data = request.json
        conn = database.get_db()
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO patients (patient_id, name, age, sex, phone, address)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(patient_id) DO UPDATE SET
                name=excluded.name, age=excluded.age, sex=excluded.sex,
                phone=excluded.phone, address=excluded.address
        ''', (
            data['patient_id'], data.get('name'), data.get('age'),
            data.get('sex'), data.get('phone'), data.get('address')
        ))

        cursor.execute('SELECT risk_key FROM scans WHERE patient_id=? ORDER BY created_at DESC LIMIT 1', (data['patient_id'],))
        last = cursor.fetchone()
        risk_increased = False
        if last:
            prev_risk = RISK_ORDER.get(last['risk_key'], 0)
            curr_risk = RISK_ORDER.get(data['multimodal']['risk_key'], 0)
            risk_increased = curr_risk > prev_risk

        cursor.execute('''
            INSERT INTO scans (
                patient_id, scan_date, doctor, department, clinical_notes,
                smoking, chewing, arecanut, alcohol,
                img_class, img_confidence, img_uncertainty, img_uncertainty_label,
                multi_class, multi_confidence, multi_uncertainty, multi_uncertainty_label,
                risk_key, gradcam
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ''', (
            data['patient_id'], data.get('scan_date'), data.get('doctor'),
            data.get('department'), data.get('clinical_notes'),
            int(data.get('smoking', 0)), int(data.get('chewing', 0)),
            int(data.get('arecanut', 0)), int(data.get('alcohol', 0)),
            data['image_only']['class'], data['image_only']['confidence'],
            data['image_only']['uncertainty'], data['image_only']['uncertainty_label'],
            data['multimodal']['class'], data['multimodal']['confidence'],
            data['multimodal']['uncertainty'], data['multimodal']['uncertainty_label'],
            data['multimodal']['risk_key'], data.get('gradcam')
        ))

        conn.commit()
        conn.close()
        return jsonify({'success': True, 'risk_increased': risk_increased})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/patient_history/<patient_id>', methods=['GET'])
@app.route('/patient_history/<patient_id>', methods=['GET'])
def patient_history(patient_id):
    try:
        conn = database.get_db()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM patients WHERE patient_id=?', (patient_id,))
        patient = cursor.fetchone()
        cursor.execute('SELECT * FROM scans WHERE patient_id=? ORDER BY created_at ASC', (patient_id,))
        scans = cursor.fetchall()
        conn.close()

        if not patient:
            return jsonify({'error': 'Patient not found'}), 404

        scans_list = []
        for i, s in enumerate(scans):
            s_dict = dict(s)
            if i > 0:
                prev_risk = RISK_ORDER.get(scans[i - 1]['risk_key'], 0)
                curr_risk = RISK_ORDER.get(s['risk_key'], 0)
                s_dict['risk_increased'] = curr_risk > prev_risk
                s_dict['risk_decreased'] = curr_risk < prev_risk
            else:
                s_dict['risk_increased'] = False
                s_dict['risk_decreased'] = False
            scans_list.append(s_dict)

        return jsonify({'patient': dict(patient), 'scans': scans_list, 'total_scans': len(scans_list)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/patients', methods=['GET'])
def list_patients():
    try:
        conn = database.get_db()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT p.*, COUNT(s.id) as scan_count, MAX(s.created_at) as last_scan,
                   (SELECT risk_key FROM scans WHERE patient_id=p.patient_id ORDER BY created_at DESC LIMIT 1) as latest_risk
            FROM patients p
            LEFT JOIN scans s ON s.patient_id = p.patient_id
            GROUP BY p.patient_id ORDER BY last_scan DESC
        ''')
        patients = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return jsonify({'patients': patients})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json()
    username = data.get('username', '').strip()
    password = data.get('password', '')
    doctors = load_doctors()
    hashed = hashlib.sha256(password.encode()).hexdigest()
    if username in doctors and doctors[username]['password'] == hashed:
        session['doctor_id'] = username
        session['doctor_name'] = doctors[username]['name']
        session['doctor_role'] = doctors[username]['role']
        return jsonify({'success': True, 'name': doctors[username]['name'], 'role': doctors[username]['role']})
    return jsonify({'success': False, 'error': 'Invalid username or password'}), 401


@app.route('/api/logout', methods=['POST'])
def api_logout():
    session.clear()
    return jsonify({'success': True})


if __name__ == '__main__':
    app.run(debug=False, port=5000)