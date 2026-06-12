# Oral Cancer AI Project Report

## 1. Project Overview
This project is a multimodal oral cancer screening and diagnostic support system built with Python, TensorFlow, and Flask. It combines clinical lesion image classification, multimodal image + metadata prediction, histopathology ensemble classification, uncertainty estimation, and patient history tracking into a single application.

## 2. Key Objectives
- Build image-based screening models for oral cancer and related conditions.
- Incorporate metadata (age, sex, smoking, chewing, arecanut, alcohol) into a multimodal predictor.
- Add histopathology ensemble prediction for OSCC detection.
- Provide explainability through Grad-CAM overlays and SHAP metadata explanations.
- Maintain patient history and scan records via SQLite.
- Expose the system through a lightweight Flask web API and HTML frontend.

## 3. Repository Structure
- `app.py` - Main Flask application serving routes for prediction, histories, reminders, and authentication.
- `database.py` - SQLite connection and initialization logic for patient and scan data.
- `prepare_dataset.py` - Dataset preparation and train/validation/test split script for histopathology images.
- `train_histopath.py` - Histopathology model training script using ResNet50 and DenseNet121 backbones.
- `retrain.py`, `retrain2.py`, `train_generated_models.py`, `train_scratch.py` - Additional training workflows and experiment scripts.
- `data/` - Contains cleaned metadata, split datasets, augmented folders, histopathology images, and other source data.
- `models/` - Stored trained models, including clinical and histopathology model weights.
- `notebooks/` - Jupyter notebooks for exploration, evaluation, dataset preparation, and explainability.
- `index.html`, `patient_history.html`, `reminders.html`, `habit_tracker.html`, `admin.html` - Frontend pages for the web app.

## 4. Data Pipeline
- Clinical dataset and metadata are prepared and stored under `data/`.
- Histopathology images are organized in subdirectories such as `histopath/Normal` and `histopath/OSCC`.
- `prepare_dataset.py` reads multiple source folders, de-duplicates images, balances classes, and splits data into `train`, `val`, and `test` subsets.
- The application uses preprocessed images at 224x224 for clinical and multimodal models, and 96x96 for histopathology predictions.

## 5. Models and Machine Learning Components
### Clinical Model
- `models/best_model.h5` - Core image classification model for clinical oral lesion screening.
- Class labels: `Normal`, `OC`, `OPMD`, `Variations`.
- Predictions are run with Monte Carlo dropout for uncertainty estimation.

### Multimodal Model
- `models/multimodal_model.h5` - Model that combines image input with patient metadata.
- Uses the same four-class label set and outputs a final multimodal risk prediction.
- Clinical and multimodal outputs are compared to choose the higher-risk result.

### Histopathology Ensemble
- `models/histo_custom_1.keras`, `models/histo_custom_2.keras`, `models/histo_custom_3.keras`, `models/histo_custom_4.keras`.
- Ensemble voting is used to aggregate binary OSCC detection predictions.
- Model outputs include class, confidence, uncertainty, and a descriptive screening recommendation.

### Explainability
- Grad-CAM is generated in `app.py` for the clinical image model to visualize important image regions.
- SHAP metadata explanations are available via the `/shap_explain` endpoint using the multimodal model.

## 6. Application Features
### Flask API Endpoints
- `/` - Serves the main frontend page.
- `/predict` - Accepts image and metadata to return clinical, multimodal, and Grad-CAM results.
- `/predict_histo_ensemble` - Accepts histopathology images and returns ensemble OSCC predictions.
- `/shap_explain` - Returns SHAP values for metadata-driven multimodal predictions.
- `/save_scan` - Saves patient scan reports to SQLite, including risk tracking and history.
- `/patient_history/<patient_id>` - Retrieves a patient's stored scans and risk trends.
- `/patients` - Lists patients and summary scan statistics.
- `/api/login` and `/api/logout` - Simple doctor authentication using `doctors.json`.

### Risk Scoring and Decision Logic
- Uses predefined risk categories: `Low`, `Low-Med`, `Medium`, `High`.
- Final multimodal risk is chosen based on the higher clinical or metadata-informed risk.
- Historical scan comparisons compute whether patient risk increased or decreased over time.

## 7. Notable Assets
- `patients.db` - SQLite database for patient records and scan histories.
- `test_gradcam.jpg` - Example Grad-CAM output / image artifact.
- `models/gradcam_model.h5` and generated histopathology models in `models/generated/`.
- `results/generated_architectures/` - Stored JSON architecture definitions for automated model generation.

## 8. Deployment Notes
- The web application is designed to run on Flask with CORS enabled.
- Models are loaded from the `models/` folder at startup.
- The app listens on port `5000` by default.
- The system relies on `tensorflow`, `opencv-python`, `flask`, `flask-cors`, `numpy`, `shap`, and SQLite.

## 9. Future Enhancements
- Add a dedicated `README.md` with setup and usage instructions.
- Add automated dataset versioning and validation checks.
- Expand the metadata model to include additional clinical factors.
- Improve frontend usability for doctor workflows and scan review.
- Add model evaluation metrics, benchmark reports, and a deployment-ready Docker setup.

## 10. Conclusion
This project implements an end-to-end oral cancer AI workflow that spans dataset preparation, model training, explainable predictions, and patient management. It combines clinical imaging, histopathology, metadata, and uncertainty estimation into a practical screening support application.
