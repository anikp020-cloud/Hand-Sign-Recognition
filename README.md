# Real-Time Hand Sign Recognition

Recognizes eight hand signs from a webcam in real time. MediaPipe Hands extracts 21 hand
landmarks, which are converted into a 63-dimensional geometric feature vector and classified
with scikit-learn models.

**Signs:** A, B, HELLO, YES, PLEASE, THANKYOU, GOODBYE, NONE

## How it works
1. **Landmarks:** MediaPipe Hands gives 21 (x, y, z) points per hand.
2. **Features:** wrist-centering, mirroring of left hands, and palm-size normalization, giving 63 values.
3. **Classifier:** SVM (RBF) in a `StandardScaler` pipeline; other models are compared in the notebooks.
4. **Real time:** a small threshold (`models/threshold.txt`) and a short sliding window smooth the predictions.

## Results
Dataset: 510 self-collected samples, 8 classes, stratified 70/30 split (153 test samples).

| Model | Test accuracy |
|---|---|
| SVM (RBF) | 99.3% |
| Logistic Regression | 98.7% |
| Random Forest | 98.7% |
| Gradient Boosting | 98.0% |
| Deep MLP (Keras) | 98.0% |
| Decision Tree | 97.4% |
| KNN (k=7) | 94.8% |

The dataset is small and collected by one person in one setting, so these numbers
show the approach works but are not a measure of generalization to new users.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (use source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

## Usage
```bash
python collect_v2.py   # record samples for each sign into data/*.csv
python train_v2.py     # train and save models/sign_svm.joblib
python infer_v2.py     # webcam inference
python app.py          # PyQt5 desktop GUI
```
Notebooks (`Main.ipynb`, `Hand_Sign_Recognition_*.ipynb`) contain the model comparison and plots in `results/`.

## Files
```
collect_v2.py / train_v2.py / infer_v2.py   data collection, training, inference
app.py                                       PyQt5 GUI
data/                                        landmark features (CSV, no images)
models/                                      trained SVM, labels, threshold
results/                                     confusion matrices and class distribution
```

## Author
Anik Paul, Punjabi University, Patiala. Built during a summer internship at the RAMAN Lab, MNIT Jaipur.
