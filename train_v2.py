# train_v2.py
import glob, os, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_DIR = "data"
files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
if not files:
    raise SystemExit("No CSVs in data/. Run collect_v2.py first and save samples.")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).dropna()
if "label" not in df.columns:
    raise SystemExit("CSVs must have a 'label' column.")

X = df.drop(columns=["label"]).values
y = df["label"].astype(str).values

le = LabelEncoder(); y_enc = le.fit_transform(y)

Xtr, Xte, ytr, yte = train_test_split(X, y_enc, test_size=0.3, random_state=42, stratify=y_enc)

clf = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, class_weight="balanced", random_state=42)
)
clf.fit(Xtr, ytr)

pred = clf.predict(Xte)
acc = accuracy_score(yte, pred)
print(f"Accuracy: {acc:.3f}")
print(classification_report(yte, pred, target_names=le.classes_))
print("Confusion matrix:\n", confusion_matrix(yte, pred))

os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/sign_svm.joblib")
joblib.dump(le,  "models/labels.joblib")
print("Saved: models/sign_svm.joblib, models/labels.joblib")
