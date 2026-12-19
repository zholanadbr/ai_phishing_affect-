from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

WORDS = ["urgent", "verify", "suspended", "pin", "credentials", "overdue", "reset"]

root = Path(__file__).resolve().parent.parent
out = root / "results"
out.mkdir(exist_ok=True)

df = pd.read_csv(root / "data" / "sample_emails.csv")
y = df["label"]

pred_base = [1 if any(w in t.lower() for w in WORDS) else 0 for t in df["text"]]
X = TfidfVectorizer().fit_transform(df["text"])
pred_ai = LogisticRegression().fit(X, y).predict(X)

rows = []
for name, p in [("Baseline", pred_base), ("AI (LogReg)", pred_ai)]:
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    rows.append({
        "model": name,
        "precision": precision_score(y, p, zero_division=0),
        "recall": recall_score(y, p, zero_division=0),
        "f1": f1_score(y, p, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
    })

res = pd.DataFrame(rows)
res.to_csv(out / "metrics.csv", index=False)
print(res.to_string(index=False))

res.set_index("model").plot(kind="bar", figsize=(6, 4), rot=0)
plt.tight_layout()
plt.savefig(out / "metrics_comparison.png", dpi=150)
