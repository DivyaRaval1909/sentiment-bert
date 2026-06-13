"""
Baseline: TF-IDF + Logistic Regression on SST-2
Run this to get a classical ML baseline to compare against your BERT results.

Install: pip install datasets scikit-learn
"""

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Load same dataset as the BERT script
dataset = load_dataset("glue", "sst2")

train_texts = dataset["train"]["sentence"]
train_labels = dataset["train"]["label"]
val_texts = dataset["validation"]["sentence"]
val_labels = dataset["validation"]["label"]

# TF-IDF features
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(train_texts)
X_val = vectorizer.transform(val_texts)

# Logistic Regression
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, train_labels)

# Evaluate
preds = clf.predict(X_val)
acc = accuracy_score(val_labels, preds)
f1 = f1_score(val_labels, preds)

print("\n=== BASELINE RESULTS (TF-IDF + Logistic Regression) ===")
print(f"Accuracy: {acc:.4f}")
print(f"F1 Score: {f1:.4f}")
print("\nCompare these numbers against your DistilBERT results from train.py")
