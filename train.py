"""
Sentiment Classification with Fine-tuned DistilBERT on SST-2
Run on Google Colab (free GPU): Runtime > Change runtime type > GPU

Install dependencies first:
pip install transformers datasets evaluate accelerate scikit-learn
"""

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate

# -------------------------------
# 1. Load dataset
# -------------------------------
# SST-2: binary sentiment classification (0 = negative, 1 = positive)
dataset = load_dataset("glue", "sst2")
print(dataset)

# -------------------------------
# 2. Tokenize
# -------------------------------
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(examples):
    return tokenizer(examples["sentence"], truncation=True)

tokenized = dataset.map(tokenize_fn, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# -------------------------------
# 3. Load model
# -------------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2
)

# -------------------------------
# 4. Metrics
# -------------------------------
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=preds, references=labels)
    f1 = f1_metric.compute(predictions=preds, references=labels)
    return {"accuracy": acc["accuracy"], "f1": f1["f1"]}

# -------------------------------
# 5. Training setup
# -------------------------------
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_steps=50,
    report_to="none",  # change to "wandb" if you want experiment tracking
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# -------------------------------
# 6. Train
# -------------------------------
trainer.train()

# -------------------------------
# 7. Final evaluation
# -------------------------------
results = trainer.evaluate()
print("\n=== FINAL RESULTS ===")
print(f"Accuracy: {results['eval_accuracy']:.4f}")
print(f"F1 Score: {results['eval_f1']:.4f}")

# -------------------------------
# 8. Save model
# -------------------------------
trainer.save_model("./sentiment-distilbert")
tokenizer.save_pretrained("./sentiment-distilbert")
print("\nModel saved to ./sentiment-distilbert")
