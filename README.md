# Sentiment Classification with Fine-tuned DistilBERT

Fine-tuned DistilBERT on the SST-2 (Stanford Sentiment Treebank) dataset for
binary sentiment classification, compared against a classical ML baseline.

## Results

| Model                          | Accuracy | F1 Score |
|---------------------------------|----------|----------|
| TF-IDF + Logistic Regression    | 79.82%   | 0.8044   |
| Fine-tuned DistilBERT            | **90.37%** | **0.9041** |

Fine-tuning DistilBERT improved accuracy by **~10.5 percentage points** over
the classical baseline.

### Training details (final epoch)

| Metric              | Value   |
|---------------------|---------|
| Training Loss       | 0.0989  |
| Validation Loss      | 0.2478  |
| Epochs               | 3       |
| Validation Accuracy  | 0.9037  |
| Validation F1        | 0.9041  |

## Setup

```bash
pip install transformers datasets evaluate accelerate scikit-learn bertviz
```

## Usage

1. Train the baseline:
   ```bash
   python baseline.py
   ```

2. Fine-tune DistilBERT (GPU recommended — Google Colab free tier):
   ```bash
   python train.py
   ```

3. (Optional) Visualize attention patterns:
   ```bash
   jupyter notebook attention_viz.py
   ```

## Dataset

[SST-2](https://huggingface.co/datasets/glue) (part of the GLUE benchmark) —
~67K labeled movie review sentences, binary sentiment (positive/negative).
Loaded automatically via HuggingFace `datasets`.

## Approach

1. **Baseline**: TF-IDF vectorization (unigrams + bigrams, top 10K features)
   with Logistic Regression as a classical ML reference point.
2. **Fine-tuning**: `distilbert-base-uncased` fine-tuned for 3 epochs using
   the HuggingFace `Trainer` API with learning rate scheduling and
   best-checkpoint selection based on validation accuracy.
3. **Evaluation**: Accuracy and F1 score computed on the held-out SST-2
   validation set for both models.

## Project Structure

```
.
├── train.py            # Fine-tunes DistilBERT on SST-2
├── baseline.py          # TF-IDF + Logistic Regression baseline
├── attention_viz.py     # Attention visualization with BertViz
└── README.md
```

## Tech Stack

- **Framework**: PyTorch
- **Libraries**: HuggingFace Transformers, HuggingFace Datasets, scikit-learn
- **Hardware**: Trained on Google Colab (T4 GPU)
