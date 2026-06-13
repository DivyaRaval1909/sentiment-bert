"""
Optional: Attention Visualization with BertViz
Run this after training to visualize what your fine-tuned model attends to.

Install: pip install bertviz transformers

Run in a Jupyter/Colab notebook (not plain script) since BertViz renders HTML.
"""

from transformers import AutoTokenizer, AutoModel
from bertviz import head_view

# Load YOUR fine-tuned model
MODEL_PATH = "./sentiment-distilbert"  # path from train.py output

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModel.from_pretrained(MODEL_PATH, output_attentions=True)

# Try a few example sentences
sentences = [
    "This movie was absolutely fantastic, I loved every minute of it!",
    "Waste of time, terrible acting and boring plot.",
    "It was okay, nothing special but not bad either.",
]

for sentence in sentences:
    inputs = tokenizer.encode(sentence, return_tensors="pt")
    outputs = model(inputs)
    attention = outputs.attentions  # tuple of attention weights per layer

    tokens = tokenizer.convert_ids_to_tokens(inputs[0])

    print(f"\nSentence: {sentence}")
    print(f"Tokens: {tokens}")

    # In a notebook, this renders an interactive visualization:
    # head_view(attention, tokens)

# -------------------------------
# For analyzing misclassifications:
# -------------------------------
"""
After running train.py, load the validation set, run predictions,
and find examples where predicted label != true label.
For each, run the attention visualization above and note patterns:
- Does the model focus on negation words (not, never)?
- Does it miss sarcasm or mixed sentiment?
- Are short sentences classified less accurately than long ones?

Write 2-3 sentences about what you observe — this becomes your
"failure mode analysis" for the resume bullet point.
"""
