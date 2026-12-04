"""Print the scores for one text and three labels from the public Hub weights.

This is the snippet from the model card ("How to use"), kept as a file so the example has one testable source:

    pip install "transformers>=5.20.2" "gliclass==0.1.21"
    python scripts/demo.py

Needs no repo install, no dataset and no GPU (CPU works; it is slower). First run downloads ~615 MB of fp32 weights.
`add_prefix_space=False`, `max_length=8192` and `max_classes=256` are what v0.1 was trained with; the `gliclass`
pipeline defaults (1,024 tokens, 25 labels) are lower.
"""
import torch
from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from transformers import AutoTokenizer

REPO = "Srimon12/ultragliclass-v0.1"

model = GLiClassModel.from_pretrained(REPO)
tokenizer = AutoTokenizer.from_pretrained(REPO, add_prefix_space=False)  # trained without a prefix space

pipe = ZeroShotClassificationPipeline(
    model, tokenizer,
    classification_type="multi-label",   # or "single-label"
    device="cuda:0" if torch.cuda.is_available() else "cpu",
    max_length=8192,                     # trained length; gliclass defaults to 1,024
    max_classes=256,                     # trained label count; gliclass defaults to 25
)

text = "The invoice total does not match the purchase order and the vendor is not on the approved list."
labels = ["approve", "reject", "escalate to finance"]
print(pipe(text, labels, threshold=0.5)[0])
