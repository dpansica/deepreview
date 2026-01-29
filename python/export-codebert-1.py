#python3.11
#pip install torch>=2.1 transformers>=4.36 onnx>=1.15 onnxruntime>=1.16
#pip install onnxscript>=0.1.0


import torch
from transformers import RobertaModel, RobertaTokenizer

MODEL_NAME = "microsoft/codebert-base"
ONNX_PATH = "codebert-base.onnx"

# 1. Load tokenizer & model
tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
model = RobertaModel.from_pretrained(MODEL_NAME)
model.eval()

# 2. Dummy input (serve solo per tracing)
dummy_input = tokenizer(
    "public void testExample() { assertTrue(true); }",
    return_tensors="pt",
    padding="max_length",
    truncation=True,
    max_length=128,
)

input_ids = dummy_input["input_ids"]
attention_mask = dummy_input["attention_mask"]

# 3. Export ONNX
torch.onnx.export(
    model,
    (input_ids, attention_mask),
    ONNX_PATH,
    input_names=["input_ids", "attention_mask"],
    output_names=["last_hidden_state"],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
    },
    opset_version=17,
    do_constant_folding=True,
)

print(f"✅ CodeBERT esportato correttamente in {ONNX_PATH}")