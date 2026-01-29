from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors
from transformers import RobertaTokenizerFast
import os
import json

output_dir = "codebert-tokenizer"
os.makedirs(output_dir, exist_ok=True)

tokenizer = RobertaTokenizerFast.from_pretrained("microsoft/codebert-base")
tokenizer.save_pretrained(output_dir)

# 1️⃣ Crea tokenizer BPE dai file reali
tokenizer = Tokenizer(
    models.BPE()
)
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
tokenizer.decoder = decoders.ByteLevel()

# 2️⃣ Aggiungi token speciali necessari per Roberta/CodeBERT
tokenizer.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>", "<mask>"])

# 3️⃣ Imposta RobertaProcessing
tokenizer.post_processor = processors.RobertaProcessing(
    cls=("<s>", tokenizer.token_to_id("<s>")),
    sep=("</s>", tokenizer.token_to_id("</s>"))
)

# 4️⃣ Salva tokenizer.json pronto per DJL
tokenizer.save(os.path.join(output_dir, "tokenizer.json"))

print("✅ Tutti i file salvati in", output_dir)
