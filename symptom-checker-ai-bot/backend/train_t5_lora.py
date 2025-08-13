import os
from datasets import load_dataset
from transformers import (
    T5ForConditionalGeneration, T5TokenizerFast, DataCollatorForSeq2Seq,
    Trainer, TrainingArguments
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_NAME = "t5-small"
DATA_FILE = "data/abdominal_pain_pairs.jsonl"
OUT_DIR = "models/t5-small-lora"

MAX_SRC = 256
MAX_TGT = 256

def tokenize_batch(example, tokenizer):
    model_in = tokenizer(example["input"], truncation=True, max_length=MAX_SRC)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(example["output"], truncation=True, max_length=MAX_TGT)
    model_in["labels"] = labels["input_ids"]
    return model_in

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)
    base = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16, lora_alpha=32, lora_dropout=0.1,
        target_modules=["q", "v"]
    )
    model = get_peft_model(base, lora_cfg)

    ds = load_dataset("json", data_files=DATA_FILE, split="train").shuffle(seed=42)
    ds = ds.map(lambda ex: tokenize_batch(ex, tokenizer), batched=True, remove_columns=["input","output"])

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=50,
        save_steps=500,
        save_total_limit=1,
        bf16=False, fp16=False,
        report_to=[],
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds, data_collator=collator, tokenizer=tokenizer
    )

    trainer.train()
    tokenizer.save_pretrained(OUT_DIR)
    model.save_pretrained(OUT_DIR)
    print("Saved LoRA adapters to", OUT_DIR)

if __name__ == "__main__":
    main()
