import argparse
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace


BASE_MODEL = "microsoft/deberta-v3-xsmall"
ID_TO_LABEL = {0: "ham", 1: "spam"}
MAX_LENGTH = 128


def read_sms(path):
    texts, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not reader.fieldnames or not {"text", "label"} <= set(reader.fieldnames):
            raise ValueError(f"{path.name} harus punya kolom text dan label.")
        for row in reader:
            text, label = row["text"], row["label"]
            if None in row or not text or not text.strip() or label not in {"0", "1"}:
                raise ValueError(f"SMS atau label tidak valid di {path.name}, baris {reader.line_num}.")
            texts.append(text)
            labels.append(int(label))
    if not texts:
        raise ValueError(f"{path.name} tidak berisi SMS.")
    return {"text": texts, "label": labels}


def encode_split(rows, tokenizer):
    from datasets import Dataset

    return Dataset.from_dict(rows).map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH),
        batched=True,
        remove_columns=["text"],
    )


def spam_metrics(result):
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, _ = precision_recall_fscore_support(
        result.label_ids,
        result.predictions.argmax(axis=-1),
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    return {"precision_spam": float(precision), "recall_spam": float(recall), "f1_spam": float(f1)}


def train(args):
    train_rows = read_sms(args.data_dir / "train.csv")
    val_rows = read_sms(args.data_dir / "val.csv")
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(ID_TO_LABEL),
        id2label=ID_TO_LABEL,
        label2id={label: index for index, label in ID_TO_LABEL.items()},
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.run_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            bf16=args.bf16,
            group_by_length=True,
            logging_steps=100,
            disable_tqdm=True,
            learning_rate=2e-5,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="f1_spam",
            greater_is_better=True,
            report_to="none",
            seed=42,
        ),
        train_dataset=encode_split(train_rows, tokenizer),
        eval_dataset=encode_split(val_rows, tokenizer),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if args.bf16 else None),
        compute_metrics=spam_metrics,
    )
    trainer.train()
    trainer.save_model(str(args.model_dir))
    trainer.save_state()


def evaluate(args):
    test_rows = read_sms(args.data_dir / "test.csv")
    if not (args.model_dir / "config.json").is_file():
        raise ValueError(f"Model belum tersedia di {args.model_dir}. Jalankan train dulu.")
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, use_fast=False, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.run_dir / "eval"),
            per_device_eval_batch_size=args.batch_size,
            bf16=args.bf16,
            disable_tqdm=True,
            report_to="none",
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if args.bf16 else None),
        compute_metrics=spam_metrics,
    )
    result = trainer.predict(encode_split(test_rows, tokenizer), metric_key_prefix="test")
    predictions = result.predictions.argmax(axis=-1)
    labels = result.label_ids
    lower_style = [
        text == text.lower() and not re.search(r"[.,!?']", text)
        for text in test_rows["text"]
    ]
    report = {}
    for group, indices in {
        "overall": slice(None),
        "lowercase_without_selected_punctuation": lower_style,
        "other": [not has_style for has_style in lower_style],
    }.items():
        group_predictions = predictions[indices]
        group_labels = labels[indices]
        if not len(group_labels):
            continue
        scores = spam_metrics(
            SimpleNamespace(label_ids=group_labels, predictions=result.predictions[indices])
        )
        report[group] = {
            **scores,
            "samples": len(group_labels),
            "true_positives": int(((group_labels == 1) & (group_predictions == 1)).sum()),
            "false_positives": int(((group_labels == 0) & (group_predictions == 1)).sum()),
            "false_negatives": int(((group_labels == 1) & (group_predictions == 0)).sum()),
            "true_negatives": int(((group_labels == 0) & (group_predictions == 0)).sum()),
        }
    report_json = json.dumps(report, indent=2)
    if args.metrics_file:
        args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_file.write_text(report_json + "\n", encoding="utf-8")
    print(report_json)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune DeBERTa-v3-xsmall untuk klasifikasi SMS.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("train", "Training dengan train.csv dan memilih checkpoint dengan val.csv."),
        ("evaluate", "Mengukur performa model tersimpan pada test.csv."),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data-dir", type=Path, default=Path("data"))
        command.add_argument("--model-dir", type=Path, default=Path("models/sms-spam"))
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--run-dir", type=Path, default=Path("runs"))
        command.add_argument("--bf16", action="store_true")
    commands.choices["train"].add_argument("--epochs", type=int, default=3)
    commands.choices["train"].add_argument("--base-model", default=BASE_MODEL)
    commands.choices["train"].add_argument("--gradient-accumulation-steps", type=int, default=1)
    commands.choices["evaluate"].add_argument("--metrics-file", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or getattr(args, "epochs", 1) < 1:
        parser.error("--batch-size dan --epochs harus lebih besar dari 0.")
    if getattr(args, "gradient_accumulation_steps", 1) < 1:
        parser.error("--gradient-accumulation-steps harus lebih besar dari 0.")
    try:
        {"train": train, "evaluate": evaluate}[args.command](args)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
