import argparse
import csv
import json
import re
import sys
from dataclasses import asdict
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
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    predictions = result.predictions.argmax(axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        result.label_ids,
        predictions,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(result.label_ids, predictions)),
        "precision_spam": float(precision),
        "recall_spam": float(recall),
        "f1_spam": float(f1),
        "f1_macro": float(f1_score(result.label_ids, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(result.label_ids, predictions, labels=[0, 1], average="weighted", zero_division=0)),
    }


def print_table(headers, rows):
    formatted = [headers, *[
        ["-" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        for row in rows
    ]]
    widths = [max(map(len, column)) for column in zip(*formatted)]
    for row in formatted:
        print("  ".join(cell.rjust(width) for cell, width in zip(row, widths)), file=sys.stderr)


def print_training_report(state, validation_labels, report_dir):
    from matplotlib.figure import Figure

    history = state["log_history"]
    evaluations = [row for row in history if "eval_loss" in row]
    if not evaluations:
        return
    runtime = next((row["train_runtime"] for row in reversed(history) if "train_runtime" in row), None)
    best = next((row for row in evaluations if row["step"] == state.get("best_global_step")), None)
    if runtime is not None:
        print(f"Durasi training {runtime / 60:.2f} menit", file=sys.stderr)
    if best is not None:
        print(f"Best epoch {best['epoch']:g}", file=sys.stderr)
        print(f"F1 spam checkpoint terbaik {best['eval_f1_spam']:.4f}", file=sys.stderr)

    # Trainer logs mean loss over intervals of optimizer steps.
    loss_intervals = []
    previous_step = 0
    for row in history:
        if "loss" in row:
            loss_intervals.append((previous_step, row["step"], row["loss"]))
            previous_step = row["step"]

    rows = []
    previous_eval_step = 0
    for row in evaluations:
        weighted_loss = 0
        logged_steps = 0
        for start, end, loss in loss_intervals:
            overlap = max(0, min(end, row["step"]) - max(start, previous_eval_step))
            weighted_loss += overlap * loss
            logged_steps += overlap
        previous_eval_step = row["step"]

        accuracy = row.get("eval_accuracy")
        # Logs from earlier runs have full-precision spam precision/recall.
        if accuracy is None and validation_labels and row.get("eval_precision_spam", 0) > 0:
            positives = sum(validation_labels)
            tp = round(positives * row["eval_recall_spam"])
            fp = round(tp * (1 / row["eval_precision_spam"] - 1))
            accuracy = (len(validation_labels) - positives - fp + tp) / len(validation_labels)
        rows.append((
            row["epoch"], weighted_loss / logged_steps if logged_steps else None,
            row["eval_loss"], accuracy, row.get("eval_f1_spam"),
        ))

    print_table(["epoch", "train_loss_log", "eval_loss", "eval_accuracy", "eval_f1_spam"], rows)
    figure = Figure(figsize=(11, 4), layout="constrained")
    loss_plot, score_plot = figure.subplots(1, 2)
    epochs, train_loss, val_loss, accuracy, f1_spam = zip(*rows)
    loss_plot.plot(epochs, train_loss, marker="o", label="Training (dari log)")
    loss_plot.plot(epochs, val_loss, marker="o", label="Validation")
    loss_plot.set(title="Training dan validation loss", ylabel="Loss")
    if any(value is not None for value in accuracy):
        score_plot.plot(epochs, accuracy, marker="o", label="Accuracy")
    score_plot.plot(epochs, f1_spam, marker="o", label="F1 spam")
    score_plot.set(title="Metrik validation", ylabel="Skor")
    for axis in (loss_plot, score_plot):
        axis.set(xlabel="Epoch", xticks=epochs)
        axis.grid(alpha=0.25)
        axis.legend()
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_path = report_dir / "training_history.png"
    figure.savefig(plot_path, dpi=150)
    print(f"Grafik training disimpan di {plot_path}", file=sys.stderr)


def train(args):
    train_rows = read_sms(args.data_dir / "train.csv")
    val_rows = read_sms(args.data_dir / "val.csv")
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    class LogLossAtEpochEnd(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_log = True
            return control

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
        callbacks=[LogLossAtEpochEnd()],
    )
    trainer.train()
    trainer.save_model(str(args.model_dir))
    trainer.save_state()
    print_training_report(asdict(trainer.state), val_rows["label"], args.run_dir / "reports")


def evaluate(args):
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report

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
    report_dir = args.run_dir / "reports"
    validation_path = args.data_dir / "val.csv"
    validation_rows = read_sms(validation_path) if validation_path.is_file() else None
    state_path = args.run_dir / "checkpoints" / "trainer_state.json"
    if state_path.is_file():
        print_training_report(
            json.loads(state_path.read_text(encoding="utf-8")),
            validation_rows["label"] if validation_rows else None,
            report_dir,
        )
    validation = (
        trainer.predict(encode_split(validation_rows, tokenizer), metric_key_prefix="validation")
        if validation_rows else None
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

    metric_names = ["loss", "accuracy", "precision_spam", "recall_spam", "f1_spam", "f1_macro", "f1_weighted"]
    evaluations = [("Validation", "validation", validation)] if validation is not None else []
    evaluations.append(("Test", "test", result))
    print(file=sys.stderr)
    print_table(["Split", *metric_names], [
        [split, *(evaluation.metrics[f"{prefix}_{name}"] for name in metric_names)]
        for split, prefix, evaluation in evaluations
    ])
    label_names = ["Ham", "Spam"]
    print("\nClassification report pada test set", file=sys.stderr)
    print(classification_report(
        labels, predictions, labels=[0, 1], target_names=label_names, digits=4, zero_division=0,
    ), file=sys.stderr)
    print(f"False positive (Ham → Spam) {report['overall']['false_positives']}", file=sys.stderr)
    print(f"False negative (Spam → Ham) {report['overall']['false_negatives']}", file=sys.stderr)
    figure = Figure(figsize=(6, 5), layout="constrained")
    axis = figure.subplots()
    ConfusionMatrixDisplay.from_predictions(
        labels, predictions, labels=[0, 1], display_labels=label_names,
        ax=axis, cmap="Blues", colorbar=False,
    )
    axis.set(title="Confusion matrix pada test set", xlabel="Prediksi", ylabel="Label asli")
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_path = report_dir / "confusion_matrix.png"
    figure.savefig(plot_path, dpi=150)
    print(f"Grafik confusion matrix disimpan di {plot_path}", file=sys.stderr)

    report["overall"]["loss"] = float(result.metrics["test_loss"])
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
