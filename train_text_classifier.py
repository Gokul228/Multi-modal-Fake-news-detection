"""
Retrain the text classifier (saves model.pt for App.py).

CSV labels must be integers: 0 = fake, 1 = real (same as App.py run_text_prediction).

Examples:
  python train_text_classifier.py --csv data\\my_news.csv --text_col text --label_col label --epochs 4
  python train_text_classifier.py --csv data\\my_news.csv --weighted --epochs 4 --out model.pt
  # Match legacy Model.py (title only, max 30 tokens) — closest to original model.pt behavior:
  python train_text_classifier.py --from_tdata --tdata_text title --max_len 30 --epochs 3 --batch 16 --out model.pt
  # Full article (longer); set TEXT_MAX_LEN in .env to the same --max_len
  python train_text_classifier.py --from_tdata --tdata_text combined --max_len 128 --epochs 3 --out model.pt

Requires: torch, transformers, pandas, scikit-learn, accelerate
  pip install accelerate
"""
from __future__ import annotations

import argparse
import inspect
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    Trainer,
    TrainingArguments,
)


class RowsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        t = " ".join(str(self.texts[idx]).split())
        y = int(self.labels[idx])
        enc = self.tokenizer(
            t,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(y, dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    """Cross-entropy with per-class weights (helps imbalanced fake vs real counts)."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.get("logits")
        if self.class_weights is None:
            loss = outputs.loss
        else:
            w = self.class_weights.to(logits.device)
            loss = F.cross_entropy(logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def load_tdata_paired(project_root: str, text_mode: str, dedupe: bool) -> pd.DataFrame:
    """Merge TData/Fake.csv + TData/True.csv (label 0=fake, 1=real).

    text_mode:
      title    — headline only (same input style as legacy Model.py)
      body     — article body column only
      combined — title + body (much longer; inference must use the same style)
    """
    fake_path = os.path.join(project_root, "TData", "Fake.csv")
    true_path = os.path.join(project_root, "TData", "True.csv")
    for path in (fake_path, true_path):
        if not os.path.isfile(path):
            raise SystemExit("Missing %s (expected project TData/ folder)." % path)
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    needed = {"title", "text"}
    if not needed.issubset(fake_df.columns) or not needed.issubset(true_df.columns):
        raise SystemExit("TData CSVs need columns: title, text. Found fake=%s true=%s" % (
            list(fake_df.columns),
            list(true_df.columns),
        ))

    def row_to_text(row) -> str:
        title = " ".join(str(row["title"]).strip().split())
        body = " ".join(str(row["text"]).strip().split())
        if text_mode == "title":
            return title
        if text_mode == "body":
            return body
        if text_mode == "combined":
            return " ".join((title + " " + body).split())
        raise SystemExit("Invalid text_mode: %s" % text_mode)

    fake_df = fake_df.copy()
    true_df = true_df.copy()
    fake_df["text"] = fake_df.apply(row_to_text, axis=1)
    true_df["text"] = true_df.apply(row_to_text, axis=1)
    fake_df["label"] = 0
    true_df["label"] = 1
    out = pd.concat(
        [fake_df[["text", "label"]], true_df[["text", "label"]]],
        ignore_index=True,
    )
    out = out.dropna()
    if dedupe:
        n0 = len(out)
        out = out.drop_duplicates(subset=["text"], keep="first")
        print("Dedupe: %d -> %d rows" % (n0, len(out)))
    return out


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="CSV path with text and label columns")
    src.add_argument(
        "--from_tdata",
        action="store_true",
        help="Use bundled TData/Fake.csv and TData/True.csv (see --tdata_text; 0=fake, 1=real)",
    )
    p.add_argument(
        "--tdata_text",
        choices=("title", "body", "combined"),
        default="title",
        help="With --from_tdata: which fields to tokenize. Default 'title' matches legacy Model.py.",
    )
    p.add_argument(
        "--dedupe",
        action="store_true",
        help="Drop duplicate text rows (keep first). Off by default so more rows train like Model.py.",
    )
    p.add_argument("--text_col", default="text", help="Text column name (--csv only)")
    p.add_argument("--label_col", default="label", help="Label column: 0=fake, 1=real (--csv only)")
    p.add_argument("--out", default="model.pt", help="Output weights file")
    p.add_argument("--model_name", default="distilbert-base-uncased")
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--weighted",
        action="store_true",
        help="Use class-balanced loss weights (recommended if fake/real counts differ a lot)",
    )
    args = p.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    if args.from_tdata:
        df = load_tdata_paired(project_root, text_mode=args.tdata_text, dedupe=args.dedupe)
        text_col, label_col = "text", "label"
        print(
            "Loaded TData/Fake.csv + TData/True.csv from",
            project_root,
            "| tdata_text=%s dedupe=%s" % (args.tdata_text, args.dedupe),
        )
    else:
        df = pd.read_csv(args.csv)
        text_col, label_col = args.text_col, args.label_col
        if text_col not in df.columns or label_col not in df.columns:
            raise SystemExit("Missing columns. Found: %s" % list(df.columns))

    df = df[[text_col, label_col]].dropna()
    df[label_col] = df[label_col].astype(int)
    if not set(df[label_col].unique()).issubset({0, 1}):
        raise SystemExit("Labels must be only 0 and 1 (0=fake, 1=real).")

    vc = df[label_col].value_counts().sort_index()
    print("Label counts (0=fake, 1=real):\n", vc.to_string(), "\nTotal rows:", len(df))

    x_train, x_val, y_train, y_val = train_test_split(
        df[text_col].values,
        df[label_col].values,
        test_size=0.15,
        random_state=args.seed,
        stratify=df[label_col].values,
    )

    # Same tokenizer class/settings as App.py (do_lower_case=True).
    tokenizer = DistilBertTokenizer.from_pretrained(args.model_name, do_lower_case=True)
    model = DistilBertForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    train_ds = RowsDataset(x_train, y_train, tokenizer, args.max_len)
    val_ds = RowsDataset(x_val, y_val, tokenizer, args.max_len)

    def compute_metrics(eval_pred):
        logits = eval_pred.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        labels = eval_pred.label_ids
        pred = np.argmax(logits, axis=1)
        return {"accuracy": accuracy_score(labels, pred)}

    out_dir = "_train_ckpt"
    os.makedirs(out_dir, exist_ok=True)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_kw = (
        {"eval_strategy": "epoch"}
        if "eval_strategy" in ta_params
        else {"evaluation_strategy": "epoch"}
    )

    targs = TrainingArguments(
        output_dir=out_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        save_strategy="no",
        logging_steps=50,
        load_best_model_at_end=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        **eval_kw,
    )

    class_weights = None
    trainer_cls = Trainer
    trainer_kw: dict = {}
    if args.weighted:
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
        class_weights = torch.tensor(cw, dtype=torch.float32)
        print("Class weights (0, 1):", class_weights.tolist())
        trainer_cls = WeightedTrainer
        trainer_kw["class_weights"] = class_weights

    trainer = trainer_cls(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        **trainer_kw,
    )

    trainer.train()
    print("Eval:", trainer.evaluate())

    torch.save(model.state_dict(), args.out)
    print("Saved:", os.path.abspath(args.out))
    print("Set TEXT_MAX_LEN in .env to %s to match training." % args.max_len)
    if args.from_tdata and args.tdata_text == "title" and args.max_len <= 64:
        print(
            "You trained on headlines only (legacy style). "
            "Long pasted articles are still truncated to TEXT_MAX_LEN tokens — "
            "usually the first sentence dominates the prediction."
        )


if __name__ == "__main__":
    main()
