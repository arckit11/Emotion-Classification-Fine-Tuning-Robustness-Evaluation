"""
Export a trained model to ONNX for the browser demo and check that the
exported files still perform like the PyTorch model on the test set.

Needs: pip install onnx onnxruntime
Usage: python export_onnx.py outputs/experiments/full_trunc_mix outputs/release
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch
from onnxruntime import InferenceSession
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from experiments import load_data, score


class Logits(torch.nn.Module):
    """Expose only the logits, which is what transformers.js expects."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(source, release):
    model = AutoModelForSequenceClassification.from_pretrained(source, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(source)
    model.save_pretrained(release)
    tokenizer.save_pretrained(release)

    onnx_dir = os.path.join(release, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    full = os.path.join(onnx_dir, "model.onnx")
    example = tokenizer(["a short example", "a second, somewhat longer example"], padding=True, return_tensors="pt")
    torch.onnx.export(
        Logits(model), (example["input_ids"], example["attention_mask"]), full,
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "tokens"},
                      "attention_mask": {0: "batch", 1: "tokens"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    quantize_dynamic(full, os.path.join(onnx_dir, "model_quantized.onnx"),
                     per_channel=True, weight_type=QuantType.QInt8)


def evaluate(release):
    """Score each ONNX file on every test condition, one text at a time as in the demo."""
    tokenizer = AutoTokenizer.from_pretrained(release)
    _, _, _, test, labels = load_data()
    report = {}
    for name in ["model.onnx", "model_quantized.onnx"]:
        path = os.path.join(release, "onnx", name)
        session = InferenceSession(path, providers=["CPUExecutionProvider"])
        report[name] = {"megabytes": round(os.path.getsize(path) / 1e6, 1), "test": {}}
        for condition, texts in test.items():
            preds = []
            for text in texts:
                enc = tokenizer(text, truncation=True, max_length=config.MAX_LENGTH, return_tensors="np")
                logits = session.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                                            "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
                preds.append(int(logits.argmax()))
            report[name]["test"][condition] = score(labels, preds)
        clean, cut = report[name]["test"]["clean"], report[name]["test"]["truncation"]
        print(f"{name}: {report[name]['megabytes']} MB, clean {clean['accuracy']:.4f}, "
              f"truncation {cut['accuracy']:.4f}", flush=True)
    with open(os.path.join(config.REPORTS_DIR, "onnx_parity.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="directory of the trained PyTorch model")
    parser.add_argument("release", help="directory to write the files to publish")
    args = parser.parse_args()
    shutil.rmtree(os.path.join(args.release, "onnx"), ignore_errors=True)
    export(args.source, args.release)
    evaluate(args.release)
