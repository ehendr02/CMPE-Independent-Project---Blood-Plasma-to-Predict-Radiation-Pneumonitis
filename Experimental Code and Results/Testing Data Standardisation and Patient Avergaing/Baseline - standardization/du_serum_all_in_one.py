"""One-file Du serum CNN experiment: train, validate, save diagnostics, optionally test.

INPUT: patient_split.npz and heldout_test.npz from DATA_FOLDER below.
OUTPUT: unique run directory under the SAME FOLDER AS THIS PY FILE / runs /.

IMPORTANT:
- Uses arrays from NPZ unchanged: any standardization already applied when preparing
  the NPZ files remains applied. This script DOES NOT standardize or unstandardize.
- For unbiased final test results, use RUN_HELDOUT_TEST=False while tuning. Change
  to True once for final evaluation of a chosen model. True is provided here to
  support the requested one-click training + testing workflow.
- Requires numpy, torch, matplotlib (plots); no dependency on original .py files.
"""
from __future__ import annotations

import csv
import json
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# =========================== EDIT SETTINGS HERE ============================
DATA_FOLDER = Path(r"C:\Users\ehendr02\Desktop\CMPE 401\Self Defined Raman Project\code\CNN designed for serum\du_serum_cnn_experiment")
TRAIN_FILE = DATA_FOLDER / "patient_split.npz"
TEST_FILE = DATA_FOLDER / "heldout_test.npz"

RUN_NAME = "du_serum_standardized spectra"  # Used in the output folder name
EPOCHS = 70
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
KERNEL_SIZE = 5
POOL_SIZE = 2
SEED = 1
RUN_HELDOUT_TEST = False  # Set False while tuning; True for ONE final test
# ===========================================================================

HERE = Path(__file__).resolve().parent


def new_run_directory():
    root = HERE / "runs"
    root.mkdir(parents=True, exist_ok=True)
    label = "".join(c if c.isalnum() or c in "-_" else "_" for c in RUN_NAME).strip("_") or "run"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = root / f"{stamp}_{label}"
    i = 2
    while candidate.exists():
        candidate = root / f"{stamp}_{label}_{i}"
        i += 1
    candidate.mkdir()
    return candidate

class DuSerumCNN1D(nn.Module):
    """Four-block Conv1D-BN-ReLU CNN reconstructed from Du et al. Fig. 1."""

    FILTERS = (8, 16, 32, 48)  # Exact filter counts from the paper.

    def __init__(self, n_points: int = 882, n_classes: int = 2,
                 kernel_size: int = 5, pool_size: int = 2):
        super().__init__()
        if n_points < 2 or n_classes < 2:
            raise ValueError("n_points >= 2 and n_classes >= 2 are required")
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be a positive odd number to preserve length")
        if pool_size < 1 or pool_size > n_points:
            raise ValueError("pool_size must be between 1 and n_points")

        self.n_points = n_points
        self.n_classes = n_classes
        self.kernel_size = kernel_size
        self.pool_size = pool_size

        blocks = []
        in_ch = 1
        for n_filters in self.FILTERS:
            blocks.append(nn.Sequential(
                nn.Conv1d(in_ch, n_filters, kernel_size=kernel_size,
                          stride=1, padding=kernel_size // 2),
                nn.BatchNorm1d(n_filters),
                nn.ReLU(),
            ))
            in_ch = n_filters
        self.blocks = nn.Sequential(*blocks)

        # The paper specifies one max-pooling operation after the four blocks.
        # Exact pool size was not provided; 2 is an explicit assumption.
        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_size)
        pooled_length = (n_points - pool_size) // pool_size + 1
        self.classifier = nn.Linear(48 * pooled_length, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1:] != (1, self.n_points):
            raise ValueError(f"Input must have shape (N, {self.n_points}) or "
                             f"(N, 1, {self.n_points}), got {tuple(x.shape)}")
        x = self.blocks(x)
        x = self.pool(x)
        x = x.flatten(start_dim=1)
        # RAW LOGITS: torch.nn.CrossEntropyLoss includes log-softmax internally.
        # To obtain class probabilities use torch.softmax(logits, dim=1).
        return self.classifier(x)


def load_data(npz_path: Path):
    if not npz_path.exists():
        raise FileNotFoundError(
            f"No prepared data found at {npz_path}. "
            "Run prepare_raman_data.py first, saving patient_split.npz "
            "next to the Python scripts."
        )
    with np.load(npz_path, allow_pickle=False) as data:
        result = []
        for x_key, y_key in (("X_train", "y_train"), ("X_val", "y_val")):
            x = np.asarray(data[x_key], dtype=np.float32)
            y = np.asarray(data[y_key], dtype=np.int64)
            if x.ndim != 2 or y.shape != (x.shape[0],):
                raise ValueError(f"Unexpected shapes: {x_key}={x.shape}; {y_key}={y.shape}")
            if not np.isfinite(x).all():
                raise ValueError(f"{x_key} contains NaNs or inf values")
            if not np.all(np.isin(y, [0, 1])):
                raise ValueError(f"{y_key} must contain only 0 or 1")
            result.append((x, y))
    if result[0][0].shape[1] != result[1][0].shape[1]:
        raise ValueError("Train and validation spectra must have the same length")
    return result


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_right, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                loss.backward()
                optimizer.step()
            n = len(yb)
            count += n
            total_loss += loss.item() * n
            total_right += (logits.argmax(dim=1) == yb).sum().item()
    return total_loss / count, total_right / count


def make_plot(history, dest):
    # Figure and CSV are useful for comparing convergence to the ResNet.
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping learning_curves.png")
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="train")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="validation")
    axes[1].set(xlabel="Epoch", ylabel="Fraction correct", title="Accuracy", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(dest, dpi=170)
    plt.close(fig)


def train_model(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.check_only:
        model = DuSerumCNN1D(882, 2, args.kernel_size, args.pool_size)
        model.eval()
        with torch.no_grad():
            scores = model(torch.zeros(2, 1, 882))
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Du et al. four-block 1D CNN: {n_params:,} parameters")
        print("Forward pass:", tuple(scores.shape))
        print(model)
        return

    (x_train, y_train), (x_val, y_val) = load_data(args.data)
    model = DuSerumCNN1D(n_points=x_train.shape[1], n_classes=2,
                         kernel_size=args.kernel_size, pool_size=args.pool_size).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Du et al. 1D CNN adaptation | parameters={n_params:,} | device={device}")
    print(f"Spectra: train={len(y_train)} / validation={len(y_val)} | "
          f"classes train={np.bincount(y_train, minlength=2).tolist()} "
          f"val={np.bincount(y_val, minlength=2).tolist()}")
    print("NOTE: kernel size, pool size and optimizer are implementation assumptions.")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_train[:, None, :]),
                                            torch.from_numpy(y_train)),
                              batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val[:, None, :]),
                                          torch.from_numpy(y_val)),
                            batch_size=args.batch, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "du_serum_cnn_best.pt"
    best_loss = float("inf")
    history = []
    run_config = {
        "model": "Du et al. serum Raman CNN adaptation", "seed": args.seed,
        "epochs_requested": args.epochs, "batch_size": args.batch,
        "learning_rate": args.lr, "weight_decay": args.weight_decay,
        "kernel_size": args.kernel_size, "pool_size": args.pool_size,
        "n_points": model.n_points, "n_classes": model.n_classes,
        "n_parameters": n_params, "device": str(device),
        "data_file": str(args.data.resolve()),
        "n_train": len(y_train), "n_val": len(y_val),
        "train_class_counts": np.bincount(y_train, minlength=2).tolist(),
        "val_class_counts": np.bincount(y_val, minlength=2).tolist(),
        "labels": {"0": "Not RP2+", "1": "RP2+"},
    }
    (args.out_dir / "training_config.json").write_text(json.dumps(run_config, indent=2))

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device,
                                          optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
               "val_loss": val_loss, "val_accuracy": val_acc,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"train loss={train_loss:.4f}, acc={train_acc:.2%} | "
              f"val loss={val_loss:.4f}, acc={val_acc:.2%}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                "state_dict": model.state_dict(), "n_points": model.n_points,
                "n_classes": model.n_classes, "kernel_size": model.kernel_size,
                "pool_size": model.pool_size, "best_epoch": epoch,
                "best_val_loss": best_loss,
            }, checkpoint_path)

        # Save an updated history after every epoch, including interrupted runs.
        with (args.out_dir / "training_history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

    make_plot(history, args.out_dir / "learning_curves.png")
    best = min(history, key=lambda record: record["val_loss"])
    (args.out_dir / "training_summary.json").write_text(json.dumps({
        **run_config, "best_epoch": int(best["epoch"]),
        "best_validation_loss": float(best["val_loss"]),
        "best_validation_accuracy": float(best["val_accuracy"]),
        "final_epoch": int(history[-1]["epoch"]),
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_loss": float(history[-1]["val_loss"]),
    }, indent=2))

    # Validation predictions are computed using the BEST saved checkpoint.
    best_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_checkpoint["state_dict"])
    model.eval()
    prob_chunks = []
    with torch.no_grad():
        for xb, _ in val_loader:
            logits = model(xb.to(device))
            prob_chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(prob_chunks)
    pred = probs.argmax(axis=1)
    with (args.out_dir / "validation_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["spectrum_index", "true_label", "predicted_label", "P_Not_RP2_positive", "P_RP2_positive"])
        for i in range(len(y_val)):
            writer.writerow([i, int(y_val[i]), int(pred[i]), float(probs[i, 0]), float(probs[i, 1])])
    cm = np.array([[np.sum((y_val == i) & (pred == j)) for j in range(2)] for i in range(2)], dtype=int)
    np.savetxt(args.out_dir / "validation_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not RP2+", "RP2+"],
               yticklabels=["Not RP2+", "RP2+"], xlabel="Predicted", ylabel="Actual",
               title="Best-checkpoint validation confusion matrix")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center")
        fig.tight_layout()
        fig.savefig(args.out_dir / "validation_confusion_matrix.png", dpi=170)
        plt.close(fig)
    except ImportError:
        print("matplotlib unavailable: skipping validation confusion matrix plot")

    print(f"Best checkpoint (validation loss): {checkpoint_path}")
    print(f"Training history: {args.out_dir / 'training_history.csv'}")
    return checkpoint_path


def summarize(actual, predicted, title):
    actual = np.asarray(actual, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    def ratio(n, d):
        return float(n / d) if d else None
    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    balanced = ((sensitivity + specificity) / 2
                if sensitivity is not None and specificity is not None else None)
    precision = ratio(tp, tp + fp)
    recall = sensitivity
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    metrics = {
        "count": len(actual),
        "accuracy": ratio(tp + tn, len(actual)),
        "balanced_accuracy": balanced,
        "sensitivity_RP2_positive": sensitivity,
        "specificity_Not_RP2_positive": specificity,
        "precision_RP2_positive": precision,
        "f1_RP2_positive": f1,
        "confusion_matrix_rows_actual_0_1": [[tn, fp], [fn, tp]],
    }
    print(f"\n{title} (n={len(actual)}):")
    print("Actual rows / predicted columns: [Not RP2+, RP2+]")
    print(np.array(metrics["confusion_matrix_rows_actual_0_1"]))
    for key in ("accuracy", "balanced_accuracy", "sensitivity_RP2_positive",
                "specificity_Not_RP2_positive", "precision_RP2_positive", "f1_RP2_positive"):
        val = metrics[key]
        print(f"{key}: {val:.2%}" if val is not None else f"{key}: undefined")
    return metrics


def evaluate_model(args):
    if not args.data.is_file() or not args.checkpoint.is_file():
        raise FileNotFoundError("Missing heldout_test.npz or trained checkpoint. "
                                "Run prepare_raman_data.py and du_serum_cnn.py first.")
    with np.load(args.data, allow_pickle=False) as d:
        X = np.asarray(d["X_test"], dtype=np.float32)
        y = np.asarray(d["y_test"], dtype=np.int64)
        patients = np.asarray(d["patient_ids"], dtype=str) if "patient_ids" in d else None
    if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or len(y) == 0 or not np.all(np.isin(y, [0, 1])):
        raise ValueError("Test dataset must have nonempty, finite spectra and binary labels")
    if patients is not None and len(patients) != len(y):
        raise ValueError("patient_ids length must match test spectra")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = DuSerumCNN1D(n_points=int(checkpoint["n_points"]),
                         n_classes=int(checkpoint["n_classes"]),
                         kernel_size=int(checkpoint["kernel_size"]),
                         pool_size=int(checkpoint["pool_size"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    if X.shape[1] != model.n_points:
        raise ValueError(f"Model expects {model.n_points} Raman points, got {X.shape[1]}")

    loader = DataLoader(TensorDataset(torch.from_numpy(X[:, None, :]),
                                      torch.from_numpy(y)), batch_size=args.batch)
    probabilities = []
    losses = []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].numpy())
            losses.append(torch.nn.functional.cross_entropy(logits, yb, reduction="sum").item())
    p1 = np.concatenate(probabilities)
    test_cross_entropy = float(sum(losses) / len(y))
    predicted = (p1 >= 0.5).astype(np.int64)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"spectrum_level": summarize(y, predicted, "SPECTRUM-LEVEL RESULTS")}
    metrics["spectrum_level"]["cross_entropy_loss"] = test_cross_entropy
    metrics["test_dataset"] = str(args.data.resolve())
    metrics["checkpoint"] = str(args.checkpoint.resolve())
    metrics["best_validation_epoch"] = checkpoint.get("best_epoch")
    metrics["classification_threshold"] = 0.5
    metrics["class_labels"] = {"0": "Not RP2+", "1": "RP2+"}
    metrics["n_model_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    metrics["class_counts"] = np.bincount(y, minlength=2).tolist()
    cm = np.asarray(metrics["spectrum_level"]["confusion_matrix_rows_actual_0_1"])
    np.savetxt(args.out_dir / "test_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    # ROC and precision-recall points are computed at every distinct threshold.
    def threshold_curves(y_true, prob):
        order = np.argsort(-prob, kind="stable")
        ys, ps = y_true[order], prob[order]
        distinct_ends = np.r_[np.flatnonzero(np.diff(ps)) + 1, len(ps)] - 1
        tps = np.cumsum(ys == 1)[distinct_ends].astype(float)
        fps = np.cumsum(ys == 0)[distinct_ends].astype(float)
        n_pos, n_neg = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
        threshold = np.r_[np.inf, ps[distinct_ends]]
        recall = np.r_[0.0, tps / n_pos]
        fpr = np.r_[0.0, fps / n_neg]
        precision = np.r_[1.0, np.divide(tps, tps + fps, out=np.ones_like(tps), where=(tps + fps) != 0)]
        return threshold, fpr, recall, precision

    def write_rows(name, columns, rows):
        with (args.out_dir / name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(columns)
            w.writerows(rows)

    if len(np.unique(y)) == 2:
        thresholds, fpr, recall_curve, precision_curve = threshold_curves(y, p1)
        roc_auc = float(np.trapezoid(recall_curve, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(recall_curve, fpr))
        average_precision = float(np.sum((recall_curve[1:] - recall_curve[:-1]) * precision_curve[1:]))
        metrics["spectrum_level"]["roc_auc"] = roc_auc
        metrics["spectrum_level"]["average_precision"] = average_precision
        write_rows("roc_curve.csv", ["threshold", "false_positive_rate", "true_positive_rate"],
                   zip(thresholds, fpr, recall_curve))
        write_rows("precision_recall_curve.csv", ["threshold", "recall", "precision"],
                   zip(thresholds, recall_curve, precision_curve))
    else:
        metrics["spectrum_level"]["roc_auc"] = None
        metrics["spectrum_level"]["average_precision"] = None
        print("ROC/AUC and average precision undefined: both test classes are required")
    tn, fp, fn, tp = cm.ravel()
    def safe_ratio(n, d):
        return float(n / d) if d else None
    class_rows = [
        ["Not RP2+", int(tn + fp), safe_ratio(tn, tn + fn), safe_ratio(tn, tn + fp), safe_ratio(2 * tn, 2 * tn + fp + fn)],
        ["RP2+", int(tp + fn), safe_ratio(tp, tp + fp), safe_ratio(tp, tp + fn), safe_ratio(2 * tp, 2 * tp + fp + fn)]
    ]
    write_rows("class_metrics.csv", ["class", "support", "precision", "recall", "f1"], class_rows)

    predictions_file = args.out_dir / "spectrum_predictions.csv"
    with predictions_file.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["spectrum_index", "patient_id", "true_label", "predicted_label", "P_RP2_positive"])
        for i, (real, guess, prob) in enumerate(zip(y, predicted, p1)):
            patient = patients[i] if patients is not None else ""
            writer.writerow([i, patient, int(real), int(guess), float(prob)])

    if patients is not None:
        # Average P(RP2+) across the spectra collected from a given patient.
        # This is an extra analysis, NOT a patient-level metric reported in Du et al.
        unique_patients = np.unique(patients)
        patient_true, patient_pred = [], []
        patient_records = []
        for patient in unique_patients:
            m = (patients == patient)
            labels = np.unique(y[m])
            if len(labels) != 1:
                raise ValueError(f"Patient {patient} has mixed true labels; cannot aggregate")
            patient_prob = float(p1[m].mean())
            patient_label = int(labels[0])
            patient_guess = int(patient_prob >= 0.5)
            patient_true.append(patient_label)
            patient_pred.append(patient_guess)
            patient_records.append([patient, int(m.sum()), patient_label,
                                    patient_guess, patient_prob])
        metrics["patient_level_mean_probability"] = summarize(
            patient_true, patient_pred, "PATIENT-LEVEL RESULTS (mean spectrum probability)")
        with (args.out_dir / "patient_predictions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["patient_id", "n_spectra", "true_label", "predicted_label", "mean_P_RP2_positive"])
            writer.writerows(patient_records)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not RP2+", "RP2+"],
               yticklabels=["Not RP2+", "RP2+"], xlabel="Predicted", ylabel="Actual",
               title="Held-out test confusion matrix")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center")
        fig.tight_layout()
        fig.savefig(args.out_dir / "confusion_matrix.png", dpi=180)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(p1[y == 0], bins=np.linspace(0, 1, 21), alpha=0.6, label="Actual Not RP2+")
        ax.hist(p1[y == 1], bins=np.linspace(0, 1, 21), alpha=0.6, label="Actual RP2+")
        ax.axvline(0.5, ls="--", color="black", label="Decision threshold")
        ax.set(xlabel="Predicted P(RP2+)", ylabel="Spectrum count", title="Test probability distribution")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "probability_distribution.png", dpi=180)
        plt.close(fig)
        # Reliability diagram: equal-width bins, ignoring empty bins.
        bin_idx = np.minimum((p1 * 10).astype(int), 9)
        calib = []
        for i in range(10):
            m = bin_idx == i
            if m.any():
                calib.append((i, int(m.sum()), float(np.mean(p1[m])), float(np.mean(y[m]))))
        write_rows("calibration_bins.csv", ["bin", "n_spectra", "mean_predicted_probability", "observed_positive_fraction"], calib)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        ax.plot([r[2] for r in calib], [r[3] for r in calib], "o-", label="Observed")
        ax.set(xlim=(0,1), ylim=(0,1), xlabel="Mean predicted P(RP2+)",
               ylabel="Observed fraction RP2+", title="Test calibration")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "calibration_plot.png", dpi=180)
        plt.close(fig)
        if len(np.unique(y)) == 2:
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(fpr, recall_curve, label=f"AUC = {roc_auc:.3f}")
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate",
                   ylabel="True positive rate", title="Held-out ROC curve")
            ax.legend()
            fig.tight_layout()
            fig.savefig(args.out_dir / "roc_curve.png", dpi=180)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.step(recall_curve, precision_curve, where="post", label=f"AP = {average_precision:.3f}")
            ax.axhline(np.mean(y), color="gray", ls="--", label="Class prevalence")
            ax.set(xlim=(0,1), ylim=(0,1), xlabel="Recall", ylabel="Precision",
                   title="Held-out precision–recall curve")
            ax.legend()
            fig.tight_layout()
            fig.savefig(args.out_dir / "precision_recall_curve.png", dpi=180)
            plt.close(fig)
    except ImportError:
        print("matplotlib is unavailable: skipping diagnostic images")
    metrics["spectrum_level"]["brier_score"] = float(np.mean((p1 - y)**2))
    (args.out_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))
    with (args.out_dir / "evaluation_summary.txt").open("w") as f:
        f.write("Du serum CNN held-out test evaluation\n")
        f.write("0 = Not RP2+, 1 = RP2+\n\n")
        for key, val in metrics["spectrum_level"].items():
            f.write(f"{key}: {val}\n")
        if "patient_level_mean_probability" in metrics:
            f.write("\nPatient-level aggregation (requires uniform patient labels):\n")
            for key, val in metrics["patient_level_mean_probability"].items():
                f.write(f"{key}: {val}\n")
    print(f"\nPrediction and metrics files saved in: {args.out_dir}")
    print("Checkpoint's best validation epoch:", int(checkpoint["best_epoch"]))
    return metrics


def main():
    if not TRAIN_FILE.is_file():
        raise FileNotFoundError(f"Cannot find training data: {TRAIN_FILE}")
    if RUN_HELDOUT_TEST and not TEST_FILE.is_file():
        raise FileNotFoundError(f"Cannot find test data: {TEST_FILE}")
    run_dir = new_run_directory()
    print(f"\nLoading train/validation data: {TRAIN_FILE}")
    print(f"Saving ALL results under: {run_dir}")
    print("Data is used exactly as saved in .npz (no extra standardization).")
    args = SimpleNamespace(
        seed=SEED, data=TRAIN_FILE, out_dir=run_dir,
        kernel_size=KERNEL_SIZE, pool_size=POOL_SIZE,
        epochs=EPOCHS, batch=BATCH_SIZE, lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, check_only=False,
    )
    checkpoint = train_model(args)
    if RUN_HELDOUT_TEST:
        print("\nEvaluating held-out test (avoid using these results to tune the model)...")
        evaluate_model(SimpleNamespace(
            checkpoint=checkpoint, data=TEST_FILE,
            batch=64, out_dir=run_dir / "test_diagnostics"))
    else:
        print("\nHeld-out test NOT evaluated (RUN_HELDOUT_TEST=False).")
    print(f"\nCOMPLETE. Results saved in: {run_dir}")


if __name__ == "__main__":
    main()
