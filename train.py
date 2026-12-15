"""Train and evaluate DS-WoodNet on stratified image-level folds."""
from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from data import PERTURBATIONS, PerturbedDataset, TransformSubset, normalize_batch, odia_tensor, train_transform
from model import NUM_CLASSES, CenterLoss, DSWoodNet, build_model, model_uses_center, model_uses_odia

SEEDS = [42, 2026, 3407]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


@dataclass
class RunConfig:
    data_root: Path
    output_root: Path
    batch_size: int = 16
    epochs: int = 50
    lr: float = 5e-4
    center_lr: float = 5e-3
    weight_decay: float = 1e-4
    num_workers: int = 0
    folds: int = 5
    seeds: tuple[int, ...] = tuple(SEEDS)
    device: str = str(DEVICE)
    pretrained: bool = True
    amp: bool = True
    max_nonfinite_batches: int = 8


def dataloader_kwargs(cfg: RunConfig, *, shuffle: bool, drop_last: bool = False) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "batch_size": cfg.batch_size,
        "shuffle": shuffle,
        "num_workers": cfg.num_workers,
        "pin_memory": (DEVICE.type == "cuda"),
        "drop_last": drop_last,
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return kwargs


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def optimizer_trainable_params(optimizer: optim.Optimizer) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.requires_grad:
                params.append(param)
    return params


def gradients_are_finite(params: list[torch.nn.Parameter]) -> bool:
    for param in params:
        if param.grad is not None and not torch.isfinite(param.grad).all():
            return False
    return True


def parameters_are_finite(params: list[torch.nn.Parameter]) -> bool:
    for param in params:
        if not torch.isfinite(param.detach()).all():
            return False
    return True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    use_odia: bool,
    lambda_center: float,
    center_loss: CenterLoss | None,
    max_batches: int | None = None,
    max_nonfinite_batches: int = 8,
) -> dict[str, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total = 0
    correct = 0
    loss_sum = 0.0
    nonfinite_batches = 0
    rng = random.Random(torch.initial_seed())
    np_rng = np.random.default_rng(torch.initial_seed() % (2**32))
    trainable_params = optimizer_trainable_params(optimizer)

    for batch_idx, (images, labels, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        if use_odia:
            images = torch.stack([odia_tensor(img, rng, np_rng) for img in images])
        images = normalize_batch(images)
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(scaler.is_enabled())):
            if isinstance(model, DSWoodNet):
                logits, embedding = model(images)
            else:
                logits = model(images)
                embedding = None
            loss = criterion(logits, labels)
            if center_loss is not None and embedding is not None and lambda_center > 0:
                loss = loss + lambda_center * center_loss(embedding, labels)
        if not torch.isfinite(loss):
            nonfinite_batches += 1
            optimizer.zero_grad(set_to_none=True)
            print(
                f"[WARN] skipping non-finite training loss at batch {batch_idx}: "
                f"{float(loss.detach().cpu())}",
                flush=True,
            )
            if nonfinite_batches > max_nonfinite_batches:
                raise FloatingPointError(
                    f"Too many non-finite training losses in one epoch: {nonfinite_batches}"
                )
            continue

        if scaler is not None and DEVICE.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if not gradients_are_finite(trainable_params):
                scaler.update()
                nonfinite_batches += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"[WARN] skipping non-finite gradients at batch {batch_idx}", flush=True)
                if nonfinite_batches > max_nonfinite_batches:
                    raise FloatingPointError(
                        f"Too many non-finite gradients/losses in one epoch: {nonfinite_batches}"
                    )
                continue
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=0.5)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if not gradients_are_finite(trainable_params):
                nonfinite_batches += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"[WARN] skipping non-finite gradients at batch {batch_idx}", flush=True)
                if nonfinite_batches > max_nonfinite_batches:
                    raise FloatingPointError(
                        f"Too many non-finite gradients/losses in one epoch: {nonfinite_batches}"
                    )
                continue
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=0.5)
            optimizer.step()
        if not parameters_are_finite(trainable_params):
            raise FloatingPointError(f"Non-finite model parameter detected after optimizer step at batch {batch_idx}")

        loss_sum += float(loss.detach().cpu()) * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)

    if total == 0:
        raise FloatingPointError("All batches were skipped due to non-finite losses.")
    return {
        "loss": loss_sum / total,
        "accuracy": correct / total,
        "nonfinite_batches": float(nonfinite_batches),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    class_names: list[str],
    perturbation: str,
    run_id: str,
    out_dir: Path,
) -> dict[str, float]:
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_paths = []
    ratios = []

    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            if isinstance(model, DSWoodNet):
                logits, _ = model(images)
                ratio = model.spectral_contribution_ratio()
                if ratio is not None:
                    ratios.extend(ratio.numpy().tolist())
            else:
                logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_paths.extend(list(paths))

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    probs_np = np.array(all_probs)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "ece": float(expected_calibration_error(probs_np, y_true)),
        "spectral_ratio_mean": float(np.mean(ratios)) if ratios else math.nan,
        "spectral_ratio_sd": float(np.std(ratios, ddof=1)) if len(ratios) > 1 else math.nan,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(out_dir / f"{run_id}_{perturbation}_predictions.csv", all_paths, y_true, y_pred, probs_np)
    write_per_class(out_dir / f"{run_id}_{perturbation}_per_class.csv", class_names, precision, recall, f1, support)
    np.save(out_dir / f"{run_id}_{perturbation}_confusion.npy", confusion_matrix(y_true, y_pred))
    return metrics


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = predictions == labels
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confidences > low) & (confidences <= high)
        if not np.any(mask):
            continue
        ece += np.mean(mask) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def write_predictions(path: Path, paths: list[str], y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "pred", "confidence"])
        for p, t, pred, prob in zip(paths, y_true, y_pred, probs):
            writer.writerow([p, int(t), int(pred), float(np.max(prob))])


def write_per_class(
    path: Path,
    class_names: list[str],
    precision: np.ndarray,
    recall: np.ndarray,
    f1: np.ndarray,
    support: np.ndarray,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_index", "class_name", "precision", "recall", "f1", "support"])
        for i, name in enumerate(class_names):
            writer.writerow([i, name, float(precision[i]), float(recall[i]), float(f1[i]), int(support[i])])


def run_single_experiment(
    cfg: RunConfig,
    model_key: str,
    train_idx: list[int],
    val_idx: list[int],
    seed: int,
    fold: int,
    lambda_center: float,
    max_train_batches: int | None = None,
    max_eval_batches: int | None = None,
) -> list[dict[str, object]]:
    set_global_seed(seed)
    base = ImageFolder(cfg.data_root)
    class_names = base.classes
    train_ds = TransformSubset(base, train_idx, train_transform())
    train_loader = DataLoader(
        train_ds,
        **dataloader_kwargs(cfg, shuffle=True, drop_last=True),
    )
    model = build_model(model_key, pretrained=cfg.pretrained).to(DEVICE)
    effective_lr = min(cfg.lr, 1e-4) if model_key == "full_center" else cfg.lr
    effective_center_lr = min(cfg.center_lr, 1e-6) if model_key == "full_center" else cfg.center_lr
    optimizer = optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and DEVICE.type == "cuda"))
    center_loss = CenterLoss() if model_uses_center(model_key) and lambda_center > 0 else None
    if center_loss is not None:
        center_loss = center_loss.to(DEVICE)
        optimizer.add_param_group({"params": center_loss.parameters(), "lr": effective_center_lr, "weight_decay": 0.0})

    run_id = make_run_id(model_key, seed, fold, lambda_center)
    run_dir = Path(cfg.output_root) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_dict_rows(run_dir / "split.csv", [
        {"image": Path(base.samples[i][0]).relative_to(base.root).as_posix(),
         "label": base.samples[i][1], "split": subset}
        for subset, indices in [("train", train_idx), ("validation", val_idx)] for i in indices
    ])
    epoch_rows = []
    print(
        f"[RUN START] {run_id} train={len(train_idx)} val={len(val_idx)} "
        f"epochs={cfg.epochs} batch={cfg.batch_size} lr={effective_lr:g} center_lr={effective_center_lr:g}",
        flush=True,
    )

    for epoch in range(cfg.epochs):
        epoch_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            use_odia=model_uses_odia(model_key),
            lambda_center=lambda_center,
            center_loss=center_loss,
            max_batches=max_train_batches,
            max_nonfinite_batches=cfg.max_nonfinite_batches,
        )
        scheduler.step()
        epoch_rows.append({"epoch": epoch + 1, **epoch_metrics})
        print(
            f"[EPOCH] {run_id} {epoch + 1}/{cfg.epochs} "
            f"loss={epoch_metrics['loss']:.4f} acc={epoch_metrics['accuracy']:.4f} "
            f"nonfinite={int(epoch_metrics.get('nonfinite_batches', 0))}",
            flush=True,
        )

    write_dict_rows(run_dir / "train_log.csv", epoch_rows)
    torch.save(model.state_dict(), run_dir / "final_model.pth")

    result_rows = []
    for perturbation in PERTURBATIONS:
        eval_ds = PerturbedDataset(base, val_idx, perturbation, seed=seed + fold)
        if max_eval_batches is not None:
            eval_ds = Subset(eval_ds, list(range(min(len(eval_ds), max_eval_batches * cfg.batch_size))))
        eval_loader = DataLoader(
            eval_ds,
            **dataloader_kwargs(cfg, shuffle=False, drop_last=False),
        )
        metrics = evaluate(model, eval_loader, class_names, perturbation, run_id, run_dir)
        row = {
            "run_id": run_id,
            "model": model_key,
            "seed": seed,
            "fold": fold,
            "lambda_center": lambda_center,
            "perturbation": perturbation,
            **metrics,
        }
        result_rows.append(row)
        print(
            f"[EVAL] {run_id} {perturbation} "
            f"acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} ece={metrics['ece']:.4f}",
            flush=True,
        )

    write_dict_rows(run_dir / "metrics.csv", result_rows)
    print(f"[RUN DONE] {run_id}", flush=True)
    return result_rows


def write_dict_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def make_run_id(model_key: str, seed: int, fold: int, lambda_center: float) -> str:
    return f"{model_key}_seed{seed}_fold{fold}_lambda{lambda_center:g}".replace(".", "p")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--model", default="full_center", choices=[
        "full_center", "full", "odia_only", "spatial_only", "spectral_only",
        "spatial_spectral_no_sscaf", "resnet50", "mobilenetv3_large",
        "efficientnetv2_s", "convnextv2_tiny",
    ])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="One training batch and one batch per condition")
    args = parser.parse_args()
    cfg = RunConfig(args.data, args.output, epochs=1 if args.smoke else args.epochs,
                    batch_size=args.batch_size, num_workers=args.num_workers,
                    pretrained=not args.no_pretrained, amp=not (args.no_amp or args.smoke),
                    seeds=tuple(args.seeds))
    dataset = ImageFolder(cfg.data_root)
    if len(dataset.classes) != NUM_CLASSES or min(np.bincount(dataset.targets)) < cfg.folds:
        parser.error("Expected 46 class folders with at least five images each.")
    if cfg.epochs < 1 or not 2 <= cfg.batch_size <= len(dataset) * 4 // 5:
        parser.error("Check epoch count and batch size.")
    limit = 1 if args.smoke else None
    if args.smoke:
        cfg.output_root = cfg.output_root / "smoke"
    for seed in cfg.seeds:
        cv = StratifiedKFold(cfg.folds, shuffle=True, random_state=seed)
        for fold, (train, val) in enumerate(cv.split(dataset.samples, dataset.targets)):
            if args.fold is not None and args.fold != fold:
                continue
            run_single_experiment(cfg, args.model, train.tolist(), val.tolist(), seed, fold,
                                  0.001 if args.model == "full_center" else 0.0, limit, limit)
            if args.smoke:
                return


if __name__ == "__main__":
    main()
