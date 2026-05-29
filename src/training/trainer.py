"""
Training engine for the PoseNet visual localization model.

Manages the full training loop including:
    - Forward / backward pass per epoch.
    - Gradient clipping (mandatory, max_norm=1.0).
    - Learning rate scheduling (ReduceLROnPlateau).
    - TensorBoard logging (loss components + learning rate).
    - Checkpoint saving (best_model.pth and last_model.pth).
    - Early stopping.

INPUT:
    model          — PoseNet instance.
    loaders        — dict with 'train' and 'val' DataLoader.
    pose_loss      — PoseLoss criterion.
    config         — dict loaded from configs/default.yaml.
    checkpoint_dir — path to save model weights.
    log_dir        — path for TensorBoard SummaryWriter.

OUTPUT:
    Saves best_model.pth and last_model.pth to checkpoint_dir.

CẦN ĐẠT:
    - Gradient clipping applied every step (AGENTS.md §5.2).
    - Both best and last checkpoints are always saved (AGENTS.md §5.3).
    - Every epoch logs: Loss/train, Loss/val, Loss_translation, Loss_rotation,
      and current learning rate (AGENTS.md §5.4).
    - Early stopping with patience from config (AGENTS.md §5.5).
"""

import time
from pathlib import Path
from typing import Dict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.training.losses import PoseLoss


# ─── Training constants ───────────────────────────────────────────────────────
GRAD_CLIP_MAX_NORM = 1.0   # Maximum gradient norm for clipping (AGENTS.md §5.2)


class Trainer:
    """Manages the full PoseNet training loop.

    INPUT:
        model          (nn.Module): PoseNet instance moved to device internally.
        loaders        (dict): {'train': DataLoader, 'val': DataLoader}.
        pose_loss      (PoseLoss): Loss criterion.
        config         (dict): Hyperparameters from configs/default.yaml.
        checkpoint_dir (str): Directory for .pth checkpoints.
        log_dir        (str): Directory for TensorBoard event files.

    OUTPUT: None (results saved to disk after each epoch).

    CẦN ĐẠT:
        - best_model.pth saved whenever val_loss improves.
        - last_model.pth always overwritten at end of each epoch.
        - Training stops early if val_loss stagnates for early_stop_patience epochs.
    """

    def __init__(
        self,
        model,
        loaders: Dict[str, DataLoader],
        pose_loss: PoseLoss,
        config: dict,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "outputs/logs",
    ) -> None:
        self.model     = model
        self.loaders   = loaders
        self.criterion = pose_loss
        self.config    = config

                # Device selection — configurable via config['device']
        # Acceptable values: "cpu", "cuda", "gpu" (alias for cuda).
        # If not specified, fallback to automatic detection.
        device_cfg = self.config.get("device")
        if device_cfg in ["cpu", "cuda", "gpu"]:
            chosen = "cuda" if device_cfg == "gpu" else device_cfg
        else:
            chosen = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(chosen)
        self.model.to(self.device)
        self.criterion.to(self.device)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir)

        # Optimizer — train parameters with requires_grad=True + learnable loss parameters (if any)
        params_to_optimize = list(filter(lambda p: p.requires_grad, model.parameters()))
        if hasattr(self.criterion, "s_t") and hasattr(self.criterion, "s_r"):
            params_to_optimize.append(self.criterion.s_t)
            params_to_optimize.append(self.criterion.s_r)

        self.optimizer = optim.Adam(
            params_to_optimize,
            lr=config.get("lr", 1e-4),
            weight_decay=config.get("weight_decay", 1e-4),
        )

        # LR scheduler
        self.scheduler_type = config.get("scheduler", "plateau")
        if self.scheduler_type == "cosine":
            num_epochs = config.get("num_epochs", 100)
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=num_epochs, eta_min=1e-6
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", patience=5, factor=0.5, verbose=True
            )

        self.best_val_loss    = float("inf")
        self.patience_counter = 0

    # ──────────────────────────────────────────────────────────────────────────
    def train_one_epoch(self, epoch: int) -> dict:
        """Run one full pass over the training DataLoader.

        INPUT:
            epoch (int): Current epoch number (1-indexed), used for logging.
        OUTPUT:
            dict: {'total': float, 'trans': float, 'rot': float} — averaged losses.
        CẦN ĐẠT:
            - Gradient clipping applied after each backward pass.
            - All three loss components accumulated and averaged over batches.
        """
        self.model.train()
        total_loss = trans_loss = rot_loss = 0.0

        for images, poses in self.loaders["train"]:
            images = images.to(self.device)  # (B, 3, 224, 224)
            poses  = poses.to(self.device)   # (B, 6)

            self.optimizer.zero_grad()
            pred = self.model(images)        # (B, 6)

            loss, l_trans, l_rot = self.criterion(pred, poses)
            loss.backward()

            # Mandatory gradient clipping — prevents exploding gradients (AGENTS.md §5.2)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=GRAD_CLIP_MAX_NORM
            )

            self.optimizer.step()

            total_loss += loss.item()
            trans_loss += l_trans.item()
            rot_loss   += l_rot.item()

        n = len(self.loaders["train"])
        return {
            "total": total_loss / n,
            "trans": trans_loss / n,
            "rot":   rot_loss   / n,
        }

    # ──────────────────────────────────────────────────────────────────────────
    def validate(self) -> dict:
        """Run one full pass over the validation DataLoader.

        INPUT: None (uses self.loaders['val']).
        OUTPUT:
            dict: {'total': float, 'trans': float, 'rot': float} — averaged losses.
        CẦN ĐẠT:
            - No gradient computation (torch.no_grad()).
            - Model in eval() mode to disable Dropout.
        """
        self.model.eval()
        total_loss = trans_loss = rot_loss = 0.0

        with torch.no_grad():
            for images, poses in self.loaders["val"]:
                images = images.to(self.device)  # (B, 3, 224, 224)
                poses  = poses.to(self.device)   # (B, 6)

                pred = self.model(images)        # (B, 6)
                loss, l_trans, l_rot = self.criterion(pred, poses)

                total_loss += loss.item()
                trans_loss += l_trans.item()
                rot_loss   += l_rot.item()

        n = len(self.loaders["val"])
        return {
            "total": total_loss / n,
            "trans": trans_loss / n,
            "rot":   rot_loss   / n,
        }

    # ──────────────────────────────────────────────────────────────────────────
    def _save_checkpoint(self, epoch: int, filename: str) -> None:
        """Save a model checkpoint.

        INPUT:
            epoch    (int): Current epoch number.
            filename (str): Checkpoint filename, e.g. 'best_model.pth'.
        OUTPUT: None — file written to self.checkpoint_dir.
        CẦN ĐẠT:
            - Checkpoint contains model weights, optimizer state, epoch, and val_loss.
        """
        torch.save(
            {
                "epoch":             epoch,
                "model_state_dict":  self.model.state_dict(),
                "optimizer_state":   self.optimizer.state_dict(),
                "val_loss":          self.best_val_loss,
            },
            self.checkpoint_dir / filename,
        )

    # ──────────────────────────────────────────────────────────────────────────
    def fit(self, num_epochs: int, early_stop_patience: int = 15) -> None:
        """Run the full training loop with early stopping.

        INPUT:
            num_epochs          (int): Maximum number of training epochs.
            early_stop_patience (int): Epochs without val_loss improvement before stopping.
        OUTPUT: None — checkpoints saved to self.checkpoint_dir.
        CẦN ĐẠT:
            - Log Loss/train, Loss/val, Loss_translation, Loss_rotation, LR each epoch.
            - Save best_model.pth whenever val_loss improves.
            - Always save last_model.pth at end of each epoch.
            - Stop early if val_loss does not improve for early_stop_patience epochs.
        """
        print(f"Training on: {self.device}")
        print(f"Max epochs: {num_epochs} | Early stop patience: {early_stop_patience}")
        print("-" * 70)

        for epoch in range(1, num_epochs + 1):
            t_start = time.time()

            train_m = self.train_one_epoch(epoch)
            val_m   = self.validate()

            # LR scheduler step
            if self.scheduler_type == "cosine":
                self.scheduler.step()
            else:
                self.scheduler.step(val_m["total"])
            current_lr = self.optimizer.param_groups[0]["lr"]

            # ── TensorBoard logging (AGENTS.md §5.4) ──────────────────────
            self.writer.add_scalar("Loss/train",            train_m["total"], epoch)
            self.writer.add_scalar("Loss/val",              val_m["total"],   epoch)
            self.writer.add_scalar("Loss_translation/train", train_m["trans"], epoch)
            self.writer.add_scalar("Loss_translation/val",   val_m["trans"],   epoch)
            self.writer.add_scalar("Loss_rotation/train",    train_m["rot"],   epoch)
            self.writer.add_scalar("Loss_rotation/val",      val_m["rot"],     epoch)
            self.writer.add_scalar("Learning_rate",          current_lr,       epoch)

            # Log learnable loss weights to TensorBoard
            if hasattr(self.criterion, "s_t") and hasattr(self.criterion, "s_r"):
                weight_t = torch.exp(-self.criterion.s_t).item()
                weight_r = torch.exp(-self.criterion.s_r).item()
                self.writer.add_scalar("Loss_weight/translation", weight_t, epoch)
                self.writer.add_scalar("Loss_weight/rotation",    weight_r, epoch)

            elapsed = time.time() - t_start
            print(
                f"Epoch [{epoch:3d}/{num_epochs}]  "
                f"Train: {train_m['total']:8.4f}  "
                f"Val: {val_m['total']:8.4f}  "
                f"(Trans {val_m['trans']:.4f} | Rot {val_m['rot']:.4f})  "
                f"LR: {current_lr:.2e}  "
                f"Time: {elapsed:.1f}s"
            )

            if hasattr(self.criterion, "s_t") and hasattr(self.criterion, "s_r"):
                weight_t = torch.exp(-self.criterion.s_t).item()
                weight_r = torch.exp(-self.criterion.s_r).item()
                print(f"  └─ Learnable weights -> Trans: {weight_t:.2f} | Rot: {weight_r:.2f}")

            # ── Save last checkpoint every epoch (AGENTS.md §5.3) ─────────
            self._save_checkpoint(epoch, "last_model.pth")

            # ── Save best checkpoint when val_loss improves ───────────────
            if val_m["total"] < self.best_val_loss:
                self.best_val_loss    = val_m["total"]
                self.patience_counter = 0
                self._save_checkpoint(epoch, "best_model.pth")
                print(f"  ✓ Best model saved  (val_loss={self.best_val_loss:.4f})")
            else:
                self.patience_counter += 1

            # ── Early stopping check (AGENTS.md §5.5) ─────────────────────
            if self.patience_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered at epoch {epoch}.")
                print(f"Val loss did not improve for {early_stop_patience} epochs.")
                break

        self.writer.close()
        print("\nTraining complete.")
        print(f"  Best val loss : {self.best_val_loss:.4f}")
        print(f"  Checkpoints   : {self.checkpoint_dir}")
