"""
Visualization utilities for the PoseNet visual localization model evaluation.

Generates:
    - 2D Top-down trajectory plots comparing Ground Truth vs Predictions (X-Z plane).
    - Absolute Translation Error per frame plot.

INPUT:
    pred_poses — numpy array (N, 6) of predictions in real units.
    gt_poses   — numpy array (N, 6) of ground truths in real units.
    save_path  — file destination path for saving output visualization.

OUTPUT:
    Saves an image file containing both plots.

CẦN ĐẠT:
    - Plots are clear and well-labeled.
    - Path and target dirs are handled gracefully.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_trajectory_2d(
    pred_poses: np.ndarray,
    gt_poses: np.ndarray,
    save_path: str = "outputs/plots/trajectory_2d.png",
) -> None:
    """Plot a 2D top-down view trajectory (X-Z plane) and error over frames.

    INPUT:
        pred_poses (np.ndarray): Predicted poses of shape (N, 6).
        gt_poses   (np.ndarray): Ground truth poses of shape (N, 6).
        save_path  (str): Path where the final image will be saved.

    OUTPUT: None (saves plot file to disk).

    CẦN ĐẠT:
        - X-Z plane is selected for Top-Down view.
        - Start positions marked clearly.
        - Directory generated automatically if not exists.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Top-down view (X-Z)
    ax = axes[0]
    ax.plot(
        gt_poses[:, 0],
        gt_poses[:, 2],
        "b-",
        lw=2,
        label="Ground Truth",
        alpha=0.8,
    )
    ax.plot(
        pred_poses[:, 0],
        pred_poses[:, 2],
        "r-",
        lw=1.5,
        label="Predicted",
        alpha=0.8,
    )

    # Mark Start Positions
    ax.scatter(
        gt_poses[0, 0],
        gt_poses[0, 2],
        s=120,
        c="blue",
        marker="*",
        zorder=5,
        label="Start GT",
    )
    ax.scatter(
        pred_poses[0, 0],
        pred_poses[0, 2],
        s=120,
        c="red",
        marker="*",
        zorder=5,
        label="Start Pred",
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title("Trajectory — Top-Down View (X-Z)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # Error per frame plot
    ax2 = axes[1]
    trans_errors = np.linalg.norm(pred_poses[:, :3] - gt_poses[:, :3], axis=1)
    ax2.plot(trans_errors, "g-", lw=1.5)
    ax2.axhline(
        y=trans_errors.mean(),
        color="r",
        linestyle="--",
        label=f"Mean ATE: {trans_errors.mean():.3f}m",
    )

    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("Translation Error (m)")
    ax2.set_title("Absolute Translation Error per Frame")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Auto create directory
    save_path_p = Path(save_path)
    save_path_p.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(str(save_path_p), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  trajectory plot saved → {save_path_p}")
