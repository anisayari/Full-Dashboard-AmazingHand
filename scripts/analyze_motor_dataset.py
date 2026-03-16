#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances


FINGER_LANDMARKS: dict[str, list[int]] = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}

AUG_COPIES_PER_SAMPLE = 5
AUG_SCALE_STD = 0.018
AUG_SHIFT_STD_XY = 0.005
AUG_SHIFT_STD_Z = 0.003
AUG_DROPOUT_PROB = 0.018
AUG_ROTATION_STD_RAD = 0.055
AUG_TILT_STD_RAD = 0.03
EDA_RANDOM_SEED = 42
ROOT = Path(__file__).resolve().parents[1]


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.strip().lower()).strip("_") or "unknown"


def _load_samples(dataset_path: Path, hand: str) -> list[dict]:
    payload = json.loads(dataset_path.read_text())
    samples = []
    for sample in payload.get("samples", []):
        if str(sample.get("hand") or "").strip().lower() != hand:
            continue
        features = sample.get("features") or []
        targets = sample.get("motorTargetsDeg") or []
        if len(features) != 63 or len(targets) != 8:
            continue
        samples.append(
            {
                "step_id": str(sample.get("stepId") or ""),
                "step_title": str(sample.get("stepTitle") or sample.get("stepId") or ""),
                "features": np.asarray(features, dtype=np.float32),
                "targets": np.asarray(targets, dtype=np.float32),
            }
        )
    if not samples:
        raise SystemExit(f"No valid samples found for hand={hand!r} in {dataset_path}")
    return samples


def _load_latest_session(training_sessions_path: Path, hand: str) -> dict | None:
    if not training_sessions_path.exists():
        return None
    payload = json.loads(training_sessions_path.read_text())
    sessions = [
        session
        for session in payload.get("sessions", [])
        if str(session.get("hand") or "").strip().lower() == hand
    ]
    sessions.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return sessions[0] if sessions else None


def _finger_dims(landmarks: list[int]) -> list[int]:
    dims: list[int] = []
    for index in landmarks:
        dims.extend([index * 3, index * 3 + 1, index * 3 + 2])
    return dims


def _save_bar_pose_counts(out_path: Path, pose_labels: list[str], counts: list[int]) -> None:
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(np.arange(len(pose_labels)), counts, color="#0f766e")
    ax.set_title("Samples per pose")
    ax.set_ylabel("Sample count")
    ax.set_xticks(np.arange(len(pose_labels)))
    ax.set_xticklabels(pose_labels, rotation=70, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_heatmap(out_path: Path, matrix: np.ndarray, xlabels: list[str], ylabels: list[str], title: str, cbar_label: str) -> None:
    fig, ax = plt.subplots(figsize=(max(8, len(xlabels) * 0.55), max(6, len(ylabels) * 0.32)))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _sample_scatter_indices(labels: list[str], point_kinds: list[str], rng: np.random.Generator, *, max_points: int = 1200) -> list[int]:
    total = len(labels)
    if total <= max_points:
        return list(range(total))

    buckets: dict[tuple[str, str], list[int]] = {}
    for index, (label, point_kind) in enumerate(zip(labels, point_kinds)):
        buckets.setdefault((str(label), str(point_kind)), []).append(index)

    sampled: list[int] = []
    sampled_set: set[int] = set()
    per_bucket = max(1, max_points // max(1, len(buckets)))
    for bucket_key in sorted(buckets):
        bucket = list(buckets[bucket_key])
        rng.shuffle(bucket)
        chosen = bucket[:per_bucket]
        sampled.extend(chosen)
        sampled_set.update(chosen)

    if len(sampled) < max_points:
        remainder = [idx for idx in range(total) if idx not in sampled_set]
        rng.shuffle(remainder)
        sampled.extend(remainder[: max_points - len(sampled)])
    elif len(sampled) > max_points:
        rng.shuffle(sampled)
        sampled = sampled[:max_points]
    return sorted(sampled)


def _augment_features(
    xs: np.ndarray,
    ys: np.ndarray,
    rng: np.random.Generator,
    *,
    copies_per_sample: int = AUG_COPIES_PER_SAMPLE,
    scale_std: float = AUG_SCALE_STD,
    shift_std_xy: float = AUG_SHIFT_STD_XY,
    shift_std_z: float = AUG_SHIFT_STD_Z,
    landmark_dropout_prob: float = AUG_DROPOUT_PROB,
    rotation_std_rad: float = AUG_ROTATION_STD_RAD,
    tilt_std_rad: float = AUG_TILT_STD_RAD,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    xs_base = np.asarray(xs, dtype=np.float32)
    ys_base = np.asarray(ys, dtype=np.float32)
    if xs_base.size == 0 or copies_per_sample <= 0:
        return xs_base, ys_base, {
            "base_samples": int(xs_base.shape[0]),
            "augmented_samples": int(xs_base.shape[0]),
            "copies_per_sample": 0,
            "noise_std_min": 0.0,
            "noise_std_max": 0.0,
            "global_scale_std": round(float(scale_std), 6),
            "global_shift_std_xy": round(float(shift_std_xy), 6),
            "global_shift_std_z": round(float(shift_std_z), 6),
            "landmark_dropout_prob": round(float(landmark_dropout_prob), 6),
            "global_rotation_std_rad": round(float(rotation_std_rad), 6),
            "global_tilt_std_rad": round(float(tilt_std_rad), 6),
        }

    feature_count = int(xs_base.shape[1]) if xs_base.ndim == 2 else 0
    landmark_count = feature_count // 3 if feature_count % 3 == 0 else 0
    feature_std = np.std(xs_base, axis=0)
    noise_scale = np.clip(feature_std * 0.04, 0.0015, 0.035).astype(np.float32)

    xs_parts = [xs_base]
    ys_parts = [ys_base]
    coords_base = xs_base.reshape(xs_base.shape[0], landmark_count, 3) if landmark_count > 0 else None
    for _ in range(int(copies_per_sample)):
        jitter = rng.normal(0.0, 1.0, size=xs_base.shape).astype(np.float32) * noise_scale
        scale = rng.normal(1.0, scale_std, size=(xs_base.shape[0], 1)).astype(np.float32)
        if coords_base is not None:
            wrist = coords_base[:, :1, :]
            centered = coords_base - wrist
            rot_x = rng.normal(0.0, tilt_std_rad, size=(xs_base.shape[0],)).astype(np.float32)
            rot_y = rng.normal(0.0, tilt_std_rad, size=(xs_base.shape[0],)).astype(np.float32)
            rot_z = rng.normal(0.0, rotation_std_rad, size=(xs_base.shape[0],)).astype(np.float32)
            cx = np.cos(rot_x)
            sx = np.sin(rot_x)
            cy = np.cos(rot_y)
            sy = np.sin(rot_y)
            cz = np.cos(rot_z)
            sz = np.sin(rot_z)
            rot_mat_x = np.stack(
                (
                    np.stack((np.ones_like(cx), np.zeros_like(cx), np.zeros_like(cx)), axis=1),
                    np.stack((np.zeros_like(cx), cx, -sx), axis=1),
                    np.stack((np.zeros_like(cx), sx, cx), axis=1),
                ),
                axis=1,
            )
            rot_mat_y = np.stack(
                (
                    np.stack((cy, np.zeros_like(cy), sy), axis=1),
                    np.stack((np.zeros_like(cy), np.ones_like(cy), np.zeros_like(cy)), axis=1),
                    np.stack((-sy, np.zeros_like(cy), cy), axis=1),
                ),
                axis=1,
            )
            rot_mat_z = np.stack(
                (
                    np.stack((cz, -sz, np.zeros_like(cz)), axis=1),
                    np.stack((sz, cz, np.zeros_like(cz)), axis=1),
                    np.stack((np.zeros_like(cz), np.zeros_like(cz), np.ones_like(cz)), axis=1),
                ),
                axis=1,
            )
            rotation = np.einsum("nij,njk,nkl->nil", rot_mat_z, rot_mat_y, rot_mat_x, optimize=True).astype(np.float32)
            shift = np.zeros((xs_base.shape[0], 1, 3), dtype=np.float32)
            shift[:, :, 0:2] = rng.normal(0.0, shift_std_xy, size=(xs_base.shape[0], 1, 2)).astype(np.float32)
            shift[:, :, 2:3] = rng.normal(0.0, shift_std_z, size=(xs_base.shape[0], 1, 1)).astype(np.float32)
            rotated = np.einsum("nij,nkj->nki", rotation, centered, optimize=True)
            augmented_coords = wrist + (rotated * scale[:, None, :]) + shift + jitter.reshape(xs_base.shape[0], landmark_count, 3)
            if landmark_dropout_prob > 0:
                dropout_mask = rng.random((xs_base.shape[0], landmark_count, 1)) < landmark_dropout_prob
                augmented_coords = np.where(dropout_mask, coords_base, augmented_coords)
            xs_parts.append(augmented_coords.reshape(xs_base.shape[0], feature_count))
        else:
            xs_parts.append(xs_base * scale + jitter)
        ys_parts.append(ys_base.copy())

    xs_aug = np.concatenate(xs_parts, axis=0)
    ys_aug = np.concatenate(ys_parts, axis=0)
    return xs_aug, ys_aug, {
        "base_samples": int(xs_base.shape[0]),
        "augmented_samples": int(xs_aug.shape[0]),
        "copies_per_sample": int(copies_per_sample),
        "noise_std_min": round(float(np.min(noise_scale)), 6),
        "noise_std_max": round(float(np.max(noise_scale)), 6),
        "global_scale_std": round(float(scale_std), 6),
        "global_shift_std_xy": round(float(shift_std_xy), 6),
        "global_shift_std_z": round(float(shift_std_z), 6),
        "landmark_dropout_prob": round(float(landmark_dropout_prob), 6),
        "global_rotation_std_rad": round(float(rotation_std_rad), 6),
        "global_tilt_std_rad": round(float(tilt_std_rad), 6),
    }


def _build_eda_snapshot(
    xs: np.ndarray,
    labels: list[str],
    rng: np.random.Generator,
    *,
    point_kinds: list[str] | None = None,
    max_scatter_points: int = 1200,
) -> dict:
    xs = np.asarray(xs, dtype=np.float32)
    unique_labels = sorted({label for label in labels if label})
    if xs.ndim != 2 or xs.shape[0] == 0 or not unique_labels:
        return {
            "sample_count": int(xs.shape[0]) if xs.ndim == 2 else 0,
            "pose_count": len(unique_labels),
            "nearest_neighbor_pose_accuracy": 0.0,
            "mean_within_spread": 0.0,
            "mean_nearest_distance": 0.0,
            "mean_separation_score": 0.0,
            "median_separation_score": 0.0,
            "top_overlap_risks": [],
            "pca": {"explained_variance_ratio": [0.0, 0.0], "points": []},
        }

    grouped_indices: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        grouped_indices.setdefault(label, []).append(index)

    centroids: dict[str, np.ndarray] = {}
    within_spreads: dict[str, float] = {}
    for label in unique_labels:
        pose_x = xs[grouped_indices[label]]
        centroid = pose_x.mean(axis=0)
        centroids[label] = centroid
        within_spreads[label] = float(np.mean(np.linalg.norm(pose_x - centroid, axis=1)))

    centroid_matrix = np.stack([centroids[label] for label in unique_labels], axis=0)
    centroid_distances = pairwise_distances(centroid_matrix, metric="euclidean")

    nearest_pose: dict[str, str] = {}
    nearest_distance: dict[str, float] = {}
    separation_score: dict[str, float] = {}
    for pose_index, label in enumerate(unique_labels):
        distances = centroid_distances[pose_index].copy()
        distances[pose_index] = np.inf
        nearest_idx = int(np.argmin(distances))
        nearest_pose[label] = unique_labels[nearest_idx]
        nearest_distance[label] = float(distances[nearest_idx])
        separation_score[label] = nearest_distance[label] / max(within_spreads[label], 1e-6)

    sample_distance_matrix = pairwise_distances(xs, metric="euclidean")
    np.fill_diagonal(sample_distance_matrix, np.inf)
    nearest_sample_index = np.argmin(sample_distance_matrix, axis=1)
    nearest_sample_labels = [labels[index] for index in nearest_sample_index.tolist()]
    nn_accuracy = float(np.mean(np.asarray(nearest_sample_labels) == np.asarray(labels)))

    pose_nn_accuracy: dict[str, float] = {}
    for label in unique_labels:
        indices = grouped_indices[label]
        pose_nn_accuracy[label] = float(np.mean([1.0 if nearest_sample_labels[idx] == label else 0.0 for idx in indices]))

    overlap_rows = [
        {
            "pose": label,
            "nearest_pose": nearest_pose[label],
            "count": int(len(grouped_indices[label])),
            "within_pose_spread": round(within_spreads[label], 6),
            "nearest_centroid_distance": round(nearest_distance[label], 6),
            "separation_ratio": round(separation_score[label], 6),
            "nearest_neighbor_accuracy": round(pose_nn_accuracy[label], 6),
        }
        for label in unique_labels
    ]
    overlap_rows.sort(key=lambda item: (item["separation_ratio"], item["nearest_neighbor_accuracy"]))

    point_kinds = point_kinds or ["base"] * xs.shape[0]
    pca_points: list[dict] = []
    explained_variance_ratio = [0.0, 0.0]
    if xs.shape[0] >= 2 and xs.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=EDA_RANDOM_SEED)
        coords = pca.fit_transform(xs)
        explained_variance_ratio = [round(float(value), 6) for value in pca.explained_variance_ratio_[:2]]
        sample_indices = _sample_scatter_indices(labels, point_kinds, rng, max_points=max_scatter_points)
        pca_points = [
            {
                "pose": labels[index],
                "kind": point_kinds[index],
                "x": round(float(coords[index, 0]), 6),
                "y": round(float(coords[index, 1]), 6),
            }
            for index in sample_indices
        ]

    spread_values = np.asarray([within_spreads[label] for label in unique_labels], dtype=np.float64)
    nearest_values = np.asarray([nearest_distance[label] for label in unique_labels], dtype=np.float64)
    separation_values = np.asarray([separation_score[label] for label in unique_labels], dtype=np.float64)
    return {
        "sample_count": int(xs.shape[0]),
        "pose_count": int(len(unique_labels)),
        "nearest_neighbor_pose_accuracy": round(nn_accuracy, 6),
        "mean_within_spread": round(float(np.mean(spread_values)), 6),
        "mean_nearest_distance": round(float(np.mean(nearest_values)), 6),
        "mean_separation_score": round(float(np.mean(separation_values)), 6),
        "median_separation_score": round(float(np.median(separation_values)), 6),
        "top_overlap_risks": overlap_rows[:12],
        "pca": {
            "explained_variance_ratio": explained_variance_ratio,
            "points": pca_points,
        },
    }


def _pose_centroid_map(xs: np.ndarray, labels: list[str]) -> dict[str, np.ndarray]:
    grouped: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        grouped.setdefault(label, []).append(index)
    return {
        label: np.asarray(xs[indices], dtype=np.float32).mean(axis=0)
        for label, indices in grouped.items()
        if indices
    }


def _save_snapshot_pca_plot(out_path: Path, snapshot: dict, title: str) -> None:
    points = [point for point in snapshot.get("pca", {}).get("points", []) if isinstance(point, dict)]
    if not points:
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.set_title(title)
        ax.text(0.5, 0.5, "No PCA points available", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return

    unique_labels = sorted({str(point.get("pose") or "") for point in points if str(point.get("pose") or "")})
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(unique_labels))))
    variance = snapshot.get("pca", {}).get("explained_variance_ratio", [0.0, 0.0])

    fig, ax = plt.subplots(figsize=(12.5, 9.5))
    for label in unique_labels:
        color = colors[label_to_idx[label] % len(colors)]
        aug_points = [point for point in points if point.get("pose") == label and point.get("kind") == "aug"]
        base_points = [point for point in points if point.get("pose") == label and point.get("kind") != "aug"]
        if aug_points:
            ax.scatter(
                [float(point["x"]) for point in aug_points],
                [float(point["y"]) for point in aug_points],
                s=12,
                alpha=0.18,
                marker=".",
                color=color,
                linewidths=0,
            )
        if base_points:
            ax.scatter(
                [float(point["x"]) for point in base_points],
                [float(point["y"]) for point in base_points],
                s=28,
                alpha=0.62,
                marker="o",
                color=color,
                edgecolors="white",
                linewidths=0.25,
            )
            cx = float(np.mean([float(point["x"]) for point in base_points]))
            cy = float(np.mean([float(point["y"]) for point in base_points]))
            ax.text(cx, cy, label, fontsize=7.5, color="black", ha="center", va="center")

    ax.set_title(title)
    ax.set_xlabel(f"PC1 ({float(variance[0] or 0.0) * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({float(variance[1] or 0.0) * 100:.1f}% var)")
    ax.grid(alpha=0.16)
    ax.text(
        0.01,
        0.01,
        "Base: cercle plein | Augmente: point diffus",
        transform=ax.transAxes,
        fontsize=9,
        ha="left",
        va="bottom",
        color="#334155",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_augmentation_comparison(out_path: Path, before: dict, after: dict) -> None:
    metrics = [
        ("1-NN accuracy", "nearest_neighbor_pose_accuracy", "Ratio"),
        ("Within spread", "mean_within_spread", "Distance"),
        ("Nearest centroid", "mean_nearest_distance", "Distance"),
        ("Separation score", "mean_separation_score", "Ratio"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    for ax, (title, key, ylabel) in zip(axes.flat, metrics):
        before_value = float(before.get(key) or 0.0)
        after_value = float(after.get(key) or 0.0)
        ax.bar(["Before", "After"], [before_value, after_value], color=["#0f766e", "#2563eb"], width=0.58)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("EDA before vs after augmentation")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_separability_chart(out_path: Path, pose_labels: list[str], ratios: list[float], nearest_distances: list[float], spreads: list[float]) -> None:
    x = np.arange(len(pose_labels))
    width = 0.27
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(x - width, spreads, width=width, label="Within-pose spread", color="#ef4444")
    ax.bar(x, nearest_distances, width=width, label="Nearest other centroid", color="#2563eb")
    ax.bar(x + width, ratios, width=width, label="Separation ratio", color="#16a34a")
    ax.set_title("Pose separation diagnostics")
    ax.set_xticks(x)
    ax.set_xticklabels(pose_labels, rotation=70, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_model_comparison(out_path: Path, candidates: list[dict]) -> None:
    labels = [str(item.get("label") or item.get("model_name") or "").strip() for item in candidates]
    val_mae = [float(item.get("cv_val_mae", {}).get("mean") or item.get("val_mae") or 0.0) for item in candidates]
    test_mae = [float(item.get("test_mae") or 0.0) for item in candidates]
    val_rmse = [float(item.get("cv_val_rmse", {}).get("mean") or item.get("val_rmse") or 0.0) for item in candidates]
    test_rmse = [float(item.get("test_rmse") or 0.0) for item in candidates]

    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * width, val_mae, width=width, label="CV val MAE", color="#0f766e")
    ax.bar(x - 0.5 * width, test_mae, width=width, label="Holdout test MAE", color="#14b8a6")
    ax.bar(x + 0.5 * width, val_rmse, width=width, label="CV val RMSE", color="#1d4ed8")
    ax.bar(x + 1.5 * width, test_rmse, width=width, label="Holdout test RMSE", color="#60a5fa")
    ax.set_title("Model comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Degrees")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_learning_curves(out_path: Path, history: list[dict], model_label: str) -> None:
    epochs = [int(point.get("epoch") or 0) for point in history]
    train_loss = [float(point.get("loss") or 0.0) for point in history]
    val_loss = [float(point.get("val_loss") or 0.0) for point in history]
    train_mae = [float(point.get("train_mae") or 0.0) for point in history]
    val_mae = [float(point.get("val_mae") or 0.0) for point in history]
    train_rmse = [float(point.get("train_rmse") or 0.0) for point in history]
    val_rmse = [float(point.get("val_rmse") or 0.0) for point in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(epochs, train_loss, label="train", color="#0f766e")
    axes[0].plot(epochs, val_loss, label="val", color="#dc2626")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    axes[1].plot(epochs, train_mae, label="train", color="#0f766e")
    axes[1].plot(epochs, val_mae, label="val", color="#dc2626")
    axes[1].set_title("MAE (deg)")
    axes[1].grid(alpha=0.2)
    axes[1].legend()

    axes[2].plot(epochs, train_rmse, label="train", color="#0f766e")
    axes[2].plot(epochs, val_rmse, label="val", color="#dc2626")
    axes[2].set_title("RMSE (deg)")
    axes[2].grid(alpha=0.2)
    axes[2].legend()

    fig.suptitle(f"Learning curves - {model_label}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze saved AI hand motor dataset and latest training session.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "ai-hand-training-dataset.json",
    )
    parser.add_argument(
        "--sessions",
        type=Path,
        default=ROOT / "data" / "motor-training-sessions.json",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=ROOT / "reports" / "ai-training" / "latest",
    )
    parser.add_argument("--hand", default="left")
    args = parser.parse_args()

    hand = str(args.hand or "").strip().lower()
    samples = _load_samples(args.dataset, hand)
    latest_session = _load_latest_session(args.sessions, hand)

    outdir = args.outdir / _slug(hand)
    outdir.mkdir(parents=True, exist_ok=True)

    xs = np.stack([sample["features"] for sample in samples], axis=0)
    ys = np.stack([sample["targets"] for sample in samples], axis=0)
    pose_labels = [sample["step_id"] for sample in samples]
    session_summary = latest_session.get("summary") if isinstance(latest_session, dict) and isinstance(latest_session.get("summary"), dict) else None
    session_augmentation = session_summary.get("augmentation") if isinstance(session_summary, dict) and isinstance(session_summary.get("augmentation"), dict) else {}
    copies_per_sample = int(session_augmentation.get("copies_per_sample") or AUG_COPIES_PER_SAMPLE)
    scale_std = float(session_augmentation.get("global_scale_std") or AUG_SCALE_STD)
    shift_std_xy = float(session_augmentation.get("global_shift_std_xy") or AUG_SHIFT_STD_XY)
    shift_std_z = float(session_augmentation.get("global_shift_std_z") or AUG_SHIFT_STD_Z)
    dropout_prob = float(session_augmentation.get("landmark_dropout_prob") or AUG_DROPOUT_PROB)
    rotation_std_rad = float(session_augmentation.get("global_rotation_std_rad") or AUG_ROTATION_STD_RAD)
    tilt_std_rad = float(session_augmentation.get("global_tilt_std_rad") or AUG_TILT_STD_RAD)

    augmentation_rng = np.random.default_rng(EDA_RANDOM_SEED)
    xs_augmented, ys_augmented, augmentation_meta = _augment_features(
        xs,
        ys,
        augmentation_rng,
        copies_per_sample=copies_per_sample,
        scale_std=scale_std,
        shift_std_xy=shift_std_xy,
        shift_std_z=shift_std_z,
        landmark_dropout_prob=dropout_prob,
        rotation_std_rad=rotation_std_rad,
        tilt_std_rad=tilt_std_rad,
    )
    augmented_pose_labels = pose_labels * (1 + int(augmentation_meta["copies_per_sample"]))
    augmented_point_kinds = ["base"] * len(pose_labels) + ["aug"] * max(0, len(xs_augmented) - len(xs))
    eda_before = _build_eda_snapshot(
        xs,
        pose_labels,
        np.random.default_rng(EDA_RANDOM_SEED),
        point_kinds=["base"] * len(pose_labels),
    )
    eda_after = _build_eda_snapshot(
        xs_augmented,
        augmented_pose_labels,
        np.random.default_rng(EDA_RANDOM_SEED),
        point_kinds=augmented_point_kinds,
    )
    base_centroids = _pose_centroid_map(xs, pose_labels)
    augmented_centroids = _pose_centroid_map(xs_augmented, augmented_pose_labels)
    centroid_drifts = [
        float(np.linalg.norm(augmented_centroids[label] - base_centroids[label]))
        for label in sorted(base_centroids)
        if label in augmented_centroids
    ]
    augmentation_meta["centroid_drift_mean"] = round(float(np.mean(centroid_drifts)), 6) if centroid_drifts else 0.0
    augmentation_meta["centroid_drift_max"] = round(float(np.max(centroid_drifts)), 6) if centroid_drifts else 0.0

    unique_pose_labels = sorted(set(pose_labels))
    pose_counts = {label: pose_labels.count(label) for label in unique_pose_labels}
    pose_centroids = {
        label: xs[np.asarray([item == label for item in pose_labels])].mean(axis=0)
        for label in unique_pose_labels
    }
    pose_target_means = np.stack(
        [ys[np.asarray([item == label for item in pose_labels])].mean(axis=0) for label in unique_pose_labels],
        axis=0,
    )
    centroid_matrix = np.stack([pose_centroids[label] for label in unique_pose_labels], axis=0)
    centroid_distances = pairwise_distances(centroid_matrix, metric="euclidean")

    within_pose_spread: dict[str, float] = {}
    nearest_other_pose: dict[str, str] = {}
    nearest_centroid_distance: dict[str, float] = {}
    separation_ratio: dict[str, float] = {}
    for pose_index, label in enumerate(unique_pose_labels):
        mask = np.asarray([item == label for item in pose_labels])
        pose_x = xs[mask]
        centroid = pose_centroids[label]
        spread = float(np.linalg.norm(pose_x - centroid, axis=1).mean())
        distances = centroid_distances[pose_index].copy()
        distances[pose_index] = np.inf
        nearest_idx = int(np.argmin(distances))
        nearest = unique_pose_labels[nearest_idx]
        nearest_distance = float(distances[nearest_idx])
        within_pose_spread[label] = spread
        nearest_other_pose[label] = nearest
        nearest_centroid_distance[label] = nearest_distance
        separation_ratio[label] = nearest_distance / max(spread, 1e-6)

    finger_stability_rows = []
    finger_separation_rows = []
    for label in unique_pose_labels:
        mask = np.asarray([item == label for item in pose_labels])
        pose_x = xs[mask]
        centroid = pose_centroids[label]
        finger_stability = []
        finger_separation = []
        for finger_name, landmark_ids in FINGER_LANDMARKS.items():
            dims = _finger_dims(landmark_ids)
            pose_centroid = centroid[dims]
            finger_spread = float(np.linalg.norm(pose_x[:, dims] - pose_centroid, axis=1).mean())
            nearest_label = nearest_other_pose[label]
            nearest_pose_centroid = pose_centroids[nearest_label][dims]
            nearest_distance = float(np.linalg.norm(pose_centroid - nearest_pose_centroid))
            finger_stability.append(finger_spread)
            finger_separation.append(nearest_distance / max(finger_spread, 1e-6))
        finger_stability_rows.append(finger_stability)
        finger_separation_rows.append(finger_separation)

    finger_stability_matrix = np.asarray(finger_stability_rows, dtype=np.float32)
    finger_separation_matrix = np.asarray(finger_separation_rows, dtype=np.float32)

    sample_distance_matrix = pairwise_distances(xs, metric="euclidean")
    np.fill_diagonal(sample_distance_matrix, np.inf)
    nearest_sample_index = np.argmin(sample_distance_matrix, axis=1)
    nearest_sample_labels = [pose_labels[index] for index in nearest_sample_index.tolist()]
    nn_accuracy = float(np.mean(np.asarray(nearest_sample_labels) == np.asarray(pose_labels)))

    confusion_counts: dict[tuple[str, str], int] = {}
    pose_nn_accuracy: dict[str, float] = {}
    for label in unique_pose_labels:
        mask = np.asarray([item == label for item in pose_labels])
        correct = np.mean(np.asarray([nearest_sample_labels[i] == label for i, active in enumerate(mask) if active]))
        pose_nn_accuracy[label] = float(correct)
    for actual, predicted in zip(pose_labels, nearest_sample_labels):
        if actual == predicted:
            continue
        key = tuple(sorted((actual, predicted)))
        confusion_counts[key] = confusion_counts.get(key, 0) + 1
    overlap_risks = [
        {
            "pose": label,
            "nearest_pose": nearest_other_pose[label],
            "within_pose_spread": round(within_pose_spread[label], 6),
            "nearest_centroid_distance": round(nearest_centroid_distance[label], 6),
            "separation_ratio": round(separation_ratio[label], 6),
            "nearest_neighbor_accuracy": round(pose_nn_accuracy[label], 6),
        }
        for label in unique_pose_labels
    ]
    overlap_risks.sort(key=lambda item: (item["separation_ratio"], item["nearest_neighbor_accuracy"]))

    top_confusions = [
        {"pose_a": key[0], "pose_b": key[1], "count": count}
        for key, count in sorted(confusion_counts.items(), key=lambda item: item[1], reverse=True)[:12]
    ]

    _save_bar_pose_counts(
        outdir / "pose_counts.png",
        unique_pose_labels,
        [pose_counts[label] for label in unique_pose_labels],
    )
    _save_heatmap(
        outdir / "motor_targets_heatmap.png",
        pose_target_means,
        [f"motor_{idx}" for idx in range(pose_target_means.shape[1])],
        unique_pose_labels,
        "Mean motor targets by pose",
        "Degrees",
    )
    _save_snapshot_pca_plot(outdir / "pose_pca.png", eda_before, "PCA of captured pose features")
    _save_snapshot_pca_plot(outdir / "pose_pca_before_augmentation.png", eda_before, "PCA before augmentation")
    _save_snapshot_pca_plot(outdir / "pose_pca_after_augmentation.png", eda_after, "PCA after augmentation")
    _save_augmentation_comparison(outdir / "augmentation_eda_comparison.png", eda_before, eda_after)
    _save_heatmap(
        outdir / "pose_centroid_distances.png",
        centroid_distances,
        unique_pose_labels,
        unique_pose_labels,
        "Centroid distances between poses",
        "Euclidean distance",
    )
    _save_separability_chart(
        outdir / "pose_separation.png",
        unique_pose_labels,
        [separation_ratio[label] for label in unique_pose_labels],
        [nearest_centroid_distance[label] for label in unique_pose_labels],
        [within_pose_spread[label] for label in unique_pose_labels],
    )
    _save_heatmap(
        outdir / "finger_stability_heatmap.png",
        finger_stability_matrix,
        list(FINGER_LANDMARKS.keys()),
        unique_pose_labels,
        "Within-pose finger spread",
        "Mean centroid distance",
    )
    _save_heatmap(
        outdir / "finger_separation_heatmap.png",
        finger_separation_matrix,
        list(FINGER_LANDMARKS.keys()),
        unique_pose_labels,
        "Finger separation ratio against nearest confusing pose",
        "Ratio",
    )

    if isinstance(latest_session, dict):
        if isinstance(session_summary, dict):
            candidates = [
                item
                for item in session_summary.get("candidates", [])
                if isinstance(item, dict) and str(item.get("status") or "") == "done"
            ]
            if candidates:
                _save_model_comparison(outdir / "model_comparison.png", candidates)
            best_name = str(session_summary.get("model_name") or "").strip().lower()
            best_candidate = next(
                (
                    item
                    for item in candidates
                    if str(item.get("model_name") or "").strip().lower() == best_name
                ),
                candidates[0] if candidates else None,
            )
            if isinstance(best_candidate, dict):
                history = [point for point in best_candidate.get("history", []) if isinstance(point, dict) and point.get("epoch")]
                if history:
                    _save_learning_curves(
                        outdir / "best_model_learning_curves.png",
                        history,
                        str(best_candidate.get("label") or best_candidate.get("model_name") or "best model"),
                    )

    summary = {
        "hand": hand,
        "sample_count": len(samples),
        "pose_count": len(unique_pose_labels),
        "feature_count": int(xs.shape[1]),
        "target_count": int(ys.shape[1]),
        "nearest_neighbor_pose_accuracy": round(nn_accuracy, 6),
        "pose_counts": pose_counts,
        "top_overlap_risks": overlap_risks[:10],
        "top_confusions": top_confusions,
        "finger_stability_mean": {
            finger: round(float(finger_stability_matrix[:, idx].mean()), 6)
            for idx, finger in enumerate(FINGER_LANDMARKS.keys())
        },
        "finger_separation_mean": {
            finger: round(float(finger_separation_matrix[:, idx].mean()), 6)
            for idx, finger in enumerate(FINGER_LANDMARKS.keys())
        },
        "eda": {
            "before": eda_before,
            "after": eda_after,
            "augmentation": augmentation_meta,
        },
        "latest_training_session": None,
    }
    if isinstance(session_summary, dict) and isinstance(latest_session, dict):
        summary["latest_training_session"] = {
            "session_id": str(latest_session.get("session_id") or ""),
            "created_at": str(latest_session.get("created_at") or ""),
            "best_model": str(session_summary.get("model_label") or session_summary.get("model_name") or ""),
            "train_mae": session_summary.get("train_mae"),
            "val_mae": session_summary.get("val_mae"),
            "test_mae": session_summary.get("test_mae"),
            "train_rmse": session_summary.get("train_rmse"),
            "val_rmse": session_summary.get("val_rmse"),
            "test_rmse": session_summary.get("test_rmse"),
            "cv_fold_count": session_summary.get("cv_fold_count"),
            "cv_repeat_count": session_summary.get("cv_repeat_count"),
            "cv_run_count": session_summary.get("cv_run_count"),
            "validation_strategy": session_summary.get("validation_strategy"),
            "artifact_path": session_summary.get("artifact_path"),
        }

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))

    report_lines = [
        f"# AI Hand Training EDA ({hand})",
        "",
        f"- Samples: {len(samples)}",
        f"- Poses: {len(unique_pose_labels)}",
        f"- Features per sample: {xs.shape[1]}",
        f"- Motor targets per sample: {ys.shape[1]}",
        f"- 1-NN pose determinism accuracy: {nn_accuracy * 100:.2f}%",
        "",
        "## Main findings",
    ]
    for item in overlap_risks[:5]:
        report_lines.append(
            f"- {item['pose']} is closest to {item['nearest_pose']} with separation ratio {item['separation_ratio']:.2f} and 1-NN accuracy {item['nearest_neighbor_accuracy'] * 100:.1f}%."
        )
    report_lines.append("")
    report_lines.append("## Augmentation impact")
    report_lines.append(
        f"- Before augmentation: {eda_before['sample_count']} samples, 1-NN pose accuracy {float(eda_before['nearest_neighbor_pose_accuracy']) * 100:.2f}%, mean separation {float(eda_before['mean_separation_score']):.3f}."
    )
    report_lines.append(
        f"- After augmentation: {eda_after['sample_count']} samples, 1-NN pose accuracy {float(eda_after['nearest_neighbor_pose_accuracy']) * 100:.2f}%, mean separation {float(eda_after['mean_separation_score']):.3f}."
    )
    report_lines.append(
        f"- Augmentation config: x{1 + int(augmentation_meta['copies_per_sample'])} dataset size, scale std {float(augmentation_meta['global_scale_std']):.3f}, XY shift std {float(augmentation_meta['global_shift_std_xy']):.3f}, Z shift std {float(augmentation_meta['global_shift_std_z']):.3f}, rotation std {float(augmentation_meta.get('global_rotation_std_rad') or 0.0):.3f} rad, tilt std {float(augmentation_meta.get('global_tilt_std_rad') or 0.0):.3f} rad, landmark dropout {float(augmentation_meta['landmark_dropout_prob']):.3f}."
    )
    report_lines.append(
        f"- Pose centroid drift after augmentation: mean {float(augmentation_meta['centroid_drift_mean']):.4f}, max {float(augmentation_meta['centroid_drift_max']):.4f}. Le 1-NN apres augmentation est a lire avec prudence car les echantillons synthetiques restent tres proches des originaux."
    )
    if top_confusions:
        report_lines.append("")
        report_lines.append("## Most confused pose pairs")
        for item in top_confusions[:6]:
            report_lines.append(f"- {item['pose_a']} vs {item['pose_b']}: {item['count']} nearest-neighbor confusions")
    if summary["latest_training_session"]:
        session = summary["latest_training_session"]
        report_lines.append("")
        report_lines.append("## Latest training session")
        report_lines.append(f"- Session: {session['session_id']}")
        report_lines.append(f"- Best model: {session['best_model']}")
        report_lines.append(f"- CV validation MAE: {float(session['val_mae'] or 0.0):.3f} deg")
        report_lines.append(f"- Holdout test MAE: {float(session['test_mae'] or 0.0):.3f} deg")
        report_lines.append(f"- CV protocol: {session['cv_repeat_count']} repeats x {session['cv_fold_count']} folds")
        report_lines.append(f"- Strategy: {session['validation_strategy']}")

    (outdir / "REPORT.md").write_text("\n".join(report_lines) + "\n")
    print(json.dumps({"ok": True, "outdir": str(outdir), "summary_path": str(outdir / 'summary.json')}, indent=2))


if __name__ == "__main__":
    main()
