"""Offline self-ensembling and multi-target supervision from MISC §3.3–3.4."""

import torch
import torch.nn.functional as F


def teacher_target_keys(batch):
    return zip(batch["scenario_id"], batch["track_id"], batch["timestamp"].tolist())


@torch.no_grad()
def cluster_teacher_predictions(trajectories, probabilities, num_targets, iterations=20):
    """Cluster full trajectories per agent and sum model probability mass per cluster."""
    points = trajectories.float().flatten(start_dim=2)
    probabilities = probabilities.float()
    if not 1 <= num_targets <= points.size(1):
        raise ValueError("num_targets must be between 1 and the number of teacher modes")

    rows = torch.arange(points.size(0), device=points.device)
    centers = [points[rows, probabilities.argmax(dim=1)]]
    nearest_distance = points.new_full(points.shape[:2], float("inf"))
    for _ in range(1, num_targets):
        distance = (points - centers[-1][:, None]).square().sum(dim=-1)
        nearest_distance = torch.minimum(nearest_distance, distance)
        centers.append(points[rows, nearest_distance.argmax(dim=1)])
    centers = torch.stack(centers, dim=1)

    for _ in range(iterations):
        assignments = F.one_hot(torch.cdist(points, centers).argmin(dim=-1), num_targets)
        membership = assignments.transpose(1, 2).float()
        counts = membership.sum(dim=-1, keepdim=True)
        means = (membership @ points) / counts.clamp_min(1)
        centers = torch.where(counts > 0, means, centers)

    assignments = F.one_hot(torch.cdist(points, centers).argmin(dim=-1), num_targets)
    confidence = (assignments * probabilities.unsqueeze(-1)).sum(dim=1)
    confidence = confidence / confidence.sum(dim=1, keepdim=True)
    return centers.reshape(points.size(0), num_targets, *trajectories.shape[2:]), confidence


def teacher_target_loss(output, targets, confidence):
    """Keep existing GT supervision and add confidence-weighted pseudo-target losses."""
    refined = output["new_y_hat"].float()
    coarse = output["y_hat"].float()
    targets = targets.detach().float()
    confidence = confidence.detach().float()

    with torch.no_grad():
        displacement = (refined[:, None] - targets[:, :, None]).norm(dim=-1).mean(dim=-1)
        winner = displacement.argmin(dim=-1)
        target_probabilities = (-displacement).softmax(dim=-1)

    rows = torch.arange(refined.size(0), device=refined.device)[:, None]
    refined_loss = F.smooth_l1_loss(refined[rows, winner], targets, reduction="none")
    coarse_loss = F.smooth_l1_loss(coarse[rows, winner], targets, reduction="none")
    scores = output["new_pi"].float().softmax(dim=-1)
    classification_loss = F.smooth_l1_loss(
        scores[:, None].expand_as(target_probabilities), target_probabilities, reduction="none"
    ).mean(dim=-1)
    regression_loss = (refined_loss + coarse_loss).mean(dim=(-2, -1))
    return ((classification_loss + regression_loss) * confidence).sum(dim=1).mean()
