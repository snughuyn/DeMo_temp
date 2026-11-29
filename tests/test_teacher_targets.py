import unittest

import torch

from src.utils.teacher_targets import cluster_teacher_predictions, teacher_target_loss
from src.utils.temporal_consistency import compute_temporal_loss


class TeacherTargetTest(unittest.TestCase):
    def test_clusters_preserve_teacher_probability_mass(self):
        points = torch.tensor([0.0, 2.0, 10.0, 12.0])
        trajectories = points.view(1, 4, 1, 1).expand(-1, -1, 3, 2)
        centers, confidence = cluster_teacher_predictions(
            trajectories, torch.tensor([[0.5, 0.1, 0.2, 0.2]]), num_targets=2
        )
        torch.testing.assert_close(centers[0, :, 0, 0], torch.tensor([1.0, 11.0]))
        torch.testing.assert_close(confidence, torch.tensor([[0.6, 0.4]]))

    def test_teacher_loss_updates_both_student_heads(self):
        points = torch.tensor([0.0, 10.0]).view(1, 2, 1, 1)
        refined = points.expand(-1, -1, 3, 2).clone().requires_grad_()
        coarse = refined.detach().clone().requires_grad_()
        scores = torch.zeros(1, 2, requires_grad=True)
        targets = (refined.detach() + 1).requires_grad_()
        confidence = torch.tensor([[0.75, 0.25]], requires_grad=True)

        teacher_target_loss(
            {"new_y_hat": refined, "y_hat": coarse, "new_pi": scores}, targets, confidence
        ).backward()

        for student in (refined, coarse, scores):
            self.assertGreater(student.grad.abs().sum().item(), 0.0)
        self.assertIsNone(targets.grad)
        self.assertIsNone(confidence.grad)

    def test_temporal_loss_requires_gradient_only_for_current_frame(self):
        current = torch.zeros(1, 1, 3, 2, requires_grad=True)
        next_frame = torch.ones(1, 1, 3, 2, requires_grad=True)
        pose = {"track_id": ["agent"], "origin": torch.zeros(1, 2), "theta": torch.zeros(1)}
        loss = compute_temporal_loss({"y_hat": current}, {"y_hat": next_frame}, pose, pose)

        loss.backward()

        self.assertGreater(current.grad.abs().sum().item(), 0.0)
        self.assertIsNone(next_frame.grad)


if __name__ == "__main__":
    unittest.main()
