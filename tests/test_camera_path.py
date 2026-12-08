import unittest

import torch

from utils.camera_utils import sample_camera_path


class CameraPathTests(unittest.TestCase):
    def setUp(self):
        self.p = torch.eye(4).repeat(3, 1, 1)
        self.p[:, 0, 3] = torch.tensor([0., 1., 4.])
        self.k = torch.tensor([[1., 1., .5, .5], [2., 2., .5, .5], [3., 3., .5, .5]])

    def test_allocation_and_intrinsics(self):
        p, k = sample_camera_path(self.p, self.k, 9)
        self.assertEqual(len(p), 9)
        self.assertTrue(torch.all(p[1:, 0, 3] > p[:-1, 0, 3]))
        knots = [p[:, 0, 3].sub(x).abs().argmin().item() for x in [0, 1, 4]]
        self.assertLess(knots[1], 4)
        torch.testing.assert_close(k[knots], self.k)
        torch.testing.assert_close(p[knots], self.p)

    def test_closed_and_duplicate(self):
        p, k = sample_camera_path(self.p[[0,0,1,2,0]], self.k[[0,0,1,2,0]], 11, True)
        self.assertEqual(len(k), 11)
        self.assertFalse(torch.equal(p[0], p[-1]))
        self.assertTrue(torch.all(p.diff(dim=0).abs().sum((1,2)) > 0))

    def test_rotation_only_and_stationary(self):
        p = self.p[:2].clone()
        p[1, :3, 3] = 0
        p[1, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
        path, _ = sample_camera_path(p, self.k[:2], 5)
        torch.testing.assert_close(path[[0,-1]], p)
        torch.testing.assert_close(torch.linalg.det(path[:,:3,:3]), torch.ones(5))
        path, _ = sample_camera_path(self.p[:1], self.k[:1], 5)
        torch.testing.assert_close(path, self.p[:1].expand(5,-1,-1))

    def test_short_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            sample_camera_path(self.p, self.k, 2)
