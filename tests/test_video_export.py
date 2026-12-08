import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict as Fields

from test_spar import render_video_with_semantic, semantic_labels_to_color


class Decoder:
    def decode_to_logits(self, features, labels):
        assert labels == ["floor", "window"]
        return torch.cat((features, -features), dim=1)


class Model:
    lseg_model = Decoder()

    def render_views(self, tokens, pose, intrinsics, moment_scale):
        x = pose[0, 0, 3] + tokens[0, 0, 0]
        return Fields(rendered_images=x.expand(1, 1, 3, 8, 8),
                      rendered_sem_features=x.expand(1, 1, 4, 4))


class VideoExportTests(unittest.TestCase):
    def test_video_and_scores_use_requested_batch_and_cameras(self):
        poses = torch.eye(4).repeat(2, 4, 1, 1)
        poses[1, :, 0, 3] = torch.tensor([20., -1., 1., 21.])
        k = torch.tensor([1., 1., .5, .5]).expand(2, 4, 4)
        scene = Fields(c2w=poses, fxfycxcy=k, scene_tokens=torch.tensor([[[10.]], [[.25]]]),
                       input_idx=torch.tensor([[0, 3], [0, 3]]),
                       target_idx=torch.tensor([[1, 2], [1, 2]]), moment_scale=None)
        with tempfile.TemporaryDirectory() as d:
            rgb, labels = render_video_with_semantic(Model(), scene, 5, False,
                                                      ["floor", "window"], 1, d)
            with np.load(Path(d) / "0001_cameras.npz") as meta:
                self.assertEqual(meta["labels"].tolist(), ["floor", "window"])
                np.testing.assert_array_equal(meta["input_c2w"][:,0,3], [20, 21])
                loc = meta["c2w"][:,0,3] + .25
            scores = np.load(Path(d) / "0001_logits.npy")
            self.assertEqual(scores.shape, (5, 2, 2, 2))
            self.assertEqual(scores.dtype, np.float16)
            np.testing.assert_allclose(scores[:,0,1,1], loc)
            np.testing.assert_allclose(rgb[:,2,5,5].numpy(), loc)
            np.testing.assert_array_equal(labels[:,3,6].numpy(), scores[:,:,1,1].argmax(1)+1)

    def test_extra_prompts_receive_distinct_colors(self):
        out = semantic_labels_to_color(np.array([[20, 21, 22]]))
        self.assertEqual(len(np.unique(out.reshape(-1, 3), axis=0)), 3)
