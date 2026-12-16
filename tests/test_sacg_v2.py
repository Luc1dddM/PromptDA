import io
import unittest
import torch
from promptda.sacg_v2 import SACGv2, SACGv2Loss, sparse_residual, PromptDASACGv2


torch.set_num_threads(1)

class TestSACGv2(unittest.TestCase):
    def test_alignment_and_invalid_values(self):
        coarse = torch.tensor([[[[1., 2.], [3., 4.]]]])
        sparse = torch.tensor([[[[1.5, float('nan')], [float('inf'), 4.]]]])
        residual, mask, raw = sparse_residual(sparse, coarse)
        torch.testing.assert_close(residual, torch.tensor([[[[.5, 0.], [0., 0.]]]]))
        torch.testing.assert_close(mask, torch.tensor([[[[1., 0.], [0., 1.]]]]))
        self.assertTrue(torch.isfinite(raw).all())
        # Downsampled sparse grid uses aligned pixel centres; no filling between samples.
        r, m, _ = sparse_residual(torch.tensor([[[[2.]]]]), torch.ones(1, 1, 4, 4))
        self.assertEqual(m.sum().item(), 1)
        self.assertEqual(r[0, 0, 2, 2].item(), 1)

    def test_identity_gradient_shapes_checkpoint(self):
        for mode in ('additive', 'log'):
            model = SACGv2(8, width=8, feature_channels=8, correction=mode)
            for h, w in ((31, 39), (32, 40)):
                rgb = torch.rand(2, 3, h, w)
                coarse = torch.rand(2, 1, h, w) + .5
                out = model(rgb, torch.zeros(2, 1, 8, 10), coarse, torch.rand(2, 8, 7, 9))
                torch.testing.assert_close(out['refined_depth'], coarse)
                self.assertEqual(out['refined_depth'].shape, coarse.shape)
                loss = (out['refined_depth'] - 2).abs().mean()
                loss.backward()
                self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
                optimizer = torch.optim.SGD(model.parameters(), lr=.01)
                optimizer.step(); optimizer.zero_grad()
                model(rgb, torch.zeros(2, 1, 8, 10), coarse, torch.rand(2, 8, 7, 9))['refined_depth'].mean().backward()
                self.assertGreater(model.stem[0].weight.grad.abs().sum().item(), 0)
                break
            buf = io.BytesIO(); torch.save(model.state_dict(), buf); buf.seek(0)
            clone = SACGv2(8, width=8, feature_channels=8, correction=mode)
            clone.load_state_dict(torch.load(buf, weights_only=True))
            for a, b in zip(model.parameters(), clone.parameters()): torch.testing.assert_close(a, b)

    def test_padding_constant_and_empty(self):
        model = SACGv2(8, width=8, feature_channels=8, use_features=False, gated=False)
        x = torch.ones(1, 1, 17, 19)
        r, m, _ = sparse_residual(x * 2, x)
        torch.testing.assert_close(r, x)
        torch.testing.assert_close(m, x)
        block = model.stem[0]
        result = block(torch.ones(1, block.in_channels, 17, 19))
        torch.testing.assert_close(result, result[..., :1, :1].expand_as(result), atol=1e-6, rtol=1e-5)
        out = model(torch.ones(1, 3, 17, 19), torch.zeros_like(x), x)
        self.assertTrue(torch.isfinite(out['refined_depth']).all())

    def test_loss_invalid_and_gradient(self):
        pred = torch.ones(1, 1, 8, 8, requires_grad=True)
        gt = torch.ones_like(pred); gt[..., 3, 3] = float('nan')
        loss, info = SACGv2Loss()(pred, pred.detach(), gt, torch.isfinite(gt))
        self.assertEqual(loss.item(), 0)
        loss.backward(); self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(info['L_grad'], 0)

    def test_wrapper_freezes_backbone(self):
        class Dummy(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.depth_head = torch.nn.Module(); self.depth_head.scratch = torch.nn.Module(); self.depth_head.scratch.output_conv1 = torch.nn.Conv2d(3, 8, 1)
            def forward(self, rgb, sparse):
                self.depth_head.scratch.output_conv1(rgb)
                return rgb[:, :1] + 1
        backbone = Dummy(); model = PromptDASACGv2(backbone, SACGv2(8, width=8, feature_channels=8))
        model.train(); self.assertFalse(backbone.training)
        self.assertFalse(any(p.requires_grad for p in backbone.parameters()))
        out = model(torch.rand(1,3,16,16), torch.ones(1,1,16,16))
        out['refined_depth'].sum().backward()
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))

if __name__ == '__main__': unittest.main()
