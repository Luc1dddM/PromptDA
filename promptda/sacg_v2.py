"""Experimental frozen-PromptDA metric residual adapter (depths in metres)."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from promptda.sacg import PromptDASACG, _depthwise_gaussian_init
from promptda.model.config import model_configs
from promptda.promptda import PromptDA


def sparse_residual(sparse, coarse, min_depth=0.01, max_depth=20.0, clip=2.0):
    """Sample coarse at sparse pixel centres; splat only actual samples onto its grid.

    The coordinate mapping follows align_corners=False. Colliding samples are
    averaged, never interpolated across empty pixels. Inputs must share a camera
    field of view and be registered; this cannot be inferred from tensor shape.
    """
    b, _, hs, ws = sparse.shape
    h, w = coarse.shape[-2:]
    valid = torch.isfinite(sparse) & (sparse > min_depth) & (sparse <= max_depth)
    safe = torch.where(valid, sparse, torch.zeros_like(sparse))
    sampled = F.interpolate(coarse, size=(hs, ws), mode='bilinear', align_corners=False)
    valid = valid & torch.isfinite(sampled) & (sampled > 0)
    residual = torch.where(valid, safe - sampled, torch.zeros_like(safe)).clamp(-clip, clip)
    yy = ((torch.arange(hs, device=sparse.device) + .5) * h / hs).floor().long().clamp(max=h-1)
    xx = ((torch.arange(ws, device=sparse.device) + .5) * w / ws).floor().long().clamp(max=w-1)
    indices = (yy[:, None] * w + xx[None, :]).reshape(1, -1).expand(b, -1)
    counts = coarse.new_zeros(b, h*w).scatter_add(1, indices, valid.reshape(b, -1).to(coarse.dtype))
    sums = coarse.new_zeros(b, h*w).scatter_add(1, indices, residual.reshape(b, -1))
    depths = coarse.new_zeros(b, h*w).scatter_add(1, indices, torch.where(valid, safe, 0).reshape(b, -1))
    mask = (counts > 0).to(coarse.dtype)
    return (sums / counts.clamp_min(1)).reshape(b, 1, h, w), mask.reshape(b, 1, h, w), (depths / counts.clamp_min(1)).reshape(b, 1, h, w)


def block(cin, cout, stride=1, dilation=1, norm='group'):
    groups = next(g for g in (8, 4, 2, 1) if cout % g == 0)
    normalization = nn.GroupNorm(groups, cout) if norm == 'group' else nn.BatchNorm2d(cout)
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation,
                                   dilation=dilation, padding_mode='replicate', bias=False),
                         normalization, nn.ReLU(inplace=True))


class SACGv2(nn.Module):
    def __init__(self, dpt_channels, width=32, feature_channels=16, norm='group',
                 use_features=True, feature_projection=True, use_residual=True,
                 raw_sparse=False, multiscale=True, gated=True, correction='additive',
                 correction_bound=1.0, residual_clip=2.0, max_depth=20.0):
        super().__init__()
        if correction not in ('additive', 'log') or correction_bound <= 0 or residual_clip <= 0:
            raise ValueError('Invalid correction mode or bound')
        self.use_features, self.use_residual, self.raw_sparse = use_features, use_residual, raw_sparse
        self.multiscale, self.gated, self.correction = multiscale, gated, correction
        self.correction_bound, self.residual_clip, self.max_depth = correction_bound, residual_clip, max_depth
        self.feature_projection = feature_projection
        if use_features:
            if feature_projection:
                groups = next(g for g in (8, 4, 2, 1) if feature_channels % g == 0)
                self.project = nn.Sequential(nn.Conv2d(dpt_channels, feature_channels, 1, bias=False),
                                             nn.GroupNorm(groups, feature_channels), nn.ReLU(inplace=True),
                                             block(feature_channels, feature_channels, norm=norm))
            else:
                self.project = nn.Identity()
                feature_channels = dpt_channels
        else:
            feature_channels = 0
        cin = 4 + feature_channels + (2 if use_residual else 0) + int(raw_sparse)
        self.stem = block(cin, width, norm=norm)
        if multiscale:
            self.down1 = block(width, width, stride=2, norm=norm)
            self.down2 = block(width, width, stride=2, norm=norm)
            self.context = nn.Sequential(*(block(width, width, dilation=d, norm=norm) for d in (1, 2, 4, 8)))
            self.fuse = block(width * 2, width, norm=norm)
        else:
            self.context = nn.Sequential(*(block(width, width, norm=norm) for _ in range(3)))
        self.head = nn.Conv2d(width, 1, 3, padding=1, padding_mode='replicate')
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Preserve the baseline learned signed confidence filter and its min/max scaling.
        self.lidar_filter = nn.Conv2d(1, 1, 31, padding=15, padding_mode='replicate', bias=False)
        _depthwise_gaussian_init(self.lidar_filter)
        self.gate_net = nn.Sequential(block(3, 16, norm=norm), nn.Conv2d(16, 1, 3, padding=1, padding_mode='replicate')) if gated else None

    def forward(self, rgb, sparse, d_coarse, dpt_feat=None):
        if rgb.shape[-2:] != d_coarse.shape[-2:]:
            raise ValueError('RGB and coarse depth must be aligned')
        residual, mask, sparse_grid = sparse_residual(sparse, d_coarse, max_depth=self.max_depth, clip=self.residual_clip)
        inputs = [rgb, d_coarse]
        if self.use_residual:
            inputs += [residual, mask]
        if self.raw_sparse:
            inputs.append(sparse_grid)
        if self.use_features:
            if dpt_feat is None:
                raise ValueError('DPT features required')
            feat = self.project(dpt_feat)
            inputs.append(F.interpolate(feat, size=d_coarse.shape[-2:], mode='bilinear', align_corners=True))
        x = self.stem(torch.cat(inputs, 1))
        if self.multiscale:
            ctx = self.context(self.down2(self.down1(x)))
            x = self.fuse(torch.cat([x, F.interpolate(ctx, size=x.shape[-2:], mode='bilinear', align_corners=False)], 1))
        else:
            x = self.context(x)
        delta = self.correction_bound * torch.tanh(self.head(x) / self.correction_bound)
        # Reuse the baseline's gradient-consistency signal and field semantics.
        from promptda.sacg import SACGModule
        c_grad, edge = SACGModule.compute_gradient_consistency(self, rgb, d_coarse)
        density = self.lidar_filter(mask)
        density = density - density.amin(dim=(-2, -1), keepdim=True)
        density = (density / density.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)).clamp(0, 1)
        gate = torch.sigmoid(self.gate_net(torch.cat([c_grad, density, d_coarse], 1))) if self.gated else torch.ones_like(d_coarse)
        applied = gate * delta
        refined = (d_coarse + applied).clamp_min(1e-6) if self.correction == 'additive' else d_coarse.clamp_min(1e-6) * torch.exp(applied)
        return dict(refined_depth=refined, coarse_depth=d_coarse, gate_map=gate, c_grad=c_grad,
                    f_lidar=density, delta_depth=delta, edge_strength=edge, dpt_feat=dpt_feat,
                    sparse_residual=residual, sparse_mask=mask)


class PromptDASACGv2(PromptDASACG):
    @classmethod
    def from_pretrained(cls, encoder='vitl', promptda_ckpt=None, dpt_variant='legacy', **kwargs):
        backbone = PromptDA.from_pretrained(pretrained_model_name_or_path=promptda_ckpt, encoder=encoder,
                                            use_mlf=False, dpt_variant=dpt_variant)
        return cls(backbone, SACGv2(dpt_channels=model_configs[encoder]['features'] // 2, **kwargs))

    def forward(self, rgb, sparse_depth):
        self._feat_cache['dpt_feat'] = None
        with torch.no_grad():
            coarse = self.promptda(rgb, sparse_depth)
        return self.sacg(rgb, sparse_depth, coarse, self._feat_cache['dpt_feat'])


class SACGv2Loss(nn.Module):
    def __init__(self, grad_weight=0.1, rel_weight=0., residual_weight=0., scales=(1, 2, 4), max_depth=float('inf')):
        super().__init__()
        self.grad_weight, self.rel_weight, self.residual_weight = grad_weight, rel_weight, residual_weight
        self.scales, self.max_depth = scales, max_depth

    def forward(self, refined_depth, coarse_depth, target, valid_mask, **kwargs):
        valid = valid_mask.bool() & torch.isfinite(target) & (target > .01) & (target <= self.max_depth)
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        def mean(x, mask):
            return torch.where(mask, x, torch.zeros_like(x)).sum() / mask.sum().clamp_min(1)
        main = mean((refined_depth - safe_target).abs(), valid)
        rel = mean((refined_depth - safe_target).abs() / safe_target.clamp_min(.01), valid)
        reg = mean(F.smooth_l1_loss(refined_depth, coarse_depth, reduction='none'), valid)
        grad = refined_depth.sum() * 0
        terms = 0
        # Strided comparisons avoid averaging invalid values into valid pixels.
        for s in self.scales:
            p, t, m = refined_depth[..., ::s, ::s], safe_target[..., ::s, ::s], valid[..., ::s, ::s]
            for dim in (-1, -2):
                if p.shape[dim] < 2:
                    continue
                a, b = [slice(None)] * 4, [slice(None)] * 4
                a[dim], b[dim] = slice(1, None), slice(None, -1)
                a, b = tuple(a), tuple(b)
                grad = grad + mean(((p[a]-p[b])-(t[a]-t[b])).abs(), m[a] & m[b])
                terms += 1
        grad = grad / max(terms, 1)
        total = main + self.grad_weight * grad + self.rel_weight * rel + self.residual_weight * reg
        return total, {'L_main': main.item(), 'L_grad': grad.item(), 'L_rel': rel.item(),
                       'L_residual': reg.item(), 'loss_total': total.item()}
