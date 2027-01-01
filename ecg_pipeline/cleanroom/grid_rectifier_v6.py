"""ECGParse v0.9.0 `0%-D0` MIT-Safe High-Resolution Sub-Pixel Precision Grid Rectifier (`ECGParseGridRectifierV6`).

100% pure clean-room MIT architecture backed by BSD-3-Clause `torchvision` ImageNet-1K
`ConvNeXt` (`convnext_base` default, optional `convnext_small` / `convnext_tiny`) with **ZERO BatchNorm**:
  - **Higher-resolution stride-1/2 skips (`fine_s1=32`, `fine_s2=64`)** designed for native
    `1024x1280` (Stage 1) -> `1440x1824` (Stage 2, ~`6.5 px/mm` = `~32.5 px` per 5-mm box on flatbeds,
    `1.60x` more pixels than `RectV5`'s `1152x1440`!).
  - **Expanded `ASPP(448)` + 3-layer Factorized Axial Self-Attention at `s32`** for long-range 5-mm
    phase propagation across severe 2D multi-fold accordion crumples, overhead glare hotspots, cast
    shadows, and low-resolution `2-4 px/mm` captures.
  - **11-channel stride-1 output (`maps: (B, 11, H, W)` — exact superset of `RectV5`'s 8 channels):**
      0: `paper_mask` logit
      1: `cos_x` pre-tanh (5-mm horizontal phase)
      2: `sin_x` pre-tanh (5-mm horizontal phase)
      3: `cos_y` pre-tanh (5-mm vertical phase)
      4: `sin_y` pre-tanh (5-mm vertical phase)
      5: `inter_hm` logit (sharp `sigma=1.50 px` 5-mm x 5-mm intersection heatmap)
      6: `grid_v` logit (5-mm vertical major gridline mask)
      7: `grid_h` logit (5-mm horizontal major gridline mask)
      8: `dx_sub_px` (`1.75 * tanh(...)`, continuous sub-pixel X offset in `[-1.75, +1.75]` px to true intersection!)
      9: `dy_sub_px` (`1.75 * tanh(...)`, continuous sub-pixel Y offset in `[-1.75, +1.75]` px to true intersection!)
     10: `log_var_xy` (clamped `[-4.0, +2.0]`, per-vertex heteroscedastic log-uncertainty for MAP confidence-weighted TPS!)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
import torchvision.models as tvm

from ecg_pipeline.cleanroom.grid_rectifier_v5 import (
    _ASPPGn,
    _AxialAttnLayer2D,
    _BACKBONE_DIMS,
    _ConvGnSiLU,
    _UpGnBlock,
)

RECT_V6_STAGE1_HW: tuple[int, int] = (1024, 1280)
RECT_V6_STAGE2_HW: tuple[int, int] = (1440, 1824)
RECT_V6_SUBPIX_SCALE: float = 1.75


class ECGParseGridRectifierV6(nn.Module):
    """Zero-BatchNorm ConvNeXt-Base + 3-Layer Axial Context + Sub-Pixel `(dx, dy, log_var)` ECG Grid Rectifier (100% MIT)."""

    def __init__(
        self,
        backbone: str = "convnext_base",
        *,
        pretrained: bool = True,
        ctx_dim: int = 448,
        axial_layers: int = 3,
        fine_ch: tuple[int, int] = (32, 64),
        use_grad_ckpt: bool = False,
        drop_path_rate: float = 0.10,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone)
        if self.backbone_name not in _BACKBONE_DIMS:
            raise ValueError(
                f"Unsupported RectifierV6 backbone={self.backbone_name!r}; expected one of {sorted(_BACKBONE_DIMS)}."
            )
        c4, c8, c16, c32 = _BACKBONE_DIMS[self.backbone_name]
        self.ctx_dim = int(ctx_dim)
        self.axial_layers_count = int(axial_layers)
        self.fine_ch = (int(fine_ch[0]), int(fine_ch[1]))
        self.use_grad_ckpt = bool(use_grad_ckpt)

        if self.backbone_name == "convnext_tiny":
            w = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            cn = tvm.convnext_tiny(weights=w, stochastic_depth_prob=drop_path_rate)
        elif self.backbone_name == "convnext_small":
            w = tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
            cn = tvm.convnext_small(weights=w, stochastic_depth_prob=drop_path_rate)
        else:
            w = tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
            cn = tvm.convnext_base(weights=w, stochastic_depth_prob=drop_path_rate)

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        self.stage4 = nn.Sequential(cn.features[0], cn.features[1])
        self.stage8 = nn.Sequential(cn.features[2], cn.features[3])
        self.stage16 = nn.Sequential(cn.features[4], cn.features[5])
        self.stage32 = nn.Sequential(cn.features[6], cn.features[7])

        f1, f2 = self.fine_ch
        self.fine_s1 = nn.Sequential(
            _ConvGnSiLU(3, f1, k=3, s=1, p=1),
            _ConvGnSiLU(f1, f1, k=3, s=1, p=1),
        )
        self.fine_s2 = nn.Sequential(
            _ConvGnSiLU(f1, f2, k=3, s=2, p=1),
            _ConvGnSiLU(f2, f2, k=3, s=1, p=1),
        )

        self.aspp32 = _ASPPGn(c32, self.ctx_dim, rates=(2, 4, 8))
        n_heads = 8 if self.ctx_dim % 8 == 0 else 4
        self.axial32 = nn.ModuleList([_AxialAttnLayer2D(self.ctx_dim, num_heads=n_heads) for _ in range(self.axial_layers_count)])

        self.orient_head = nn.Sequential(
            nn.LayerNorm(self.ctx_dim * 2),
            nn.Linear(self.ctx_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 4),
        )

        self.up4 = _UpGnBlock(self.ctx_dim, c16, 288)
        self.up3 = _UpGnBlock(288, c8, 192)
        self.up2 = _UpGnBlock(192, c4, 112)
        self.up1 = _UpGnBlock(112, f2, 64)
        self.up0 = _UpGnBlock(64, f1, 40)

        # Decoupled core 8-ch head (exact RectV5 contract) + 3-ch sub-pixel offset & log-uncertainty head
        self.head = nn.Sequential(
            _ConvGnSiLU(40, 32, k=3, p=1),
            nn.Conv2d(32, 8, kernel_size=1),
        )
        self.head_subpix = nn.Sequential(
            _ConvGnSiLU(40, 32, k=3, p=1),
            _ConvGnSiLU(32, 32, k=3, p=1),
            nn.Conv2d(32, 3, kernel_size=1),
        )
        # Initialize sub-pixel offsets near zero & log_var_xy near 0.0 (sigma ~ 1.0 px) for smooth startup
        nn.init.normal_(self.head_subpix[-1].weight, std=0.01)
        nn.init.zeros_(self.head_subpix[-1].bias)

    def config_dict(self) -> dict[str, object]:
        return {
            "arch": "ECGParseGridRectifierV6",
            "backbone": self.backbone_name,
            "ctx_dim": self.ctx_dim,
            "axial_layers": self.axial_layers_count,
            "fine_ch": list(self.fine_ch),
        }

    def _run_ckpt(self, fn: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        if self.training and self.use_grad_ckpt and any(a.requires_grad for a in args):
            return _grad_ckpt(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_in = x
        x_fine = (x_in - 0.5) * 2.0
        x_norm = (x_in - self.im_mean.to(device=x_in.device, dtype=x_in.dtype)) / self.im_std.to(
            device=x_in.device, dtype=x_in.dtype
        )

        s1 = self.fine_s1(x_fine)
        s2 = self.fine_s2(s1)

        s4 = self.stage4(x_norm)
        s8 = self._run_ckpt(self.stage8, s4)
        s16 = self._run_ckpt(self.stage16, s8)
        s32 = self._run_ckpt(self.stage32, s16)

        ctx = self.aspp32(s32)
        for blk in self.axial32:
            ctx = self._run_ckpt(blk, ctx)

        pooled = torch.cat([ctx.mean(dim=(2, 3)), ctx.amax(dim=(2, 3))], dim=1)
        orient = self.orient_head(pooled)

        d = self._run_ckpt(self.up4, ctx, s16)
        d = self._run_ckpt(self.up3, d, s8)
        d = self._run_ckpt(self.up2, d, s4)
        d = self._run_ckpt(self.up1, d, s2)
        d0 = self._run_ckpt(self.up0, d, s1)

        core8 = self.head(d0)
        sub3 = self.head_subpix(d0)
        dx_sub = RECT_V6_SUBPIX_SCALE * torch.tanh(sub3[:, 0:1])
        dy_sub = RECT_V6_SUBPIX_SCALE * torch.tanh(sub3[:, 1:2])
        log_var = sub3[:, 2:3].clamp(-4.0, 2.0)
        maps = torch.cat([core8, dx_sub, dy_sub, log_var], dim=1)
        return {"orientation_logits": orient, "maps": maps}
