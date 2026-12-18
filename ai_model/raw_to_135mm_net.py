"""
RawTo135mmNet: End-to-End PyTorch Architecture for S23 Ultra RAW -> 135mm Virtual Lens
Input:  4-channel normalized GBRG Bayer tensor [B, 4, H, W] (values in [0, 1])
        + relative depth map [B, 1, H, W] (values in [0, 1], where 1 = closest)
Output: Clean RGB image [B, 3, H, W] in [0, 1] with 135mm perspective compression,
        inpainted disocclusion holes, and neural color/tone mapping (no traditional ISP).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DifferentiableDollyZoom135mm(nn.Module):
    """
    Differentiable 23mm -> 135mm backward-warping layer.
    Uses inverse depth to compute per-pixel perspective shift so the subject
    at `subject_dist` stays the same size while the background compresses.
    """
    def __init__(self, phone_eq_mm: float = 23.0, target_eq_mm: float = 135.0):
        super().__init__()
        self.zoom_ratio = target_eq_mm / phone_eq_mm

    def forward(
        self,
        raw_4ch: torch.Tensor,
        rel_depth: torch.Tensor,
        subject_dist: float = 1.0,
    ):
        B, C, H, W = raw_4ch.shape
        device = raw_4ch.device

        # Normalized coordinates in [-1, 1]
        ys = torch.linspace(-1.0, 1.0, H, device=device)
        xs = torch.linspace(-1.0, 1.0, W, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

        # Estimate metric depth Z from relative depth (1=close, 0=far)
        z_map = subject_dist / (0.35 + 1.3 * rel_depth.clamp(0.0, 1.0))  # [B, 1, H, W]
        dolly_back = subject_dist * (self.zoom_ratio - 1.0)

        # Effective radial scale per pixel:
        # At Z == subject_dist -> scale == 1.0 (subject keeps size)
        # At Z > subject_dist (background) -> scale < 1.0 (background magnifies/compresses)
        scale = (z_map + dolly_back) / (self.zoom_ratio * z_map + 1e-6)
        scale = scale.permute(0, 2, 3, 1)  # [B, H, W, 1]

        sample_grid = base_grid * scale

        # Warp 4-channel RAW into 135mm virtual camera coordinates
        warped_4ch = F.grid_sample(
            raw_4ch,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

        # Approximate disocclusion / out-of-bounds mask (helps the neural refiner know what to inpaint)
        oob = ((sample_grid[..., 0].abs() > 0.99) | (sample_grid[..., 1].abs() > 0.99)).float()
        # Depth discontinuity edges also signal disocclusion zones
        grad_x = (rel_depth[:, :, :, 1:] - rel_depth[:, :, :, :-1]).abs()
        grad_y = (rel_depth[:, :, 1:, :] - rel_depth[:, :, :-1, :]).abs()
        grad_x = F.pad(grad_x, (0, 1, 0, 0))
        grad_y = F.pad(grad_y, (0, 0, 0, 1))
        hole_hint = (oob.unsqueeze(1) + (grad_x + grad_y) * 3.0).clamp(0.0, 1.0)

        return warped_4ch, hole_hint


class RawTo135mmNet(nn.Module):
    """
    Lightweight Mobile-Ready Neural ISP + 135mm Refiner (U-Net with Residual Bottleneck).
    Designed to run smoothly on Snapdragon 8 Gen 2 (Galaxy S23 Ultra) via ONNX Runtime.
    """
    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.dolly_zoom = DifferentiableDollyZoom135mm(phone_eq_mm=23.0, target_eq_mm=135.0)

        # Input: 4ch warped RAW + 1ch depth + 1ch hole hint = 6 channels
        self.enc1 = nn.Sequential(
            nn.Conv2d(6, base_ch, kernel_size=3, padding=1),
            nn.GELU(),
            ResidualBlock(base_ch),
        )
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)
        self.enc2 = ResidualBlock(base_ch * 2)

        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1)
        self.bottleneck = nn.Sequential(
            ResidualBlock(base_ch * 4),
            ResidualBlock(base_ch * 4),
        )

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1),
            nn.GELU(),
            ResidualBlock(base_ch * 2),
        )

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=1),
            nn.GELU(),
            ResidualBlock(base_ch),
        )

        # Predict residual correction over a fast baseline RGB demosaic
        self.head = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)

        # Initialize head near zero so even BEFORE training, the model outputs
        # a clean, usable 135mm baseline image instead of random noise!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def fast_raw_to_rgb_base(raw_4ch: torch.Tensor) -> torch.Tensor:
        """
        Converts 4-channel [R, G1, G2, B] into a gamma-corrected 3-channel RGB baseline.
        """
        r = raw_4ch[:, 0:1]
        g = 0.5 * (raw_4ch[:, 1:2] + raw_4ch[:, 2:3])
        b = raw_4ch[:, 3:4]
        rgb = torch.cat([r * 1.45, g * 1.0, b * 1.65], dim=1)  # Rough daylight WB
        rgb = torch.pow(rgb.clamp(1e-5, 1.0), 1.0 / 2.2)
        return rgb

    def forward(self, raw_4ch: torch.Tensor, rel_depth: torch.Tensor) -> torch.Tensor:
        warped_4ch, hole_hint = self.dolly_zoom(raw_4ch, rel_depth)
        base_rgb = self.fast_raw_to_rgb_base(warped_4ch)

        x = torch.cat([warped_4ch, rel_depth, hole_hint], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.gelu(self.down1(e1)))
        b = self.bottleneck(F.gelu(self.down2(e2)))

        d2 = self.up2(b)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        delta_rgb = self.head(d1)
        out_rgb = (base_rgb + delta_rgb).clamp(0.0, 1.0)
        return out_rgb


def train_step(
    model: RawTo135mmNet,
    optimizer: torch.optim.Optimizer,
    raw_4ch: torch.Tensor,
    rel_depth: torch.Tensor,
    target_135mm_rgb: torch.Tensor,
) -> float:
    """
    One supervised training step using paired (S23 Ultra RAW -> Real 135mm Camera RGB) data.
    """
    model.train()
    optimizer.zero_grad()
    pred = model(raw_4ch, rel_depth)
    loss = F.l1_loss(pred, target_135mm_rgb)
    loss.backward()
    optimizer.step()
    return float(loss.item())


if __name__ == "__main__":
    # Quick sanity check
    net = RawTo135mmNet(base_ch=24).eval()
    dummy_raw = torch.rand(1, 4, 384, 512)
    dummy_depth = torch.rand(1, 1, 384, 512)
    with torch.no_grad():
        out = net(dummy_raw, dummy_depth)
    print(f"Sanity check passed! Input: {tuple(dummy_raw.shape)} -> Output: {tuple(out.shape)}")
