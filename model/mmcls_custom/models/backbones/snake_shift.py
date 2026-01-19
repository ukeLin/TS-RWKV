# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops


class SnakeShift(nn.Module):
    def __init__(
        self,
        channels: int,
        n_groups: int = 4,
        kernel_size: int = 9,
        extend_scope: float = 1.0,
        morph: int = 0,
        offset_scale: float = 1.0,
        modulation: bool = True,
    ):
        super().__init__()
        
        if morph not in (0, 1):
            raise ValueError("morph should be 0 (horizontal) or 1 (vertical).")
        
        assert channels % n_groups == 0, f"channels ({channels}) must be divisible by n_groups ({n_groups})"
        
        self.channels = channels
        self.n_groups = n_groups
        self.kernel_size = kernel_size
        self.extend_scope = extend_scope
        self.morph = morph
        self.offset_scale = offset_scale
        self.modulation = modulation
        self.channels_per_group = channels // n_groups
        
        self.gn_offset = nn.GroupNorm(kernel_size, 2 * kernel_size)
        self.tanh = nn.Tanh()
        self.offset_conv = nn.Conv2d(channels, 2 * kernel_size, 3, padding=1)
        
        if modulation:
            self.modulation_conv = nn.Sequential(
                nn.Conv2d(channels, channels // 4, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(channels // 4, n_groups, kernel_size=3, padding=1, bias=True)
            )
            nn.init.constant_(self.modulation_conv[-1].weight, 0)
            nn.init.constant_(self.modulation_conv[-1].bias, 1)
        
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)
    
    def forward(self, x, patch_resolution):
        B, N, C = x.shape
        H, W = patch_resolution
        assert N == H * W, f"N ({N}) must equal H*W ({H*W})"
        
        x_2d = x.transpose(1, 2).reshape(B, C, H, W)
        
        offset = self.offset_conv(x_2d)
        offset = self.gn_offset(offset)
        offset = self.tanh(offset) * self.offset_scale
        
        if self.modulation:
            modulation = torch.sigmoid(self.modulation_conv(x_2d))
        else:
            modulation = None
        
        y_coordinate_map, x_coordinate_map = self._get_coordinate_map_2D(
            offset=offset,
            device=x.device
        )
        
        output_groups = []
        for g in range(self.n_groups):
            start_c = g * self.channels_per_group
            end_c = (g + 1) * self.channels_per_group
            x_g = x_2d[:, start_c:end_c, :, :]
            
            shifted_g = self._get_interpolated_feature(
                x_g,
                y_coordinate_map,
                x_coordinate_map,
            )
            
            if modulation is not None:
                mod_weight = modulation[:, g:g+1, :, :]
                mod_weight_resized = F.interpolate(
                    mod_weight, 
                    size=(shifted_g.shape[2], shifted_g.shape[3]),
                    mode='bilinear',
                    align_corners=True
                )
                shifted_g = shifted_g * mod_weight_resized
            
            output_groups.append(shifted_g)
        
        output = torch.cat(output_groups, dim=1)
        
        if output.shape[2] != H or output.shape[3] != W:
            output = F.interpolate(output, size=(H, W), mode='bilinear', align_corners=True)
        
        output = output.reshape(B, C, N).transpose(1, 2)
        
        return output
    
    def _get_coordinate_map_2D(self, offset: torch.Tensor, device: torch.device):
        batch_size, _, width, height = offset.shape
        kernel_size = offset.shape[1] // 2
        center = kernel_size // 2
        
        y_offset_, x_offset_ = torch.split(offset, kernel_size, dim=1)
        
        y_center_ = torch.arange(0, width, dtype=torch.float32, device=device)
        y_center_ = einops.repeat(y_center_, "w -> k w h", k=kernel_size, h=height)
        
        x_center_ = torch.arange(0, height, dtype=torch.float32, device=device)
        x_center_ = einops.repeat(x_center_, "h -> k w h", k=kernel_size, w=width)
        
        if self.morph == 0:
            y_spread_ = torch.zeros([kernel_size], device=device)
            x_spread_ = torch.linspace(-center, center, kernel_size, device=device)
            
            y_grid_ = einops.repeat(y_spread_, "k -> k w h", w=width, h=height)
            x_grid_ = einops.repeat(x_spread_, "k -> k w h", w=width, h=height)
            
            y_new_ = y_center_ + y_grid_
            x_new_ = x_center_ + x_grid_
            
            y_new_ = einops.repeat(y_new_, "k w h -> b k w h", b=batch_size)
            x_new_ = einops.repeat(x_new_, "k w h -> b k w h", b=batch_size)
            
            y_offset_ = einops.rearrange(y_offset_, "b k w h -> k b w h")
            y_offset_new_ = y_offset_.detach().clone()
            
            y_offset_new_[center] = 0
            
            for index in range(1, center + 1):
                y_offset_new_[center + index] = (
                    y_offset_new_[center + index - 1] + y_offset_[center + index]
                )
                y_offset_new_[center - index] = (
                    y_offset_new_[center - index + 1] + y_offset_[center - index]
                )
            
            y_offset_new_ = einops.rearrange(y_offset_new_, "k b w h -> b k w h")
            y_new_ = y_new_.add(y_offset_new_.mul(self.extend_scope))
            
            y_coordinate_map = einops.rearrange(y_new_, "b k w h -> b (w k) h")
            x_coordinate_map = einops.rearrange(x_new_, "b k w h -> b (w k) h")
            
        elif self.morph == 1:
            y_spread_ = torch.linspace(-center, center, kernel_size, device=device)
            x_spread_ = torch.zeros([kernel_size], device=device)
            
            y_grid_ = einops.repeat(y_spread_, "k -> k w h", w=width, h=height)
            x_grid_ = einops.repeat(x_spread_, "k -> k w h", w=width, h=height)
            
            y_new_ = y_center_ + y_grid_
            x_new_ = x_center_ + x_grid_
            
            y_new_ = einops.repeat(y_new_, "k w h -> b k w h", b=batch_size)
            x_new_ = einops.repeat(x_new_, "k w h -> b k w h", b=batch_size)
            
            x_offset_ = einops.rearrange(x_offset_, "b k w h -> k b w h")
            x_offset_new_ = x_offset_.detach().clone()
            
            x_offset_new_[center] = 0
            
            for index in range(1, center + 1):
                x_offset_new_[center + index] = (
                    x_offset_new_[center + index - 1] + x_offset_[center + index]
                )
                x_offset_new_[center - index] = (
                    x_offset_new_[center - index + 1] + x_offset_[center - index]
                )
            
            x_offset_new_ = einops.rearrange(x_offset_new_, "k b w h -> b k w h")
            x_new_ = x_new_.add(x_offset_new_.mul(self.extend_scope))
            
            y_coordinate_map = einops.rearrange(y_new_, "b k w h -> b w (h k)")
            x_coordinate_map = einops.rearrange(x_new_, "b k w h -> b w (h k)")
        
        return y_coordinate_map, x_coordinate_map
    
    def _get_interpolated_feature(
        self,
        input_feature: torch.Tensor,
        y_coordinate_map: torch.Tensor,
        x_coordinate_map: torch.Tensor,
        interpolate_mode: str = "bilinear",
    ):
        if interpolate_mode not in ("bilinear", "bicubic"):
            raise ValueError("interpolate_mode should be 'bilinear' or 'bicubic'.")
        
        y_max = input_feature.shape[-2] - 1
        x_max = input_feature.shape[-1] - 1
        
        y_coordinate_map_ = self._coordinate_map_scaling(y_coordinate_map, origin=[0, y_max])
        x_coordinate_map_ = self._coordinate_map_scaling(x_coordinate_map, origin=[0, x_max])
        
        y_coordinate_map_ = torch.unsqueeze(y_coordinate_map_, dim=-1)
        x_coordinate_map_ = torch.unsqueeze(x_coordinate_map_, dim=-1)
        
        grid = torch.cat([x_coordinate_map_, y_coordinate_map_], dim=-1)
        
        interpolated_feature = F.grid_sample(
            input=input_feature,
            grid=grid,
            mode=interpolate_mode,
            padding_mode="zeros",
            align_corners=True,
        )
        
        return interpolated_feature
    
    def _coordinate_map_scaling(
        self,
        coordinate_map: torch.Tensor,
        origin: list,
        target: list = [-1, 1],
    ):
        min_val, max_val = origin
        a, b = target
        
        coordinate_map_scaled = torch.clamp(coordinate_map, min_val, max_val)
        
        scale_factor = (b - a) / (max_val - min_val)
        coordinate_map_scaled = a + scale_factor * (coordinate_map_scaled - min_val)
        
        return coordinate_map_scaled


class DualSnakeShift(nn.Module):
    def __init__(
        self,
        channels: int,
        n_groups: int = 4,
        kernel_size: int = 9,
        extend_scope: float = 1.0,
        offset_scale: float = 1.0,
        modulation: bool = True,
    ):
        super().__init__()
        
        self.channels = channels
        self.n_groups = n_groups
        
        self.snake_shift_h = SnakeShift(
            channels=channels,
            n_groups=n_groups,
            kernel_size=kernel_size,
            extend_scope=extend_scope,
            morph=0,
            offset_scale=offset_scale,
            modulation=modulation,
        )
        
        self.snake_shift_v = SnakeShift(
            channels=channels,
            n_groups=n_groups,
            kernel_size=kernel_size,
            extend_scope=extend_scope,
            morph=1,
            offset_scale=offset_scale,
            modulation=modulation,
        )
        
        self.alpha = nn.Parameter(torch.ones(2) * 0.5, requires_grad=True)
    
    def forward(self, x, patch_resolution):
        x_h = self.snake_shift_h(x, patch_resolution)
        x_v = self.snake_shift_v(x, patch_resolution)
        
        alpha_norm = torch.softmax(self.alpha, dim=0)
        output = alpha_norm[0] * x_h + alpha_norm[1] * x_v
        
        return output


def snake_shift(x, channels, n_groups=4, patch_resolution=None,
                kernel_size=9, extend_scope=1.0, offset_scale=1.0,
                modulation=True, dual_mode=False, shift_module=None):
    if shift_module is None:
        if dual_mode:
            shift_module = DualSnakeShift(
                channels=channels,
                n_groups=n_groups,
                kernel_size=kernel_size,
                extend_scope=extend_scope,
                offset_scale=offset_scale,
                modulation=modulation
            ).to(x.device)
        else:
            shift_module = SnakeShift(
                channels=channels,
                n_groups=n_groups,
                kernel_size=kernel_size,
                extend_scope=extend_scope,
                morph=0,
                offset_scale=offset_scale,
                modulation=modulation
            ).to(x.device)
    
    return shift_module(x, patch_resolution)


if __name__ == '__main__':
    B, H, W, C = 2, 16, 16, 64
    N = H * W
    
    x = torch.randn(B, N, C).cuda()
    patch_resolution = (H, W)
    
    print("=" * 60)
    print("Testing Single Snake-Shift (Horizontal)")
    print("=" * 60)
    
    snake_shift_module = SnakeShift(
        channels=C,
        n_groups=4,
        kernel_size=9,
        extend_scope=1.0,
        morph=0,
        offset_scale=1.0,
        modulation=True
    ).cuda()
    
    output = snake_shift_module(x, patch_resolution)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Snake-Shift parameters: {sum(p.numel() for p in snake_shift_module.parameters()):,}")
    
    print("\n" + "=" * 60)
    print("Testing Dual Snake-Shift (Horizontal + Vertical)")
    print("=" * 60)
    
    dual_snake_shift_module = DualSnakeShift(
        channels=C,
        n_groups=4,
        kernel_size=9,
        extend_scope=1.0,
        offset_scale=1.0,
        modulation=True
    ).cuda()
    
    output_dual = dual_snake_shift_module(x, patch_resolution)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_dual.shape}")
    print(f"Dual Snake-Shift parameters: {sum(p.numel() for p in dual_snake_shift_module.parameters()):,}")
    
    print("\n" + "=" * 60)
    print("Comparison with different kernel sizes")
    print("=" * 60)
    
    for ks in [3, 5, 7, 9]:
        module = SnakeShift(
            channels=C,
            n_groups=4,
            kernel_size=ks,
            extend_scope=1.0,
            morph=0,
            offset_scale=1.0,
            modulation=True
        ).cuda()
        params = sum(p.numel() for p in module.parameters())
        print(f"Kernel size {ks}: {params:,} parameters")
