# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Load WKV CUDA extension
T_MAX = 65536
from torch.utils.cpp_extension import load
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
wkv_cuda = load(
    name="wkv_sass", 
    sources=[
        os.path.join(current_dir, 'cuda', 'wkv_op.cpp'), 
        os.path.join(current_dir, 'cuda', 'wkv_cuda.cu')
    ],
    verbose=True, 
    extra_cuda_cflags=['-res-usage', '--maxrregcount 60', '--use_fast_math', '-O3', '-Xptxas -O3', f'-DTmax={T_MAX}']
)

class WKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B, T, C, w, u, k, v):
        ctx.B = B
        ctx.T = T
        ctx.C = C
        assert T <= T_MAX
        half_mode = (w.dtype == torch.half)
        bf_mode = (w.dtype == torch.bfloat16)
        ctx.save_for_backward(w, u, k, v)
        w = w.float().contiguous()
        u = u.float().contiguous()
        k = k.float().contiguous()
        v = v.float().contiguous()
        y = torch.empty((B, T, C), device='cuda', memory_format=torch.contiguous_format)
        wkv_cuda.forward(B, T, C, w, u, k, v, y)
        if half_mode:
            y = y.half()
        elif bf_mode:
            y = y.bfloat16()
        return y

    @staticmethod
    def backward(ctx, gy):
        B = ctx.B
        T = ctx.T
        C = ctx.C
        assert T <= T_MAX
        w, u, k, v = ctx.saved_tensors
        gw = torch.zeros((B, C), device='cuda').contiguous()
        gu = torch.zeros((B, C), device='cuda').contiguous()
        gk = torch.zeros((B, T, C), device='cuda').contiguous()
        gv = torch.zeros((B, T, C), device='cuda').contiguous()
        half_mode = (w.dtype == torch.half)
        bf_mode = (w.dtype == torch.bfloat16)
        wkv_cuda.backward(B, T, C,
                          w.float().contiguous(),
                          u.float().contiguous(),
                          k.float().contiguous(),
                          v.float().contiguous(),
                          gy.float().contiguous(),
                          gw, gu, gk, gv)
        if half_mode:
            gw = torch.sum(gw.half(), dim=0)
            gu = torch.sum(gu.half(), dim=0)
            return (None, None, None, gw.half(), gu.half(), gk.half(), gv.half())
        elif bf_mode:
            gw = torch.sum(gw.bfloat16(), dim=0)
            gu = torch.sum(gu.bfloat16(), dim=0)
            return (None, None, None, gw.bfloat16(), gu.bfloat16(), gk.bfloat16(), gv.bfloat16())
        else:
            gw = torch.sum(gw, dim=0)
            gu = torch.sum(gu, dim=0)
            return (None, None, None, gw, gu, gk, gv)


class MVCShift(nn.Module):
    def __init__(self, dim, compress_ratio=1, kernel_sizes=(3, 3, 3), dilations=(1, 2, 3)):
        super(MVCShift, self).__init__()
        assert len(kernel_sizes) == len(dilations) == 3, "Kernel sizes and dilations should have 3 values each."
        embed_dim = int(dim * compress_ratio)
        self.conv1x1 = nn.Conv2d(
            in_channels=dim, out_channels=embed_dim, kernel_size=1, bias=False
        )
        self.dw_convs = nn.ModuleList([
            nn.Conv2d(embed_dim, embed_dim, kernel_size=ks, padding=ks//2 * d, dilation=d,
                      groups=embed_dim, bias=False) for ks, d in zip(kernel_sizes, dilations)
        ])
        self.projs = nn.ModuleList([
            nn.Conv2d(embed_dim, dim, kernel_size=1, bias=False) for _ in range(3)
        ])

    def forward(self, x):
        xx = self.conv1x1(x)
        outs = [self.projs[i](self.dw_convs[i](xx)) for i in range(3)]
        out = x + sum(outs)
        return out


class OmniShift(nn.Module):
    def __init__(self, dim):
        super(OmniShift, self).__init__()
        self.conv1x1 = nn.Conv2d(
            in_channels=dim, out_channels=dim, kernel_size=1, groups=dim, bias=False
        )
        self.conv3x3 = nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=3,
            padding=1,
            groups=dim,
            bias=False,
        )
        self.conv5x5 = nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=5,
            padding=2,
            groups=dim,
            bias=False,
        )
        self.alpha = nn.Parameter(torch.randn(4), requires_grad=True)

        self.conv5x5_reparam = nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=5,
            padding=2,
            groups=dim,
            bias=False,
        )
        self.repram_flag = True

    def forward_train(self, x):
        out1x1 = self.conv1x1(x)
        out3x3 = self.conv3x3(x)
        out5x5 = self.conv5x5(x)

        out = (
            self.alpha[0] * x
            + self.alpha[1] * out1x1
            + self.alpha[2] * out3x3
            + self.alpha[3] * out5x5
        )
        return out

    def reparam_5x5(self):
        padded_weight_1x1 = F.pad(self.conv1x1.weight, (2, 2, 2, 2))
        padded_weight_3x3 = F.pad(self.conv3x3.weight, (1, 1, 1, 1))
        identity_weight = F.pad(torch.ones_like(self.conv1x1.weight), (2, 2, 2, 2))

        combined_weight = (
            self.alpha[0] * identity_weight
            + self.alpha[1] * padded_weight_1x1
            + self.alpha[2] * padded_weight_3x3
            + self.alpha[3] * self.conv5x5.weight
        )
        device = self.conv5x5_reparam.weight.device
        combined_weight = combined_weight.to(device)
        self.conv5x5_reparam.weight = nn.Parameter(combined_weight)

    def forward(self, x):
        if self.training:
            self.repram_flag = True
            out = self.forward_train(x)
        elif self.training is False and self.repram_flag is True:
            self.reparam_5x5()
            self.repram_flag = False
            out = self.conv5x5_reparam(x)
        elif self.training is False and self.repram_flag is False:
            out = self.conv5x5_reparam(x)

        return out


def q_shift(input, shift_pixel=1, gamma=1/4, resolution=None):
    assert gamma <= 1/4
    B, N, C = input.shape
    if resolution is None:
        sqrt_N = int(N ** 0.5)
        if sqrt_N * sqrt_N == N:
            resolution = (sqrt_N, sqrt_N)
        else:
            raise ValueError("Cannot infer a valid resolution for the given input shape.")

    input = input.transpose(1, 2).reshape(B, C, resolution[0], resolution[1])
    input = input
    B, C, H, W = input.shape
    output = torch.zeros_like(input)
    output[:, 0:int(C*gamma), :, shift_pixel:W] = input[:, 0:int(C*gamma), :, 0:W-shift_pixel]
    output[:, int(C*gamma):int(C*gamma*2), :, 0:W-shift_pixel] = input[:, int(C*gamma):int(C*gamma*2), :, shift_pixel:W]
    output[:, int(C*gamma*2):int(C*gamma*3), shift_pixel:H, :] = input[:, int(C*gamma*2):int(C*gamma*3), 0:H-shift_pixel, :]
    output[:, int(C*gamma*3):int(C*gamma*4), 0:H-shift_pixel, :] = input[:, int(C*gamma*3):int(C*gamma*4), shift_pixel:H, :]
    output[:, int(C*gamma*4):, ...] = input[:, int(C*gamma*4):, ...]
    return output.flatten(2).transpose(1, 2)


def RUN_CUDA(B, T, C, w, u, k, v):
    return WKV.apply(B, T, C, w.cuda(), u.cuda(), k.cuda(), v.cuda())


class CrossMerge(nn.Module):
    """多方向扫描结果的交叉融合模块"""
    def __init__(self, n_directions=4):
        super().__init__()
        self.n_directions = n_directions
        self.weight_proj = nn.Conv2d(n_directions, n_directions, kernel_size=1, bias=True)

    def forward(self, grids):
        assert isinstance(grids, (list, tuple)) and len(grids) == self.n_directions
        B, C, H, W = grids[0].shape
        
        # 计算每个方向的平均激活作为权重计算的输入
        mean_stack = torch.cat([g.mean(dim=1, keepdim=True) for g in grids], dim=1)  # [B, 4, H, W]
        
        # 学习自适应权重
        logits = self.weight_proj(mean_stack)
        weights = torch.softmax(logits, dim=1)  # [B, 4, H, W]

        # 加权融合
        stacked = torch.stack(grids, dim=1)  # [B, 4, C, H, W]
        fused = (stacked * weights.unsqueeze(2)).sum(dim=1)  # [B, C, H, W]
        return fused


class SpectralMixer(nn.Module):
    """Channel Mixing模块 - 对应图中的Channel Mixing分支"""
    def __init__(self, n_embd, n_layer, layer_id, shift_mode='mvc_shift',
                 channel_gamma=1/4, shift_pixel=1, hidden_rate=4, key_norm=True):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        
        # 空间混合参数
        with torch.no_grad():
            ratio_1_to_almost0 = (1.0 - (self.layer_id / self.n_layer))
            x = torch.ones(1, 1, self.n_embd)
            for i in range(self.n_embd):
                x[0, 0, i] = i / self.n_embd
            self.spatial_mix_k = nn.Parameter(torch.pow(x, ratio_1_to_almost0))
            self.spatial_mix_r = nn.Parameter(torch.pow(x, ratio_1_to_almost0))

        self.shift_pixel = shift_pixel
        self.shift_mode = shift_mode
        if shift_pixel > 0:
            if shift_mode == 'mvc_shift':
                self.shift_func = MVCShift(n_embd)
            elif shift_mode == 'omni_shift':
                self.shift_func = OmniShift(n_embd)
            elif shift_mode == 'da_shift':
                from .da_shift import DeformableAdaptiveShift
                self.shift_func = DeformableAdaptiveShift(
                    channels=n_embd,
                    n_groups=4,
                    kernel_size=3,
                    offset_scale=1.0,
                    modulation=True
                )
            elif shift_mode == 'dual_snake_shift':
                from .snake_shift import DualSnakeShift
                self.shift_func = DualSnakeShift(
                    channels=n_embd,
                    n_groups=4,
                    kernel_size=3,
                    extend_scope=1.5,
                    offset_scale=1.0,
                    modulation=True
                )
            elif shift_mode == 'snake_shift':
                from .snake_shift import SnakeShift
                self.shift_func = SnakeShift(
                    channels=n_embd,
                    n_groups=4,
                    kernel_size=3,
                    extend_scope=2.0,
                    morph=0,
                    offset_scale=1.0,
                    modulation=True
                )
            elif shift_mode == 'q_shift':
                self.shift_func = lambda x, resolution: q_shift(x, shift_pixel=1, gamma=1/4, resolution=resolution)
            else:
                self.shift_func = None
            self.channel_gamma = channel_gamma
        else:
            self.spatial_mix_k = None
            self.spatial_mix_r = None

        # Channel Mixing的核心组件
        hidden_sz = hidden_rate * n_embd
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)

        if key_norm:
            self.key_norm = nn.LayerNorm(hidden_sz)
        else:
            self.key_norm = None

        self.value.scale_init = 0
        self.receptance.scale_init = 0
        self.key.scale_init = 1

    def forward(self, x, resolution=None):
        # Shift操作
        if self.shift_pixel > 0 and self.shift_func is not None:
            if self.shift_mode in ['mvc_shift', 'omni_shift']:
                B, T, C = x.size()
                H, W = resolution
                x_2d = x.transpose(1, 2).reshape(B, C, H, W)
                xx_2d = self.shift_func(x_2d)
                xx = xx_2d.flatten(2).transpose(1, 2)
            elif self.shift_mode in ['dual_snake_shift', 'snake_shift']:
                # 蛇形扫描模块期望输入是(B, N, C)格式，直接传入x即可
                xx = self.shift_func(x, resolution)
            elif self.shift_mode == 'da_shift':
                xx = self.shift_func(x, resolution)
            elif self.shift_mode == 'q_shift':
                xx = self.shift_func(x, resolution)
            else:
                xx = x
            xk = x * self.spatial_mix_k + xx * (1 - self.spatial_mix_k)
            xr = x * self.spatial_mix_r + xx * (1 - self.spatial_mix_r)
        else:
            xk = x
            xr = x

        # Channel Mixing核心计算
        k = self.key(xk)
        k = torch.square(torch.relu(k))  # 平方ReLU激活
        if self.key_norm is not None:
            k = self.key_norm(k)
        kv = self.value(k)

        # 输出
        rkv = torch.sigmoid(self.receptance(xr)) * kv
        return rkv


class StructureAwareRWKV2D(nn.Module):
    def __init__(self, n_embd, n_layer, layer_id=0, shift_mode='dual_snake_shift', 
                 key_norm=True, init_mode='fancy', drop_path=0.):
        super().__init__()
        
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.layer_id = layer_id
        self.n_directions = 4
        self.shift_mode = shift_mode
        
        # 添加扫描顺序缓存
        self.scan_cache = {}
        self.scan_indices_cache = {}
        
        if shift_mode == 'dual_snake_shift':
            from .snake_shift import DualSnakeShift
            self.shift_func = DualSnakeShift(
                channels=n_embd,
                n_groups=4,
                kernel_size=3,
                extend_scope=1.5,
                offset_scale=1.0,
                modulation=True
            )
        elif shift_mode == 'snake_shift':
            from .snake_shift import SnakeShift
            self.shift_func = SnakeShift(
                channels=n_embd,
                n_groups=4,
                kernel_size=3,
                extend_scope=2.0,
                morph=0,
                offset_scale=1.0,
                modulation=True
            )
        elif shift_mode == 'da_shift':
            from .da_shift import DeformableAdaptiveShift
            self.shift_func = DeformableAdaptiveShift(
                channels=n_embd,
                n_groups=4,
                kernel_size=3,
                offset_scale=1.0,
                modulation=True
            )
        elif shift_mode == 'omni_shift':
            self.shift_func = OmniShift(n_embd)
        elif shift_mode == 'mvc_shift':
            self.shift_func = MVCShift(n_embd)
        elif shift_mode == 'q_shift':
            self.shift_func = lambda x, resolution: q_shift(x, shift_pixel=1, gamma=1/4, resolution=resolution)
        else:
            self.shift_func = None
        
        self.branches = nn.ModuleList([
            StructureAwareRWKVBranch(
                n_embd=self.n_embd,
                n_layer=n_layer,
                layer_id=i,
                key_norm=key_norm,
                init_mode=init_mode
            ) for i in range(self.n_directions)
        ])
        
        # 使用CrossMerge替换简单的卷积融合
        self.cross_merge = CrossMerge(self.n_directions)
        
        # 添加Channel Mixing分支
        self.channel_mixer = SpectralMixer(
            n_embd=n_embd,
            n_layer=n_layer,
            layer_id=0,  # 可以根据需要调整
            shift_mode=shift_mode,
            key_norm=key_norm
        )
        
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
    
    def sass(self, hw_shape):
        """带缓存的扫描顺序计算"""
        if hw_shape in self.scan_cache:
            return self.scan_cache[hw_shape]
        
        H, W = hw_shape
        L = H * W
        o1, o2, o3, o4 = [], [], [], []
        o1_inverse = [-1 for _ in range(L)]
        o2_inverse = [-1 for _ in range(L)]
        o3_inverse = [-1 for _ in range(L)]
        o4_inverse = [-1 for _ in range(L)]

        if H % 2 == 1:
            i, j = H - 1, W - 1
            j_d = "left"
        else:
            i, j = H - 1, 0
            j_d = "right"

        while i > -1:
            assert j_d in ["right", "left"]
            idx = i * W + j
            o1_inverse[idx] = len(o1)
            o1.append(idx)
            if j_d == "right":
                if j < W - 1:
                    j = j + 1
                else:
                    i = i - 1
                    j_d = "left"
            else:
                if j > 0:
                    j = j - 1
                else:
                    i = i - 1
                    j_d = "right"

        i, j = 0, 0
        i_d = "down"
        while j < W:
            assert i_d in ["down", "up"]
            idx = i * W + j
            o2_inverse[idx] = len(o2)
            o2.append(idx)
            if i_d == "down":
                if i < H - 1:
                    i = i + 1
                else:
                    j = j + 1
                    i_d = "up"
            else:
                if i > 0:
                    i = i - 1
                else:
                    j = j + 1
                    i_d = "down"

        # 修复: 统一使用行遍历，保持空间连续性
        for diag in range(H + W - 1):
            for i in range(min(diag + 1, H)):
                j = diag - i
                if 0 <= j < W:
                    idx = i * W + j
                    o3_inverse[idx] = len(o3)
                    o3.append(idx)

        # 修复: 统一使用行遍历，保持空间连续性
        for diag in range(H + W - 1):
            for i in range(min(diag + 1, H)):
                j = diag - i
                if 0 <= j < W:
                    idx = i * W + (W - j - 1)  # 镜像j坐标
                    o4_inverse[idx] = len(o4)
                    o4.append(idx)

        result = ((tuple(o1), tuple(o2), tuple(o3), tuple(o4)),
                  (tuple(o1_inverse), tuple(o2_inverse), tuple(o3_inverse), tuple(o4_inverse)))
        
        # 缓存结果
        self.scan_cache[hw_shape] = result
        return result
    
    def forward(self, x):
        B, C, H, W = x.shape
        L = H * W
        resolution = (H, W)
        
        x_seq = x.flatten(2).transpose(1, 2)
        
        if self.shift_func is not None:
            x_shifted = self.shift_func(x_seq, resolution)
        else:
            x_shifted = x_seq
        
        # 获取或创建缓存的扫描索引
        key = (H, W, x.device)
        if key not in self.scan_indices_cache:
            orders, inverse_orders = self.sass((H, W))
            self.scan_indices_cache[key] = (
                [torch.tensor(order, device=x.device, dtype=torch.long) for order in orders],
                [torch.tensor(inv, device=x.device, dtype=torch.long) for inv in inverse_orders]
            )
        
        scan_indices_list, inverse_indices_list = self.scan_indices_cache[key]
        
        outputs = []
        for i, (branch, scan_indices, inverse_indices) in enumerate(
            zip(self.branches, scan_indices_list, inverse_indices_list)
        ):
            out_seq = branch(x_shifted, scan_indices, inverse_indices)
            outputs.append(out_seq)
        
        grids = [o.transpose(1, 2).reshape(B, C, H, W) for o in outputs]
        
        # 使用CrossMerge进行多方向融合
        spatial_fused = self.cross_merge(grids)
        
        # Channel Mixing分支
        channel_mixed = self.channel_mixer(x_shifted, resolution)
        channel_fused = channel_mixed.transpose(1, 2).reshape(B, C, H, W)
        
        # 结合Spatial和Channel的结果
        combined_fused = spatial_fused + channel_fused
        
        out = x + self.drop_path(combined_fused)
        
        return out


class StructureAwareRWKVBranch(nn.Module):
    def __init__(self, n_embd, n_layer, layer_id, key_norm=True, init_mode='fancy'):
        super().__init__()
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.layer_id = layer_id
        
        with torch.no_grad():
            ratio_0_to_1 = (self.layer_id / max(self.n_layer - 1, 1))
            
            decay_speed = torch.ones(self.n_embd)
            for h in range(self.n_embd):
                decay_speed[h] = -5 + 8 * (h / max(self.n_embd - 1, 1)) ** (0.7 + 1.3 * ratio_0_to_1)
            self.spatial_decay = nn.Parameter(decay_speed)
            
            zigzag = (torch.tensor([(i + 1) % 3 - 1 for i in range(self.n_embd)]) * 0.5)
            self.spatial_first = nn.Parameter(torch.ones(self.n_embd) * math.log(0.3) + zigzag)
        
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        
        if key_norm:
            self.key_norm = nn.LayerNorm(n_embd)
        else:
            self.key_norm = None
        
        self.output = nn.Linear(n_embd, n_embd, bias=False)
        
        self.key.scale_init = 0
        self.receptance.scale_init = 0
        self.output.scale_init = 0
        self.value.scale_init = 1
    
    def forward(self, x_seq, scan_indices, inverse_indices=None):
        """
        修复: 接受预计算的inverse_indices参数
        """
        B, L, C = x_seq.shape
        
        k = self.key(x_seq)
        v = self.value(x_seq)
        r = self.receptance(x_seq)
        sr = torch.sigmoid(r)
        
        k_scanned = k[:, scan_indices, :]
        v_scanned = v[:, scan_indices, :]
        
        rwkv = RUN_CUDA(B, L, C, 
                       self.spatial_decay / L, 
                       self.spatial_first / L, 
                       k_scanned, v_scanned)
        
        # 使用预计算的inverse索引
        if inverse_indices is not None:
            rwkv_restored = rwkv[:, inverse_indices, :]
        else:
            # 回退到argsort（不推荐）
            inverse_indices_computed = torch.argsort(scan_indices)
            rwkv_restored = rwkv[:, inverse_indices_computed, :]
        
        if self.key_norm is not None:
            rwkv_restored = self.key_norm(rwkv_restored)
        rwkv_restored = sr * rwkv_restored
        
        out_seq = self.output(rwkv_restored)
        
        return out_seq
