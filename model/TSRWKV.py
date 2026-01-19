import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
from timm.models.layers import DropPath
DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from .Encoder import Encoder_B, Encoder_S, Encoder_T
from .ccm import CCMix


class Linear2d(nn.Linear):
    def forward(self, x: torch.Tensor):
        return F.conv2d(x, self.weight[:, :, None, None], self.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        state_dict[prefix + "weight"] = state_dict[prefix + "weight"].view(self.weight.shape)
        return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        x = x.permute(0, 2, 3, 1)
        x = nn.functional.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x

class ChannelFusionConv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(ChannelFusionConv, self).__init__()
        # 确保groups参数的安全性
        groups = min(2, ch_in) if ch_in >= 2 else 1
        
        # 主要卷积分支
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_in, kernel_size=3, stride=1, padding=1, groups=groups, bias=True),
            nn.GELU(),
            nn.BatchNorm2d(ch_in),
            nn.Conv2d(ch_in, ch_out * 4, kernel_size=(1, 1)),
            nn.GELU(),
            nn.BatchNorm2d(ch_out * 4),
            nn.Conv2d(ch_out * 4, ch_out, kernel_size=(1, 1))
        )
        
        # 残差连接投影层（当输入输出通道数不同时）
        self.shortcut = None
        if ch_in != ch_out:
            self.shortcut = nn.Conv2d(ch_in, ch_out, kernel_size=1, bias=False)
        
        # 最终激活和归一化
        self.final_act = nn.GELU()
        self.final_norm = nn.BatchNorm2d(ch_out)
    
    def forward(self, x):
        # 主分支
        out = self.conv(x)
        
        # 残差连接
        if self.shortcut is not None:
            x = self.shortcut(x)
        
        # 残差连接 + 最终处理
        out = out + x
        out = self.final_act(out)
        out = self.final_norm(out)
        
        return out

class PatchExpand(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        self.conv = nn.Conv2d(in_channels, out_channels * (scale_factor ** 2), 1)
        
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.conv(x)
        x = x.reshape(B, -1, self.scale_factor, self.scale_factor, H, W)
        x = x.permute(0, 1, 4, 2, 5, 3)
        x = x.reshape(B, -1, H * self.scale_factor, W * self.scale_factor)
        return x

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels=None, n_layer=4, scale_factor=2, 
                 shift_mode='dual_snake_shift'):
        super().__init__()
        assert in_channels % 4 == 0
        
        from model.mmcls_custom.models.backbones.sass_rwkv import StructureAwareRWKV2D
        
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.structure_aware_rwkv = StructureAwareRWKV2D(
            n_embd=in_channels,
            n_layer=n_layer,
            layer_id=0,
            shift_mode=shift_mode,
            key_norm=True,
            drop_path=0.1
        )
        
        self.norm2 = nn.BatchNorm2d(in_channels)
        
        # 跳跃连接处理
        self.use_skip = skip_channels is not None
        if self.use_skip:
            self.skip_proj = None
            if skip_channels != in_channels:
                self.skip_proj = nn.Conv2d(skip_channels, in_channels, 1)
            
            # 确保ChannelFusionConv的输入通道数能被groups整除
            fusion_in_channels = 2 * in_channels
            self.concat_layer = ChannelFusionConv(fusion_in_channels, in_channels)
        else:
            self.skip_proj = None
            self.concat_layer = None

        self.upsample = PatchExpand(in_channels, out_channels, scale_factor)
        
    def forward(self, x, skip):
        # 保存输入用于残差连接
        identity = x
        
        # RWKV处理
        x = self.norm1(x)
        x_sg = self.structure_aware_rwkv(x)
        
        # RWKV的残差连接
        x_sg = x_sg + identity
        
        # 处理跳跃连接
        if self.use_skip and skip is not None:
            skip_feat = skip
            if self.skip_proj is not None:
                skip_feat = self.skip_proj(skip_feat)
            
            x_cat = torch.cat([x_sg, skip_feat], dim=1)
            x_fused = self.concat_layer(x_cat)
        else:
            x_fused = x_sg
        
        x_fused = self.norm2(x_fused)
        out = self.upsample(x_fused)
        
        return out


class TSRWKV(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, img_size=512, encoder_pretrained_path=None):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.img_size = img_size
        # 确保与编码器的embed_dims一致
        self.embed_dims = [32, 64, 128, 192]  # stage1, stage2, stage3, stage4
        self.encoder = Encoder_S(embed_dims=self.embed_dims, img_size=img_size)
        
        if encoder_pretrained_path is not None:
            self.load_encoder_pretrained(encoder_pretrained_path)
        
        # CCM处理[enc3, enc2, enc1]对应[128, 64, 32]，目标维度32
        # 注意：CCM的target_size会根据实际输入动态计算，这里设置基础尺寸
        self.ccm = CCMix([self.embed_dims[2], self.embed_dims[1], self.embed_dims[0]], 
                         self.embed_dims[0], img_size//2)  # 基础target_size，会动态调整
        
        # 修复跳跃连接配置：第一个解码器不使用跳跃连接
        self.decoder_stage4 = DecoderBlock(192, 128, skip_channels=None, shift_mode='dual_snake_shift', scale_factor=2)
        self.decoder_stage3 = DecoderBlock(128, 64, skip_channels=128, shift_mode='dual_snake_shift', scale_factor=2)
        self.decoder_stage2 = DecoderBlock(64, 32, skip_channels=64, shift_mode='dual_snake_shift', scale_factor=2)
        self.decoder_stage1 = DecoderBlock(32, 16, skip_channels=32, shift_mode='dual_snake_shift', scale_factor=2)
        
        # 主分割头
        self.seg_head = nn.Conv2d(16, num_classes, kernel_size=1)
        
        # 深度监督分割头
        self.seg_head_dec4 = nn.Conv2d(128, num_classes, kernel_size=1)
        self.seg_head_dec3 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.seg_head_dec2 = nn.Conv2d(32, num_classes, kernel_size=1)
        
    def load_encoder_pretrained(self, pretrained_path):
        print(f"Loading encoder pretrained weights from: {pretrained_path}")
        try:
            pretrained_dict = torch.load(pretrained_path, map_location='cpu')
            
            if 'state_dict' in pretrained_dict:
                pretrained_dict = pretrained_dict['state_dict']
            elif 'model' in pretrained_dict:
                pretrained_dict = pretrained_dict['model']
            
            pretrained_params = sum(p.numel() for p in pretrained_dict.values())
            encoder_params_before = {name: param.clone() for name, param in self.encoder.named_parameters()}
            msg = self.encoder.load_state_dict(pretrained_dict, strict=False)
            
            loaded_params = 0
            loaded_keys = 0
            for name, param in self.encoder.named_parameters():
                if name in pretrained_dict:
                    loaded_params += param.numel()
                    loaded_keys += 1
            
            total_encoder_params = sum(p.numel() for p in self.encoder.parameters())
            
            print(f"✓ Encoder pretrained weights loaded successfully!")
            print(f"  Pretrained file contains: {pretrained_params:,} parameters")
            print(f"  Encoder total parameters: {total_encoder_params:,}")
            print(f"  Loaded parameters: {loaded_params:,} ({loaded_params/total_encoder_params*100:.1f}%)")
            print(f"  Loaded keys: {loaded_keys}")
            print(f"  Missing keys: {len(msg.missing_keys)}")
            print(f"  Unexpected keys: {len(msg.unexpected_keys)}")
            
            if msg.missing_keys:
                print(f"\n  Missing keys (first 10): {msg.missing_keys[:10]}")
            if msg.unexpected_keys:
                print(f"  Unexpected keys (first 10): {msg.unexpected_keys[:10]}")
                
        except Exception as e:
            print(f"⚠ Warning: Could not load encoder pretrained weights: {e}")
            print(f"  Continuing with randomly initialized encoder...")
    
    def freeze_encoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = False
            
    def unfreeze_encoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = True

    
    def forward(self, x):
        # 输入通道处理
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            x = x[:, :3, :, :]
        
        # 编码器前向传播，保存各阶段特征
        for blk in self.encoder.stage0:
            x = blk(x)
        enc0 = x  # stem_dim=24
        
        for blk in self.encoder.stage1:
            x = blk(x)
        enc1 = x  # 32维
        
        for blk in self.encoder.stage2:
            x = blk(x)
        enc2 = x  # 64维
        
        for blk in self.encoder.stage3:
            x = blk(x)
        enc3 = x  # 128维
        
        for blk in self.encoder.stage4:
            x = blk(x)
        enc4 = x  # 192维
        
        # CCM融合特征，验证输入输出维度
        enc3_fused, enc2_fused, enc1_fused = self.ccm([enc3, enc2, enc1])
        
        # 解码器前向传播，修复跳跃连接
        dec4 = self.decoder_stage4(enc4, None)  # 192->128, 无跳跃连接
        dec3 = self.decoder_stage3(dec4, enc3_fused)  # 128->64, 跳跃连接128维
        dec2 = self.decoder_stage2(dec3, enc2_fused)  # 64->32, 跳跃连接64维
        dec1 = self.decoder_stage1(dec2, enc1_fused)  # 32->16, 跳跃连接32维
        
        out = self.seg_head(dec1)

        out_dec4 = F.interpolate(self.seg_head_dec4(dec4), 
                                 size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        out_dec3 = F.interpolate(self.seg_head_dec3(dec3), 
                                 size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        out_dec2 = F.interpolate(self.seg_head_dec2(dec2), 
                                 size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        
        return out, out_dec4, out_dec3, out_dec2
