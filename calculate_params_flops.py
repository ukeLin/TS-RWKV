import torch
import sys
import os
from thop import profile, clever_format

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.TSRWKV import TSRWKV

# 检查CUDA是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def calculate_params_flops(layers, dims, img_size=256, num_classes=9):
    """
    计算给定配置下的参数量和FLOPs
    
    Args:
        layers: 编码器层数配置，例如 [2,2,4,2] 或 [3,3,6,3]
        dims: 编码器维度配置，例如 [32,64,128,192]
        img_size: 输入图像尺寸
        num_classes: 分类数量
    
    Returns:
        params: 参数量 (M)
        flops: FLOPs (G)
    """
    # 创建模型 - 需要修改TSRWKV以支持自定义layers和dims
    # 这里我们需要直接创建encoder
    from model.Encoder import Encoder
    
    # 创建完整的TSRWKV模型，使用传入的img_size
    model = TSRWKV(in_channels=3, num_classes=num_classes, img_size=img_size)
    
    # 替换encoder为自定义配置
    model.encoder = Encoder(
        dim_in=3,
        num_classes=1000,  # encoder的分类头（不影响UNet）
        img_size=img_size,
        depths=layers,
        stem_dim=24,
        embed_dims=dims,
        exp_ratios=[2., 2.5, 3.0, 4.0],
        norm_layers=['bn_2d', 'bn_2d', 'ln_2d', 'ln_2d'],
        act_layers=['silu', 'silu', 'gelu', 'gelu'],
        dw_kss=[5, 5, 5, 5],
        attn_ss=[False, False, True, True],
        drop=0.,
        drop_path=0.05
    )
    
    # 更新embed_dims以匹配encoder
    model.embed_dims = dims
    
    # 重新创建CCM和decoder以匹配新的dims
    from model.ccm import CCMix
    from model.TSRWKV import DecoderBlock
    import torch.nn as nn
    
    model.ccm = CCMix([dims[2], dims[1], dims[0]], dims[0], img_size//2)
    
    model.decoder_stage4 = DecoderBlock(dims[3], dims[2], skip_channels=None, 
                                        shift_mode='dual_snake_shift', scale_factor=2)
    model.decoder_stage3 = DecoderBlock(dims[2], dims[1], skip_channels=dims[2], 
                                        shift_mode='dual_snake_shift', scale_factor=2)
    model.decoder_stage2 = DecoderBlock(dims[1], dims[0], skip_channels=dims[1], 
                                        shift_mode='dual_snake_shift', scale_factor=2)
    model.decoder_stage1 = DecoderBlock(dims[0], 16, skip_channels=dims[0], 
                                        shift_mode='dual_snake_shift', scale_factor=2)
    
    model.seg_head = nn.Conv2d(16, num_classes, kernel_size=1)
    model.seg_head_dec4 = nn.Conv2d(dims[2], num_classes, kernel_size=1)
    model.seg_head_dec3 = nn.Conv2d(dims[1], num_classes, kernel_size=1)
    model.seg_head_dec2 = nn.Conv2d(dims[0], num_classes, kernel_size=1)
    
    model.eval()
    model.to(device)  # 移动模型到设备
    
    # 创建输入张量
    input_tensor = torch.randn(1, 3, img_size, img_size).to(device)
    
    # 计算FLOPs和参数量
    with torch.no_grad():
        flops, params = profile(model, inputs=(input_tensor,), verbose=False)
    
    # 转换为M和G单位
    params_m = params / 1e6
    flops_g = flops / 1e9
    
    return params_m, flops_g


def verify_standard_model():
    """
    验证标准模型的参数量和FLOPs
    """
    print("\n" + "=" * 80)
    print("验证标准模型 (512×512输入)")
    print("=" * 80)
    
    # 标准配置: [3,3,6,3] layers, [32,64,128,192] dims
    layers = [3, 3, 6, 3]
    dims = [32, 64, 128, 192]
    
    try:
        params_m, flops_g = calculate_params_flops(layers, dims, img_size=512, num_classes=9)
        print(f"标准模型 (512×512):")
        print(f"  Layers: {layers}")
        print(f"  Dims: {dims}")
        print(f"  参数量: {params_m:.2f}M")
        print(f"  FLOPs: {flops_g:.2f}G")
        print(f"\n预期FLOPs: 45.12G (您提供的参考值)")
        print(f"计算FLOPs: {flops_g:.2f}G")
        print(f"差异: {abs(flops_g - 45.12):.2f}G")
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

def main():
    """
    测试表格中的所有配置
    """
    # 首先验证标准模型
    verify_standard_model()
    
    print("\n" + "=" * 80)
    print("编码器配置消融实验 - 参数量和FLOPs计算 (256×256输入)")
    print("=" * 80)
    print(f"{'Layers':<20} {'Dims':<25} {'#Params (M)':<15} {'#FLOPs (G)':<15}")
    print("-" * 80)
    
    # 表格中的配置 (256×256输入)
    configs = [
        # 不同层数配置
        ([2, 2, 4, 2], [32, 64, 128, 192], "Layers ablation 1"),
        ([3, 3, 6, 3], [32, 64, 128, 192], "Layers ablation 2 (Best)"),
        ([4, 4, 8, 4], [32, 64, 128, 192], "Layers ablation 3"),
        
        # 不同维度配置
        ([3, 3, 6, 3], [32, 48, 96, 160], "Dims ablation 1"),
        ([3, 3, 6, 3], [48, 72, 144, 240], "Dims ablation 2"),
        ([3, 3, 6, 3], [64, 96, 192, 320], "Dims ablation 3"),
    ]
    
    results = []
    
    for layers, dims, description in configs:
        try:
            params_m, flops_g = calculate_params_flops(layers, dims, img_size=512, num_classes=2)
            results.append((layers, dims, params_m, flops_g, description))
            
            layers_str = str(layers)
            dims_str = str(dims)
            print(f"{layers_str:<20} {dims_str:<25} {params_m:<15.2f} {flops_g:<15.2f}")
            
        except Exception as e:
            print(f"{str(layers):<20} {str(dims):<25} Error: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("-" * 80)
    print("\n详细结果 (256×256):")
    print("=" * 80)
    
    for layers, dims, params_m, flops_g, description in results:
        print(f"\n配置: {description}")
        print(f"  Layers: {layers}")
        print(f"  Dims: {dims}")
        print(f"  参数量: {params_m:.2f}M")
        print(f"  FLOPs: {flops_g:.2f}G")
    
    print("\n" + "=" * 80)
    print("计算完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()
