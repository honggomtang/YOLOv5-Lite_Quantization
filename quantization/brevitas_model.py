"""
YOLOv5-Lite Brevitas Quantized Model
====================================
Brevitas를 사용한 INT8 양자화 모델 변환

W8A8: Weight 8-bit, Activation 8-bit
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any

import brevitas.nn as qnn
from brevitas.quant import Int8WeightPerTensorFloat, Int8ActPerTensorFloat
from brevitas.quant import Int8Bias


class QuantConv2d(nn.Module):
    """
    Brevitas QuantConv2d wrapper for YOLOv5-Lite Conv layers
    Conv2d + BatchNorm2d -> QuantConv2d (fused)
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bias: bool = False,
        weight_bit_width: int = 8,
        act_bit_width: int = 8,
    ):
        super().__init__()
        
        self.conv = qnn.QuantConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
            weight_bit_width=weight_bit_width,
            weight_quant=Int8WeightPerTensorFloat,
            return_quant_tensor=True,
        )
        
        self.act = qnn.QuantReLU(
            bit_width=act_bit_width,
            act_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True,
        )
    
    def forward(self, x):
        x = self.conv(x)
        x = self.act(x)
        return x


def convert_conv_to_quant(
    module: nn.Module,
    weight_bit_width: int = 8,
    act_bit_width: int = 8,
) -> nn.Module:
    """
    Conv2d + BatchNorm + Act -> QuantConv2d로 변환
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            quant_conv = qnn.QuantConv2d(
                in_channels=child.in_channels,
                out_channels=child.out_channels,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups,
                bias=child.bias is not None,
                weight_bit_width=weight_bit_width,
                weight_quant=Int8WeightPerTensorFloat,
            )
            
            quant_conv.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                quant_conv.bias.data.copy_(child.bias.data)
            
            setattr(module, name, quant_conv)
        else:
            convert_conv_to_quant(child, weight_bit_width, act_bit_width)
    
    return module


class QuantizedYOLOv5Lite(nn.Module):
    """
    Brevitas 양자화를 적용한 YOLOv5-Lite 모델
    """
    
    def __init__(
        self,
        model: nn.Module,
        weight_bit_width: int = 8,
        act_bit_width: int = 8,
        calibrate: bool = True,
    ):
        super().__init__()
        self.weight_bit_width = weight_bit_width
        self.act_bit_width = act_bit_width
        
        self.quant_inp = qnn.QuantIdentity(
            bit_width=act_bit_width,
            act_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True,
        )
        
        self.model = model
        self._quantize_model()
        
        self.names = getattr(model, 'names', None)
        self.stride = getattr(model, 'stride', None)
        self.nc = getattr(model, 'nc', None)
    
    def _quantize_model(self):
        """모델의 Conv2d 레이어들을 QuantConv2d로 변환"""
        self._replace_conv_layers(self.model)
    
    def _replace_conv_layers(self, module: nn.Module, prefix: str = ''):
        """재귀적으로 Conv2d를 QuantConv2d로 교체"""
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            
            if isinstance(child, nn.Conv2d) and not isinstance(child, qnn.QuantConv2d):
                quant_conv = qnn.QuantConv2d(
                    in_channels=child.in_channels,
                    out_channels=child.out_channels,
                    kernel_size=child.kernel_size,
                    stride=child.stride,
                    padding=child.padding,
                    dilation=child.dilation,
                    groups=child.groups,
                    bias=child.bias is not None,
                    weight_bit_width=self.weight_bit_width,
                    weight_quant=Int8WeightPerTensorFloat,
                )
                
                with torch.no_grad():
                    quant_conv.weight.data.copy_(child.weight.data)
                    if child.bias is not None:
                        quant_conv.bias.data.copy_(child.bias.data)
                
                setattr(module, name, quant_conv)
            else:
                self._replace_conv_layers(child, full_name)
    
    def forward(self, x):
        return self.model(x)


def create_quantized_model(
    weights_path: str,
    weight_bit_width: int = 8,
    act_bit_width: int = 8,
    device: str = 'cpu',
) -> QuantizedYOLOv5Lite:
    """
    양자화된 YOLOv5-Lite 모델 생성
    
    Args:
        weights_path: FP32 가중치 파일 경로
        weight_bit_width: 가중치 비트 폭 (기본: 8)
        act_bit_width: 활성화 비트 폭 (기본: 8)
        device: 디바이스 (cpu/cuda)
    
    Returns:
        QuantizedYOLOv5Lite: 양자화된 모델
    """
    import sys
    from pathlib import Path
    ROOT = Path(__file__).parent.parent
    sys.path.append(str(ROOT))
    
    from models.experimental import attempt_load
    
    print(f"Loading FP32 model from {weights_path}...")
    model = attempt_load(weights_path, map_location=device)
    model.eval()
    
    print(f"Creating W{weight_bit_width}A{act_bit_width} quantized model...")
    quant_model = QuantizedYOLOv5Lite(
        model=model,
        weight_bit_width=weight_bit_width,
        act_bit_width=act_bit_width,
    )
    
    return quant_model


def calibrate_model(
    model: nn.Module,
    calibration_loader,
    device: str = 'cpu',
    num_batches: int = 100,
):
    """
    PTQ calibration 수행
    
    Args:
        model: 양자화된 모델
        calibration_loader: 교정용 데이터 로더
        device: 디바이스
        num_batches: 교정에 사용할 배치 수
    """
    print(f"Calibrating model with {num_batches} batches...")
    model.eval()
    model.to(device)
    
    with torch.no_grad():
        for i, (images, *_) in enumerate(calibration_loader):
            if i >= num_batches:
                break
            
            images = images.to(device).float() / 255.0
            _ = model(images)
            
            if (i + 1) % 10 == 0:
                print(f"  Calibrated {i + 1}/{num_batches} batches")
    
    print("Calibration complete!")


def save_quantized_model(model: nn.Module, save_path: str):
    """양자화된 모델 저장"""
    torch.save({
        'model': model.state_dict(),
        'weight_bit_width': model.weight_bit_width,
        'act_bit_width': model.act_bit_width,
        'names': model.names,
        'stride': model.stride,
        'nc': model.nc,
    }, save_path)
    print(f"Quantized model saved to {save_path}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Create Brevitas quantized YOLOv5-Lite model')
    parser.add_argument('--weights', type=str, default='weights/v5lite-e.pt', help='FP32 weights path')
    parser.add_argument('--weight-bits', type=int, default=8, help='Weight bit width')
    parser.add_argument('--act-bits', type=int, default=8, help='Activation bit width')
    parser.add_argument('--save', type=str, default='quantized/w8a8_model.pt', help='Save path')
    parser.add_argument('--device', type=str, default='cpu', help='Device')
    
    args = parser.parse_args()
    
    quant_model = create_quantized_model(
        weights_path=args.weights,
        weight_bit_width=args.weight_bits,
        act_bit_width=args.act_bits,
        device=args.device,
    )
    
    import os
    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    save_quantized_model(quant_model, args.save)
    
    print(f"\nModel summary:")
    print(f"  Weight bits: {args.weight_bits}")
    print(f"  Activation bits: {args.act_bits}")
    print(f"  Saved to: {args.save}")
