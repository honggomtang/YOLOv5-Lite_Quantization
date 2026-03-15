"""
YOLOv5-Lite 양자화 모듈
======================
W4A8 (Weight 4-bit, Activation 8-bit) 양자화 구현

FPGA에서 W4A8을 사용하는 이유:
1. 메모리 대역폭 절감: 가중치 크기 8배 감소 (FP32 -> INT4)
2. 연산 효율: INT8 MAC 유닛 활용
3. 전력 효율: 정수 연산이 부동소수점 대비 효율적

양자화 공식:
    Q(x) = round(x / scale) + zero_point
    x' = (Q(x) - zero_point) * scale

이 모듈은 기본 구조만 제공합니다.
실제 FPGA 배포 시 타겟 플랫폼에 맞게 수정이 필요합니다.
"""

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple
from pathlib import Path


# ============================================================================
# 양자화 설정
# ============================================================================
@dataclass
class QuantConfig:
    """
    양자화 설정 클래스
    
    Attributes:
        weight_bits: 가중치 비트 수 (기본값 4)
        activation_bits: 활성화 비트 수 (기본값 8)
        symmetric: 대칭 양자화 여부
        per_channel: 채널별 양자화 여부 (가중치)
        calibration_method: 교정 방법 ('minmax', 'histogram', 'entropy')
    """
    weight_bits: int = 4
    activation_bits: int = 8
    symmetric: bool = True
    per_channel: bool = True
    calibration_method: str = 'minmax'
    
    def __post_init__(self):
        assert self.weight_bits in [2, 4, 8], "Weight bits must be 2, 4, or 8"
        assert self.activation_bits in [4, 8, 16], "Activation bits must be 4, 8, or 16"
        
    @property
    def weight_qmin(self):
        if self.symmetric:
            return -(2 ** (self.weight_bits - 1))
        return 0
    
    @property
    def weight_qmax(self):
        if self.symmetric:
            return 2 ** (self.weight_bits - 1) - 1
        return 2 ** self.weight_bits - 1
    
    @property
    def activation_qmin(self):
        if self.symmetric:
            return -(2 ** (self.activation_bits - 1))
        return 0
    
    @property
    def activation_qmax(self):
        if self.symmetric:
            return 2 ** (self.activation_bits - 1) - 1
        return 2 ** self.activation_bits - 1


# ============================================================================
# 양자화 유틸리티 함수
# ============================================================================
def compute_scale_zp(tensor: torch.Tensor, qmin: int, qmax: int, 
                     symmetric: bool = True) -> Tuple[float, int]:
    """
    양자화 scale과 zero_point를 계산합니다.
    
    Args:
        tensor: 양자화할 텐서
        qmin: 최소 양자화 값
        qmax: 최대 양자화 값
        symmetric: 대칭 양자화 여부
    
    Returns:
        scale: 양자화 스케일
        zero_point: 양자화 zero point
    """
    min_val = tensor.min().item()
    max_val = tensor.max().item()
    
    if symmetric:
        max_abs = max(abs(min_val), abs(max_val))
        scale = max_abs / qmax if max_abs != 0 else 1.0
        zero_point = 0
    else:
        scale = (max_val - min_val) / (qmax - qmin) if max_val != min_val else 1.0
        zero_point = int(round(qmin - min_val / scale))
        zero_point = max(qmin, min(qmax, zero_point))
    
    return scale, zero_point


def quantize_tensor(tensor: torch.Tensor, scale: float, zero_point: int,
                    qmin: int, qmax: int) -> torch.Tensor:
    """
    텐서를 양자화합니다.
    
    Q(x) = clamp(round(x / scale) + zero_point, qmin, qmax)
    """
    q_tensor = torch.round(tensor / scale) + zero_point
    q_tensor = torch.clamp(q_tensor, qmin, qmax)
    return q_tensor.to(torch.int8 if qmax <= 127 else torch.int16)


def dequantize_tensor(q_tensor: torch.Tensor, scale: float, 
                      zero_point: int) -> torch.Tensor:
    """
    양자화된 텐서를 역양자화합니다.
    
    x' = (Q(x) - zero_point) * scale
    """
    return (q_tensor.float() - zero_point) * scale


# ============================================================================
# 양자화 레이어 래퍼
# ============================================================================
class QuantizedConv2d(nn.Module):
    """
    양자화된 Conv2d 레이어
    
    FPGA 구현 시 이 클래스의 forward 함수가 실제 연산을 나타냅니다:
    1. 입력 활성화 양자화 (8-bit)
    2. 가중치는 미리 양자화되어 저장 (4-bit)
    3. 정수 행렬 곱셈
    4. 출력 역양자화 및 활성화 함수 적용
    """
    def __init__(self, original_conv: nn.Conv2d, config: QuantConfig):
        super().__init__()
        
        self.config = config
        
        # 원본 Conv2d 속성 복사
        self.in_channels = original_conv.in_channels
        self.out_channels = original_conv.out_channels
        self.kernel_size = original_conv.kernel_size
        self.stride = original_conv.stride
        self.padding = original_conv.padding
        self.groups = original_conv.groups
        
        # 가중치 양자화
        weight = original_conv.weight.data
        
        if config.per_channel:
            # 채널별 양자화
            self.weight_scales = []
            self.weight_zps = []
            q_weight = torch.zeros_like(weight)
            
            for c in range(self.out_channels):
                scale, zp = compute_scale_zp(
                    weight[c], config.weight_qmin, config.weight_qmax, config.symmetric
                )
                self.weight_scales.append(scale)
                self.weight_zps.append(zp)
                q_weight[c] = quantize_tensor(
                    weight[c], scale, zp, config.weight_qmin, config.weight_qmax
                )
            
            self.register_buffer('weight_scale', torch.tensor(self.weight_scales))
            self.register_buffer('weight_zp', torch.tensor(self.weight_zps))
        else:
            # 텐서별 양자화
            scale, zp = compute_scale_zp(
                weight, config.weight_qmin, config.weight_qmax, config.symmetric
            )
            q_weight = quantize_tensor(
                weight, scale, zp, config.weight_qmin, config.weight_qmax
            )
            self.register_buffer('weight_scale', torch.tensor([scale]))
            self.register_buffer('weight_zp', torch.tensor([zp]))
        
        self.register_buffer('quantized_weight', q_weight)
        
        # 바이어스 처리
        if original_conv.bias is not None:
            self.register_buffer('bias', original_conv.bias.data.clone())
        else:
            self.bias = None
        
        # 활성화 양자화 파라미터 (교정 후 설정)
        self.register_buffer('input_scale', torch.tensor([1.0]))
        self.register_buffer('input_zp', torch.tensor([0]))
        self.register_buffer('output_scale', torch.tensor([1.0]))
        self.register_buffer('output_zp', torch.tensor([0]))
        
        self.calibrated = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        양자화된 합성곱 연산
        
        실제 FPGA에서는:
        1. 입력: INT8 (x_q)
        2. 가중치: INT4 (w_q)  
        3. 연산: INT8 x INT4 -> INT32 누적
        4. 출력: INT8 또는 FP32
        
        여기서는 시뮬레이션을 위해 float로 처리합니다.
        """
        if self.calibrated:
            # 입력 양자화
            x_q = quantize_tensor(
                x, self.input_scale.item(), self.input_zp.item(),
                self.config.activation_qmin, self.config.activation_qmax
            )
            # 시뮬레이션: float으로 역양자화 후 연산
            x = dequantize_tensor(x_q, self.input_scale.item(), self.input_zp.item())
        
        # 가중치 역양자화 (시뮬레이션)
        if self.config.per_channel:
            weight = torch.zeros_like(self.quantized_weight, dtype=torch.float32)
            for c in range(self.out_channels):
                weight[c] = dequantize_tensor(
                    self.quantized_weight[c], 
                    self.weight_scale[c].item(),
                    self.weight_zp[c].item()
                )
        else:
            weight = dequantize_tensor(
                self.quantized_weight,
                self.weight_scale.item(),
                self.weight_zp.item()
            )
        
        # 합성곱 연산
        output = nn.functional.conv2d(
            x, weight, self.bias, 
            self.stride, self.padding, 1, self.groups
        )
        
        return output
    
    def calibrate(self, input_tensor: torch.Tensor):
        """활성화 양자화 파라미터를 교정합니다."""
        scale, zp = compute_scale_zp(
            input_tensor, 
            self.config.activation_qmin, 
            self.config.activation_qmax,
            self.config.symmetric
        )
        self.input_scale.fill_(scale)
        self.input_zp.fill_(zp)
        self.calibrated = True


# ============================================================================
# 모델 양자화 함수
# ============================================================================
def quantize_model(model: nn.Module, config: QuantConfig = None) -> nn.Module:
    """
    모델의 Conv2d 레이어를 양자화된 버전으로 교체합니다.
    
    Args:
        model: 원본 PyTorch 모델
        config: 양자화 설정 (기본값: W4A8)
    
    Returns:
        양자화된 모델
    
    사용 예:
        config = QuantConfig(weight_bits=4, activation_bits=8)
        q_model = quantize_model(model, config)
        calibrate_model(q_model, calibration_data)
    """
    if config is None:
        config = QuantConfig()  # 기본값: W4A8
    
    print(f"Quantizing model with W{config.weight_bits}A{config.activation_bits}")
    
    quantized_layers = 0
    
    def replace_conv(module, name=''):
        nonlocal quantized_layers
        
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            
            if isinstance(child, nn.Conv2d):
                # Conv2d를 QuantizedConv2d로 교체
                q_conv = QuantizedConv2d(child, config)
                setattr(module, child_name, q_conv)
                quantized_layers += 1
            else:
                replace_conv(child, full_name)
    
    model_copy = model  # 실제로는 deepcopy 사용 권장
    replace_conv(model_copy)
    
    print(f"Quantized {quantized_layers} Conv2d layers")
    
    return model_copy


def calibrate_model(model: nn.Module, calibration_data: torch.Tensor):
    """
    교정 데이터를 사용하여 활성화 양자화 파라미터를 설정합니다.
    
    Args:
        model: 양자화된 모델
        calibration_data: 교정용 입력 데이터 (대표적인 이미지들)
    
    PTQ (Post-Training Quantization) 과정:
    1. 교정 데이터로 forward pass 실행
    2. 각 레이어의 활성화 범위 수집
    3. 양자화 파라미터 (scale, zero_point) 계산
    """
    print("Calibrating model...")
    
    model.eval()
    
    # 활성화 범위 수집을 위한 hook
    activation_stats = {}
    hooks = []
    
    def make_hook(name):
        def hook(module, input, output):
            if name not in activation_stats:
                activation_stats[name] = {'min': float('inf'), 'max': float('-inf')}
            
            out_flat = output.detach().flatten()
            activation_stats[name]['min'] = min(activation_stats[name]['min'], out_flat.min().item())
            activation_stats[name]['max'] = max(activation_stats[name]['max'], out_flat.max().item())
        return hook
    
    # QuantizedConv2d에 hook 등록
    for name, module in model.named_modules():
        if isinstance(module, QuantizedConv2d):
            h = module.register_forward_hook(make_hook(name))
            hooks.append(h)
    
    # 교정 데이터로 forward pass
    with torch.no_grad():
        if calibration_data.dim() == 3:
            calibration_data = calibration_data.unsqueeze(0)
        _ = model(calibration_data)
    
    # hook 제거
    for h in hooks:
        h.remove()
    
    # 수집된 통계로 양자화 파라미터 설정
    for name, module in model.named_modules():
        if isinstance(module, QuantizedConv2d) and name in activation_stats:
            stats = activation_stats[name]
            # 간단히 minmax 방식 사용
            dummy_tensor = torch.tensor([stats['min'], stats['max']])
            module.calibrate(dummy_tensor)
    
    print(f"Calibrated {len(activation_stats)} layers")


# ============================================================================
# 양자화 모델 저장/로드
# ============================================================================
def save_quantized_model(model: nn.Module, path: str):
    """양자화된 모델을 저장합니다."""
    save_dict = {
        'state_dict': model.state_dict(),
        'config': None  # QuantConfig 저장 필요
    }
    torch.save(save_dict, path)
    print(f"Quantized model saved to {path}")


def export_quantized_weights(model: nn.Module, output_dir: str):
    """
    양자화된 가중치를 FPGA용 형식으로 내보냅니다.
    
    FPGA에서 사용할 수 있는 형식으로 저장:
    - 4-bit packed weights
    - Scale factors
    - Zero points
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, module in model.named_modules():
        if isinstance(module, QuantizedConv2d):
            # 가중치 저장
            weight_path = output_dir / f"{name.replace('.', '_')}_weight.npy"
            np.save(weight_path, module.quantized_weight.cpu().numpy())
            
            # 스케일 저장
            scale_path = output_dir / f"{name.replace('.', '_')}_scale.npy"
            np.save(scale_path, module.weight_scale.cpu().numpy())
            
            print(f"Exported: {name}")
    
    print(f"Weights exported to {output_dir}")


# ============================================================================
# CLI 인터페이스
# ============================================================================
if __name__ == '__main__':
    import argparse
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    
    from models.yolo import Model
    
    parser = argparse.ArgumentParser(description='Quantize YOLOv5-Lite model')
    parser.add_argument('--cfg', type=str, default='models/v5Lite-e.yaml', help='model config')
    parser.add_argument('--weights', type=str, default=None, help='pretrained weights')
    parser.add_argument('--weight-bits', type=int, default=4, help='weight quantization bits')
    parser.add_argument('--activation-bits', type=int, default=8, help='activation quantization bits')
    parser.add_argument('--output', type=str, default='quantized_model.pt', help='output path')
    
    opt = parser.parse_args()
    
    # 모델 로드
    print(f"Loading model from {opt.cfg}...")
    model = Model(opt.cfg)
    
    if opt.weights:
        model.load_state_dict(torch.load(opt.weights)['model'].state_dict())
    
    # 양자화 설정
    config = QuantConfig(
        weight_bits=opt.weight_bits,
        activation_bits=opt.activation_bits
    )
    
    print(f"\nQuantization config: W{config.weight_bits}A{config.activation_bits}")
    
    # 모델 양자화
    q_model = quantize_model(model, config)
    
    # 더미 데이터로 교정 (실제로는 실제 이미지 사용)
    dummy_input = torch.randn(1, 3, 320, 320)
    calibrate_model(q_model, dummy_input)
    
    # 저장
    save_quantized_model(q_model, opt.output)
    
    print("\nQuantization complete!")
    print(f"Original model: FP32")
    print(f"Quantized model: W{config.weight_bits}A{config.activation_bits}")
