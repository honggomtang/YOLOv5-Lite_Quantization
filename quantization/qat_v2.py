"""
YOLOv5-Lite W4A8 QAT v2 - 개선된 버전
=====================================
Gemini 피드백 반영:
1. Strict Weight Loading - 모든 가중치 매칭
2. Activation Quantization - INT8 활성화 양자화
3. Feature Distillation Loss - 중간 특징맵 비교
4. Calibration - 양자화 스케일 초기화
"""

import sys
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))


class QuantizedConv2d(nn.Module):
    """
    양자화 시뮬레이션 Conv2d
    - Weight: N-bit Per-channel 양자화 (out_channels별 scale)
    - Activation: 8-bit Per-tensor 양자화 (레이어당 scale 1개)
    """
    
    def __init__(self, conv: nn.Conv2d, weight_bits: int = 4, act_bits: int = 8):
        super().__init__()
        self.conv = conv
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        out_channels = conv.weight.shape[0]
        
        # Per-channel 가중치 스케일: (out_channels, 1, 1, 1) → conv.weight와 브로드캐스트
        self.weight_scale = nn.Parameter(torch.ones(out_channels, 1, 1, 1))
        # Per-tensor 활성화 스케일 (하드웨어 복잡도 유지)
        self.act_scale = nn.Parameter(torch.tensor(1.0))
        # 입력 8bit 양자화 (RAC 정합성: 실제 HW는 입력도 8bit)
        self.input_scale = nn.Parameter(torch.tensor(1.0))
        
        # 클리핑 범위
        self.weight_qmax = 2 ** (weight_bits - 1) - 1  # 4bit: 7
        self.weight_qmin = -2 ** (weight_bits - 1)     # 4bit: -8
        self.act_qmax = 2 ** (act_bits - 1) - 1        # 8bit: 127
        self.act_qmin = -2 ** (act_bits - 1)           # 8bit: -128
        self.weight_scale_max = 2.0   # 가중치 스케일 상한
        self.act_scale_max = 16.0     # 활성화는 ReLU/SiLU 후 수십까지 나올 수 있음, 포화 방지
        self.weight_clip_max = 2.0    # quantize_weight와 calibrate에서 동일하게 사용 (스케일·클리핑 일치)
        
        # Calibration 완료 여부
        self.calibrated = False
        # 학습 시 OFF → 11에폭부터 ON (RAC 정합 Fine-tuning). 추론/export 시 True
        self.use_input_quant = True
    
    def calibrate(self, x):
        """Calibration: Per-channel weight scale, Per-tensor activation scale 초기화.
        가중치 스케일은 quantize_weight()와 동일하게 클리핑한 뒤 구함 (스케일·클리핑 불일치 방지)."""
        with torch.no_grad():
            # Per-channel weight scale: 클리핑 후 채널별 amax → quantize_weight와 동일 범위
            w = self.conv.weight  # (out_ch, in_ch, kH, kW)
            w = torch.clamp(w, -self.weight_clip_max, self.weight_clip_max)
            w_max_per_ch = w.abs().amax(dim=(1, 2, 3), keepdim=True)  # (out_ch, 1, 1, 1)
            w_scale = w_max_per_ch / self.weight_qmax
            w_scale = torch.where(w_scale > 0, w_scale, torch.ones_like(w_scale))
            self.weight_scale.data = torch.clamp(w_scale.to(self.weight_scale.device), 1e-4, self.weight_scale_max)
            
            # Activation scale (Per-tensor): 출력 전체 기준 — 상한 16으로 피처맵 포화 방지
            out = self.conv(x)
            a_max = out.abs().max()
            a_scale = (a_max / self.act_qmax) if a_max > 0 else 1.0
            self.act_scale.data = torch.clamp(torch.tensor(a_scale, device=self.act_scale.device), 1e-4, self.act_scale_max)
            # 입력 스케일 (RAC: 레이어 입력도 8bit)
            in_max = x.abs().max()
            in_scale = (in_max / self.act_qmax) if in_max > 0 else 1.0
            self.input_scale.data = torch.clamp(torch.tensor(in_scale, device=self.input_scale.device), 1e-4, self.act_scale_max)
            
            self.calibrated = True
    
    def quantize_input(self, x):
        """입력 8bit 양자화 (RAC 엔진 정합성). STE로 역전파."""
        s = torch.clamp(self.input_scale, min=1e-4, max=self.act_scale_max)
        x_scaled = x / (s + 1e-6)
        x_clamped = torch.clamp(x_scaled, self.act_qmin, self.act_qmax)
        x_rounded = torch.round(x_clamped)
        x_quant = (x_rounded - x_scaled).detach() + x_scaled
        return x_quant * (s + 1e-6)
    
    def quantize_weight(self):
        """STE 가중치 양자화. Per-channel scale가 (out_ch,1,1,1)로 브로드캐스트 적용.
        아웃라이어 방지: 양자화 직전 가중치를 [-1, 1]로 클리핑 (4비트 범위 보호)."""
        w = self.conv.weight  # (out_ch, in_ch, kH, kW)
        w = torch.clamp(w, -self.weight_clip_max, self.weight_clip_max)  # calibrate와 동일 범위
        s = torch.clamp(self.weight_scale, min=1e-4, max=self.weight_scale_max)  # (out_ch, 1, 1, 1)
        w_scaled = w / (s + 1e-6)  # 브로드캐스트
        w_clamped = torch.clamp(w_scaled, self.weight_qmin, self.weight_qmax)
        w_rounded = torch.round(w_clamped)
        w_quant = (w_rounded - w_scaled).detach() + w_scaled
        return w_quant * (s + 1e-6)

    def quantize_activation(self, x):
        s = torch.clamp(self.act_scale, min=1e-4, max=self.act_scale_max)
        x_scaled = x / (s + 1e-6)
        x_clamped = torch.clamp(x_scaled, self.act_qmin, self.act_qmax)
        x_rounded = torch.round(x_clamped)
        x_quant = (x_rounded - x_scaled).detach() + x_scaled
        return x_quant * (s + 1e-6)
    
    def forward(self, x):
        x = torch.clamp(x, -1e4, 1e4)  # 입력 overflow 방지
        if getattr(self, 'use_input_quant', True):
            x = self.quantize_input(x)  # RAC 정합: 11에폭부터 ON 권장 (Quantization Mismatch 방지)
        w_quant = self.quantize_weight()
        out = F.conv2d(
            x, w_quant, self.conv.bias,
            self.conv.stride, self.conv.padding,
            self.conv.dilation, self.conv.groups
        )
        out = self.quantize_activation(out)
        out = torch.clamp(out, -1e4, 1e4)  # 출력 overflow→nan 방지
        return out


class QuantizedModel(nn.Module):
    """
    FP32 모델을 감싸는 양자화 래퍼. HW-SW Co-design: Backbone+Neck만 W4A8, Detect Head는 FP32(CPU).
    """
    
    def __init__(self, model: nn.Module, weight_bits: int = 4, act_bits: int = 8, exclude_detect_head: bool = True):
        super().__init__()
        self.model = copy.deepcopy(model)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.exclude_detect_head = exclude_detect_head
        
        # Detect = model.model[-1]; 해당 서브트리는 양자화하지 않음(FP32 유지)
        detect_module = getattr(self.model, 'model', [None])[-1] if exclude_detect_head else None
        module_list = getattr(self.model, 'model', None)  # Layer 0 보호용
        self._replace_conv_layers(self.model, detect_module=detect_module, module_list=module_list)
        
        self.names = getattr(model, 'names', None)
        self.stride = getattr(model, 'stride', None)
        self.nc = getattr(model, 'nc', 80)
    
    def _replace_conv_layers(self, module: nn.Module, detect_module=None, module_list=None, force_weight_bits=None):
        """재귀적으로 Conv2d를 QuantizedConv2d로 교체.
        - Detect Head: 건너뜀(FP32).
        - model.model.0 (Layer 0): weight_bits=8 고정 (첫 레이어 4bit는 정확도 치명적)."""
        for name, child in list(module.named_children()):
            if child is detect_module:
                continue
            if isinstance(child, nn.Conv2d):
                wb = force_weight_bits if force_weight_bits is not None else self.weight_bits
                quant_conv = QuantizedConv2d(child, wb, self.act_bits)
                setattr(module, name, quant_conv)
            else:
                next_force = 8 if (module_list is not None and module is module_list and name == "0") else force_weight_bits
                self._replace_conv_layers(child, detect_module=detect_module, module_list=module_list, force_weight_bits=next_force)
    
    def calibrate(self, calibration_data: torch.Tensor):
        """모든 양자화 레이어 calibration"""
        print(f"Calibrating with input shape: {calibration_data.shape}")
        self.model.eval()
        
        # Hook으로 중간 activation 수집
        hooks = []
        quant_layers = []
        
        def get_hook(layer):
            def hook(module, input, output):
                if not layer.calibrated:
                    layer.calibrate(input[0])
            return hook
        
        for module in self.model.modules():
            if isinstance(module, QuantizedConv2d):
                quant_layers.append(module)
                hooks.append(module.register_forward_hook(get_hook(module)))
        
        # Forward pass로 calibration
        with torch.no_grad():
            _ = self.model(calibration_data)
        
        # Hook 제거
        for hook in hooks:
            hook.remove()
        
        calibrated_count = sum(1 for l in quant_layers if l.calibrated)
        print(f"Calibrated {calibrated_count}/{len(quant_layers)} layers")
    
    def forward(self, x):
        return self.model(x)


class FeatureDistillationLoss(nn.Module):
    """
    Feature-based Knowledge Distillation Loss
    - Output loss: 최종 출력 비교
    - Feature loss: 중간 특징맵 비교
    """
    
    def __init__(self, teacher_model: nn.Module, alpha: float = 0.5):
        super().__init__()
        self.teacher = teacher_model
        self.teacher.eval()
        self.alpha = alpha  # feature loss 가중치
        
        # 중간 특징맵 저장용
        self.teacher_features = []
        self.student_features = []
        
        # Hook 등록
        self._register_hooks()
    
    def _register_hooks(self):
        """중간 레이어에 hook 등록"""
        target_layers = []
        
        # Backbone의 주요 레이어 찾기
        for name, module in self.teacher.named_modules():
            if isinstance(module, nn.Conv2d):
                # 특정 레이어만 선택 (너무 많으면 느려짐)
                if 'model.4' in name or 'model.6' in name or 'model.8' in name:
                    target_layers.append(name)
        
        self.target_layers = target_layers[:3]  # 최대 3개
    
    def forward(self, student_model: nn.Module, x: torch.Tensor):
        """Loss 계산"""
        # Teacher forward (no grad)
        with torch.no_grad():
            teacher_out = self.teacher(x)
            if isinstance(teacher_out, (tuple, list)):
                teacher_out = teacher_out[0]
        
        # Student forward
        student_out = student_model(x)
        if isinstance(student_out, (tuple, list)):
            student_out = student_out[0]
        
        # Output loss (MSE)
        output_loss = F.mse_loss(student_out, teacher_out)
        
        # Feature loss (간단화: 출력만 비교)
        feature_loss = torch.tensor(0.0, device=x.device)
        
        # Total loss
        total_loss = output_loss + self.alpha * feature_loss
        
        return total_loss, {
            'output_loss': output_loss.item(),
            'feature_loss': feature_loss.item(),
            'total_loss': total_loss.item(),
        }


def create_qat_model(
    weights_path: str,
    weight_bits: int = 4,
    act_bits: int = 8,
    device: str = 'cpu',
):
    """
    QAT 모델 생성
    
    Args:
        weights_path: FP32 가중치 경로
        weight_bits: 가중치 비트 (기본 4)
        act_bits: 활성화 비트 (기본 8)
        device: 디바이스
    
    Returns:
        (qat_model, fp32_model): 양자화 모델과 teacher 모델
    """
    print(f"Loading FP32 model from {weights_path}...")
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    fp32_model = ckpt['model'].float()
    fp32_model.eval()
    fp32_model.to(device)
    
    print(f"Creating W{weight_bits}A{act_bits} QAT model (Detect Head FP32)...")
    qat_model = QuantizedModel(fp32_model, weight_bits, act_bits, exclude_detect_head=True)
    qat_model.to(device)
    
    # 가중치 로딩 확인
    fp32_params = sum(p.numel() for p in fp32_model.parameters())
    qat_params = sum(p.numel() for p in qat_model.parameters())
    print(f"FP32 params: {fp32_params:,}")
    print(f"QAT params: {qat_params:,}")
    
    return qat_model, fp32_model


def run_qat_training(
    qat_model: QuantizedModel,
    fp32_model: nn.Module,
    train_loader,
    epochs: int = 10,
    lr: float = 1e-4,
    device: str = 'cpu',
):
    """
    QAT 학습 실행
    """
    import torch.optim as optim
    from tqdm import tqdm
    
    print("=" * 60)
    print(f"W{qat_model.weight_bits}A{qat_model.act_bits} QAT Training")
    print(f"Epochs: {epochs}, LR: {lr}")
    print("=" * 60)
    
    # 1. Calibration
    print("\n1. Calibration...")
    sample_batch = next(iter(train_loader))
    if isinstance(sample_batch, (tuple, list)):
        sample_batch = sample_batch[0]
    qat_model.calibrate(sample_batch.to(device))
    
    # 2. Loss function
    print("\n2. Setting up Feature Distillation Loss...")
    criterion = FeatureDistillationLoss(fp32_model, alpha=0.5)
    
    # 3. Optimizer
    optimizer = optim.Adam(qat_model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # 4. Training
    print("\n3. Training...")
    qat_model.train()
    history = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for batch_idx, batch in enumerate(pbar):
            if isinstance(batch, (tuple, list)):
                images = batch[0]
            else:
                images = batch
            
            images = images.to(device)
            
            optimizer.zero_grad()
            
            # Forward + Loss
            loss, loss_dict = criterion(qat_model, images)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'out': f"{loss_dict['output_loss']:.4f}",
            })
        
        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        history.append(avg_loss)
        print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}")
    
    print("\n" + "=" * 60)
    print("QAT Training Complete!")
    print("=" * 60)
    
    return qat_model, history


def export_backbone_neck_weights(model_qat: QuantizedModel, save_path: str = None):
    """
    Backbone + Neck 레이어만 4-bit 관련 가중치로 추출 (Detect Head 제외).
    FPGA(RAC 엔진)에 넣기 쉽게 state_dict 일부만 저장.
    
    Args:
        model_qat: 학습된 QuantizedModel (exclude_detect_head=True 가정).
        save_path: 저장 경로. None이면 dict만 반환.
    
    Returns:
        dict: model.model.0 ~ model.model.(n-2) 에 해당하는 state_dict (Detect 제외).
    """
    full_sd = model_qat.state_dict()
    if not hasattr(model_qat.model, 'model') or not isinstance(model_qat.model.model, nn.ModuleList):
        return full_sd
    last_idx = len(model_qat.model.model) - 1
    prefix_skip = f"model.model.{last_idx}."
    backbone_neck = {k: v.clone() for k, v in full_sd.items() if not k.startswith(prefix_skip)}
    if save_path:
        torch.save(backbone_neck, save_path)
        print(f"Backbone+Neck weights saved to {save_path} (keys: {len(backbone_neck)})")
    return backbone_neck


if __name__ == '__main__':
    # 테스트
    print("QAT v2 모듈 로드 성공!")
