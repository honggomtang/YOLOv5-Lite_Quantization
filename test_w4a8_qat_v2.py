"""
W4A8 QAT v2 모델 테스트
======================
개선된 QAT 모델(QuantizedConv2d 사용)을 테스트합니다.
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent
sys.path.append(str(ROOT))

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


# ============================================================
# QAT v2 모델 구조 (Colab과 동일하게 정의)
# ============================================================

class QuantizedConv2d(nn.Module):
    """양자화 시뮬레이션 Conv2d"""
    
    def __init__(self, conv: nn.Conv2d, weight_bits: int = 4, act_bits: int = 8):
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        
        self.weight_scale = nn.Parameter(torch.tensor(1.0))
        self.act_scale = nn.Parameter(torch.tensor(1.0))
        
        self.weight_qmax = 2 ** (weight_bits - 1) - 1
        self.weight_qmin = -2 ** (weight_bits - 1)
        self.act_qmax = 2 ** (act_bits - 1) - 1
        self.act_qmin = -2 ** (act_bits - 1)
        
        self.calibrated = False
    
    def quantize_weight(self):
        w = self.conv.weight
        w_scaled = w / (self.weight_scale + 1e-8)
        w_clamped = torch.clamp(w_scaled, self.weight_qmin, self.weight_qmax)
        w_rounded = torch.round(w_clamped)
        w_quant = (w_rounded - w_scaled).detach() + w_scaled
        return w_quant * self.weight_scale
    
    def quantize_activation(self, x):
        x_scaled = x / (self.act_scale + 1e-8)
        x_clamped = torch.clamp(x_scaled, self.act_qmin, self.act_qmax)
        x_rounded = torch.round(x_clamped)
        x_quant = (x_rounded - x_scaled).detach() + x_scaled
        return x_quant * self.act_scale
    
    def forward(self, x):
        w_quant = self.quantize_weight()
        out = F.conv2d(
            x, w_quant, self.conv.bias,
            self.conv.stride, self.conv.padding,
            self.conv.dilation, self.conv.groups
        )
        out = self.quantize_activation(out)
        return out


class QuantizedModel(nn.Module):
    """FP32 모델을 양자화 모델로 변환"""
    
    def __init__(self, model: nn.Module, weight_bits: int = 4, act_bits: int = 8):
        super().__init__()
        self.model = copy.deepcopy(model)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        
        self._replace_conv_layers(self.model)
        
        self.names = getattr(model, 'names', None)
        self.stride = getattr(model, 'stride', None)
        self.nc = getattr(model, 'nc', 80)
    
    def _replace_conv_layers(self, module: nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d):
                quant_conv = QuantizedConv2d(child, self.weight_bits, self.act_bits)
                setattr(module, name, quant_conv)
            else:
                self._replace_conv_layers(child)
    
    def forward(self, x):
        return self.model(x)


# ============================================================
# Detection & Visualization
# ============================================================

def run_detection(model, img_path, img_size=320, conf_thres=0.25, device='cpu'):
    """단일 이미지에서 detection 실행"""
    from utils.general import non_max_suppression
    
    # 이미지 로드
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {img_path}")
    
    h0, w0 = img0.shape[:2]
    
    # 전처리
    img = cv2.resize(img0, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.transpose(2, 0, 1)  # HWC -> CHW
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).float().to(device)
    img = img / 255.0
    img = img.unsqueeze(0)  # add batch dim
    
    # 추론
    model.eval()
    with torch.no_grad():
        pred = model(img)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        
        # Output 통계
        print(f"  Output shape: {pred.shape}")
        print(f"  Output range: [{pred.min():.3f}, {pred.max():.3f}]")
        print(f"  Output mean: {pred.mean():.3f}")
    
    # NMS
    try:
        pred = non_max_suppression(pred, conf_thres=conf_thres, iou_thres=0.45)
    except Exception as e:
        print(f"  NMS 오류: {e}")
        return img0, []
    
    # 결과 처리
    detections = []
    if pred[0] is not None and len(pred[0]):
        det = pred[0].cpu().numpy()
        # 좌표 스케일 조정
        det[:, [0, 2]] = det[:, [0, 2]] * w0 / img_size
        det[:, [1, 3]] = det[:, [1, 3]] * h0 / img_size
        
        for *xyxy, conf, cls in det:
            detections.append({
                'bbox': [int(x) for x in xyxy],
                'confidence': float(conf),
                'class': int(cls)
            })
    
    return img0, detections


def visualize_and_save(img, detections, output_path, model_name, names=None):
    """Detection 결과 시각화 및 저장"""
    img_vis = img.copy()
    
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        conf = det['confidence']
        cls = det['class']
        
        # 클래스 이름
        if names and cls < len(names):
            label = f"{names[cls]} {conf:.2f}"
        else:
            label = f"cls{cls} {conf:.2f}"
        
        # 박스 그리기
        cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_vis, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 모델 이름 표시
    cv2.putText(img_vis, f"{model_name}: {len(detections)} objects",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    cv2.imwrite(output_path, img_vis)
    print(f"  저장됨: {output_path}")
    
    return img_vis


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights-fp32', type=str, 
                        default='weights/v5lite-e.pt',
                        help='FP32 가중치 경로')
    parser.add_argument('--weights-qat', type=str,
                        default='weights/yolov5lite_w4a8_qat_v2_final.pt',
                        help='QAT v2 가중치 경로')
    parser.add_argument('--image', type=str,
                        default='data/images/test.jpg',
                        help='테스트 이미지')
    parser.add_argument('--conf-thres', type=float, default=0.25)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    print("=" * 60)
    print("W4A8 QAT v2 모델 테스트")
    print("=" * 60)
    
    # 1. FP32 모델 로드
    print("\n[1] FP32 모델 로드...")
    ckpt = torch.load(args.weights_fp32, map_location=device, weights_only=False)
    model_fp32 = ckpt['model'].float()
    model_fp32.eval()
    model_fp32.to(device)
    names = model_fp32.names if hasattr(model_fp32, 'names') else None
    
    # 2. QAT v2 모델 생성 및 가중치 로드
    print("\n[2] W4A8 QAT v2 모델 로드...")
    model_qat = QuantizedModel(model_fp32, weight_bits=4, act_bits=8)
    model_qat.to(device)
    
    # QAT 가중치 로드
    if Path(args.weights_qat).exists():
        qat_ckpt = torch.load(args.weights_qat, map_location=device, weights_only=False)
        if 'model_state_dict' in qat_ckpt:
            model_qat.load_state_dict(qat_ckpt['model_state_dict'])
            print(f"  Epochs trained: {qat_ckpt.get('epochs', 'N/A')}")
            print(f"  Final loss: {qat_ckpt.get('final_loss', 'N/A')}")
        else:
            model_qat.load_state_dict(qat_ckpt)
        print(f"  QAT 가중치 로드 완료!")
    else:
        print(f"  경고: QAT 가중치 파일 없음 ({args.weights_qat})")
        print(f"  Calibration 없이 테스트합니다...")
    
    # 3. Detection 테스트
    print(f"\n[3] Detection 테스트: {args.image}")
    
    # FP32
    print("\n--- FP32 ---")
    img_fp32, det_fp32 = run_detection(model_fp32, args.image, device=device, conf_thres=args.conf_thres)
    visualize_and_save(img_fp32, det_fp32, 'result_v2_fp32.jpg', 'FP32', names)
    print(f"  Detected: {len(det_fp32)} objects")
    
    # W4A8 QAT v2
    print("\n--- W4A8 QAT v2 ---")
    img_qat, det_qat = run_detection(model_qat, args.image, device=device, conf_thres=args.conf_thres)
    visualize_and_save(img_qat, det_qat, 'result_v2_w4a8_qat.jpg', 'W4A8 QAT v2', names)
    print(f"  Detected: {len(det_qat)} objects")
    
    # 4. 결과 비교
    print("\n" + "=" * 60)
    print("결과 비교")
    print("=" * 60)
    print(f"FP32:         {len(det_fp32)} objects")
    print(f"W4A8 QAT v2:  {len(det_qat)} objects")
    
    if len(det_fp32) > 0 and len(det_qat) > 0:
        # Confidence 비교
        fp32_confs = [d['confidence'] for d in det_fp32]
        qat_confs = [d['confidence'] for d in det_qat]
        print(f"\nFP32 avg confidence:     {np.mean(fp32_confs):.3f}")
        print(f"W4A8 QAT avg confidence: {np.mean(qat_confs):.3f}")


if __name__ == '__main__':
    main()
