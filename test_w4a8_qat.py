"""
W4A8 QAT 모델 테스트 - FP32 vs W8A8 PTQ vs W4A8 QAT 비교
"""

import sys
import cv2
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

sys.path.append('.')

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords
from utils.plots import plot_one_box


def quantize_weights(model, bits=8):
    """Weight quantization simulation"""
    import copy
    quant_model = copy.deepcopy(model)
    
    max_val = 127 if bits == 8 else 7
    min_val = -128 if bits == 8 else -8
    
    for module in quant_model.modules():
        if isinstance(module, nn.Conv2d):
            with torch.no_grad():
                weight = module.weight.data
                w_max = weight.abs().max()
                scale = w_max / max_val
                quantized_weight = torch.clamp(torch.round(weight / scale), min_val, max_val) * scale
                module.weight.data = quantized_weight
    
    return quant_model


def load_qat_model(qat_weights_path, fp32_model):
    """QAT 가중치를 FP32 모델 구조에 로드"""
    import copy
    
    qat_model = copy.deepcopy(fp32_model)
    
    # QAT 가중치 로드
    qat_state = torch.load(qat_weights_path, map_location='cpu', weights_only=False)
    
    # state_dict 키 매핑
    if isinstance(qat_state, dict) and 'model_state_dict' in qat_state:
        qat_state = qat_state['model_state_dict']
    
    # QAT 가중치에서 원래 모델로 매핑 시도
    model_state = qat_model.state_dict()
    
    matched = 0
    for key in model_state.keys():
        # QAT 모델의 키 변환 시도
        qat_key_variants = [
            key,
            key.replace('.weight', '.conv.weight'),
            key.replace('.bias', '.conv.bias'),
        ]
        
        for qat_key in qat_key_variants:
            if qat_key in qat_state:
                if model_state[key].shape == qat_state[qat_key].shape:
                    model_state[key] = qat_state[qat_key]
                    matched += 1
                    break
    
    print(f'  매칭된 레이어: {matched}/{len(model_state)}')
    
    qat_model.load_state_dict(model_state, strict=False)
    
    # 4-bit 양자화 시뮬레이션 적용
    qat_model = quantize_weights(qat_model, bits=4)
    
    return qat_model


def run_detection(model, img_path, img_size=320, conf_thres=0.25, iou_thres=0.45):
    """단일 이미지에서 detection 수행"""
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise ValueError(f"Failed to load image: {img_path}")
    
    img = letterbox(img0, img_size, stride=32, auto=False)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).float() / 255.0
    img = img.unsqueeze(0)
    
    model.eval()
    with torch.no_grad():
        pred = model(img)[0]
        pred = non_max_suppression(pred, conf_thres, iou_thres)
    
    det = pred[0]
    if len(det):
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
    
    return det, img0


def visualize_and_save(det, img0, names, save_path, title=""):
    """Detection 결과 시각화 및 저장"""
    img = img0.copy()
    colors = [[np.random.randint(0, 255) for _ in range(3)] for _ in range(80)]
    
    for *xyxy, conf, cls in det:
        label = f'{names[int(cls)]} {conf:.2f}'
        plot_one_box(xyxy, img, label=label, color=colors[int(cls)], line_thickness=2)
    
    if title:
        cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imwrite(save_path, img)
    print(f"  저장: {save_path}")
    return img


def main():
    weights_fp32 = 'weights/v5lite-e.pt'
    weights_qat = 'weights/yolov5lite_w4a8_qat_final.pt'
    img_path = 'data/images/test.jpg'
    img_size = 320
    
    print("=" * 60)
    print("FP32 vs W8A8 PTQ vs W4A8 QAT 비교")
    print("=" * 60)
    
    # 1. FP32 모델 로드
    print("\n1. FP32 모델 로드...")
    ckpt = torch.load(weights_fp32, map_location='cpu', weights_only=False)
    model_fp32 = ckpt['model'].float()
    model_fp32.eval()
    names = model_fp32.names
    
    # 2. W8A8 PTQ 모델
    print("\n2. W8A8 PTQ 모델 생성...")
    model_w8a8 = quantize_weights(model_fp32, bits=8)
    model_w8a8.eval()
    
    # 3. W4A8 QAT 모델
    print("\n3. W4A8 QAT 모델 로드...")
    model_w4a8_qat = load_qat_model(weights_qat, model_fp32)
    model_w4a8_qat.eval()
    
    # 4. W4A8 PTQ 모델 (QAT 없이)
    print("\n4. W4A8 PTQ 모델 생성 (비교용)...")
    model_w4a8_ptq = quantize_weights(model_fp32, bits=4)
    model_w4a8_ptq.eval()
    
    # 5. Detection 실행
    print("\n5. Detection 실행...")
    
    print("\n  [FP32]")
    det_fp32, _ = run_detection(model_fp32, img_path, img_size)
    img0 = cv2.imread(img_path)
    visualize_and_save(det_fp32, img0, names, 'result_fp32.jpg', 'FP32')
    
    print("\n  [W8A8 PTQ]")
    det_w8a8, _ = run_detection(model_w8a8, img_path, img_size)
    img0 = cv2.imread(img_path)
    visualize_and_save(det_w8a8, img0, names, 'result_w8a8_ptq.jpg', 'W8A8 PTQ')
    
    print("\n  [W4A8 PTQ (QAT 없음)]")
    det_w4a8_ptq, _ = run_detection(model_w4a8_ptq, img_path, img_size)
    img0 = cv2.imread(img_path)
    visualize_and_save(det_w4a8_ptq, img0, names, 'result_w4a8_ptq.jpg', 'W4A8 PTQ')
    
    print("\n  [W4A8 QAT]")
    det_w4a8_qat, _ = run_detection(model_w4a8_qat, img_path, img_size)
    img0 = cv2.imread(img_path)
    visualize_and_save(det_w4a8_qat, img0, names, 'result_w4a8_qat.jpg', 'W4A8 QAT')
    
    # 6. 결과 비교
    print("\n" + "=" * 60)
    print("Detection 결과 비교")
    print("=" * 60)
    
    results = [
        ("FP32", det_fp32),
        ("W8A8 PTQ", det_w8a8),
        ("W4A8 PTQ", det_w4a8_ptq),
        ("W4A8 QAT", det_w4a8_qat),
    ]
    
    for name, det in results:
        print(f"\n{name}: {len(det)} objects")
        for *xyxy, conf, cls in det:
            print(f"  - {names[int(cls)]}: {conf:.3f}")
    
    print("\n" + "=" * 60)
    print("요약")
    print("=" * 60)
    print(f"FP32:      {len(det_fp32)} objects")
    print(f"W8A8 PTQ:  {len(det_w8a8)} objects")
    print(f"W4A8 PTQ:  {len(det_w4a8_ptq)} objects (QAT 없음)")
    print(f"W4A8 QAT:  {len(det_w4a8_qat)} objects (QAT 적용)")
    print("=" * 60)


if __name__ == '__main__':
    main()
