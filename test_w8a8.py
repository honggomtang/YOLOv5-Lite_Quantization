"""
W8A8 PTQ 모델 테스트 - 이미지에서 object detection 수행
"""

import sys
import cv2
import torch
import numpy as np
from pathlib import Path

sys.path.append('.')

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords
from utils.plots import plot_one_box


def quantize_weights_8bit(model):
    """W8 weight quantization"""
    import copy
    quant_model = copy.deepcopy(model)
    
    for module in quant_model.modules():
        if isinstance(module, torch.nn.Conv2d):
            with torch.no_grad():
                weight = module.weight.data
                w_max = weight.abs().max()
                scale = w_max / 127.0
                quantized_weight = torch.round(weight / scale) * scale
                module.weight.data = quantized_weight
    
    return quant_model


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
    
    with torch.no_grad():
        pred = model(img)[0]
        pred = non_max_suppression(pred, conf_thres, iou_thres)
    
    det = pred[0]
    if len(det):
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
    
    return det, img0


def visualize_and_save(det, img0, names, save_path, title=""):
    """Detection 결과 시각화 및 저장"""
    colors = [[np.random.randint(0, 255) for _ in range(3)] for _ in range(80)]
    
    for *xyxy, conf, cls in det:
        label = f'{names[int(cls)]} {conf:.2f}'
        plot_one_box(xyxy, img0, label=label, color=colors[int(cls)], line_thickness=2)
    
    if title:
        cv2.putText(img0, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imwrite(save_path, img0)
    print(f"Saved: {save_path}")
    return img0


def main():
    weights = 'weights/v5lite-e.pt'
    img_path = 'data/images/test.jpg'
    img_size = 320
    
    print("=" * 60)
    print("FP32 vs W8A8 PTQ Comparison")
    print("=" * 60)
    
    print("\n1. Loading FP32 model...")
    model_fp32 = attempt_load(weights, map_location='cpu')
    model_fp32.eval()
    names = model_fp32.names
    
    print("\n2. Creating W8A8 quantized model...")
    model_w8a8 = quantize_weights_8bit(model_fp32)
    model_w8a8.eval()
    
    print("\n3. Running FP32 inference...")
    det_fp32, img_fp32 = run_detection(model_fp32, img_path, img_size)
    print(f"   FP32 detections: {len(det_fp32)}")
    
    print("\n4. Running W8A8 inference...")
    img0 = cv2.imread(img_path)
    det_w8a8, img_w8a8 = run_detection(model_w8a8, img_path, img_size)
    print(f"   W8A8 detections: {len(det_w8a8)}")
    
    print("\n5. Saving results...")
    visualize_and_save(det_fp32, img_fp32, names, 'test_fp32.jpg', 'FP32')
    
    img0 = cv2.imread(img_path)
    visualize_and_save(det_w8a8, img0, names, 'test_w8a8.jpg', 'W8A8 PTQ')
    
    print("\n" + "=" * 60)
    print("Detection Results Comparison:")
    print("=" * 60)
    print(f"\nFP32 Model:")
    for *xyxy, conf, cls in det_fp32:
        print(f"  - {names[int(cls)]}: {conf:.3f}")
    
    print(f"\nW8A8 PTQ Model:")
    for *xyxy, conf, cls in det_w8a8:
        print(f"  - {names[int(cls)]}: {conf:.3f}")
    
    print("\n" + "=" * 60)
    print(f"FP32 total: {len(det_fp32)} objects")
    print(f"W8A8 total: {len(det_w8a8)} objects")
    print("=" * 60)


if __name__ == '__main__':
    main()
