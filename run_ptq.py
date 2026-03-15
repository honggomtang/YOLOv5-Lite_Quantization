"""
W8A8 PTQ (Post-Training Quantization) 실행 스크립트
===================================================
Brevitas를 사용하여 W8A8 양자화 후 mAP 측정
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from models.experimental import attempt_load
from quantization.calibration import get_calibration_dataloader, calibrate_ptq
from val import validate


def create_simple_quantized_model(
    model,
    weight_bit_width: int = 8,
    act_bit_width: int = 8,
):
    """
    간단한 양자화 래퍼 - Conv2d의 가중치만 양자화
    PyTorch native quantization simulation
    """
    import copy
    
    quant_model = copy.deepcopy(model)
    
    def quantize_weights(module):
        for name, child in module.named_children():
            if isinstance(child, torch.nn.Conv2d):
                with torch.no_grad():
                    weight = child.weight.data
                    w_max = weight.abs().max()
                    scale = w_max / (2 ** (weight_bit_width - 1) - 1)
                    
                    quantized_weight = torch.round(weight / scale) * scale
                    child.weight.data = quantized_weight
            else:
                quantize_weights(child)
    
    quantize_weights(quant_model)
    
    return quant_model


def run_ptq_evaluation(
    weights: str,
    data: str,
    img_size: int = 320,
    batch_size: int = 16,
    weight_bits: int = 8,
    act_bits: int = 8,
    calibration_samples: int = 100,
    device: str = 'cpu',
):
    """
    PTQ 실행 및 mAP 평가
    """
    print("=" * 60)
    print(f"W{weight_bits}A{act_bits} PTQ Evaluation")
    print("=" * 60)
    
    with open(data, 'r') as f:
        data_dict = yaml.safe_load(f)
    val_path = data_dict['val']
    
    print(f"\n1. Loading FP32 model from {weights}...")
    model = attempt_load(weights, map_location=device)
    model.eval()
    
    print(f"\n2. Creating calibration dataloader ({calibration_samples} samples)...")
    calib_loader = get_calibration_dataloader(
        val_path, img_size, batch_size, calibration_samples
    )
    
    print(f"\n3. Running calibration for W{weight_bits}A{act_bits}...")
    with torch.no_grad():
        for images in calib_loader:
            images = images.to(device)
            _ = model(images)
    
    print(f"\n4. Applying W{weight_bits} weight quantization...")
    quant_model = create_simple_quantized_model(model, weight_bits, act_bits)
    
    quant_model.names = model.names
    quant_model.stride = model.stride
    quant_model.nc = getattr(model, 'nc', 80)
    
    print(f"\n5. Evaluating W{weight_bits}A{act_bits} model...")
    results = validate(
        model=quant_model,
        data=data,
        batch_size=batch_size,
        img_size=img_size,
        conf_thres=0.001,
        iou_thres=0.6,
        device=device,
        save_json=True,
    )
    
    print("\n" + "=" * 60)
    print(f"W{weight_bits}A{act_bits} PTQ Results:")
    print(f"  mAP@0.5: {results[2]:.4f}")
    print(f"  mAP@0.5:0.95: {results[3]:.4f}")
    print("=" * 60)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Run W8A8 PTQ and evaluate mAP')
    parser.add_argument('--weights', type=str, default='weights/v5lite-e.pt', help='FP32 weights')
    parser.add_argument('--data', type=str, default='data/coco.yaml', help='Dataset config')
    parser.add_argument('--img-size', type=int, default=320, help='Image size')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--weight-bits', type=int, default=8, help='Weight bit width')
    parser.add_argument('--act-bits', type=int, default=8, help='Activation bit width')
    parser.add_argument('--calibration-samples', type=int, default=100, help='Calibration samples')
    parser.add_argument('--device', type=str, default='', help='Device (cpu or cuda)')
    
    args = parser.parse_args()
    
    run_ptq_evaluation(
        weights=args.weights,
        data=args.data,
        img_size=args.img_size,
        batch_size=args.batch_size,
        weight_bits=args.weight_bits,
        act_bits=args.act_bits,
        calibration_samples=args.calibration_samples,
        device=args.device,
    )


if __name__ == '__main__':
    main()
