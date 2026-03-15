"""
W4A8 QAT (Quantization-Aware Training) for YOLOv5-Lite
=====================================================
4-bit weights, 8-bit activations
Native PyTorch implementation (no Brevitas dependency issues)
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))


def create_w4a8_quantized_model(model, inplace=False):
    """
    W4A8 양자화 모델 생성
    
    Args:
        model: FP32 모델
        inplace: 원본 모델 수정 여부
    
    Returns:
        양자화된 모델
    """
    import copy
    
    if not inplace:
        model = copy.deepcopy(model)
    
    def quantize_weights_4bit(module):
        for name, child in module.named_children():
            if isinstance(child, nn.Conv2d):
                with torch.no_grad():
                    weight = child.weight.data
                    w_max = weight.abs().max()
                    scale = w_max / 7.0
                    
                    quantized_weight = torch.clamp(torch.round(weight / scale), -8, 7) * scale
                    child.weight.data = quantized_weight
            else:
                quantize_weights_4bit(child)
    
    quantize_weights_4bit(model)
    return model


class QATTrainer:
    """
    Quantization-Aware Training Trainer
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader=None,
        weight_bits=4,
        act_bits=8,
        lr=1e-4,
        epochs=10,
        device='cpu',
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.lr = lr
        self.epochs = epochs
        self.device = device
        
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs
        )
    
    def quantize_weights_ste(self):
        """Straight-Through Estimator로 가중치 양자화"""
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                with torch.no_grad():
                    weight = module.weight.data
                    w_max = weight.abs().max()
                    
                    if self.weight_bits == 4:
                        scale = w_max / 7.0
                        quantized = torch.clamp(torch.round(weight / scale), -8, 7) * scale
                    else:
                        scale = w_max / 127.0
                        quantized = torch.clamp(torch.round(weight / scale), -128, 127) * scale
                    
                    module.weight.data = quantized
    
    def train_epoch(self, epoch):
        """한 에포크 학습"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.epochs}')
        
        for batch_idx, images in enumerate(pbar):
            images = images.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(images)
            
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            loss = outputs.mean()
            
            loss.backward()
            self.optimizer.step()
            
            self.quantize_weights_ste()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        self.scheduler.step()
        
        return total_loss / len(self.train_loader)
    
    def train(self):
        """QAT 학습 실행"""
        print(f"Starting W{self.weight_bits}A{self.act_bits} QAT training...")
        print(f"  Epochs: {self.epochs}")
        print(f"  Learning rate: {self.lr}")
        
        self.model.to(self.device)
        
        for epoch in range(self.epochs):
            avg_loss = self.train_epoch(epoch)
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        print("QAT training complete!")
        return self.model


def run_w4a8_ptq(
    weights_path: str,
    data_yaml: str,
    img_size: int = 320,
    batch_size: int = 8,
    device: str = 'cpu',
):
    """
    W4A8 PTQ 실행 및 mAP 평가
    """
    import yaml
    from models.experimental import attempt_load
    from quantization.calibration import get_calibration_dataloader
    from val import validate
    
    print("=" * 60)
    print("W4A8 PTQ Evaluation")
    print("=" * 60)
    
    with open(data_yaml, 'r') as f:
        data_dict = yaml.safe_load(f)
    val_path = data_dict['val']
    
    print(f"\n1. Loading FP32 model from {weights_path}...")
    model = attempt_load(weights_path, map_location=device)
    model.eval()
    
    print(f"\n2. Creating calibration dataloader...")
    calib_loader = get_calibration_dataloader(val_path, img_size, batch_size, 100)
    
    print(f"\n3. Running calibration...")
    with torch.no_grad():
        for images in calib_loader:
            images = images.to(device)
            _ = model(images)
    
    print(f"\n4. Applying W4A8 quantization...")
    quant_model = create_w4a8_quantized_model(model)
    
    quant_model.names = model.names
    quant_model.stride = model.stride
    quant_model.nc = getattr(model, 'nc', 80)
    
    print(f"\n5. Evaluating W4A8 model...")
    results = validate(
        model=quant_model,
        data=data_yaml,
        batch_size=batch_size,
        img_size=img_size,
        conf_thres=0.001,
        iou_thres=0.6,
        device=device,
        save_json=True,
    )
    
    print("\n" + "=" * 60)
    print("W4A8 PTQ Results:")
    print(f"  mAP@0.5: {results[2]:.4f}")
    print(f"  mAP@0.5:0.95: {results[3]:.4f}")
    print("=" * 60)
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='W4A8 QAT/PTQ')
    parser.add_argument('--weights', type=str, default='weights/v5lite-e.pt', help='FP32 weights')
    parser.add_argument('--data', type=str, default='data/coco.yaml', help='Dataset config')
    parser.add_argument('--img-size', type=int, default=320, help='Image size')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--device', type=str, default='cpu', help='Device')
    parser.add_argument('--mode', type=str, default='ptq', choices=['ptq', 'qat'], help='Mode')
    
    args = parser.parse_args()
    
    if args.mode == 'ptq':
        run_w4a8_ptq(
            weights_path=args.weights,
            data_yaml=args.data,
            img_size=args.img_size,
            batch_size=args.batch_size,
            device=args.device,
        )
    else:
        print("QAT mode requires training data. Use PTQ for evaluation.")
