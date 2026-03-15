"""
PTQ Calibration for Brevitas Models
===================================
Post-Training Quantization을 위한 calibration 수행
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))


def get_calibration_dataloader(
    data_path: str,
    img_size: int = 320,
    batch_size: int = 16,
    num_samples: int = 100,
) -> DataLoader:
    """
    Calibration용 데이터로더 생성
    
    Args:
        data_path: 이미지 폴더 경로
        img_size: 입력 이미지 크기
        batch_size: 배치 크기
        num_samples: 샘플 수
    
    Returns:
        DataLoader: calibration 데이터로더
    """
    import cv2
    import numpy as np
    from torch.utils.data import Dataset
    
    class CalibrationDataset(Dataset):
        def __init__(self, img_path, img_size, num_samples):
            self.img_path = Path(img_path)
            self.img_size = img_size
            
            self.img_files = sorted(list(self.img_path.glob('*.jpg')))
            if len(self.img_files) == 0:
                self.img_files = sorted(list(self.img_path.glob('*.png')))
            
            if num_samples < len(self.img_files):
                import random
                random.seed(42)
                self.img_files = random.sample(self.img_files, num_samples)
        
        def __len__(self):
            return len(self.img_files)
        
        def __getitem__(self, idx):
            img_path = str(self.img_files[idx])
            img = cv2.imread(img_path)
            
            if img is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            
            h, w = img.shape[:2]
            scale = self.img_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            
            pad_h = self.img_size - new_h
            pad_w = self.img_size - new_w
            top = pad_h // 2
            bottom = pad_h - top
            left = pad_w // 2
            right = pad_w - left
            
            img = cv2.copyMakeBorder(img, top, bottom, left, right, 
                                     cv2.BORDER_CONSTANT, value=(114, 114, 114))
            
            img = img[:, :, ::-1].transpose(2, 0, 1)
            img = np.ascontiguousarray(img)
            
            return torch.from_numpy(img).float() / 255.0
    
    dataset = CalibrationDataset(data_path, img_size, num_samples)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    
    return dataloader


def calibrate_ptq(
    model: nn.Module,
    calibration_loader: DataLoader,
    device: str = 'cpu',
) -> nn.Module:
    """
    PTQ calibration 수행
    
    Args:
        model: Brevitas 양자화 모델
        calibration_loader: calibration 데이터로더
        device: 디바이스
    
    Returns:
        nn.Module: calibrated 모델
    """
    print("Starting PTQ calibration...")
    model.eval()
    model.to(device)
    
    with torch.no_grad():
        for i, images in enumerate(tqdm(calibration_loader, desc='Calibrating')):
            images = images.to(device)
            _ = model(images)
    
    print("PTQ calibration complete!")
    return model


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, required=True, help='Path to calibration images')
    parser.add_argument('--img-size', type=int, default=320, help='Image size')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of calibration samples')
    
    args = parser.parse_args()
    
    loader = get_calibration_dataloader(
        args.data_path,
        args.img_size,
        args.batch_size,
        args.num_samples,
    )
    
    print(f"Created calibration loader with {len(loader.dataset)} samples")
