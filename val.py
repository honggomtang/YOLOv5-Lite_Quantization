"""
YOLOv5-Lite Validation Script (mAP 측정)
========================================
COCO validation set에서 mAP를 계산합니다.

사용법:
    python val.py --weights weights/v5lite-e.pt --data data/coco.yaml --img-size 320
    python val.py --weights weights/v5lite-e.pt --data data/coco.yaml --img-size 320 --save-json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parent
sys.path.append(str(ROOT))

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import (
    check_img_size, non_max_suppression, scale_coords,
    xyxy2xywh, xywh2xyxy, box_iou
)
from utils.torch_utils import select_device, time_synchronized

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    COCO_AVAILABLE = True
except ImportError:
    COCO_AVAILABLE = False
    print("Warning: pycocotools not installed. Install with: pip install pycocotools")


class CocoDataset(torch.utils.data.Dataset):
    """간단한 COCO 데이터셋 로더"""
    
    def __init__(self, img_path, img_size=320, stride=32):
        self.img_path = Path(img_path)
        self.img_size = img_size
        self.stride = stride
        
        self.img_files = sorted(list(self.img_path.glob('*.jpg')))
        if len(self.img_files) == 0:
            self.img_files = sorted(list(self.img_path.glob('*.png')))
        
        print(f'Found {len(self.img_files)} images in {img_path}')
    
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        img_path = str(self.img_files[idx])
        img0 = cv2.imread(img_path)
        
        if img0 is None:
            raise ValueError(f'Failed to load image: {img_path}')
        
        h0, w0 = img0.shape[:2]
        
        img = letterbox(img0, self.img_size, stride=self.stride, auto=False)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        
        return torch.from_numpy(img), img_path, (h0, w0), img0.shape[:2]
    
    @staticmethod
    def collate_fn(batch):
        imgs, paths, shapes, orig_shapes = zip(*batch)
        return torch.stack(imgs, 0), paths, shapes, orig_shapes


@torch.no_grad()
def validate(
    weights=None,
    model=None,
    data='data/coco.yaml',
    batch_size=32,
    img_size=320,
    conf_thres=0.001,
    iou_thres=0.6,
    device='',
    verbose=False,
    save_json=True,
    max_det=300,
):
    """
    COCO API를 사용한 Validation
    
    Args:
        weights: 가중치 파일 경로
        model: 이미 로드된 모델 (weights 대신 사용)
        data: 데이터셋 설정 파일
        batch_size: 배치 크기
        img_size: 입력 이미지 크기
        conf_thres: confidence threshold
        iou_thres: NMS IoU threshold
        device: 디바이스
        verbose: 상세 출력
        save_json: COCO JSON 형식으로 저장 및 평가
        max_det: 이미지당 최대 검출 수
    
    Returns:
        tuple: (precision, recall, map50, map)
    """
    device = select_device(str(device) if hasattr(device, 'type') else device)
    
    # 데이터셋 설정 로드
    with open(data, 'r') as f:
        data_dict = yaml.safe_load(f)
    
    val_path = data_dict['val']
    annotations_path = data_dict.get('annotations', None)
    nc = data_dict['nc']
    names = data_dict['names']
    
    print(f'Validation path: {val_path}')
    print(f'Annotations: {annotations_path}')
    
    # 모델 로드
    if model is None:
        print(f'Loading model from {weights}...')
        model = attempt_load(weights, map_location=device)
    model.eval()
    model.to(device)
    
    # stride 및 이미지 크기 확인
    stride = int(model.stride.max())
    img_size = check_img_size(img_size, s=stride)
    
    # 데이터셋 및 데이터로더 생성
    dataset = CocoDataset(val_path, img_size, stride)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=CocoDataset.collate_fn
    )
    
    # 결과 저장용
    jdict = []
    seen = 0
    t_inference = 0
    t_nms = 0
    
    # COCO 카테고리 ID 매핑 (COCO의 실제 category_id 사용)
    coco_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
                43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
                85, 86, 87, 88, 89, 90]
    
    # Progress bar
    pbar = tqdm(dataloader, desc='Validating', bar_format='{l_bar}{bar:10}{r_bar}')
    
    for batch_i, (imgs, paths, shapes, orig_shapes) in enumerate(pbar):
        imgs = imgs.to(device).float() / 255.0
        nb = imgs.shape[0]
        
        # 추론
        t1 = time_synchronized()
        pred = model(imgs)
        if isinstance(pred, tuple):
            pred = pred[0]
        t_inference += time_synchronized() - t1
        
        # NMS
        t2 = time_synchronized()
        pred = non_max_suppression(pred, conf_thres, iou_thres)
        t_nms += time_synchronized() - t2
        
        # 각 이미지 처리
        for si, det in enumerate(pred):
            seen += 1
            path = Path(paths[si])
            shape = shapes[si]
            
            if len(det) == 0:
                continue
            
            # 좌표를 원본 이미지 크기로 변환
            det[:, :4] = scale_coords(imgs[si].shape[1:], det[:, :4], shape).round()
            
            # COCO JSON 형식으로 저장
            image_id = int(path.stem) if path.stem.isnumeric() else path.stem
            
            for *xyxy, conf, cls in det.tolist():
                x1, y1, x2, y2 = xyxy
                w = x2 - x1
                h = y2 - y1
                
                jdict.append({
                    'image_id': image_id,
                    'category_id': coco_ids[int(cls)],
                    'bbox': [round(x1, 1), round(y1, 1), round(w, 1), round(h, 1)],
                    'score': round(conf, 5)
                })
    
    # 속도 출력
    if seen == 0:
        print('\nWarning: No images found for validation. Check val path in data yaml.')
        return 0.0, 0.0, 0.0, 0.0
    t = (t_inference / seen * 1000, t_nms / seen * 1000)
    print(f'\nSpeed: {t[0]:.1f}ms inference, {t[1]:.1f}ms NMS per image')
    print(f'Total images: {seen}')
    print(f'Total detections: {len(jdict)}')
    
    # COCO API로 mAP 계산
    map50, map_val = 0.0, 0.0
    
    if save_json and COCO_AVAILABLE and annotations_path and len(jdict):
        print('\nEvaluating with COCO API...')
        
        pred_json = ROOT / 'predictions.json'
        with open(pred_json, 'w') as f:
            json.dump(jdict, f)
        
        try:
            anno = COCO(annotations_path)
            pred = anno.loadRes(str(pred_json))
            
            eval_obj = COCOeval(anno, pred, 'bbox')
            eval_obj.evaluate()
            eval_obj.accumulate()
            eval_obj.summarize()
            
            map_val = eval_obj.stats[0]  # mAP@0.5:0.95
            map50 = eval_obj.stats[1]    # mAP@0.5
            
        except Exception as e:
            print(f'COCO evaluation error: {e}')
            import traceback
            traceback.print_exc()
    else:
        if not COCO_AVAILABLE:
            print('pycocotools not available. Install with: pip install pycocotools')
        if not annotations_path:
            print('Annotations path not specified in data yaml')
    
    return 0.0, 0.0, map50, map_val


def main(opt):
    print(f'\nValidation Configuration:')
    print(f'  Weights: {opt.weights}')
    print(f'  Data: {opt.data}')
    print(f'  Image size: {opt.img_size}')
    print(f'  Batch size: {opt.batch_size}')
    print(f'  Confidence threshold: {opt.conf_thres}')
    print(f'  IoU threshold: {opt.iou_thres}')
    
    results = validate(
        weights=opt.weights,
        data=opt.data,
        batch_size=opt.batch_size,
        img_size=opt.img_size,
        conf_thres=opt.conf_thres,
        iou_thres=opt.iou_thres,
        device=opt.device,
        verbose=opt.verbose,
        save_json=opt.save_json,
    )
    
    print(f'\n=== Results ===')
    print(f'Precision: {results[0]:.4f}')
    print(f'Recall: {results[1]:.4f}')
    print(f'mAP@0.5: {results[2]:.4f}')
    print(f'mAP@0.5:0.95: {results[3]:.4f}')
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLOv5-Lite Validation')
    parser.add_argument('--weights', type=str, default='weights/v5lite-e.pt', help='model weights path')
    parser.add_argument('--data', type=str, default='data/coco.yaml', help='dataset.yaml path')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--img-size', type=int, default=320, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.001, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.6, help='NMS IoU threshold')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or cpu')
    parser.add_argument('--verbose', action='store_true', help='report per-class mAP')
    parser.add_argument('--save-json', action='store_true', default=True, help='save results to JSON for COCO eval')
    parser.add_argument('--no-save-json', dest='save_json', action='store_false', help='do not save JSON')
    
    opt = parser.parse_args()
    
    main(opt)
