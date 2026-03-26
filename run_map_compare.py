#!/usr/bin/env python3
"""
5천장(val2017) 기준 mAP 비교: FP32 vs v1(128장 기반) vs v2(5000장 기반)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch

from quick_map_w6a8 import QuantizedModel
from models.experimental import attempt_load
from val import validate

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FP32_PT = ROOT / 'weights' / 'v5lite-e.pt'
DATA_YAML = ROOT / 'data' / 'coco.yaml'

def load_qat_model(ckpt_path, fp32_pt):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt)
    saved_stage = ckpt.get('stage', 'w6')
    ckpt_fp = torch.load(fp32_pt, map_location=DEVICE, weights_only=False)
    fp32 = (ckpt_fp.get('ema') or ckpt_fp.get('model')).float()
    model = QuantizedModel(fp32, stage=saved_stage if saved_stage in ('w4','w6','w8') else 'w6')
    model.load_state_dict(state, strict=False)
    model.set_act_quant_enabled(True)
    model.eval()
    model.to(DEVICE)
    return model

def main():
    import argparse
    parser = argparse.ArgumentParser(description='FP32 vs v1 vs v2 mAP 비교')
    parser.add_argument('--v1', type=str, default='', help='v1 체크포인트 (128장 학습) 경로')
    parser.add_argument('--v2', type=str, default='', help='v2 체크포인트 (5000장 학습) 경로')
    opt = parser.parse_args()
    v1_pt = Path(opt.v1) if opt.v1 else ROOT / 'weights' / 'yolov5lite_w6a8_lsq_final.pt'
    v2_pt = Path(opt.v2) if opt.v2 else ROOT / 'weights' / 'yolov5lite_w6a8_lsq_final_v2.pt'

    if not DATA_YAML.exists():
        print(f'오류: {DATA_YAML} 없음')
        sys.exit(1)
    if not FP32_PT.exists():
        print(f'오류: {FP32_PT} 없음')
        sys.exit(1)
    if not v1_pt.exists():
        print(f'오류: v1 체크포인트 없음: {v1_pt}')
        sys.exit(1)
    if not v2_pt.exists():
        print(f'오류: v2 체크포인트 없음: {v2_pt}')
        sys.exit(1)

    print('='*60)
    print('5천장(val2017) 기준 mAP 비교')
    print('='*60)

    # 1. FP32
    print('\n[1/3] FP32 (W32A32)...')
    model_fp = attempt_load(str(FP32_PT), map_location=DEVICE)
    model_fp.eval()
    r_fp = validate(model=model_fp, data=str(DATA_YAML), batch_size=64, img_size=320,
                    conf_thres=0.001, iou_thres=0.6, device=DEVICE, save_json=True)
    map50_fp, map_fp = r_fp[2], r_fp[3]

    # 2. v1 (128장 기반)
    print('\n[2/3] W6A8 v1 (128장 학습)...')
    model_v1 = load_qat_model(v1_pt, FP32_PT)
    r_v1 = validate(model=model_v1, data=str(DATA_YAML), batch_size=64, img_size=320,
                   conf_thres=0.001, iou_thres=0.6, device=DEVICE, save_json=True)
    map50_v1, map_v1 = r_v1[2], r_v1[3]

    # 3. v2 (5000장 기반)
    print('\n[3/3] W6A8 v2 (5000장 학습)...')
    model_v2 = load_qat_model(v2_pt, FP32_PT)
    r_v2 = validate(model=model_v2, data=str(DATA_YAML), batch_size=64, img_size=320,
                   conf_thres=0.001, iou_thres=0.6, device=DEVICE, save_json=True)
    map50_v2, map_v2 = r_v2[2], r_v2[3]

    # 결과
    print('\n' + '='*60)
    print('mAP 비교 (val2017 5000장)')
    print('='*60)
    print(f'{"모델":<25} {"mAP@0.5":>10} {"mAP@0.5:0.95":>12}')
    print('-'*50)
    print(f'{"FP32 (W32A32)":<25} {map50_fp:>10.4f} {map_fp:>12.4f}')
    print(f'{"W6A8 v1 (128장 학습)":<25} {map50_v1:>10.4f} {map_v1:>12.4f}')
    print(f'{"W6A8 v2 (5000장 학습)":<25} {map50_v2:>10.4f} {map_v2:>12.4f}')
    print('-'*50)
    print(f'{"차이 v1 - FP32":<25} {map50_v1-map50_fp:>+10.4f} {map_v1-map_fp:>+12.4f}')
    print(f'{"차이 v2 - FP32":<25} {map50_v2-map50_fp:>+10.4f} {map_v2-map_fp:>+12.4f}')
    print(f'{"차이 v2 - v1":<25} {map50_v2-map50_v1:>+10.4f} {map_v2-map_v1:>+12.4f}')
    print('='*60)

if __name__ == '__main__':
    main()
