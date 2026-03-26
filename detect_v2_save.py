#!/usr/bin/env python3
"""V2 가중치로 detection → results_v2_detection/ 폴더에 결과 저장"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from quick_map_w6a8 import QuantizedModel, run_detection

import cv2
import torch

OUT_DIR = ROOT / 'results_v2_detection'

def main():
    import argparse
    parser = argparse.ArgumentParser(description='W6A8 v2 가중치로 detection → results_v2_detection/')
    parser.add_argument('--weights', type=str, default=str(ROOT / 'weights' / 'yolov5lite_w6a8_lsq_final_v2.pt'), help='v2 체크포인트 경로')
    parser.add_argument('--num', type=int, default=30, help='처리할 이미지 수')
    opt = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = Path(opt.weights)
    fp32_pt = ROOT / 'weights' / 'v5lite-e.pt'

    if not weights_path.exists():
        print(f'오류: {weights_path} 없음')
        sys.exit(1)
    if not fp32_pt.exists():
        print(f'오류: {fp32_pt} 없음')
        sys.exit(1)

    OUT_DIR.mkdir(exist_ok=True)

    # v2: val2017 5000장 전체 학습. train2017 없으면 val2017 사용 (참고: v2 학습 데이터와 겹침)
    train_dir = ROOT / 'coco' / 'images' / 'train2017'
    val_dir = ROOT / 'coco' / 'images' / 'val2017'
    if train_dir.exists():
        imgs = sorted(train_dir.glob('*.jpg'))
        img_paths = imgs[:opt.num]
        print(f'✓ train2017 (학습 미사용) {len(img_paths)}장')
    else:
        imgs = sorted(val_dir.glob('*.jpg'))
        img_paths = imgs[:opt.num]
        print(f'⚠ train2017 없음 → val2017 사용 (v2는 val2017 전체 학습, 겹침 가능)')

    if not img_paths:
        print('이미지 없음')
        sys.exit(1)

    conf_thres = 0.25   # 수정된 v2 가중치는 0.25 사용 (과다 검출 방지)
    print(f'가중치: {weights_path}')
    print(f'conf_thres: {conf_thres}')
    print(f'출력 폴더: {OUT_DIR}')
    print(f'이미지 {len(img_paths)}장')

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt)
    saved_stage = ckpt.get('stage', 'w6')
    ckpt_fp = torch.load(fp32_pt, map_location=device, weights_only=False)
    fp32 = (ckpt_fp.get('ema') or ckpt_fp.get('model')).float()
    model_qat = QuantizedModel(fp32, stage=saved_stage if saved_stage in ('w4','w6','w8') else 'w6')
    model_qat.load_state_dict(state, strict=False)
    model_qat.set_act_quant_enabled(True)
    model_qat.eval()
    model_qat.to(device)

    for i, img_path in enumerate(img_paths):
        img0, det, names = run_detection(model_qat, img_path, device, conf_thres=conf_thres)
        if img0 is not None:
            n = len(det) if det is not None else 0
            if n > 0:
                for *xyxy, conf, cls in det:
                    x1, y1, x2, y2 = map(int, xyxy)
                    cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f'{(names[int(cls)] if isinstance(names, (list,tuple)) else cls)} {conf:.2f}'
                    cv2.putText(img0, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            out_path = OUT_DIR / f'result_{img_path.stem}.jpg'
            cv2.imwrite(str(out_path), img0)
            print(f'  [{i+1}/{len(img_paths)}] {img_path.name} → {n}개 검출 → {out_path.name}')
        else:
            print(f'  [{i+1}/{len(img_paths)}] {img_path.name} → 로드 실패')

    print(f'\n✓ 완료: {OUT_DIR}')

if __name__ == '__main__':
    main()
