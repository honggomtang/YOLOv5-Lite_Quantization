#!/usr/bin/env python3
"""COCO train2017에서 이미지 일부(50장) 다운로드 → 학습 미사용 검증용"""
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANN = ROOT / 'coco' / 'annotations' / 'instances_train2017.json'
OUT_DIR = ROOT / 'coco' / 'images' / 'train2017'
NUM_IMGS = 50
BASE_URL = 'http://images.cocodataset.org/train2017'

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ANN) as f:
        data = json.load(f)
    imgs = data.get('images', [])
    # 순서 유지, 처음 NUM_IMGS개
    selected = imgs[:NUM_IMGS]
    downloaded = []
    for i, img in enumerate(selected):
        fname = img['file_name']
        dst = OUT_DIR / fname
        if dst.exists():
            downloaded.append(dst)
            continue
        url = f'{BASE_URL}/{fname}'
        try:
            urllib.request.urlretrieve(url, dst)
            downloaded.append(dst)
            print(f'  [{i+1}/{NUM_IMGS}] {fname}')
        except Exception as e:
            print(f'  [{i+1}/{NUM_IMGS}] {fname} 실패: {e}')
    existing = list(OUT_DIR.glob('*.jpg'))
    print(f'✓ train2017: {len(existing)}장 (다운로드 요청 {NUM_IMGS}장)')
    return existing

if __name__ == '__main__':
    main()
