#!/usr/bin/env python3
"""
로컬에서 COCO-Val( val2017 ) 다운로드 후 YOLO 형식 라벨로 변환.
실행 후 프로젝트/coco/images/val2017, coco/labels/val2017 가 생깁니다.
이 coco 폴더를 Drive에 올리고 Colab에서 USE_MY_DATASET=True, DATA_ROOT로 절대경로 지정하면 됩니다.
"""
import os
import sys
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "coco"


def main():
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images" / "val2017"
    label_dir = out_dir / "labels" / "val2017"

    # 1) val2017 이미지
    if not img_dir.is_dir():
        print("COCO val2017 이미지 다운로드 중 (~1GB)...")
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / "val2017.zip"
        urllib.request.urlretrieve("http://images.cocodataset.org/zips/val2017.zip", str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(str(out_dir / "images"))
        zip_path.unlink()
        print("✓ val2017 이미지 완료")
    else:
        print("✓ val2017 이미지 이미 존재")

    # 2) 어노테이션
    ann_zip = out_dir / "annotations_trainval2017.zip"
    ann_json = out_dir / "annotations" / "instances_val2017.json"
    if not ann_json.is_file():
        print("COCO 어노테이션 다운로드 중...")
        urllib.request.urlretrieve(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip", str(ann_zip)
        )
        with zipfile.ZipFile(ann_zip, "r") as z:
            z.extractall(str(out_dir))
        if ann_zip.is_file():
            ann_zip.unlink()
        print("✓ 어노테이션 완료")
    else:
        print("✓ 어노테이션 이미 존재")

    # 3) COCO → YOLO 라벨 변환
    label_dir.mkdir(parents=True, exist_ok=True)
    with open(ann_json, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cats = sorted(coco["categories"], key=lambda x: x["id"])
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(cats)}
    img_id_to_info = {
        x["id"]: (x["width"], x["height"], x["file_name"]) for x in coco["images"]
    }

    from collections import defaultdict
    ann_by_img = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0) == 1:
            continue
        ann_by_img[a["image_id"]].append(a)

    for img_id, anns in ann_by_img.items():
        if img_id not in img_id_to_info:
            continue
        w, h, fname = img_id_to_info[img_id]
        if w <= 0 or h <= 0:
            continue
        lines = []
        for a in anns:
            cid = cat_id_to_idx.get(a["category_id"], 0)
            x, y, bw, bh = a["bbox"]
            xc = (x + bw / 2) / w
            yc = (y + bh / 2) / h
            bw, bh = bw / w, bh / h
            if 0 <= xc <= 1 and 0 <= yc <= 1 and bw > 0 and bh > 0:
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        base = Path(fname).stem
        (label_dir / f"{base}.txt").write_text("\n".join(lines), encoding="utf-8")

    n_imgs = len(list(img_dir.glob("*.*")))
    n_labels = len(list(label_dir.glob("*.txt")))
    print("✓ COCO → YOLO 라벨 변환 완료")
    print(f"  이미지: {img_dir} ({n_imgs}개)")
    print(f"  라벨:   {label_dir} ({n_labels}개)")
    print(f"\nColab 사용법: 이 프로젝트(또는 coco 폴더)를 Drive에 올린 뒤")
    print(f"  USE_MY_DATASET = True")
    print(f"  DATA_ROOT = '/content/drive/MyDrive/.../YOLOv5_lite/coco'  # 실제 경로로 수정")


if __name__ == "__main__":
    main()
