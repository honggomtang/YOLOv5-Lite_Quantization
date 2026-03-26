# YOLOv5-Lite Quantization

[YOLOv5-Lite](https://github.com/ppogg/YOLOv5-Lite) **v5lite-e**를 기준으로 **FPGA·저비트 배포**를 위한 양자화 실험 코드입니다.  
핵심은 **W6A8 QAT (LSQ + 활성화 8bit fake quant + 2-Stage 학습)** 이며, **PTQ(W4A8 등)** 스크립트도 포함합니다.

**저장소**: [github.com/honggomtang/YOLOv5-Lite_Quantization](https://github.com/honggomtang/YOLOv5-Lite_Quantization)

---

## 기능 요약

| 구분 | 설명 |
|------|------|
| **W6A8 QAT** | Stem W8 + 나머지 Conv W6, 활성화 8bit, Detect 헤드는 FP32 유지 — 노트북 + `quick_map_w6a8.py` |
| **mAP 평가** | `run_map_compare.py` (FP32 vs v1 vs v2), `val.py` |
| **PTQ** | `quantization/quantize.py` (W4A8 등) |
| **추론·ONNX** | `run_inference.py`, `export_onnx.py` |

### W6A8 정량 결과 (COCO Val 5000장, 입력 320)

| 모델 | mAP@0.5 | mAP@0.5:0.95 | FP32 대비 |
|------|---------|--------------|-----------|
| FP32 | 0.336 | 0.187 | — |
| W6A8 v1 (128장 학습) | 0.241 | 0.119 | −28.3% / −36.4% |
| W6A8 v2 (5000장 학습) | 0.248 | 0.124 | −26.2% / −33.7% |

상세 이론·코드 근거·학습 스케줄은 **[docs/W6A8_QAT_통합_기술문서.md](docs/W6A8_QAT_통합_기술문서.md)** 참고.

---

## 디렉터리 구조

```
├── models/                    # v5Lite-e.yaml 등
├── utils/                     # 데이터·NMS·손실 등
├── quantization/              # PTQ, 실험용 QAT 모듈
├── scripts/                   # 가중치·COCO Val 다운로드
├── data/                      # coco.yaml, coco128_val.yaml (경로는 로컬에 맞게 수정)
├── docs/                      # W6A8 통합 기술 문서
├── quick_map_w6a8.py          # QuantizedModel, detection, mAP
├── run_map_compare.py         # FP32 vs W6A8 체크포인트 비교
├── detect_v2_save.py          # 배치 detection 결과 저장
├── run_inference.py
├── export_onnx.py
├── val.py
├── YOLOv5_Lite_W6A8_QAT_LSQ.ipynb      # QAT v1 (128장)
├── YOLOv5_Lite_W6A8_QAT_LSQ_v2.ipynb   # QAT v2 (5000장)
├── W6A8_구축_상세_문서.md
└── requirements.txt
```

---

## 설치

```bash
conda create -n yolov5lite_q python=3.10
conda activate yolov5lite_q

# PyTorch (CUDA에 맞게 선택)
pip install torch torchvision
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
```

---

## 가중치 (저장소에 미포함)

| 파일 | 용도 |
|------|------|
| `weights/v5lite-e.pt` | FP32 사전학습 (필수) |
| `weights/yolov5lite_w6a8_lsq_final.pt` | W6A8 v1 (학습 후) |
| `weights/yolov5lite_w6a8_lsq_final_v2.pt` | W6A8 v2 (학습 후) |

FP32 가중치:

```bash
python scripts/download_weights.py
```

또는 [Google Drive 링크](https://drive.google.com/uc?id=1bEqwwgSFd5f7ThGRz9ZxvKrS_oHYbLLk) → `weights/v5lite-e.pt` 로 저장.

---

## 빠른 실행

```bash
# 추론
python run_inference.py --weights weights/v5lite-e.pt --source your_image.jpg

# W6A8 단일 이미지 detection (v1 가중치 경로: weights/yolov5lite_w6a8_lsq_final.pt)
python quick_map_w6a8.py --image path/to/image.jpg

# FP32 vs v1 vs v2 mAP (체크포인트를 weights/에 두거나 --v1 --v2 지정)
python run_map_compare.py --v1 weights/yolov5lite_w6a8_lsq_final.pt --v2 weights/yolov5lite_w6a8_lsq_final_v2.pt

# ONNX
python export_onnx.py --weights weights/v5lite-e.pt --output model.onnx
```

### PTQ (W4A8 예시)

```bash
python quantization/quantize.py \
  --cfg models/v5Lite-e.yaml \
  --weight-bits 4 \
  --activation-bits 8 \
  --output quantized_model.pt
```

---

## 데이터 (COCO Val)

`data/coco.yaml`의 `val`, `annotations`는 **로컬 경로**로 맞춥니다. Val 이미지·라벨은 예:

```bash
python scripts/download_coco_val.py
```

**주의:** COCO **어노테이션 JSON·zip**(수백 MB~1GB)은 Git에 넣지 마세요. `.gitignore`에 `data/coco/annotations/` 등이 있으며, 위 스크립트로 받습니다.

---

## 문서

| 문서 | 내용 |
|------|------|
| [docs/W6A8_QAT_통합_기술문서.md](docs/W6A8_QAT_통합_기술문서.md) | LSQ, Calibration, 2-Stage, 코드 인용 |
| [W6A8_구축_상세_문서.md](W6A8_구축_상세_문서.md) | 레이어별 W6/W8, 사용법 |

---

## 참고 링크

- [YOLOv5-Lite](https://github.com/ppogg/YOLOv5-Lite)
- [ONNX Runtime](https://onnxruntime.ai/)
- [PyTorch Quantization](https://pytorch.org/docs/stable/quantization.html)

## 라이선스

YOLOv5-Lite 원저장소 라이선스를 따릅니다.
