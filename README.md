# YOLOv5-Lite FPGA Quantization Project

FPGA 배포를 위한 YOLOv5-Lite W4A8 양자화 실험 환경

## 프로젝트 구조

```
fpga_yolo/
├── models/                 # YOLOv5-Lite 모델 정의
│   ├── common.py          # 공통 레이어 (Conv, Shuffle_Block 등)
│   ├── yolo.py            # YOLO 모델 클래스
│   ├── v5Lite-e.yaml      # 경량 모델 설정 (추천)
│   ├── v5Lite-s.yaml      # 소형 모델 설정
│   └── ...
├── quantization/          # 양자화 모듈
│   ├── __init__.py
│   └── quantize.py        # W4A8 양자화 구현
├── utils/                 # 유틸리티 함수들
├── scripts/               # 실험 스크립트
├── weights/               # 학습된 가중치
├── data/                  # 데이터 설정
├── run_inference.py       # 추론 스크립트
├── export_onnx.py         # ONNX 내보내기
├── requirements.txt
└── README.md
```

## v5lite-e.pt 가중치 파일 (어디 있나요?)

**기본 위치**: `weights/v5lite-e.pt` (약 1.7MB). 프로젝트에는 포함되지 않으므로 직접 받아야 합니다.

### 받는 방법

```bash
# 스크립트로 시도 (GitHub releases)
python scripts/download_weights.py
```

자동 다운로드가 안 되면:

| 방법 | 설명 |
|------|------|
| **Google Drive** | [이 링크](https://drive.google.com/uc?id=1bEqwwgSFd5f7ThGRz9ZxvKrS_oHYbLLk)에서 받은 뒤 `weights/v5lite-e.pt`로 저장 |
| **GitHub** | [ppogg/YOLOv5-Lite](https://github.com/ppogg/YOLOv5-Lite) 저장소의 README 또는 Releases에서 v5lite-e.pt 링크 확인 |

Colab에서는 노트북 실행 시 **파일 선택 창**에서 로컬의 `v5lite-e.pt`를 업로드하면 됩니다.

---

## 설치

```bash
# 1. 가상환경 생성 (권장)
conda create -n fpga_yolo python=3.8
conda activate fpga_yolo

# 2. PyTorch 설치 (CUDA 버전에 맞게)
# CPU only:
pip install torch torchvision

# CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 3. 의존성 설치
pip install -r requirements.txt
```

## 빠른 시작

### 1. 모델 추론 테스트

```bash
# YAML 설정으로 모델 생성 (랜덤 가중치)
python run_inference.py --cfg models/v5Lite-e.yaml --source data/images/test.jpg

# 학습된 가중치로 추론
python run_inference.py --weights weights/v5lite-e.pt --source your_image.jpg
```

### 2. ONNX 내보내기

```bash
# 기본 내보내기
python export_onnx.py --cfg models/v5Lite-e.yaml --img-size 320

# 학습된 가중치 내보내기
python export_onnx.py --weights weights/v5lite-e.pt --output model.onnx
```

### 3. W4A8 양자화

```bash
python quantization/quantize.py \
    --cfg models/v5Lite-e.yaml \
    --weight-bits 4 \
    --activation-bits 8 \
    --output quantized_model.pt
```

## 모델 사양

### YOLOv5-Lite-e (추천)

| 항목 | 값 |
|------|-----|
| 입력 크기 | 320x320 |
| 파라미터 수 | ~0.5M |
| FLOPs | ~0.5G |
| Backbone | ShuffleNet V2 |

### 양자화 비트 설정

| 설정 | Weight | Activation | 용도 |
|------|--------|------------|------|
| W4A8 | 4-bit | 8-bit | FPGA 최적화 |
| W8A8 | 8-bit | 8-bit | 일반 배포 |
| FP32 | 32-bit | 32-bit | 학습/디버깅 |

## FPGA 배포 워크플로우

```
1. 모델 학습 (PyTorch)
       ↓
2. 양자화 (W4A8)
       ↓
3. ONNX 내보내기
       ↓
4. FPGA 툴체인 변환
   - Xilinx: Vitis AI
   - Intel: OpenVINO
       ↓
5. FPGA 배포 및 테스트
```

## 주요 파일 설명

### run_inference.py
- 샘플 이미지로 추론 실행
- 모델 요약 출력 (레이어, 파라미터 수)
- 결과 시각화 및 저장

### export_onnx.py
- PyTorch → ONNX 변환
- onnx-simplifier로 최적화
- FPGA 툴체인 호환성 확인

### quantization/quantize.py
- W4A8 양자화 구현
- Post-Training Quantization (PTQ)
- 교정(Calibration) 기능

## 참고 자료

- [YOLOv5-Lite GitHub](https://github.com/ppogg/YOLOv5-Lite)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Vitis AI](https://www.xilinx.com/products/design-tools/vitis/vitis-ai.html)
- [PyTorch Quantization](https://pytorch.org/docs/stable/quantization.html)

## TODO

- [x] Pre-trained weights 다운로드 스크립트 (`scripts/download_weights.py`)
- [ ] Calibration 데이터셋 준비
- [ ] QAT (Quantization-Aware Training) 구현
- [ ] FPGA 시뮬레이션 코드
- [ ] 성능 벤치마크 스크립트

## License

이 프로젝트는 YOLOv5-Lite의 라이선스를 따릅니다.
