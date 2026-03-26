# HW-SW Co-design (Zynq)

## 구성

- **FPGA (Backbone + Neck)**: W4A8 양자화. RAC 엔진 등으로 가속.
- **Zynq CPU (Detect Head)**: FP32 유지. 최종 박스/확률 연산만 CPU에서 수행.

## 코드 반영

1. **QuantizedModel**
   - `exclude_detect_head=True` (기본): `model.model[-1]`(Detect)은 양자화하지 않고 원본 `nn.Conv2d` 유지.
   - Backbone/Neck만 `QuantizedConv2d`로 교체.

2. **증류 (Distillation)**
   - 선생·학생 모두 **최종 출력** `(B, 6300, 85)` 비교.
   - 학생은 증류 loss 계산 시에만 `model_qat.eval()`로 한 번 forward → shape 일치 후 MSE.

3. **가중치 추출 (FPGA용)**
   - `quantization.qat_v2.export_backbone_neck_weights(model_qat, save_path)`  
     또는 노트북 Cell 13 내 `export_backbone_neck_weights(model_qat, bn_path)`.
   - `model.model.{last_idx}.*` (Detect) 키를 제외한 state_dict만 저장.

## 재학습

- Colab: `YOLOv5_Lite_W4A8_QAT_v2.ipynb` 사용.
- 처음에는 **EPOCHS=2**로 두고, yolo loss가 줄어드는지 확인한 뒤 30 등으로 늘려 전체 학습.
- 학습 후 `data/images/test.jpg` 등으로 `test_w4a8_qat_v2.py` 실행해 박스 시각화 확인.
