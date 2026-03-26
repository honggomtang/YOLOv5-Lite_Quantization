# W4A8 QAT 근본 개선 (Gemini 검토 + 수정 사항)

## 1. Gemini 의견 검토

| Gemini 주장 | 검토 결과 | 조치 |
|-------------|-----------|------|
| **Distillation Only → 신호 부재** | **동의.** MSE만으로는 4bit가 “어디로 갈지” 방향을 잡기 어렵다. | **Hybrid Loss** 적용: `0.7 * YOLO_Loss + 0.3 * Distill_Loss` |
| **가중치 386개 중 일부만 로드** | **현 구조는 해당 없음.** v2는 `copy.deepcopy(conv)`로 100% 복사. 다만 검증은 필요. | **가중치 검증** 로직 추가 (Conv 개수·첫 레이어 통계 비교) |
| **LR 불균형 (스케일 s)** | **동의.** 스케일 파라미터는 더 민감하게 학습하는 편이 좋다. | **Optimizer 분리**: 가중치 LR vs 스케일 LR (스케일은 상대적으로 크게, weight_decay=0) |
| **Calibration 10장 → 부족** | **동의.** 128장 1배치보다 여러 배치로 max 모으는 편이 안정적. | **다중 배치 Calibration** (4~8배치) |
| **Hybrid Loss (ComputeLoss)** | **동의.** Box+Obj+Cls로 “정답”을 주는 게 핵심. | **ComputeLoss + MSE** 조합 구현 |
| **Initial Calibration “collect_stats/compute_ama”** | Brevitas 전용. 현재는 자체 QuantizedConv2d라 해당 없음. | 다중 배치 calibration으로 대체 |

## 2. 구현 상태

- `quantization/qat_hybrid.py`: Hybrid Loss, hyp/gr 설정, 가중치 검증, 스케일 분리 Optimizer, 다중 배치 calibration.
- 노트북: Cell 7 끝에 hyp/gr + 가중치 검증, Cell 8 라벨 포함 데이터, Cell 9 다중 배치 calibration, Cell 10 Hybrid 학습으로 교체 가능 (아래 복붙용 코드 참고).

## 3. Colab에서 할 일 (요약)

1. **Cell 7 끝에** hyp/gr 설정 + 가중치 검증 코드 추가.
2. **Cell 8**을 라벨 포함 데이터로더로 교체 (COCO128 images+labels).
3. **Cell 9**를 다중 배치 calibration으로 교체.
4. **Cell 10**을 Hybrid Loss + 스케일 분리 Optimizer로 교체.

세부 코드는 아래 “복붙용 셀” 참고.
