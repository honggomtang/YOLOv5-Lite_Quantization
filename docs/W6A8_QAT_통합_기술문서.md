# YOLOv5-Lite W6A8 QAT 통합 기술 문서

본 문서는 **가중치·활성화 양자화 방법**, **사용한 기법(이론·구현)**, **실험 결과**, **코드상 근거(파일·함수·노트북)**를 한곳에 정리한 통합 레퍼런스입니다.  
구현의 **단일 소스 오브 트루스**는 학습용 노트북(`YOLOv5_Lite_W6A8_QAT_LSQ*.ipynb`)과 추론·평가용 스크립트 `quick_map_w6a8.py`입니다.

---

## 1. 요약

| 항목 | 내용 |
|------|------|
| **목표** | v5lite-e FP32를 FPGA 배포에 맞는 **W6(주)·W8(stem) + A8** 형태로 맞추면서 검출 성능을 최대한 유지 |
| **방법** | **QAT (Quantization-Aware Training)** — 학습 중 forward에 fake quant를 넣어 양자화 오차를 역전파 |
| **가중치** | **LSQ (Learned Step Size Quantization)** — 채널별 `weight_scale` 학습, 대칭 정수 범위에 양자화 |
| **활성화** | **8bit 대칭** \([-128,127]\), 레이어별 **learnable `act_scale`** + **Calibration**(퍼센타일)로 초기화 |
| **스케줄** | **2-Stage**: Stage1 = W8 + 활성화 미적용(W8A-FP32), Calibration 후 Stage2 = W6 + A8 |
| **헤드** | **Detect는 Conv 양자화·활성화 fake quant 모두 제외** (FP32 유지) |

---

## 2. 이론적 배경

### 2.1 QAT (Quantization-Aware Training)

- 학습 시에도 **양자화 연산을 시뮬레이션**하여, PTQ보다 양자화에 강한 표현을 학습합니다.
- `round`·`clamp`는 미분 불가이므로 **STE (Straight-Through Estimator)** 로 backward 시 양자화를 우회한 gradient를 사용합니다.

### 2.2 LSQ (Learned Step Size Quantization)

- Esser 등에서 제안된 방식으로, **스텝 크기(scale)를 학습 가능한 파라미터**로 두어 양자화 그리드가 데이터에 맞게 이동합니다.
- 본 프로젝트는 **출력 채널별(per-output-channel)** `weight_scale`을 두고, `LSQWeightQuantize`의 backward에서 scale에 대한 gradient를 전달합니다.

### 2.3 활성화 Fake Quantization

- Conv→BN→SiLU **이후** 텐서에 대해 \(x \mapsto s \cdot \mathrm{round}(\mathrm{clip}(x/s, q_{\min}, q_{\max}))\) 형태를 적용합니다.
- `act_scale` \(s\)는 학습되며, 초기값이 부적절하면 학습이 붕괴하므로 **Calibration**으로 먼저 잡습니다.

---

## 3. 모델 구조 (v5lite-e)

- YAML: `models/v5Lite-e.yaml`
- **Backbone** `model.0`~`6`, **Neck+Head** `model.7`~`20`, **Detect** `model.21` (총 22개 블록 인덱스 0~21).
- 상세 레이어 표는 `W6A8_구축_상세_문서.md` §3.5와 동일합니다.

---

## 4. 가중치 양자화 (어디에, 몇 비트)

### 4.1 대상

- **모든 `nn.Conv2d`**를 재귀적으로 순회하며, **마지막 Detect 모듈 서브트리는 통째로 건너뜁니다.**

**코드 근거** — `QuantizedModel._replace_conv`:

```128:139:quick_map_w6a8.py
    def _replace_conv(self, module, prefix, detect_module, module_list):
        for name, child in list(module.named_children()):
            if child is detect_module:
                continue
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Conv2d):
                bits = get_layer_bits(full_name, self.stage)
                qc = QuantConv(child, weight_bits=bits)
                self._quant_conv_list.append((full_name, qc))
                setattr(module, name, qc)
            else:
                self._replace_conv(child, f"{prefix}.{name}", detect_module, module_list)
```

### 4.2 비트 폭 분기 `get_layer_bits`

- `stage == "w8"` → 전 구간 **8bit** (Stage1).
- Stage2(`"w6"`)에서는 **stem `model.0`만 8bit**, 나머지 Conv는 **6bit**.
- `"detect"` 문자열 매칭·`model.{LAST_CONV_INDEX}` 조건은 **다른 아키텍처/구버전 호환**용이며, v5lite-e에서는 Detect가 `_replace_conv`에서 제외되므로 **실질적으로 stem만 W8**이 됩니다.

**코드 근거**:

```17:23:quick_map_w6a8.py
def get_layer_bits(name: str, stage: str) -> int:
    """v5lite-e: model.0(stem)만 W8, 나머지 W6. (Shuffle_Block/DWConvblock엔 cv1/cv2 없음)"""
    if stage == "w8": return 8
    if "model.0" in name: return 8
    if "detect" in name.lower(): return 8
    if f"model.{LAST_CONV_INDEX}" in name: return 8
    return 6
```

### 4.3 `QuantConv` — 정수 그리드와 LSQ forward

- 대칭 양자화: \(q_{\min} = -2^{b-1}\), \(q_{\max} = 2^{b-1}-1\).
- **Per-channel** `weight_scale` 초기화: 채널별 가중치 절대값 평균 기반.

**코드 근거**:

```59:81:quick_map_w6a8.py
class QuantConv(nn.Module):
    def __init__(self, conv: nn.Conv2d, weight_bits: int = 6):
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.weight_bits = weight_bits
        self.qmin = -2 ** (weight_bits - 1)
        self.qmax = 2 ** (weight_bits - 1) - 1
        w_mean = conv.weight.abs().mean(dim=(1,2,3), keepdim=True)
        denom = (2 ** (weight_bits - 1)) ** 0.5
        self.weight_scale = nn.Parameter((2.0 * w_mean.squeeze() / (denom + 1e-6)).clamp(1e-4, 1.0))
        self._scale_initialized = False
    def _init_scale(self, w):
        w_mean = w.abs().mean(dim=(1,2,3), keepdim=True)
        denom = (2 ** (self.weight_bits - 1)) ** 0.5
        return (2.0 * w_mean.squeeze() / (denom + 1e-6)).clamp(1e-4, 1.0)
    def forward(self, x):
        if not self._scale_initialized:
            with torch.no_grad():
                self.weight_scale.data.copy_(self._init_scale(self.conv.weight))
            self._scale_initialized = True
        scale = self.weight_scale.view(-1, 1, 1, 1)
        w_q = LSQWeightQuantize.apply(self.conv.weight, scale, self.qmin, self.qmax)
        return F.conv2d(x, w_q, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
```

**LSQ 연산** (forward: \(w_q = s \cdot \mathrm{round}(\mathrm{clip}(w/s))\)):

```25:42:quick_map_w6a8.py
class LSQWeightQuantize(Function):
    @staticmethod
    def forward(ctx, w, scale, qmin, qmax):
        w_scaled = w / (scale + 1e-6)
        w_clamped = w_scaled.clamp(qmin, qmax)
        w_q = scale * w_clamped.round()
        ctx.save_for_backward(w, scale, w_q)
        ctx.qmin, ctx.qmax = qmin, qmax
        return w_q
    @staticmethod
    def backward(ctx, grad_output):
        w, scale, w_q = ctx.saved_tensors
        grad_w = grad_output.clone()
        grad_scale = (grad_output * (w_q / (scale + 1e-6))).sum(dim=(1, 2, 3))
        n = w.shape[1] * w.shape[2] * w.shape[3]
        g = 1.0 / (n * ctx.qmax) ** 0.5
        grad_scale = (grad_scale * g).view(-1, 1, 1, 1)
        return grad_w, grad_scale, None, None
```

노트북 `YOLOv5_Lite_W6A8_QAT_LSQ.ipynb` **섹션 6**에 동일 개념의 `QuantConv` / `LSQWeightQuantize` / `QuantizedModel` 정의가 있으며, 학습 시 `set_stage("w6", recalibrate_weight_scale=True)`로 **W6 전환 시 scale 재보정**이 들어갑니다.

---

## 5. 활성화 양자화 (어디에, 어떻게)

### 5.1 적용 위치

- **`Conv` 블록**(`conv`+`bn`+`act`)이면서 내부 `conv`가 이미 `QuantConv`인 경우에만 래핑합니다.  
- **Detect 경로**(`model.{detect_index}`가 이름에 포함)는 **활성화 fake quant 비활성화** → 사실상 **Identity**.

**코드 근거**:

```109:150:quick_map_w6a8.py
def _is_conv_block_with_quant(m):
    return (hasattr(m, 'conv') and hasattr(m, 'bn') and hasattr(m, 'act') and
            isinstance(getattr(m, 'conv', None), QuantConv))

    def _wrap_conv_act_quant(self, module, prefix, detect_index):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if _is_conv_block_with_quant(child):
                apply_act = f"model.{detect_index}" not in full_name
                w = ConvActQuantWrapper(child, apply_act_quant=apply_act)
                w.act_quant_enabled = apply_act
                setattr(module, name, w)
            else:
                self._wrap_conv_act_quant(child, f"{prefix}.{name}", detect_index)
```

`Shuffle_Block` 내부 등 **`.conv`가 없는 블록**은 이 조건에 걸리지 않아 **출력 A8이 붙지 않습니다** (문서 `W6A8_구축_상세_문서.md` §3.3 참고).

### 5.2 `FakeQuantizeActSTE` + `ActQuantSTE`

- 8bit 대칭, **per-tensor** `act_scale` 하나(파라미터).
- Forward: \( \text{out} = s \cdot \mathrm{round}(\mathrm{clip}(x/s, -128, 127)) \).

**코드 근거**:

```44:90:quick_map_w6a8.py
class ActQuantSTE(Function):
    @staticmethod
    def forward(ctx, x, scale, qmin, qmax):
        x_scaled = x / (scale + 1e-6)
        x_quant = x_scaled.clamp(qmin, qmax).round()
        out = scale * x_quant
        ctx.save_for_backward(x_quant, scale, out)
        return out
    @staticmethod
    def backward(ctx, grad_output):
        x_quant, scale, out = ctx.saved_tensors
        grad_x = grad_output.clone()
        grad_scale = (grad_output * x_quant).sum().view(1)
        return grad_x, grad_scale, None, None

class FakeQuantizeActSTE(nn.Module):
    def __init__(self):
        super().__init__()
        self.act_scale = nn.Parameter(torch.ones(1))
        self.qmin, self.qmax = -128, 127
    def forward(self, x):
        s = self.act_scale.clamp(1e-4, 1e2)
        return ActQuantSTE.apply(x, s, self.qmin, self.qmax)
```

### 5.3 Stage1 vs Stage2 토글

- `set_act_quant_enabled(False)` → Stage1에서 **활성화 양자화 미적용** (W8A-FP32).
- Stage2에서 `True`로 전환.

**코드 근거**:

```152:155:quick_map_w6a8.py
    def set_act_quant_enabled(self, enabled: bool):
        for m in self.model.modules():
            if isinstance(m, ConvActQuantWrapper) and m.apply_act_quant:
                m.act_quant_enabled = enabled
```

---

## 6. Calibration (활성화 스케일 초기화)

- **문제**: `act_scale = 1.0`만으로 두면 학습이 불안정하거나 mAP가 무너질 수 있음.
- **해결**: 소수 배치를 forward하여 `ConvActQuantWrapper` 출력의 **절대값 통계(Max 또는 ~99.9% 퍼센타일)**로 \(s = \mathrm{stat}/127\) 설정.

**노트북 근거** — `YOLOv5_Lite_W6A8_QAT_LSQ.ipynb` 학습 루프 셀의 `calibrate_activations` docstring 및 본문:

- `method='percentile99'`: `k = max(1, int(n * 0.999))`, `torch.kthvalue`로 상위 이상치 완화.
- `init_scale = stat_val / 127.0` 후 `m.act_quant.act_scale.data.copy_(...)`.

**v1 vs v2 차이**:

| 항목 | v1 (`YOLOv5_Lite_W6A8_QAT_LSQ.ipynb`) | v2 (`YOLOv5_Lite_W6A8_QAT_LSQ_v2.ipynb`) |
|------|----------------------------------------|------------------------------------------|
| Calibration 배치 수 | `num_batches=5` | `num_batches=80` |
| 에폭 | 10 | 15 |
| LR (other / scale) | 5e-4 / 5e-5 | 1e-4 / 1e-5 |
| Re-warmup 에폭 | 1 | 2 |

v2 노트북 주석: 5000장 학습 시 큰 LR은 W6에서 발산 위험이 있어 LR을 낮춤.

---

## 7. 2-Stage 학습 스케줄 (요약)

1. **FP32 가중치 로드** 후 `QuantizedModel(..., stage="w8")` 생성.
2. **State dict 매핑**: 래핑으로 키가 `conv_block.conv` 등으로 바뀌므로 노트북에서 `.conv.weight` → `.conv_block.conv.conv.weight` 등 규칙으로 복사 (`YOLOv5_Lite_W6A8_QAT_LSQ.ipynb` 섹션 7).
3. **BN 고정**: `BatchNorm2d`를 `eval()` 및 `requires_grad=False`로 두어 QAT 안정화 (동일 노트북 셀).
4. **Stage1 (epoch 0)**: `act_quant_enabled=False` — **W8 가중치만** 학습, 활성은 FP32 경로.
5. **epoch == STAGE1_EPOCHS (1) 시점**:  
   `calibrate_activations` → `set_act_quant_enabled(True)` → `set_stage("w6", recalibrate_weight_scale=True)` — **W6 + A8**로 전환.
6. **Warmup / Re-warmup**: 초기 및 Stage2 직후 LR을 낮춰 **양자화 쇼크** 완화.
7. **손실**: 표준 YOLO `ComputeLoss`만 사용 (`DISTILL_W=0`이면 증류 없음).

하이퍼파라미터 상수는 노트북 **섹션 9** 코드 셀에 정의되어 있습니다 (`EPOCHS`, `STAGE1_EPOCHS`, `LR`, `LR_SCALE`, `RE_WARMUP_FACTOR` 등).

---

## 8. 체크포인트 형식

**노트북 저장 예** (`YOLOv5_Lite_W6A8_QAT_LSQ.ipynb`):

```python
torch.save({
    'model_state_dict': model_qat.state_dict(),
    'stage': model_qat.stage,
    'history': history
}, path)
```

**로드 시** — `run_map_compare.load_qat_model`:

```21:31:run_map_compare.py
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
```

추론·mAP 평가 시에는 **반드시** `set_act_quant_enabled(True)`로 Stage2와 동일한 경로를 켭니다.

---

## 9. 평가 방법 (코드)

- **mAP**: `val.validate(...)` — `run_map_compare.py`, `quick_map_w6a8.py`에서 `img_size=320`, `conf_thres=0.001`, `iou_thres=0.6` (COCO val 표준에 맞춤).
- **비교 스크립트**: `run_map_compare.py` — FP32 vs W6A8 v1 vs v2.

```59:66:run_map_compare.py
    r_fp = validate(model=model_fp, data=str(DATA_YAML), batch_size=64, img_size=320,
                    conf_thres=0.001, iou_thres=0.6, device=DEVICE, save_json=True)
    map50_fp, map_fp = r_fp[2], r_fp[3]
```

- **단일 이미지 detection**: `quick_map_w6a8.run_detection` — 일반적으로 `conf_thres=0.25` (저장 스크립트 `detect_v2_save.py`는 v2에 맞춰 동일 값 사용).

---

## 10. 정량 결과 (COCO Val 5000장, 입력 320)

| 모델 | mAP@0.5 | mAP@0.5:0.95 | FP32 대비 (상대 감소) |
|------|---------|--------------|------------------------|
| FP32 (W32A32) | 0.336 | 0.187 | — |
| W6A8 v1 (128장 학습) | 0.241 | 0.119 | **−28.3% / −36.4%** |
| W6A8 v2 (5000장 학습) | 0.248 | 0.124 | **−26.2% / −33.7%** |

- **v1**: `YOLOv5_Lite_W6A8_QAT_LSQ.ipynb`, COCO **128장** 서브셋.
- **v2**: `YOLOv5_Lite_W6A8_QAT_LSQ_v2.ipynb`, **5000장** train2017 스타일 대량 학습, LR·Calibration 배치 수 조정.

**해석**: 양자화(특히 W6)로 인한 표현력 손실로 FP32 대비 mAP가 크게 감소합니다. v2는 데이터·스케줄 개선으로 v1 대비 소폭 회복합니다.

---

## 11. 관련 파일 인덱스

| 파일 | 역할 |
|------|------|
| `YOLOv5_Lite_W6A8_QAT_LSQ.ipynb` | W6A8 QAT 학습 (v1), `calibrate_activations`, `ComputeLoss` 루프 |
| `YOLOv5_Lite_W6A8_QAT_LSQ_v2.ipynb` | W6A8 QAT 학습 (v2), LR·Calibration 강화 |
| `quick_map_w6a8.py` | `QuantizedModel`, LSQ/A8 구현, detection·간이 mAP |
| `run_map_compare.py` | FP32 vs v1 vs v2 전체 val mAP |
| `detect_v2_save.py` | v2 가중치 배치 detection 저장 |
| `val.py` | COCO mAP 산출 |
| `W6A8_구축_상세_문서.md` | 레이어별 W6/W8 개수 표, 사용법 |
| `data/coco.yaml` | Val 이미지·어노테이션 경로 |

---

## 12. 참고 문헌(개념)

- Nagel et al., *Data-Free Quantization Through Weight Equalization and Bias Correction* (관련 개념 배경)  
- Esser et al., *Learned Step Size Quantization* (LSQ)  
- YOLOv5-Lite 원저장소: [ppogg/YOLOv5-Lite](https://github.com/ppogg/YOLOv5-Lite)

---

*본 문서는 저장소 상태를 기준으로 작성되었으며, 노트북 셀 번호는 편집 시 달라질 수 있습니다. 학습 로직은 항상 `YOLOv5_Lite_W6A8_QAT_LSQ*.ipynb` 내 **섹션 6~9** 및 `quick_map_w6a8.py`를 우선 확인하십시오.*
