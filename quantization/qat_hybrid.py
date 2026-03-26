"""
W4A8 QAT 개선: Hybrid Loss, Calibration 강화, Optimizer 분리, 가중치 검증
======================================================================
- Hybrid Loss: YOLO ComputeLoss(Box+Obj+Cls) + Distillation MSE
- model.hyp / model.gr 설정
- 스케일 파라미터 별도 학습률
- 가중치 로딩 검증
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def get_default_hyp(device=None):
    """ComputeLoss에 필요한 기본 hyperparameters (YOLOv5 스타일)"""
    return {
        'box': 0.05,
        'obj': 1.0,
        'cls': 0.5,
        'cls_pw': 1.0,
        'obj_pw': 1.0,
        'fl_gamma': 0.0,
        'anchor_t': 4.0,
        'label_smoothing': 0.0,
    }


def set_model_hyp_gr(model, hyp=None, gr=1.0):
    """모델에 hyp, gr 설정 (ComputeLoss 필수)"""
    if hyp is None:
        hyp = get_default_hyp()
    model.hyp = hyp
    model.gr = gr  # IoU ratio for objectness target
    return model


def verify_weight_loading(model_fp32, model_qat, verbose=True):
    """
    QAT 모델이 FP32에서 가중치를 제대로 이어받았는지 검증.
    QuantizedModel은 deepcopy(conv)로 각 Conv를 감싸므로, conv.weight는 복사된 상태여야 함.
    """
    fp32_conv_params = []
    qat_conv_params = []
    for name, m in model_fp32.named_modules():
        if isinstance(m, nn.Conv2d):
            fp32_conv_params.append((name, m.weight.shape, m.weight.abs().mean().item()))
    for name, m in model_qat.named_modules():
        if hasattr(m, 'conv') and hasattr(m.conv, 'weight'):  # QuantizedConv2d
            qat_conv_params.append((name, m.conv.weight.shape, m.conv.weight.abs().mean().item()))
    matched = 0
    mismatched = []
    for i, (name_fp, shape_fp, mean_fp) in enumerate(fp32_conv_params):
        if i < len(qat_conv_params):
            name_q, shape_q, mean_q = qat_conv_params[i]
            if shape_fp == shape_q and abs(mean_fp - mean_q) < 1e-5:
                matched += 1
            else:
                mismatched.append((name_fp, shape_fp, shape_q))
        else:
            mismatched.append((name_fp, shape_fp, None))
    if verbose:
        print(f"[가중치 검증] FP32 Conv: {len(fp32_conv_params)}, QAT QuantizedConv: {len(qat_conv_params)}, 일치: {matched}/{len(fp32_conv_params)}")
        if mismatched:
            for name, s1, s2 in mismatched[:5]:
                print(f"  불일치: {name} fp32={s1} qat={s2}")
            if len(mismatched) > 5:
                print(f"  ... 외 {len(mismatched)-5}개")
    return matched == len(fp32_conv_params) and len(qat_conv_params) == len(fp32_conv_params)


def create_optimizer_with_scale_lr(model, lr_weights=1e-4, lr_scale=1e-4, weight_decay=5e-4):
    """
    가중치(conv 등)와 양자화 스케일(weight_scale, act_scale)을 다른 학습률로.
    스케일 LR은 가중치와 맞추거나 더 낮게 (1e-4) — 너무 크면 정수 가중치가 안정화되기 전에 범위가 틀어짐.
    """
    scale_params = []
    other_params = []
    for n, p in model.named_parameters():
        if 'weight_scale' in n or 'act_scale' in n:
            scale_params.append(p)
        else:
            other_params.append(p)
    param_groups = [
        {'params': other_params, 'lr': lr_weights, 'weight_decay': weight_decay},
        {'params': scale_params, 'lr': lr_scale, 'weight_decay': 0.0},
    ]
    return torch.optim.Adam(param_groups)


class HybridLoss:
    """Total = yolo_weight * YOLO_Loss + distill_weight * MSE(normalized teacher, normalized student)"""

    def __init__(self, compute_loss_fn, teacher_model, yolo_weight=0.999, distill_weight=0.001):
        self.compute_loss_fn = compute_loss_fn
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        self.yolo_weight = yolo_weight
        self.distill_weight = distill_weight
        # 정규화 제거: max로 나누면 '비율'만 맞추게 되어 절대 크기(Magnitude)를 잃어 YOLO와 충돌. raw MSE + 극소 비중.

    def __call__(self, student_model, images, targets, student_p=None):
        """
        student_p: student 예측 (list of 3 tensors). None이면 student_model(images)로 계산.
        targets: (N, 6) img_idx, class, x, y, w, h (normalized)
        """
        device = images.device
        if student_p is None:
            student_p = student_model(images)
            if isinstance(student_p, (tuple, list)):
                student_p = student_p[0] if isinstance(student_p[0], list) else student_p
        # YOLO loss (필요 시 targets를 device로)
        if targets is not None and targets.shape[0] > 0:
            targets = targets.to(device)
            loss_yolo, loss_components = self.compute_loss_fn(student_p, targets)
            loss_yolo = loss_yolo.mean() if loss_yolo.dim() > 0 else loss_yolo
        else:
            loss_yolo = torch.tensor(0.0, device=device)
        # Distillation (teacher는 eval이라 (concat, x) 또는 concat 반환)
        with torch.no_grad():
            teacher_p = self.teacher_model(images)
            if isinstance(teacher_p, (tuple, list)):
                teacher_p = teacher_p[0]  # (B,6300,85) 또는 list
        # 정규화 없이 raw MSE. P3/P4/P5 전 스케일 비교 (40x40만 쓰지 않음)
        if isinstance(teacher_p, list) and isinstance(student_p, list):
            loss_distill = torch.tensor(0.0, device=device)
            for sp, tp in zip(student_p, teacher_p):
                if tp.dim() == 3 and sp.dim() == 5:
                    B, N, C = tp.shape
                    sp_flat = sp.view(B, -1, C)
                    min_n = min(sp_flat.shape[1], N)
                    loss_distill = loss_distill + nn.functional.mse_loss(sp_flat[:, :min_n], tp[:, :min_n])
                else:
                    loss_distill = loss_distill + nn.functional.mse_loss(sp, tp)
            loss_distill = loss_distill / max(len(student_p), 1)
        else:
            # teacher가 concat (B,6300,85) 하나일 때: 학생도 concat해서 전체 비교
            if isinstance(student_p, list):
                st = torch.cat([s.view(s.shape[0], -1, s.shape[-1]) for s in student_p], dim=1)
            else:
                st = student_p
            te = teacher_p[0] if isinstance(teacher_p, list) else teacher_p
            if st.shape != te.shape:
                min_n = min(st.shape[1], te.shape[1])
                min_c = min(st.shape[2], te.shape[2])
                st, te = st[:, :min_n, :min_c], te[:, :min_n, :min_c]
            loss_distill = nn.functional.mse_loss(st, te)
        total = self.yolo_weight * loss_yolo + self.distill_weight * loss_distill
        return total, {'yolo': loss_yolo.item(), 'distill': loss_distill.item(), 'total': total.item()}


def calibrate_multi_batch(model_qat, dataloader, device, num_batches=8):
    """여러 배치로 calibration (스케일 초기값을 더 안정적으로)."""
    model_qat.eval()
    batch_count = 0
    for batch in dataloader:
        if isinstance(batch, (tuple, list)):
            images = batch[0]
        else:
            images = batch
        images = images.to(device)
        with torch.no_grad():
            _ = model_qat(images)
        batch_count += 1
        if batch_count >= num_batches:
            break
    calibrated = sum(1 for m in model_qat.modules() if getattr(m, 'calibrated', False))
    print(f"[Calibration] {num_batches} 배치 완료, calibrated layers: {calibrated}")
    return model_qat
