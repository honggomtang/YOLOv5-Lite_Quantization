#!/usr/bin/env python3
"""W6A8 vs W32A32 mAP 빠른 측정"""
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

LAST_CONV_INDEX = 24

def get_layer_bits(name: str, stage: str) -> int:
    """v5lite-e: model.0(stem)만 W8, 나머지 W6. (Shuffle_Block/DWConvblock엔 cv1/cv2 없음)"""
    if stage == "w8": return 8
    if "model.0" in name: return 8
    if "detect" in name.lower(): return 8
    if f"model.{LAST_CONV_INDEX}" in name: return 8
    return 6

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

class FakeQuantizeActSTE(nn.Module):
    def __init__(self):
        super().__init__()
        self.act_scale = nn.Parameter(torch.ones(1))
        self.qmin, self.qmax = -128, 127
    def forward(self, x):
        s = self.act_scale.clamp(1e-4, 1e2)
        return ActQuantSTE.apply(x, s, self.qmin, self.qmax)

class ConvActQuantWrapper(nn.Module):
    def __init__(self, conv_block, apply_act_quant: bool = True):
        super().__init__()
        self.conv_block = conv_block
        self.apply_act_quant = apply_act_quant
        self.act_quant = FakeQuantizeActSTE() if apply_act_quant else nn.Identity()
        self.act_quant_enabled = apply_act_quant
        self.f = getattr(conv_block, 'f', -1)
        self.i = getattr(conv_block, 'i', 0)
        self.type = getattr(conv_block, 'type', 'ConvActQuantWrapper')
        self.np = getattr(conv_block, 'np', 0)
    def forward(self, x):
        out = self.conv_block(x)
        if self.apply_act_quant and self.act_quant_enabled:
            return self.act_quant(out)
        return out

def _is_conv_block_with_quant(m):
    return (hasattr(m, 'conv') and hasattr(m, 'bn') and hasattr(m, 'act') and
            isinstance(getattr(m, 'conv', None), QuantConv))

class QuantizedModel(nn.Module):
    def __init__(self, model: nn.Module, stage: str = "w6", exclude_detect_head: bool = True):
        super().__init__()
        self.model = copy.deepcopy(model)
        self.stage = stage
        self._quant_conv_list = []
        module_list = getattr(self.model, 'model', None)
        detect_module = module_list[-1] if (exclude_detect_head and module_list) else None
        self._replace_conv(self.model, "model", detect_module, module_list)
        detect_index = len(module_list) - 1 if module_list else 999
        self._wrap_conv_act_quant(self.model, "model", detect_index)
        self.names = getattr(model, 'names', None)
        self.stride = getattr(model, 'stride', None)
        self.nc = getattr(model, 'nc', 80)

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

    def set_act_quant_enabled(self, enabled: bool):
        for m in self.model.modules():
            if isinstance(m, ConvActQuantWrapper) and m.apply_act_quant:
                m.act_quant_enabled = enabled

    def forward(self, x):
        return self.model(x)


def run_detection(model, img_path, device, img_size=320, conf_thres=0.25, iou_thres=0.45):
    """단일 이미지 Detection"""
    import cv2
    import numpy as np
    from utils.datasets import letterbox
    from utils.general import non_max_suppression, scale_coords

    img0 = cv2.imread(str(img_path))
    if img0 is None:
        return None, None, None
    img = letterbox(img0, img_size, stride=32, auto=False)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img_t = torch.from_numpy(img).float().to(device) / 255.0
    img_t = img_t.unsqueeze(0)
    with torch.no_grad():
        pred = model(img_t)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        pred = non_max_suppression(pred, conf_thres, iou_thres)
    det = pred[0]
    if len(det):
        det[:, :4] = scale_coords(img_t.shape[2:], det[:, :4], img0.shape).round()
    names = model.names if hasattr(model, 'names') and model.names else list(range(80))
    return img0, det, names


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, default='', help='Detection 할 이미지 (zidane.jpg 등)')
    parser.add_argument('--mAP', action='store_true', help='mAP 측정 (기본: Detection만)')
    parser.add_argument('--full', action='store_true', help='전체 5000장 (val2017) 사용, 기본은 128장')
    opt = parser.parse_args()

    from models.experimental import attempt_load
    from utils.torch_utils import select_device

    device = select_device('')
    if opt.full:
        data_yaml = ROOT / 'data' / 'coco.yaml'
        print('✓ 전체 5000장 (val2017)')
    else:
        data_yaml = ROOT / 'data' / 'coco128_val.yaml'
        if not data_yaml.exists():
            data_yaml = ROOT / 'data' / 'coco.yaml'
    fp32_pt = ROOT / 'weights' / 'v5lite-e.pt'
    w6a8_pt = ROOT / 'weights' / 'yolov5lite_w6a8_lsq_final.pt'

    if not w6a8_pt.exists():
        print(f'오류: {w6a8_pt} 없음')
        sys.exit(1)
    if not fp32_pt.exists():
        print(f'오류: {fp32_pt} 없음')
        sys.exit(1)

    # ----- Detection 모드 (--image) -----
    if opt.image:
        import cv2
        img_path = Path(opt.image)
        if not img_path.exists():
            print(f'오류: 이미지 없음: {opt.image}')
            sys.exit(1)
        print(f'Detection: {img_path}')
        ckpt = torch.load(w6a8_pt, map_location=device, weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        saved_stage = ckpt.get('stage', 'w6')
        ckpt_fp = torch.load(fp32_pt, map_location=device, weights_only=False)
        fp32 = (ckpt_fp.get('ema') or ckpt_fp.get('model')).float()
        model_qat = QuantizedModel(fp32, stage=saved_stage if saved_stage in ('w4','w6','w8') else 'w6')
        model_qat.load_state_dict(state, strict=False)
        model_qat.set_act_quant_enabled(True)
        model_qat.eval()
        model_qat.to(device)
        img0, det, names = run_detection(model_qat, img_path, device, conf_thres=0.25)
        if img0 is not None:
            n = len(det) if det is not None else 0
            print(f'  → {n}개 검출')
            if n > 0:
                for *xyxy, conf, cls in det:
                    x1, y1, x2, y2 = map(int, xyxy)
                    cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f'{(names[int(cls)] if isinstance(names, (list,tuple)) else cls)} {conf:.2f}'
                    cv2.putText(img0, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            out_path = ROOT / 'result_w6a8_zidane.jpg'
            cv2.imwrite(str(out_path), img0)
            print(f'  저장: {out_path}')
        if not opt.mAP:
            return

    if not data_yaml.exists():
        print(f'오류: {data_yaml} 없음')
        sys.exit(1)

    from val import validate

    print('='*50)
    print('1. W32A32 (FP32) mAP')
    print('='*50)
    model_fp = attempt_load(str(fp32_pt), map_location=device)
    model_fp.eval()
    r_fp = validate(model=model_fp, data=str(data_yaml), batch_size=64, img_size=320, conf_thres=0.001, iou_thres=0.6, device=device, save_json=True)
    map50_fp, map_fp = r_fp[2], r_fp[3]

    print('\n' + '='*50)
    print('2. W6A8 (LSQ QAT) mAP')
    print('='*50)
    ckpt = torch.load(w6a8_pt, map_location=device, weights_only=False)
    state = ckpt.get('model_state_dict', ckpt)
    saved_stage = ckpt.get('stage', 'w6')
    ckpt_fp = torch.load(fp32_pt, map_location=device, weights_only=False)
    fp32 = (ckpt_fp.get('ema') or ckpt_fp.get('model')).float()  # fuse 없이 (QAT용)
    model_qat = QuantizedModel(fp32, stage=saved_stage if saved_stage in ('w4','w6','w8') else 'w6')
    model_qat.load_state_dict(state, strict=False)
    model_qat.set_act_quant_enabled(True)
    model_qat.eval()
    model_qat.to(device)
    r_qat = validate(model=model_qat, data=str(data_yaml), batch_size=64, img_size=320, conf_thres=0.001, iou_thres=0.6, device=device, save_json=True)
    map50_qat, map_qat = r_qat[2], r_qat[3]

    print('\n' + '='*50)
    print('비교 결과')
    print('='*50)
    print(f'{"모델":<20} {"mAP@0.5":>10} {"mAP@0.5:0.95":>12}')
    print(f'{"W32A32 (FP32)":<20} {map50_fp:>10.4f} {map_fp:>12.4f}')
    print(f'{"W6A8 (LSQ QAT)":<20} {map50_qat:>10.4f} {map_qat:>12.4f}')
    print(f'{"차이 (W6A8 - FP32)":<20} {map50_qat-map50_fp:>+10.4f} {map_qat-map_fp:>+12.4f}')


if __name__ == '__main__':
    main()
