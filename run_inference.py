"""
YOLOv5-Lite 추론 스크립트
========================
FPGA 양자화 실험을 위한 기본 추론 파이프라인

사용법:
    python run_inference.py --weights weights/v5lite-e.pt --source data/images/test.jpg
    python run_inference.py --cfg models/v5Lite-e.yaml --source data/images/test.jpg
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

# 프로젝트 루트를 path에 추가
FILE = Path(__file__).resolve()
ROOT = FILE.parent
sys.path.append(str(ROOT))

from models.yolo import Model
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords, check_img_size
from utils.datasets import letterbox
from utils.torch_utils import select_device, time_synchronized


# ============================================================================
# 모델 요약 출력 함수
# ============================================================================
def print_model_summary(model, verbose=False):
    """
    모델의 레이어 이름과 파라미터 수를 출력합니다.
    FPGA 구현 시 각 레이어의 연산량을 파악하는데 유용합니다.
    
    Args:
        model: PyTorch 모델
        verbose: True면 상세 정보 출력
    """
    print("\n" + "=" * 70)
    print("MODEL SUMMARY")
    print("=" * 70)
    
    total_params = 0
    trainable_params = 0
    
    # 레이어별 정보 수집
    layer_info = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # leaf modules only
            params = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            if params > 0:
                layer_info.append({
                    'name': name,
                    'type': module.__class__.__name__,
                    'params': params,
                    'trainable': trainable
                })
                total_params += params
                trainable_params += trainable
    
    # 출력 형식
    print(f"{'Layer Name':<40} {'Type':<20} {'Params':>12}")
    print("-" * 70)
    
    if verbose:
        for info in layer_info:
            print(f"{info['name']:<40} {info['type']:<20} {info['params']:>12,}")
    else:
        # 상위 20개 레이어만 출력
        for info in layer_info[:20]:
            print(f"{info['name']:<40} {info['type']:<20} {info['params']:>12,}")
        if len(layer_info) > 20:
            print(f"... and {len(layer_info) - 20} more layers")
    
    print("-" * 70)
    print(f"Total Parameters:     {total_params:>12,}")
    print(f"Trainable Parameters: {trainable_params:>12,}")
    print(f"Model Size (MB):      {total_params * 4 / 1024 / 1024:>12.2f}")
    print("=" * 70 + "\n")
    
    return total_params, trainable_params


# ============================================================================
# 이미지 전처리 함수
# ============================================================================
def preprocess_image(img_path, img_size=320, stride=32):
    """
    입력 이미지를 모델 입력 형식으로 변환합니다.
    
    FPGA 구현 시 이 전처리 과정도 고려해야 합니다:
    - letterbox padding
    - BGR to RGB 변환
    - HWC to CHW 변환
    - 0-255 to 0-1 정규화
    
    Args:
        img_path: 이미지 경로
        img_size: 모델 입력 크기
        stride: 모델 stride (보통 32)
    
    Returns:
        img: 전처리된 텐서 (1, 3, H, W)
        img0: 원본 이미지 (시각화용)
        ratio, pad: letterbox 정보 (후처리용)
    """
    # 이미지 로드
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    
    # Letterbox resize (aspect ratio 유지)
    img = letterbox(img0, img_size, stride=stride, auto=False)[0]
    
    # 색상 변환 및 차원 변경
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
    img = np.ascontiguousarray(img)
    
    # 텐서 변환 및 정규화
    img = torch.from_numpy(img).float()
    img /= 255.0  # 0-255 to 0-1
    
    if img.ndimension() == 3:
        img = img.unsqueeze(0)  # batch dimension 추가
    
    return img, img0


# ============================================================================
# 후처리 함수
# ============================================================================
def postprocess(pred, img, img0, conf_thres=0.25, iou_thres=0.45, classes=None):
    """
    모델 출력을 검출 결과로 변환합니다.
    
    FPGA에서 NMS를 구현할지, CPU에서 처리할지 결정해야 합니다.
    NMS는 연산량이 많고 동적이므로 보통 CPU에서 처리합니다.
    
    Args:
        pred: 모델 출력
        img: 전처리된 이미지
        img0: 원본 이미지
        conf_thres: confidence threshold
        iou_thres: NMS IoU threshold
        classes: 필터링할 클래스 (None이면 전체)
    
    Returns:
        detections: [x1, y1, x2, y2, conf, cls] 형태의 검출 결과
    """
    # Non-Maximum Suppression 적용
    pred = non_max_suppression(pred, conf_thres, iou_thres, classes=classes)
    
    detections = []
    for det in pred:
        if len(det):
            # 좌표를 원본 이미지 크기로 변환
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
            detections.append(det.cpu().numpy())
    
    return detections


# ============================================================================
# 시각화 함수
# ============================================================================
def visualize(img0, detections, names, save_path=None):
    """
    검출 결과를 이미지에 시각화합니다.
    
    Args:
        img0: 원본 이미지
        detections: 검출 결과 리스트
        names: 클래스 이름 리스트
        save_path: 저장 경로 (None이면 저장 안함)
    """
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0)
    ]
    
    img = img0.copy()
    
    for det in detections:
        for *xyxy, conf, cls in det:
            x1, y1, x2, y2 = map(int, xyxy)
            cls = int(cls)
            color = colors[cls % len(colors)]
            
            # 바운딩 박스 그리기
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # 라벨 그리기
            label = f"{names[cls]} {conf:.2f}"
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(img, (x1, y1 - t_size[1] - 4), (x1 + t_size[0], y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    if save_path:
        cv2.imwrite(save_path, img)
        print(f"Result saved to {save_path}")
    
    return img


# ============================================================================
# 메인 추론 함수
# ============================================================================
def run_inference(
    weights=None,
    cfg=None,
    source='data/images/test.jpg',
    img_size=320,
    conf_thres=0.25,
    iou_thres=0.45,
    device='',
    save_result=True,
    print_summary=True
):
    """
    YOLOv5-Lite 추론을 실행합니다.
    
    Args:
        weights: 가중치 파일 경로 (.pt)
        cfg: 모델 설정 파일 경로 (.yaml) - weights가 없을 때 사용
        source: 입력 이미지 경로
        img_size: 입력 이미지 크기
        conf_thres: confidence threshold
        iou_thres: NMS IoU threshold
        device: 'cpu' 또는 '0', '0,1' 등
        save_result: 결과 이미지 저장 여부
        print_summary: 모델 요약 출력 여부
    """
    # 디바이스 설정
    device = select_device(device)
    print(f"Using device: {device}")
    
    # -------------------------------------------------------------------------
    # 1. 모델 로드
    # -------------------------------------------------------------------------
    print("\n[1/4] Loading model...")
    
    if weights and Path(weights).exists():
        # 학습된 가중치에서 모델 로드
        model = attempt_load(weights, map_location=device)
        print(f"Loaded weights from {weights}")
    elif cfg:
        # YAML 설정에서 모델 생성 (랜덤 가중치)
        model = Model(cfg).to(device)
        print(f"Created model from {cfg} (random weights)")
        print("WARNING: Using random weights. Download pretrained weights for actual inference.")
    else:
        raise ValueError("Either --weights or --cfg must be provided")
    
    model.eval()
    
    # stride 확인
    stride = int(model.stride.max())
    img_size = check_img_size(img_size, s=stride)
    
    # 클래스 이름
    names = model.names if hasattr(model, 'names') else [str(i) for i in range(80)]
    
    # 모델 요약 출력
    if print_summary:
        print_model_summary(model, verbose=False)
    
    # -------------------------------------------------------------------------
    # 2. 이미지 전처리
    # -------------------------------------------------------------------------
    print("[2/4] Preprocessing image...")
    
    if not Path(source).exists():
        # 테스트용 더미 이미지 생성
        print(f"Image not found: {source}")
        print("Creating dummy test image...")
        dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        Path(source).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(source, dummy_img)
    
    img, img0 = preprocess_image(source, img_size, stride)
    img = img.to(device)
    
    print(f"Input shape: {img.shape}")
    
    # -------------------------------------------------------------------------
    # 3. 추론
    # -------------------------------------------------------------------------
    print("[3/4] Running inference...")
    
    # Warmup
    if device.type != 'cpu':
        model(torch.zeros(1, 3, img_size, img_size).to(device))
    
    # 추론 시간 측정
    t1 = time_synchronized()
    with torch.no_grad():
        pred = model(img)
    t2 = time_synchronized()
    
    inference_time = (t2 - t1) * 1000
    print(f"Inference time: {inference_time:.1f}ms")
    
    # -------------------------------------------------------------------------
    # 4. 후처리 및 시각화
    # -------------------------------------------------------------------------
    print("[4/4] Postprocessing...")
    
    # pred[0]은 inference 출력, pred[1]은 training 출력
    if isinstance(pred, tuple):
        pred = pred[0]
    
    detections = postprocess(pred, img, img0, conf_thres, iou_thres)
    
    # 검출 결과 출력
    n_detections = sum(len(d) for d in detections)
    print(f"Detected {n_detections} objects")
    
    for det in detections:
        for *xyxy, conf, cls in det:
            print(f"  - {names[int(cls)]}: {conf:.2f} at {xyxy}")
    
    # 결과 시각화 및 저장
    if save_result:
        save_path = str(Path(source).stem) + '_result.jpg'
        visualize(img0, detections, names, save_path)
    
    print("\nInference complete!")
    return pred, detections


# ============================================================================
# CLI 인터페이스
# ============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLOv5-Lite Inference')
    parser.add_argument('--weights', type=str, default=None, help='weights path (.pt)')
    parser.add_argument('--cfg', type=str, default='models/v5Lite-e.yaml', help='model config (.yaml)')
    parser.add_argument('--source', type=str, default='data/images/test.jpg', help='input image path')
    parser.add_argument('--img-size', type=int, default=320, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--device', default='', help='cuda device (0, 0,1,2,3) or cpu')
    parser.add_argument('--no-save', action='store_true', help='do not save results')
    parser.add_argument('--no-summary', action='store_true', help='do not print model summary')
    
    opt = parser.parse_args()
    
    run_inference(
        weights=opt.weights,
        cfg=opt.cfg,
        source=opt.source,
        img_size=opt.img_size,
        conf_thres=opt.conf_thres,
        iou_thres=opt.iou_thres,
        device=opt.device,
        save_result=not opt.no_save,
        print_summary=not opt.no_summary
    )
