"""
YOLOv5-Lite ONNX 내보내기 스크립트
=================================
FPGA 배포를 위한 ONNX 모델 생성

사용법:
    python export_onnx.py --weights weights/v5lite-e.pt --img-size 320
    python export_onnx.py --cfg models/v5Lite-e.yaml --img-size 320 --output model.onnx

FPGA 툴체인 (Vivado HLS, Vitis AI 등)은 ONNX 모델을 입력으로 받습니다.
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

FILE = Path(__file__).resolve()
ROOT = FILE.parent
sys.path.append(str(ROOT))

from models.yolo import Model
from models.experimental import attempt_load
from utils.general import check_img_size, set_logging
from utils.torch_utils import select_device
from utils.activations import Hardswish, SiLU


# ============================================================================
# ONNX 호환성을 위한 활성화 함수 교체
# ============================================================================
def replace_activations(model):
    """
    일부 활성화 함수를 ONNX 호환 버전으로 교체합니다.
    
    FPGA 구현 시 주의사항:
    - SiLU (Swish): x * sigmoid(x) - 연산량 많음
    - Hardswish: 근사 버전으로 더 효율적
    - ReLU: 가장 FPGA 친화적
    
    W4A8 양자화 시 활성화 함수 선택이 정확도에 영향을 줍니다.
    """
    for k, m in model.named_modules():
        m._non_persistent_buffers_set = set()
        if isinstance(m, nn.Hardswish):
            m = Hardswish()
        elif isinstance(m, nn.SiLU):
            m = SiLU()
    return model


# ============================================================================
# ONNX 내보내기 함수
# ============================================================================
def export_onnx(
    model,
    img,
    output_path,
    opset_version=12,
    dynamic=False,
    simplify=True,
    verbose=False
):
    """
    PyTorch 모델을 ONNX 형식으로 내보냅니다.
    
    Args:
        model: PyTorch 모델
        img: 더미 입력 텐서
        output_path: 출력 ONNX 파일 경로
        opset_version: ONNX opset 버전 (기본값 12)
        dynamic: 동적 배치/입력 크기 지원 여부
        simplify: onnx-simplifier 적용 여부
        verbose: 상세 출력 여부
    
    FPGA 배포 시 고려사항:
    - opset_version: 툴체인 호환성 확인 필요
    - dynamic=False: 고정 크기가 FPGA에 더 효율적
    - simplify=True: 불필요한 연산 제거로 최적화
    """
    print(f"\nExporting to ONNX (opset {opset_version})...")
    
    try:
        import onnx
        
        # 동적 축 설정
        if dynamic:
            dynamic_axes = {
                'images': {0: 'batch', 2: 'height', 3: 'width'},
                'output': {0: 'batch'}
            }
        else:
            dynamic_axes = None
        
        # ONNX 내보내기
        torch.onnx.export(
            model,
            img,
            output_path,
            verbose=verbose,
            opset_version=opset_version,
            input_names=['images'],
            output_names=['output'],
            dynamic_axes=dynamic_axes
        )
        
        # ONNX 모델 검증
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        
        print(f"ONNX model saved to: {output_path}")
        print(f"ONNX model size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB")
        
        # onnx-simplifier로 최적화
        if simplify:
            try:
                import onnxsim
                
                print("Simplifying ONNX model...")
                onnx_model, check = onnxsim.simplify(onnx_model)
                
                if check:
                    onnx.save(onnx_model, output_path)
                    print(f"Simplified model saved")
                    print(f"Simplified size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB")
                else:
                    print("Simplification failed, keeping original model")
                    
            except ImportError:
                print("onnx-simplifier not installed. Run: pip install onnx-simplifier")
            except Exception as e:
                print(f"Simplification error: {e}")
        
        # 모델 정보 출력
        print_onnx_info(onnx_model)
        
        return True
        
    except ImportError:
        print("ONNX not installed. Run: pip install onnx")
        return False
    except Exception as e:
        print(f"ONNX export failed: {e}")
        return False


# ============================================================================
# ONNX 모델 정보 출력
# ============================================================================
def print_onnx_info(onnx_model):
    """
    ONNX 모델의 입출력 정보를 출력합니다.
    FPGA 구현 시 데이터 형식과 크기를 확인하는데 유용합니다.
    """
    print("\n" + "=" * 50)
    print("ONNX MODEL INFO")
    print("=" * 50)
    
    # 입력 정보
    print("\nInputs:")
    for input in onnx_model.graph.input:
        name = input.name
        shape = [dim.dim_value for dim in input.type.tensor_type.shape.dim]
        dtype = input.type.tensor_type.elem_type
        print(f"  {name}: shape={shape}, dtype={dtype}")
    
    # 출력 정보
    print("\nOutputs:")
    for output in onnx_model.graph.output:
        name = output.name
        shape = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
        dtype = output.type.tensor_type.elem_type
        print(f"  {name}: shape={shape}, dtype={dtype}")
    
    # 연산자 통계
    op_counts = {}
    for node in onnx_model.graph.node:
        op_type = node.op_type
        op_counts[op_type] = op_counts.get(op_type, 0) + 1
    
    print("\nOperator Statistics:")
    for op, count in sorted(op_counts.items(), key=lambda x: -x[1]):
        print(f"  {op}: {count}")
    
    print("=" * 50)


# ============================================================================
# TorchScript 내보내기 (선택사항)
# ============================================================================
def export_torchscript(model, img, output_path):
    """
    TorchScript 형식으로 내보냅니다.
    일부 FPGA 툴체인에서 지원할 수 있습니다.
    """
    print(f"\nExporting to TorchScript...")
    
    try:
        ts = torch.jit.trace(model, img)
        ts.save(output_path)
        print(f"TorchScript model saved to: {output_path}")
        return True
    except Exception as e:
        print(f"TorchScript export failed: {e}")
        return False


# ============================================================================
# 메인 함수
# ============================================================================
def main(opt):
    set_logging()
    t = time.time()
    
    # 디바이스 설정 (내보내기는 CPU에서 수행)
    device = select_device(opt.device)
    
    # -------------------------------------------------------------------------
    # 1. 모델 로드
    # -------------------------------------------------------------------------
    print("\n[1/3] Loading model...")
    
    if opt.weights and Path(opt.weights).exists():
        model = attempt_load(opt.weights, map_location=device)
        print(f"Loaded weights from {opt.weights}")
    elif opt.cfg:
        model = Model(opt.cfg).to(device)
        print(f"Created model from {opt.cfg} (random weights)")
    else:
        raise ValueError("Either --weights or --cfg must be provided")
    
    # stride 확인 및 이미지 크기 조정
    gs = int(max(model.stride))
    opt.img_size = [check_img_size(x, gs) for x in opt.img_size]
    
    # 모델 정보 출력
    print(f"Model stride: {gs}")
    print(f"Input size: {opt.img_size}")
    
    # -------------------------------------------------------------------------
    # 2. 모델 준비
    # -------------------------------------------------------------------------
    print("\n[2/3] Preparing model for export...")
    
    # 활성화 함수 교체
    model = replace_activations(model)
    
    # Detect 레이어 설정
    for m in model.modules():
        if hasattr(m, 'export'):
            m.export = True  # grid 포함하지 않음 (후처리는 별도)
    
    model.eval()
    
    # 더미 입력 생성
    img = torch.zeros(opt.batch_size, 3, *opt.img_size).to(device)
    
    # 모델 테스트
    print("Running test inference...")
    with torch.no_grad():
        y = model(img)
    
    if isinstance(y, tuple):
        print(f"Output shapes: {[x.shape for x in y]}")
    else:
        print(f"Output shape: {y.shape}")
    
    # -------------------------------------------------------------------------
    # 3. ONNX 내보내기
    # -------------------------------------------------------------------------
    print("\n[3/3] Exporting model...")
    
    # 출력 파일명 결정
    if opt.output:
        output_path = opt.output
    elif opt.weights:
        output_path = opt.weights.replace('.pt', '.onnx')
    else:
        output_path = 'yolov5_lite.onnx'
    
    # ONNX 내보내기
    success = export_onnx(
        model,
        img,
        output_path,
        opset_version=opt.opset,
        dynamic=opt.dynamic,
        simplify=opt.simplify,
        verbose=opt.verbose
    )
    
    # TorchScript 내보내기 (옵션)
    if opt.torchscript:
        ts_path = output_path.replace('.onnx', '.torchscript')
        export_torchscript(model, img, ts_path)
    
    # 완료
    elapsed = time.time() - t
    print(f"\nExport complete ({elapsed:.2f}s)")
    
    if success:
        print("\nNext steps for FPGA deployment:")
        print("1. Verify ONNX model with Netron: https://netron.app/")
        print("2. Run quantization (see quantization/ folder)")
        print("3. Convert to FPGA-specific format (Vitis AI, HLS, etc.)")


# ============================================================================
# CLI 인터페이스
# ============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLOv5-Lite ONNX Export')
    parser.add_argument('--weights', type=str, default=None, help='weights path (.pt)')
    parser.add_argument('--cfg', type=str, default='models/v5Lite-e.yaml', help='model config (.yaml)')
    parser.add_argument('--output', type=str, default=None, help='output ONNX path')
    parser.add_argument('--img-size', nargs='+', type=int, default=[320, 320], help='image size [height, width]')
    parser.add_argument('--batch-size', type=int, default=1, help='batch size')
    parser.add_argument('--opset', type=int, default=12, help='ONNX opset version')
    parser.add_argument('--dynamic', action='store_true', help='dynamic batch size')
    parser.add_argument('--simplify', action='store_true', default=True, help='simplify ONNX model')
    parser.add_argument('--no-simplify', dest='simplify', action='store_false', help='do not simplify')
    parser.add_argument('--torchscript', action='store_true', help='also export TorchScript')
    parser.add_argument('--device', default='cpu', help='cuda device or cpu')
    parser.add_argument('--verbose', action='store_true', help='verbose output')
    
    opt = parser.parse_args()
    opt.img_size *= 2 if len(opt.img_size) == 1 else 1
    
    print("Export Configuration:")
    print(f"  Weights: {opt.weights}")
    print(f"  Config: {opt.cfg}")
    print(f"  Image size: {opt.img_size}")
    print(f"  Batch size: {opt.batch_size}")
    print(f"  ONNX opset: {opt.opset}")
    print(f"  Dynamic: {opt.dynamic}")
    print(f"  Simplify: {opt.simplify}")
    
    main(opt)
