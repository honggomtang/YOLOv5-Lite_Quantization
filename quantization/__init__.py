"""
YOLOv5-Lite Quantization Module
===============================
FPGA 배포를 위한 양자화 도구

지원하는 양자화 방식:
- W4A8: Weight 4-bit, Activation 8-bit (FPGA 최적화)
- W8A8: Weight 8-bit, Activation 8-bit (기본)
- PTQ: Post-Training Quantization
- QAT: Quantization-Aware Training
"""

from .quantize import (
    quantize_model,
    calibrate_model,
    QuantConfig,
)

__all__ = [
    'quantize_model',
    'calibrate_model', 
    'QuantConfig',
]
