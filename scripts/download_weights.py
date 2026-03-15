#!/usr/bin/env python3
"""
v5lite-e.pt 가중치 파일 다운로드
================================
프로젝트 루트에서 실행: python scripts/download_weights.py
"""

import os
import sys
from pathlib import Path

# 프로젝트 루트
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
TARGET = WEIGHTS_DIR / "v5lite-e.pt"
MIN_SIZE = 1_000_000  # 1MB 이상


def main():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    if TARGET.exists() and TARGET.stat().st_size >= MIN_SIZE:
        print(f"✓ 이미 존재함: {TARGET} ({TARGET.stat().st_size / 1024 / 1024:.1f} MB)")
        return 0

    print("v5lite-e.pt 다운로드 시도...")
    print()

    # 1) GitHub Releases (ppogg/YOLOv5-Lite)
    try:
        import torch
        url = "https://github.com/ppogg/YOLOv5-Lite/releases/download/v1.4/v5lite-e.pt"
        print(f"1) GitHub: {url}")
        torch.hub.download_url_to_file(url, TARGET)
        if TARGET.exists() and TARGET.stat().st_size >= MIN_SIZE:
            print(f"   ✓ 다운로드 완료: {TARGET.stat().st_size / 1024 / 1024:.1f} MB")
            return 0
        TARGET.unlink(missing_ok=True)
    except Exception as e:
        print(f"   실패: {e}")
        TARGET.unlink(missing_ok=True)

    # 2) 수동 다운로드 안내
    print()
    print("자동 다운로드에 실패했습니다. 아래 중 한 가지 방법으로 받아서 넣어주세요.")
    print()
    print("  [방법 1] Google Drive (브라우저에서 받기)")
    print("    https://drive.google.com/uc?id=1bEqwwgSFd5f7ThGRz9ZxvKrS_oHYbLLk")
    print(f"    받은 파일을 다음 위치에 저장: {TARGET}")
    print()
    print("  [방법 2] YOLOv5-Lite 저장소")
    print("    https://github.com/ppogg/YOLOv5-Lite")
    print("    README 또는 Releases에서 v5lite-e.pt 링크 확인 후 다운로드")
    print()
    print(f"  저장 경로: {TARGET}")
    print()
    return 1


if __name__ == "__main__":
    sys.exit(main())
