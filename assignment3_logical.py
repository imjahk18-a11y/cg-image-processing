"""
Assignment 3: Logical Operations on Images
- AND
- OR
- NOT
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 이미지 경로 설정
# ============================================================
IMG_PATH = r'C:\Users\user\Desktop\26_1st_Sem\CG\img_sample.jpg'
SAVE_DIR = r'C:\Users\user\Desktop\26_1st_Sem\CG'

# ============================================================
# 이미지 로드 및 그레이스케일 변환
# ============================================================
original_img = cv2.imread(IMG_PATH)

if original_img is None:
    print("[ERROR] 이미지를 찾을 수 없습니다. 경로를 확인해주세요:", IMG_PATH)
else:
    gray_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    print("[OK] 이미지 로드 완료:", gray_img.shape)

    h, w = gray_img.shape

    # ==========================================================
    # 마스크(Mask) 생성 — 중앙 원형 마스크
    # 논리 연산에서 마스크 역할을 하는 두 번째 이미지로 활용
    # ==========================================================
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    radius = min(h, w) // 3
    cv2.circle(mask, center, radius, 255, -1)   # 원 내부: 255(흰색)

    # ==========================================================
    # 논리 연산 (Logical / Bitwise Operations)
    # cv2.bitwise_* 함수는 픽셀 단위 비트 연산 수행
    # ==========================================================

    # 1) AND: 두 이미지의 공통(겹치는) 밝은 영역만 유지
    #    → 마스크 영역(원 내부)에 해당하는 원본 픽셀만 표시
    and_img = cv2.bitwise_and(gray_img, mask)

    # 2) OR: 두 이미지 중 하나라도 밝은 픽셀이면 밝게
    #    → 마스크 영역은 255, 그 외는 원본 픽셀 값
    or_img = cv2.bitwise_or(gray_img, mask)

    # 3) NOT: 비트 반전 — 밝은 영역↔어두운 영역 전환 (네거티브 이미지)
    not_img = cv2.bitwise_not(gray_img)

    # ==========================================================
    # 시각화 — 전체 결과 한눈에
    # ==========================================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('Assignment 3: Logical (Bitwise) Operations on Images', fontsize=15, fontweight='bold')

    items = [
        (gray_img, 'Original (A)', 'gray'),
        (mask,     'Mask (Circle B)', 'gray'),
        (and_img,  'AND  (A & B)\n원 내부 영역 추출', 'gray'),
        (or_img,   'OR   (A | B)\n마스크 영역 강조', 'gray'),
        (not_img,  'NOT  (~A)\n색 반전 (네거티브)', 'gray'),
    ]

    for idx, (img, title, cmap) in enumerate(items):
        r, c = divmod(idx, 3)
        axes[r][c].imshow(img, cmap=cmap, vmin=0, vmax=255)
        axes[r][c].set_title(title, fontsize=11, fontweight='bold')
        axes[r][c].axis('off')

    # 마지막 빈 셀: 연산 설명 텍스트
    desc = (
        "Logical Operations Summary\n\n"
        "AND  (A & B)\n"
        "  → 두 비트가 모두 1일 때만 1\n"
        "  → 마스크로 영역 추출에 활용\n\n"
        "OR   (A | B)\n"
        "  → 두 비트 중 하나라도 1이면 1\n"
        "  → 두 영역 합산에 활용\n\n"
        "NOT  (~A)\n"
        "  → 모든 비트를 반전\n"
        "  → 네거티브 이미지 생성"
    )
    axes[1][2].text(0.05, 0.95, desc, transform=axes[1][2].transAxes,
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1][2].axis('off')

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_logical.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [Logical] 완료 - result_logical.png 저장")

    # ==========================================================
    # 히스토그램 비교
    # ==========================================================
    fig_hist, axes_h = plt.subplots(1, 4, figsize=(18, 4))
    fig_hist.suptitle('Assignment 3: Logical Operations — Histogram Comparison', fontsize=14, fontweight='bold')

    hist_data = [
        (gray_img, 'Original',   'steelblue'),
        (and_img,  'AND Result', 'lightcoral'),
        (or_img,   'OR Result',  'cornflowerblue'),
        (not_img,  'NOT Result', 'mediumseagreen'),
    ]

    for i, (img, title, color) in enumerate(hist_data):
        axes_h[i].hist(img.ravel(), bins=256, range=[0, 256], color=color, alpha=0.85)
        axes_h[i].set_title(title, fontsize=11, fontweight='bold')
        axes_h[i].set_xlabel('Pixel Value')
        axes_h[i].set_ylabel('Frequency')
        axes_h[i].set_xlim([0, 256])
        axes_h[i].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_logical_hist.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [Logical Histogram] 완료 - result_logical_hist.png 저장")

    # ==========================================================
    # 최종 요약 출력
    # ==========================================================
    print("\n" + "="*50)
    print("[DONE] Assignment 3 완료 요약")
    print("="*50)
    print(f"  마스크  : 중앙 원형 (반지름 {radius}px)")
    print(f"  AND     → 픽셀 범위: [{and_img.min()}, {and_img.max()}]")
    print(f"  OR      → 픽셀 범위: [{or_img.min()}, {or_img.max()}]")
    print(f"  NOT     → 픽셀 범위: [{not_img.min()}, {not_img.max()}]")
    print("="*50)
    print("  저장 파일:")
    print("    result_logical.png")
    print("    result_logical_hist.png")
    print("="*50)
