"""
Assignment 4: Morphological Operations
- Dilation  (팽창)
- Erosion   (침식)
- Opening   (열기: Erosion → Dilation)
- Closing   (닫기: Dilation → Erosion)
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

    # ==========================================================
    # 구조 요소(Structuring Element / Kernel) 정의
    # MORPH_RECT  : 직사각형 커널 — 전방향 균일 팽창/침식
    # MORPH_ELLIPSE: 타원형 커널 — 둥근 형태 보존
    # MORPH_CROSS  : 십자형 커널 — 수직/수평 방향 강조
    # ==========================================================
    kernel_size = (5, 5)
    kernel_rect    = cv2.getStructuringElement(cv2.MORPH_RECT,    kernel_size)
    kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    kernel_cross   = cv2.getStructuringElement(cv2.MORPH_CROSS,   kernel_size)

    # 기본 사용 커널: 직사각형
    kernel = kernel_rect

    # ==========================================================
    # 형태학적 연산 (Morphological Operations)
    # ==========================================================

    # 1) Dilation (팽창): 밝은 영역 확대, 작은 구멍/틈 메움
    dilated_img = cv2.dilate(gray_img, kernel, iterations=1)

    # 2) Erosion (침식): 어두운 영역 확대, 잡음 제거, 객체 얇아짐
    eroded_img = cv2.erode(gray_img, kernel, iterations=1)

    # 3) Opening (열기) = Erosion → Dilation
    #    → 작은 밝은 잡음(점) 제거, 객체 형태 유지
    opening_img = cv2.morphologyEx(gray_img, cv2.MORPH_OPEN, kernel)

    # 4) Closing (닫기) = Dilation → Erosion
    #    → 작은 어두운 구멍(점) 메움, 윤곽 부드럽게
    closing_img = cv2.morphologyEx(gray_img, cv2.MORPH_CLOSE, kernel)

    # ==========================================================
    # 차이 이미지 (Difference) — 원본과의 변화량 강조
    # ==========================================================
    diff_dilate  = cv2.absdiff(gray_img, dilated_img)
    diff_erode   = cv2.absdiff(gray_img, eroded_img)
    diff_opening = cv2.absdiff(gray_img, opening_img)
    diff_closing = cv2.absdiff(gray_img, closing_img)

    # ==========================================================
    # 시각화 1: 연산 결과 (2×3 그리드)
    # ==========================================================
    fig_morph, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig_morph.suptitle('Assignment 4: Morphological Operations', fontsize=15, fontweight='bold')

    morph_data = [
        (gray_img,    'Original'),
        (dilated_img, 'Dilation\n(밝은 영역 확대, kernel 5×5)'),
        (eroded_img,  'Erosion\n(어두운 영역 확대, kernel 5×5)'),
        (opening_img, 'Opening\n(Erosion → Dilation)'),
        (closing_img, 'Closing\n(Dilation → Erosion)'),
    ]

    for idx, (img, title) in enumerate(morph_data):
        r, c = divmod(idx, 3)
        axes[r][c].imshow(img, cmap='gray', vmin=0, vmax=255)
        axes[r][c].set_title(title, fontsize=10, fontweight='bold')
        axes[r][c].axis('off')

    # 마지막 셀: 커널 시각화
    im = axes[1][2].imshow(kernel, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    axes[1][2].set_title('Structuring Element\n(5×5 Rect Kernel)', fontsize=10, fontweight='bold')
    axes[1][2].set_xticks(range(kernel_size[1]))
    axes[1][2].set_yticks(range(kernel_size[0]))
    axes[1][2].tick_params(labelsize=8)
    for i in range(kernel_size[0]):
        for j in range(kernel_size[1]):
            axes[1][2].text(j, i, str(kernel[i, j]),
                            ha='center', va='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_morphology.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [Morphology] 완료 - result_morphology.png 저장")

    # ==========================================================
    # 시각화 2: 차이 이미지 (원본 대비 변화량)
    # ==========================================================
    fig_diff, axes_d = plt.subplots(1, 4, figsize=(18, 4))
    fig_diff.suptitle('Assignment 4: Morphological Operations — Difference from Original',
                       fontsize=14, fontweight='bold')

    diff_data = [
        (diff_dilate,  'Dilation Diff',  'Reds'),
        (diff_erode,   'Erosion Diff',   'Blues'),
        (diff_opening, 'Opening Diff',   'Greens'),
        (diff_closing, 'Closing Diff',   'Purples'),
    ]

    for i, (img, title, cmap) in enumerate(diff_data):
        axes_d[i].imshow(img, cmap=cmap)
        axes_d[i].set_title(title, fontsize=11, fontweight='bold')
        axes_d[i].axis('off')

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_morphology_diff.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [Morphology Diff] 완료 - result_morphology_diff.png 저장")

    # ==========================================================
    # 시각화 3: 커널 모양 비교 (Rect / Ellipse / Cross)
    # ==========================================================
    fig_kern, axes_k = plt.subplots(1, 3, figsize=(10, 3))
    fig_kern.suptitle('Structuring Element Types (5×5)', fontsize=13, fontweight='bold')

    kernel_data = [
        (kernel_rect,    'MORPH_RECT\n(직사각형)',  'Blues'),
        (kernel_ellipse, 'MORPH_ELLIPSE\n(타원형)', 'Greens'),
        (kernel_cross,   'MORPH_CROSS\n(십자형)',   'Reds'),
    ]

    for i, (k, title, cmap) in enumerate(kernel_data):
        axes_k[i].imshow(k, cmap=cmap, vmin=0, vmax=1)
        axes_k[i].set_title(title, fontsize=10, fontweight='bold')
        axes_k[i].set_xticks(range(kernel_size[1]))
        axes_k[i].set_yticks(range(kernel_size[0]))
        axes_k[i].tick_params(labelsize=7)
        for row in range(kernel_size[0]):
            for col in range(kernel_size[1]):
                axes_k[i].text(col, row, str(k[row, col]),
                                ha='center', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_morphology_kernels.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [Kernel Types] 완료 - result_morphology_kernels.png 저장")

    # ==========================================================
    # 최종 요약 출력
    # ==========================================================
    print("\n" + "="*55)
    print("[DONE] Assignment 4 완료 요약")
    print("="*55)
    print(f"  커널 : {kernel_size[0]}×{kernel_size[1]} MORPH_RECT  (직사각형)")
    print(f"  Dilation → 평균 픽셀: {dilated_img.mean():.1f}  (원본: {gray_img.mean():.1f})")
    print(f"  Erosion  → 평균 픽셀: {eroded_img.mean():.1f}")
    print(f"  Opening  → 평균 픽셀: {opening_img.mean():.1f}")
    print(f"  Closing  → 평균 픽셀: {closing_img.mean():.1f}")
    print("="*55)
    print("  저장 파일:")
    print("    result_morphology.png")
    print("    result_morphology_diff.png")
    print("    result_morphology_kernels.png")
    print("="*55)
