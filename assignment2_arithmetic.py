"""
Assignment 2: Arithmetic Operations on Images
- Addition
- Subtraction
- Multiplication
- Division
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

    # 두 번째 피연산자 이미지: 원본을 좌우 반전한 이미지 사용
    flipped_img = cv2.flip(gray_img, 1)

    # ==========================================================
    # 산술 연산 (Arithmetic Operations)
    # cv2.add / subtract / multiply / divide: 결과를 [0,255] 자동 클리핑
    # scalar 방식도 추가 예시로 포함
    # ==========================================================

    # 1) Addition: 두 이미지를 픽셀 단위로 더함 (포화 연산, 최대 255)
    add_img = cv2.add(gray_img, flipped_img)

    # 2) Subtraction: 두 이미지를 픽셀 단위로 빼기 (포화 연산, 최소 0)
    sub_img = cv2.subtract(gray_img, flipped_img)

    # 3) Multiplication: 픽셀 값에 스케일 팩터를 곱함 (결과를 [0,255]로 클리핑)
    #    cv2.multiply(src1, src2, scale) 사용 — 스케일 1.5배
    mul_img = cv2.multiply(gray_img, np.ones_like(gray_img), scale=1.5)
    mul_img = np.clip(mul_img, 0, 255).astype(np.uint8)

    # 4) Division: 픽셀 값을 스케일 팩터로 나눔 (어두워짐)
    #    cv2.divide(src1, src2, scale) 사용 — 스케일 0.5배
    div_img = cv2.divide(gray_img, np.ones_like(gray_img), scale=0.5)
    div_img = np.clip(div_img, 0, 255).astype(np.uint8)

    # ==========================================================
    # 시각화
    # ==========================================================
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle('Assignment 2: Arithmetic Operations on Images', fontsize=15, fontweight='bold')

    # 윗줄: 이미지
    arith_imgs   = [gray_img,  flipped_img,    add_img,           sub_img]
    arith_titles = ['Original', 'Flipped\n(Operand B)', 'Addition\n(A + B)', 'Subtraction\n(A - B)']

    for i, (img, title) in enumerate(zip(arith_imgs, arith_titles)):
        axes[0][i].imshow(img, cmap='gray', vmin=0, vmax=255)
        axes[0][i].set_title(title, fontsize=11, fontweight='bold')
        axes[0][i].axis('off')

    # 아랫줄: 이미지 + 설명
    arith_imgs2   = [gray_img,  mul_img,               div_img,              flipped_img]
    arith_titles2 = ['Original', 'Multiplication\n(A × 1.5)', 'Division\n(A × 0.5)', 'Flipped\n(Reference)']

    for i, (img, title) in enumerate(zip(arith_imgs2, arith_titles2)):
        axes[1][i].imshow(img, cmap='gray', vmin=0, vmax=255)
        axes[1][i].set_title(title, fontsize=11, fontweight='bold')
        axes[1][i].axis('off')

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_arithmetic.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [Arithmetic] 완료 - result_arithmetic.png 저장")

    # ==========================================================
    # 각 연산별 히스토그램 비교
    # ==========================================================
    fig_hist, axes_h = plt.subplots(2, 3, figsize=(16, 9))
    fig_hist.suptitle('Assignment 2: Arithmetic Operations — Histogram Comparison', fontsize=14, fontweight='bold')

    hist_data = [
        (gray_img,  'Original',              'steelblue'),
        (add_img,   'Addition (A + B)',       'lightcoral'),
        (sub_img,   'Subtraction (A - B)',    'cornflowerblue'),
        (mul_img,   'Multiplication (A×1.5)', 'mediumseagreen'),
        (div_img,   'Division (A×0.5)',       'mediumpurple'),
    ]

    for idx, (img, title, color) in enumerate(hist_data):
        r, c = divmod(idx, 3)
        axes_h[r][c].hist(img.ravel(), bins=256, range=[0, 256], color=color, alpha=0.85)
        axes_h[r][c].set_title(title, fontsize=11, fontweight='bold')
        axes_h[r][c].set_xlabel('Pixel Value')
        axes_h[r][c].set_ylabel('Frequency')
        axes_h[r][c].set_xlim([0, 256])
        axes_h[r][c].grid(alpha=0.3)

    # 마지막 빈 셀 숨기기
    axes_h[1][2].axis('off')

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_arithmetic_hist.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [Arithmetic Histogram] 완료 - result_arithmetic_hist.png 저장")

    # ==========================================================
    # 최종 요약 출력
    # ==========================================================
    print("\n" + "="*50)
    print("[DONE] Assignment 2 완료 요약")
    print("="*50)
    print("  연산 (Operand A = Original, Operand B = Flipped)")
    print(f"  Addition      → 픽셀 범위: [{add_img.min()}, {add_img.max()}]")
    print(f"  Subtraction   → 픽셀 범위: [{sub_img.min()}, {sub_img.max()}]")
    print(f"  Multiplication→ 픽셀 범위: [{mul_img.min()}, {mul_img.max()}]  (×1.5)")
    print(f"  Division      → 픽셀 범위: [{div_img.min()}, {div_img.max()}]  (×0.5)")
    print("="*50)
    print("  저장 파일:")
    print("    result_arithmetic.png")
    print("    result_arithmetic_hist.png")
    print("="*50)
