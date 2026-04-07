"""
Assignment 1: Histogram-based Image Enhancement
- Histogram Equalization (HE)
- Adaptive Histogram Equalization (AHE)
- Contrast Limited Adaptive Histogram Equalization (CLAHE)
- Evaluation Metrics: SSIM, PSNR, MSE
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

# ============================================================
# 이미지 경로 설정
# ============================================================
IMG_PATH = r'C:\Users\user\Desktop\26_1st_Sem\CG\img_sample.jpg'
SAVE_DIR = r'C:\Users\user\Desktop\26_1st_Sem\CG'

# ============================================================
# 유틸리티 함수
# ============================================================
def calculate_mse(imageA, imageB):
    """두 이미지 사이의 MSE(Mean Squared Error) 계산. 값이 작을수록 유사."""
    if imageA.shape != imageB.shape:
        imageB = cv2.resize(imageB, (imageA.shape[1], imageA.shape[0]))
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
    return err

def calculate_psnr(imageA, imageB):
    """두 이미지 사이의 PSNR(Peak Signal-to-Noise Ratio) 계산. 값이 클수록 유사."""
    mse_val = calculate_mse(imageA, imageB)
    if mse_val == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse_val))

def calculate_ssim(imageA, imageB):
    """두 이미지 사이의 SSIM(Structural Similarity Index) 계산. 1에 가까울수록 유사."""
    if imageA.shape != imageB.shape:
        imageB = cv2.resize(imageB, (imageA.shape[1], imageA.shape[0]))
    return ssim(imageA, imageB, data_range=255)

def show_histogram(ax, image, title, color='steelblue'):
    """히스토그램을 주어진 Axes에 그림."""
    ax.hist(image.ravel(), bins=256, range=[0, 256], color=color, alpha=0.85)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Pixel Value')
    ax.set_ylabel('Frequency')
    ax.set_xlim([0, 256])
    ax.grid(alpha=0.3)

def print_metrics(name, mse_val, psnr_val, ssim_val):
    """지표를 콘솔에 출력."""
    print(f"\n[{name}] 품질 지표 (Original vs {name})")
    print(f"   i)   SSIM : {ssim_val:.4f}  (1에 가까울수록 유사)")
    print(f"   ii)  PSNR : {psnr_val:.2f} dB  (클수록 품질 좋음)")
    print(f"   iii) MSE  : {mse_val:.2f}      (0에 가까울수록 유사)")

def add_metrics_text(fig, mse_val, psnr_val, ssim_val, x=0.72, y=-0.02):
    """그래프 하단에 지표 텍스트 추가."""
    metrics_text = (f"i)   SSIM:  {ssim_val:.4f}\n"
                    f"ii)  PSNR: {psnr_val:.2f} dB\n"
                    f"iii) MSE:  {mse_val:.2f}")
    fig.text(x, y, metrics_text, ha='center', va='top',
             fontsize=11, family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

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
    # STEP 1: HE (Histogram Equalization)
    # Original → HE output → HE Histogram → SSIM, PSNR, MSE
    # ==========================================================
    he_img = cv2.equalizeHist(gray_img)

    mse_he   = calculate_mse(gray_img, he_img)
    psnr_he  = calculate_psnr(gray_img, he_img)
    ssim_he  = calculate_ssim(gray_img, he_img)
    print_metrics("HE", mse_he, psnr_he, ssim_he)

    fig_he, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig_he.suptitle('Step 1: Histogram Equalization (HE)', fontsize=14, fontweight='bold')

    axes[0].imshow(gray_img, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(he_img, cmap='gray')
    axes[1].set_title('HE Output')
    axes[1].axis('off')

    show_histogram(axes[2], he_img, 'HE Histogram', color='lightcoral')
    add_metrics_text(fig_he, mse_he, psnr_he, ssim_he, x=0.5, y=-0.02)

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_he.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [HE] 완료 - result_he.png 저장")

    # ==========================================================
    # STEP 2: AHE (Adaptive Histogram Equalization)
    # Original → AHE output → AHE Histogram → SSIM, PSNR, MSE
    # OpenCV에서 AHE는 CLAHE에서 clipLimit을 매우 높게 설정하여 구현
    # ==========================================================
    clahe_ahe = cv2.createCLAHE(clipLimit=256.0, tileGridSize=(8, 8))
    ahe_img   = clahe_ahe.apply(gray_img)

    mse_ahe   = calculate_mse(gray_img, ahe_img)
    psnr_ahe  = calculate_psnr(gray_img, ahe_img)
    ssim_ahe  = calculate_ssim(gray_img, ahe_img)
    print_metrics("AHE", mse_ahe, psnr_ahe, ssim_ahe)

    fig_ahe, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig_ahe.suptitle('Step 2: Adaptive Histogram Equalization (AHE)', fontsize=14, fontweight='bold')

    axes[0].imshow(gray_img, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(ahe_img, cmap='gray')
    axes[1].set_title('AHE Output')
    axes[1].axis('off')

    show_histogram(axes[2], ahe_img, 'AHE Histogram', color='cornflowerblue')
    add_metrics_text(fig_ahe, mse_ahe, psnr_ahe, ssim_ahe, x=0.5, y=-0.02)

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_ahe.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [AHE] 완료 - result_ahe.png 저장")

    # ==========================================================
    # STEP 3: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Original → CLAHE output → CLAHE Histogram → SSIM, PSNR, MSE
    # ==========================================================
    clahe     = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray_img)

    mse_clahe   = calculate_mse(gray_img, clahe_img)
    psnr_clahe  = calculate_psnr(gray_img, clahe_img)
    ssim_clahe  = calculate_ssim(gray_img, clahe_img)
    print_metrics("CLAHE", mse_clahe, psnr_clahe, ssim_clahe)

    fig_clahe, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig_clahe.suptitle('Step 3: CLAHE (clipLimit=3.0, tileGridSize=8×8)', fontsize=14, fontweight='bold')

    axes[0].imshow(gray_img, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(clahe_img, cmap='gray')
    axes[1].set_title('CLAHE Output')
    axes[1].axis('off')

    show_histogram(axes[2], clahe_img, 'CLAHE Histogram', color='mediumseagreen')
    add_metrics_text(fig_clahe, mse_clahe, psnr_clahe, ssim_clahe, x=0.5, y=-0.02)

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_clahe.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [CLAHE] 완료 - result_clahe.png 저장")

    # ==========================================================
    # 최종 비교 요약 (3기법 나란히)
    # ==========================================================
    fig_cmp, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig_cmp.suptitle('Assignment 1: Histogram-based Enhancement Comparison', fontsize=14, fontweight='bold')

    # 윗줄: 이미지
    imgs   = [gray_img, he_img, ahe_img, clahe_img]
    titles = ['Original', 'HE', 'AHE', 'CLAHE']
    colors = ['gray', 'lightcoral', 'cornflowerblue', 'mediumseagreen']

    for i, (img, title) in enumerate(zip(imgs, titles)):
        axes[0][i].imshow(img, cmap='gray')
        axes[0][i].set_title(title, fontsize=12, fontweight='bold')
        axes[0][i].axis('off')

    # 아랫줄: 히스토그램
    for i, (img, title, color) in enumerate(zip(imgs, titles, colors)):
        axes[1][i].hist(img.ravel(), bins=256, range=[0, 256], color=color, alpha=0.85)
        axes[1][i].set_title(f'{title} Histogram', fontsize=10)
        axes[1][i].set_xlabel('Pixel Value')
        axes[1][i].set_ylabel('Frequency')
        axes[1][i].set_xlim([0, 256])
        axes[1][i].grid(alpha=0.3)

    # 지표 텍스트 (HE, AHE, CLAHE)
    summary = (
        f"HE    → SSIM: {ssim_he:.4f}  |  PSNR: {psnr_he:.2f} dB  |  MSE: {mse_he:.2f}\n"
        f"AHE   → SSIM: {ssim_ahe:.4f}  |  PSNR: {psnr_ahe:.2f} dB  |  MSE: {mse_ahe:.2f}\n"
        f"CLAHE → SSIM: {ssim_clahe:.4f}  |  PSNR: {psnr_clahe:.2f} dB  |  MSE: {mse_clahe:.2f}"
    )
    fig_cmp.text(0.5, -0.01, summary, ha='center', va='top',
                 fontsize=11, family='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85))

    plt.tight_layout()
    plt.savefig(rf'{SAVE_DIR}\result_histogram_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("[OK] [비교] 완료 - result_histogram_comparison.png 저장")

    # ==========================================================
    # 최종 요약 출력
    # ==========================================================
    print("\n" + "="*55)
    print("[DONE] Assignment 1 완료 요약")
    print("="*55)
    print(f"  HE    → SSIM: {ssim_he:.4f} | PSNR: {psnr_he:.2f} dB | MSE: {mse_he:.2f}")
    print(f"  AHE   → SSIM: {ssim_ahe:.4f} | PSNR: {psnr_ahe:.2f} dB | MSE: {mse_ahe:.2f}")
    print(f"  CLAHE → SSIM: {ssim_clahe:.4f} | PSNR: {psnr_clahe:.2f} dB | MSE: {mse_clahe:.2f}")
    print("="*55)
    print("  저장 파일:")
    print("    result_he.png")
    print("    result_ahe.png")
    print("    result_clahe.png")
    print("    result_histogram_comparison.png")
    print("="*55)
