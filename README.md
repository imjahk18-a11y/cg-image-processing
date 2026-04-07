# Computer Graphics — Image Processing Assignments

이미지 처리 기초 알고리즘을 Python(OpenCV)으로 구현한 과제 모음입니다.

## 과제 목록

| 과제 | 파일 | 내용 |
|------|------|------|
| Assignment 1 | `assignment1_histogram.py` | 히스토그램 기반 이미지 향상 (HE, AHE, CLAHE) |
| Assignment 2 | `assignment2_arithmetic.py` | 이미지 산술 연산 (덧셈, 뺄셈, 곱셈, 나눗셈) |
| Assignment 3 | `assignment3_logical.py` | 이미지 논리 연산 (AND, OR, NOT) |
| Assignment 4 | `assignment4_morphological.py` | 형태학적 연산 (팽창, 침식, 열기, 닫기) |

## 상세 내용

### Assignment 1: Histogram-based Image Enhancement
- **HE (Histogram Equalization)**: 전역 히스토그램 평탄화
- **AHE (Adaptive HE)**: 클립 제한 없는 타일 단위 적응형 히스토그램 평탄화
- **CLAHE (Contrast Limited AHE)**: 클립 제한(clipLimit=3.0)이 있는 CLAHE
- 품질 지표: SSIM, PSNR, MSE

### Assignment 2: Arithmetic Operations
- 덧셈 (Addition) / 뺄셈 (Subtraction): 원본 + 좌우 반전 이미지 연산
- 곱셈 (Multiplication): 스케일 1.5배 (밝기 증가)
- 나눗셈 (Division): 스케일 0.5배 (밝기 감소)

### Assignment 3: Logical (Bitwise) Operations
- **AND**: 원형 마스크로 중앙 영역 추출
- **OR**: 마스크 영역 강조
- **NOT**: 네거티브 이미지 생성

### Assignment 4: Morphological Operations
- **Dilation (팽창)**: 밝은 영역 확대, 구멍 메움
- **Erosion (침식)**: 잡음 제거, 객체 축소
- **Opening**: Erosion → Dilation (밝은 잡음 제거)
- **Closing**: Dilation → Erosion (어두운 구멍 메움)
- 구조 요소: Rect, Ellipse, Cross (5×5)

## 사용 방법

### 요구 사항
```bash
pip install opencv-python numpy matplotlib scikit-image
```

### 실행
```bash
# 실행 전 각 파일의 IMG_PATH, SAVE_DIR 경로를 본인 환경에 맞게 수정하세요.
python assignment1_histogram.py
python assignment2_arithmetic.py
python assignment3_logical.py
python assignment4_morphological.py
```

### 경로 설정
각 파일 상단의 변수를 수정하세요:
```python
IMG_PATH = r'경로\img_sample.jpg'  # 입력 이미지 경로
SAVE_DIR = r'경로'                 # 결과 이미지 저장 경로
```

## 출력 파일

| 과제 | 생성 파일 |
|------|----------|
| Assignment 1 | `result_he.png`, `result_ahe.png`, `result_clahe.png`, `result_histogram_comparison.png` |
| Assignment 2 | `result_arithmetic.png`, `result_arithmetic_hist.png` |
| Assignment 3 | `result_logical.png`, `result_logical_hist.png` |
| Assignment 4 | `result_morphology.png`, `result_morphology_diff.png`, `result_morphology_kernels.png` |

## 기술 스택
- Python 3.x
- OpenCV (`cv2`)
- NumPy
- Matplotlib
- scikit-image
