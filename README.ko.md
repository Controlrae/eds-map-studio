# EDS Map Studio

SEM-EDS 원소 맵을 수치로 바꾸는 데스크톱 앱입니다. 원소가 얼마나 균일한지, 어떤 길이 스케일에서 뭉치는지, agglomerate가 얼마나 큰지, 어떤 원소끼리 같은 곳에 있는지를 계산합니다.

[English README](README.md)

![합성 샘플의 C 맵을 intensity 곡면으로 표시한 화면](docs/images/map_3d.png)

*모든 화면은 `examples/`의 합성 데이터로 만들었습니다. 앱 화면은 한국어입니다.*

## 해결하려는 문제

배터리 전극의 EDS 맵을 눈으로 비교해 "이쪽이 더 뭉쳐 보인다"고 하는 판단은 재현하기 어렵고 과하게 해석하기 쉽습니다. 보고서 그림은 display 값으로 scale되어 있고, smoothing에 따라 수치가 바뀌며, 샘플당 맵 1장으로는 샘플 안의 변동을 알 수 없기 때문입니다.

이 도구는 정해진 공간 metric을 맵에서 계산하고, 각 값이 preprocessing에 얼마나 좌우되는지 함께 보여 줍니다. 출력 문장에는 계산한 값(measured), 가정이 들어간 해석(inferred), 이 맵으로는 확인할 수 없는 가능성(hypothesis)이라는 라벨을 붙입니다.

## 기능

- **입력:** 원소별 TIFF/CSV와 전자 이미지(Level A), 또는 AZtec report `.docx`와 그림 파일(Level B, semi-quantitative로 취급). Level B의 pixel size는 scale bar 길이(px)와 사용자가 입력한 값(µm)으로 계산합니다.
- **스케일별 균일도:** 여러 quadrat 크기에서 평균값의 CV를 구해, 픽셀이 공간적으로 random일 때의 기대값과 비교합니다. Mixing index도 계산합니다.
- **자기상관:** Moran's I, radial 평균 autocorrelation에서 구한 correlation length.
- **Agglomerate:** threshold 위 연결 영역의 개수, equivalent diameter, 간격, 면적분율.
- **Co-localization:** Pearson r, Manders 계수와 pixel shuffle, block shuffle 대조군.
- **Partitioning:** 전자 이미지를 큰 입자, 작은 입자, 입자 사이 영역으로 나누어 원소 신호를 비교합니다.
- **3D 보기:** intensity 곡면, 전자 이미지 위의 원소 색, 원소 층 비교. z축은 신호 intensity이며 높이가 아니라고 화면에 표시합니다.
- **그룹 비교:** 그룹마다 맵이 3개 이상일 때만 Welch t-test 또는 Kruskal-Wallis 검정과 Holm 보정을 합니다.
- **내보내기:** HTML 보고서, tidy CSV, 600 dpi 그림, interactive 3D HTML, 편집 가능한 Origin 프로젝트(`.opju`).

| | |
|---|---|
| ![Segmentation 화면](docs/images/segmentation.png) | ![수치와 해석 화면](docs/images/metrics.png) |
| 합성 전자 이미지의 segmentation. 근사적인 방법이라 여기서도 매끈한 carbon 영역이 "large"로 분류됩니다. | 수치, preprocessing에 따른 차이, 라벨이 붙은 해석 문장. |
| ![샘플 비교 화면](docs/images/compare.png) | ![내보내기 화면](docs/images/export.png) |
| 두 그룹, 합성 샘플 6개의 비교. | Origin으로 보내기 전 그래프 미리보기. |

## 실행

Windows, Python 3.11 이상. Origin은 `.opju`를 만들 때만 필요합니다.

1. `run.bat`을 더블클릭합니다. 처음 실행할 때 `.venv`를 만들고 필요한 패키지를 설치합니다.
2. 파일 → 설정 불러오기…에서 `examples/demo_config.yaml`을 엽니다.
3. 폴더 추가…에서 `examples/synthetic`을 고릅니다.
4. ▶ 분석 실행을 누르고 ②~⑤ 탭에서 결과를 봅니다.

명령줄:

```
.venv\Scripts\python -m semeds inspect examples/synthetic --config examples/demo_config.yaml
.venv\Scripts\python -m semeds run examples/synthetic --config examples/demo_config.yaml --out results
```

합성 데이터는 지름 2.5 µm인 작은 C/F 원판이 많은 샘플 3개와 7.5 µm인 큰 원판이 적은 샘플 3개입니다. 이 파일에서 앱이 구한 C domain 지름의 중앙값은 각각 2.9~3.0 µm, 7.6 µm입니다. 파일은 `examples/make_demo_data.py`로 다시 만들 수 있습니다.

이전에 쓰던 Streamlit 화면도 `app.py`에 남아 있습니다(`python -m streamlit run app.py`).

## 구조

```mermaid
flowchart LR
    A[TIFF/CSV 맵<br>또는 AZtec report] --> B[io]
    B --> C[preprocess<br>smoothing, registration]
    B --> D[segment<br>전자 이미지]
    C --> E[metrics]
    D --> E
    E --> F[interpret<br>라벨 붙은 문장]
    E --> G[PySide6 창]
    F --> G
    F --> H[report<br>HTML, CSV, 그림]
    E --> I[origin/spec]
    I --> J[origin/worker<br>별도 프로세스]
    J --> K[.opju]
```

`semeds/`의 분석 코드는 화면에 의존하지 않습니다. 데스크톱 창, 명령줄, Streamlit이 모두 같은 함수를 부릅니다.

## 설계에서 정한 것

- **입력을 두 Level로 나눕니다.** 데이터 파일의 값과 그림에서 읽은 값은 뜻이 다릅니다. 8-bit 컬러 TIFF는 확장자와 상관없이 그림으로 취급하고, Level B 결과에는 raw count가 아니라 display 값이라는 경고를 붙입니다.
- **Preprocessing도 결과의 일부로 보여 줍니다.** smoothing 없음, Gaussian, binning의 세 방법으로 계산해 나란히 표시합니다. 보고서에는 순수 noise도 smoothing만으로 갖게 되는 correlation length를 함께 적습니다.
- **Co-localization에 더 엄격한 대조군을 씁니다.** 픽셀을 하나씩 섞으면 공간 구조가 사라져, 매끈한 맵끼리 우연히 겹친 것도 유의해 보입니다. Block shuffle은 국소 구조를 유지합니다. 서로 독립인 합성 맵으로 이 차이를 확인하는 test가 있습니다.
- **반복이 없으면 검정하지 않습니다.** 그룹당 맵이 3개보다 적으면 p 값을 내지 않습니다. 맵 하나 안의 여러 영역은 반복으로 세지 않습니다.
- **Origin은 그리기만 합니다.** 계산은 Python에서 끝냅니다. Origin은 timeout과 취소가 있는 별도 worker 프로세스에서 항상 새 instance로 실행하므로, 열어 둔 Origin 창은 건드리지 않습니다. 워크시트와 matrix에 넣은 값은 다시 읽어 비교하고, 다르면 작업을 실패로 끝냅니다. 저장한 프로젝트도 다시 열어 plot 개수를 확인합니다.

## 테스트

```
.venv\Scripts\python -m pytest tests
```

Windows 11, Python 3.13.5에서 얻은 결과: 36 passed.

Metric은 정답을 아는 합성 맵(uniform, random, gradient, clustered, filtered noise)으로 확인합니다. 두 입력 Level, registration, segmentation, 전체 보고서, Origin으로 보내는 그래프 명세, 실제 창의 off-screen 실행도 test합니다. Origin을 실행하는 test는 없습니다.

개발 기록에 따르면 Origin 2020 (9.7.0.185)에서 실제로 돌려 확인한 명령만 씁니다. 다른 버전은 확인하지 않았습니다.

## 한계

- Top-view 맵은 2D입니다. 3D 보기는 깊이가 아니라 intensity를 보여 줍니다.
- Level A reader는 합성 TIFF/CSV로만 test했습니다. 실제 AZtec raw export 파일로는 아직 검증하지 않았습니다.
- Level A 파일의 누락값은 0으로 읽습니다.
- Level B 보고서의 원소 이름은 그림에서 읽지 않습니다. 파일 이름이나 사용자가 정한 맵 순서를 따릅니다.
- Segmentation은 texture 기반 근사입니다. 매끈한 void나 binder film도 큰 입자로 분류될 수 있어 overlay를 눈으로 확인해야 합니다.
- Moran's I, domain 개수, correlation length는 preprocessing에 크게 의존합니다. 같은 방법으로 처리한 샘플끼리만 비교하세요.
- Holm 보정은 검정한 모든 metric에 적용되므로 그룹당 맵 수가 적으면 엄격합니다.
- 해석 규칙은 Ni 계열 cathode, 불소계 binder, carbon을 가정합니다. 보고서의 문헌 설명은 서지와 초록 수준에서 확인한 것이며 본문 전체를 확인한 것이 아닙니다.
- 결과 폴더의 `run_info.json`에는 입력 파일의 전체 경로가 기록됩니다. 결과를 공유하기 전에 확인하세요.

## 만든 방법

배터리 연구자인 작성자가 요구사항을 정하고 작업을 지휘했습니다. 코드와 문서는 AI 코딩 도구인 Claude Code로 작성했습니다.

## 라이선스

Copyright (c) 2026 Jeong-Rae Jo. All rights reserved. 소스는 포트폴리오 열람용으로 공개합니다. [LICENSE](LICENSE)를 보세요. 사용한 라이브러리는 [THIRD_PARTY.md](THIRD_PARTY.md)에 있습니다.
