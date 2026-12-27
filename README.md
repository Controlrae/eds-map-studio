# EDS Map Studio

Desktop app that turns SEM-EDS element maps into numbers: how uniform each element is, at what length scale it clusters, how large the agglomerates are, and which elements sit together.

[한국어 README](README.ko.md)

![Carbon map of a synthetic sample shown as an intensity surface](docs/images/map_3d.png)

*All screenshots use the synthetic demo set in `examples/`. The user interface is in Korean.*

## The problem

Saying that one EDS map of a battery electrode "looks more agglomerated" than another is hard to repeat and easy to overread. Report images are display-scaled, smoothing changes the numbers, and one map per sample says nothing about variation within a sample.

This tool computes a fixed set of spatial metrics from the maps, shows how much each one depends on the preprocessing, and marks every sentence of its output as a measured value, an inference, or a hypothesis that the map cannot confirm.

## Features

- **Input:** element TIFF/CSV files with an electron image (Level A), or AZtec report `.docx` files and exported pictures (Level B, treated as semi-quantitative). For Level B, the pixel size is worked out from the scale bar and its typed-in length.
- **Uniformity against scale:** CV of quadrat means for several quadrat sizes, next to the value expected for spatially random pixels, and a mixing index.
- **Autocorrelation:** Moran's I and the correlation length from the radially averaged autocorrelation.
- **Agglomerates:** number, equivalent diameter, spacing and area fraction of connected domains above a threshold.
- **Co-localization:** Pearson r and Manders coefficients with pixel-shuffle and block-shuffle controls.
- **Partitioning:** element signal in large-particle, small-particle and inter-particle regions, from a segmentation of the electron image.
- **3D views:** intensity surface, element colour over the electron image, and stacked layers. Each view states that z is signal intensity, not height.
- **Group comparison:** Welch t-test or Kruskal-Wallis with Holm correction, run only when each group has at least three maps.
- **Export:** HTML report, tidy CSV, 600 dpi figures, interactive 3D HTML, and an editable Origin project (`.opju`).

| | |
|---|---|
| ![Segmentation tab](docs/images/segmentation.png) | ![Metrics and interpretation tab](docs/images/metrics.png) |
| Segmentation of the synthetic electron image. It is approximate: smooth carbon domains are also labelled "large" here. | Metrics, their dependence on preprocessing, and labelled statements. |
| ![Sample comparison tab](docs/images/compare.png) | ![Export tab](docs/images/export.png) |
| Six synthetic samples in two groups. | Preview of a graph before it is sent to Origin. |

## Quick start

Windows, Python 3.11 or later. Origin is needed only for the `.opju` export.

1. Double-click `run.bat`. The first run creates `.venv` and installs the requirements.
2. Choose 파일 → 설정 불러오기… (File → Load settings) and open `examples/demo_config.yaml`.
3. Click 폴더 추가… (Add folder) and select `examples/synthetic`.
4. Click ▶ 분석 실행 (Run analysis), then go through tabs ② to ⑤.

From the command line:

```
.venv\Scripts\python -m semeds inspect examples/synthetic --config examples/demo_config.yaml
.venv\Scripts\python -m semeds run examples/synthetic --config examples/demo_config.yaml --out results
```

The demo set has three samples with many small carbon/fluorine discs (2.5 µm across) and three with a few large ones (7.5 µm across). On these files the program reports median carbon domain diameters of 2.9 to 3.0 µm and 7.6 µm. `examples/make_demo_data.py` regenerates the files.

An older Streamlit interface is kept in `app.py` (`python -m streamlit run app.py`).

## How it works

```mermaid
flowchart LR
    A[TIFF/CSV maps<br>or AZtec report] --> B[io]
    B --> C[preprocess<br>smoothing, registration]
    B --> D[segment<br>electron image]
    C --> E[metrics]
    D --> E
    E --> F[interpret<br>labelled statements]
    E --> G[PySide6 window]
    F --> G
    F --> H[report<br>HTML, CSV, figures]
    E --> I[origin/spec]
    I --> J[origin/worker<br>separate process]
    J --> K[.opju]
```

The analysis code in `semeds/` does not depend on the interface. The desktop window, the command line and the Streamlit page all call the same functions.

## Design decisions

- **Two input levels.** Values from exported data files and values read from a picture mean different things. An 8-bit colour TIFF counts as a picture despite its extension, and Level B results carry a warning that they are display intensities, not counts.
- **Preprocessing is part of the result.** Metrics are computed for no smoothing, Gaussian smoothing and binning, and shown side by side. The report also gives the correlation length that smoothing alone would produce from pure noise.
- **A stricter control for co-localization.** Shuffling single pixels destroys the spatial structure and makes chance overlap of smooth maps look significant. The block shuffle keeps local structure, and a test shows the difference on independent synthetic maps.
- **No test without replicates.** With fewer than three maps per group, no p-value is reported. Regions within one map are not counted as replicates.
- **Origin only draws.** Calculations stay in Python. Origin runs in a separate worker process with a timeout and cancel, and always as a new instance, so an open Origin window is not touched. The values written to worksheets and matrices are read back and compared; a mismatch fails the job. The saved project is then reopened and its plots are counted.

## Testing

```
.venv\Scripts\python -m pytest tests
```

Result on Windows 11 with Python 3.13.5: 36 passed.

The metrics are tested on synthetic maps with known answers (uniform, random, gradient, clustered discs, filtered noise). Other tests cover both input levels, registration, segmentation, the full report, the graph definitions sent to Origin, and an off-screen run of the real window. No test starts Origin.

According to the development notes, the export uses only Origin commands that were run and confirmed on Origin 2020 (9.7.0.185). Other versions have not been checked.

## Limitations

- A top-view map is two-dimensional. The 3D views show intensity, not depth.
- The Level A reader has been tested on synthetic TIFF/CSV files only, not on real AZtec raw exports.
- Missing values in a Level A file are read as zero.
- Element names in Level B reports are not read from the image. They come from the file names or from the map order set by the user.
- Segmentation is texture-based and approximate. A smooth void or binder film can be labelled as a large particle, so the overlay has to be checked by eye.
- Moran's I, domain counts and correlation length depend strongly on preprocessing. Compare only samples processed the same way.
- Holm correction covers every metric that was tested, so it is strict when there are few maps per group.
- The interpretation rules assume a Ni-based cathode with a fluorinated binder and carbon. The literature notes in the report were checked at the level of bibliographic data and abstracts, not full texts.
- `run_info.json` in the results folder records the full input paths. Check it before sharing results.

## How it was built

The author, a battery researcher, set the requirements and directed the work. The code and documentation were written with Claude Code (AI-assisted development).

## License

Copyright (c) 2026 Jeong-Rae Jo. All rights reserved. Source is published for portfolio viewing; see [LICENSE](LICENSE). Third-party libraries are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
