# Third-party libraries

These libraries are installed from PyPI by `requirements.txt`; none of their code is included in this repository.
"Version tested" is the version in the environment where the test suite was run (Python 3.13.5, Windows 11).
"License as declared" was read from the package metadata of that version.

| Library | Version tested | License as declared | Used for |
|---|---|---|---|
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | arrays |
| scipy | 1.18.1 | BSD License (classifier) | filters, nearest neighbours, statistical tests |
| scikit-image | 0.26.0 | BSD License (classifier) | Otsu thresholds, connected domains, morphology |
| pandas | 3.1.1 | BSD-3-Clause | tables |
| matplotlib | 3.11.2 | Python Software Foundation License (classifier) | static figures, previews |
| plotly | 7.1.0 | MIT | interactive 3D views |
| PyYAML | 6.0.3 | MIT | configuration |
| pillow | 13.0.0 | MIT-CMU | images |
| tifffile | 2026.11.12 | BSD-3-Clause | TIFF maps |
| PySide6 | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | desktop interface |
| pywin32 | 312 | PSF | COM connection to Origin |
| streamlit | 1.67.0 | Apache-2.0 | older browser interface (`app.py`) |
| pytest | 9.2.0 | MIT | tests |

PySide6 is offered under a choice of licenses, one of which is the LGPL. It is imported as a separately installed
package and is not modified or bundled here. Anyone who distributes a packaged build has to meet the terms of the
option they choose.

Origin (OriginLab) is separate commercial software. It is not included and is needed only for the `.opju` export.
