"""분석 결과 → Origin worker job (dict). GUI 와 CLI 가 함께 쓴다."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .preset import merged
from .spec import build_graphs, build_matrices

PROJECT_NAME = "SEM_EDS_graphs.opju"


def make_job(results: list, out_dir, preset: Optional[dict] = None, kinds: Optional[list] = None,
             overlay: bool = False, matrix_samples: Optional[list] = None, matrix_elements: Optional[list] = None,
             matrix_plots: Optional[list] = None, level: float = 0.36788) -> dict:
    """matrix_samples: 3D/contour 로 보낼 샘플 이름 목록 (None = 보내지 않음, [] 도 보내지 않음)."""
    p = merged(preset)
    graphs = build_graphs(results, p, kinds, overlay, level)
    chosen = [r for r in results if matrix_samples and str(r.name) in {str(s) for s in matrix_samples}]
    matrices = build_matrices(chosen, matrix_elements) if chosen else []
    return {"out_dir": str(Path(out_dir)), "project_name": PROJECT_NAME, "per_graph_projects": False, "preset": p,
            "graphs": [g.to_dict() for g in graphs], "matrices": [m.to_dict() for m in matrices],
            "matrix_plots": list(matrix_plots or ["3d", "contour"])}


def job_timeout(job: dict) -> float:
    return 120.0 + 40.0 * len(job.get("graphs", [])) + 60.0 * len(job.get("matrices", []))
