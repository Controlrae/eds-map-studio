"""python -m semeds            → 데스크톱 앱 (PySide6)
python -m semeds run ...     → 명령줄 batch
python -m semeds inspect ... → 입력 파일 조사
"""
import sys

if len(sys.argv) > 1 and sys.argv[1] in ("run", "inspect", "-h", "--help"):
    from .cli import main
    sys.exit(main())
from .ui.main_window import run_app

sys.exit(run_app(sys.argv))
