"""Clean-start demo launcher for the Facial Recognition FastAPI + Frontend app."""
from pathlib import Path
import sys
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_required_artefacts(root: Path) -> None:
    required = [
        root / "configs" / "model_config.json",
        root / "configs" / "runtime_config.json",
        root / "artifacts" / "best_model.pt",
        root / "frontend" / "index.html",
    ]
    missing = [str(p.relative_to(root)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required artefacts: {', '.join(missing)}")


if __name__ == "__main__":
    check_required_artefacts(ROOT)
    print("All required artefacts verified. Starting server at http://127.0.0.1:8000 ...")
    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=False)
