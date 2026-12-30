import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ml")]
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
