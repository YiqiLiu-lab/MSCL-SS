import importlib.util
import os
from pathlib import Path
import subprocess
import sys

def ensure_runtime():
    if importlib.util.find_spec('torch') is not None:
        return
    candidate = Path(__file__).resolve().parent.parent / 'work/venv/Scripts/python.exe'
    if candidate.exists() and candidate.resolve() != Path(sys.executable).resolve():
        env = dict(os.environ, PYTHONUTF8='1')
        raise SystemExit(subprocess.call([str(candidate), *sys.argv], env=env))
    raise SystemExit('Missing torch. Install requirements.txt in your Python environment first.')
