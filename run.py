# General dataset-switchable runner. Edit MSCL_SS/run.py to choose dataset/settings.
# For the newest water mechanism suite use resume_water.py instead.
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parent/'MSCL_SS/run.py'),run_name='__main__')
