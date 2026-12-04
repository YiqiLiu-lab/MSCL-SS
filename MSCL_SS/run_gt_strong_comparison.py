"""Click Run: GT strong-baseline training, evaluation, and visual report.

Run with the project's work/venv interpreter. Completed fits are reused after
protocol verification. This entry does not change existing dataset presets.
"""
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__':
    home=Path(__file__).resolve().parent
    subprocess.run([sys.executable,str(home/'gt_strong_baselines.py')],check=True)
    subprocess.run([sys.executable,str(home/'report_gt_strong_baselines.py')],check=True)
    print('Report:',home/'results/gt_strong_baselines_20261012/report.html')
