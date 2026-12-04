"""Click Run: resume GT experiments, verify results, and open the report."""
from pathlib import Path
import subprocess
import sys
import webbrowser

if __name__ == '__main__':
    home=Path(__file__).resolve().parent
    for script in ['gt_final_suite.py','report_gt_final_suite.py']:
        subprocess.run([sys.executable,str(home/script)],cwd=home.parent,check=True)
    report=home/'results/gt_final_suite_20261014/report.html'
    print('Report:',report)
    webbrowser.open(report.as_uri())
