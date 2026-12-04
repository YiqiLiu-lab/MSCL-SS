"""Memory-safe serial execution of the unchanged learning-rate protocol."""
from pathlib import Path
import subprocess
import sys
import gt_history_lr_search as experiment

def serial(jobs):
    for job in jobs:
        print('START serial',job,flush=True)
        with (experiment.OUT/(job.replace(':','_')+'_serial.log')).open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(Path(experiment.__file__).resolve()),'--job',job],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('DONE serial',job,flush=True)

if __name__=='__main__':
    experiment.parallel=serial
    experiment.main()
