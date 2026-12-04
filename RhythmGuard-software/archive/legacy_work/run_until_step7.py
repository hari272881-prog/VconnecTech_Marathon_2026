"""Run the processing pipeline through Step 7, with no model construction or training."""
from pathlib import Path
import argparse
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--normalization',choices=['minmax','none','zscore'],default='minmax')
    p.add_argument('--plots',action='store_true')
    a=p.parse_args();source=a.dataset.resolve();out=a.output.resolve()
    if source==out or source in out.parents:raise ValueError('Output must be outside source dataset')
    if out.exists() and any(out.iterdir()):raise ValueError('Choose a new empty output directory; prior checkpoints are preserved.')
    out.mkdir(parents=True,exist_ok=True)
    code=Path(__file__).resolve().parent/'src'
    s13=out/'steps1_3';s45=out/'steps4_5';s67=out/'steps6_7'
    def run(name,*args):
        command=[sys.executable,str(code/name),*map(str,args)]
        print('Running:',subprocess.list2cmdline(command),flush=True)
        subprocess.run(command,check=True)
    run('model6_audit.py','--dataset',source,'--output',s13,'--full-signals')
    run('model6_prepare_steps4_5.py','--stage','selftest','--output',s45)
    run('model6_prepare_steps4_5.py','--stage','4','--source',source,'--prior',s13,'--output',s45)
    run('model6_prepare_steps4_5.py','--stage','5','--prior',s13,'--output',s45)
    run('model6_prepare_steps6_7.py','--stage','selftest','--output',s67)
    run('model6_prepare_steps6_7.py','--stage','6','--prior',s45,'--output',s67,'--normalization',a.normalization)
    run('model6_prepare_steps6_7.py','--stage','7','--output',s67)
    if a.plots:
        run('model6_prepare_steps4_5.py','--stage','plots','--source',source,'--output',s45)
        run('model6_prepare_steps6_7.py','--stage','plots','--output',s67)
    print('Completed through Step 7. Step 8 has not started.')

if __name__=='__main__':main()
