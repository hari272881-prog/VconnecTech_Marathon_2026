"""Reuse fixed DS1 bases; independently fine-tune each DS2 record on first ten minutes."""
import argparse,shutil
import model6_five_minute_transfer as core

ORIGINAL=core.ROOT/'outputs/model6_five_minute_transfer'
core.OUT=core.ROOT/'outputs/model6_ten_minute_transfer'
core.ADAPT_SECONDS=600
core.SELECTION_TRAIN_SECONDS=480

def reuse(task):
    source=ORIGINAL/task/'base';target=core.OUT/task/'base'
    assert (core.OUT/task/'plan.json').exists()
    checksum=core.digest(source/'DS1_full.keras')
    assert checksum==core.read(source/'completed.json')['sha256']
    if target.exists() and any(target.iterdir()):raise ValueError('Existing base evidence is preserved.')
    shutil.copytree(source,target,dirs_exist_ok=True)
    assert core.digest(target/'DS1_full.keras')==checksum
    core.write(target/'reuse.json',{'original_file':str(source/'DS1_full.keras'),'sha256':checksum,
      'identical_base_for_5_and_10_minutes':True,'DS1_retrained_for_10min':False,
      'copied_training_plan_describes_original_DS1_fit':True})
    plan=core.read(core.OUT/task/'plan.json')
    plan.update(base_reuse='byte-identical DS1 base from five-minute study; no DS1 retraining or reselection',
       duration_comparison='5min and 10min evaluated on identical post10min targets; earlier 5min full-tail scores retained separately',
       increased_budget='same epoch cap, batch size and LR; more adaptation examples can increase optimizer updates')
    core.write(core.OUT/task/'plan.json',plan)
    print(task,'reused fixed full-DS1 base',checksum,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','reuse-base','adapt']);p.add_argument('--task',required=True,choices=['ternary','binary']);p.add_argument('--records',nargs='+',type=int)
    a=p.parse_args()
    if a.stage=='prepare':core.prepare(a.task)
    elif a.stage=='reuse-base':reuse(a.task)
    else:
        records=a.records or core.read(core.ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2']
        core.adapt(a.task,records)
