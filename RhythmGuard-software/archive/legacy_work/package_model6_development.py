"""Save development evidence separately from the original Step 9 checkpoint."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'outputs/model6_development_diagnostics'
dest=ROOT/'outputs/model6_development_checkpoint'
dest.mkdir(exist_ok=True)
for pattern in ['*.json','*.md','*.png','*.npz','*.log']:
    for p in source.glob(pattern):shutil.copyfile(p,dest/p.name)
for p in (source/'runs').glob('*/training_summary.json'):
    target=dest/'runs'/p.parent.name
    shutil.copytree(p.parent,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp'))
shutil.copytree(source/'change_checks',dest/'change_checks',dirs_exist_ok=True)
(dest/'work').mkdir(exist_ok=True)
for p in (ROOT/'work').glob('*.py'):shutil.copyfile(p,dest/'work'/p.name)
shutil.copyfile(ROOT/'outputs/model6_review_log.md',dest/'model6_review_log.md')
(dest/'protocol').mkdir(exist_ok=True)
for name in ['paper_record_splits.json','model6_reproduction_settings.json']:
    shutil.copyfile(ROOT/'outputs/model6_steps1_3'/name,dest/'protocol'/name)
(dest/'original_baseline').mkdir(exist_ok=True)
for name in ['run_config.json','training_summary.json']:
    shutil.copyfile(ROOT/'outputs/model6_step9/run_seed1070'/name,dest/'original_baseline'/name)
shutil.copyfile(ROOT/'outputs/model6_second_audit/audit_results.json',dest/'original_baseline/second_audit.json')
manifest=[]
for p in sorted(dest.rglob('*')):
    if p.is_file() and p.name!='checkpoint_sha256.json':
        manifest.append({'file':p.relative_to(dest).as_posix(),'bytes':p.stat().st_size,
                         'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(dest/'checkpoint_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=ROOT/'outputs/model6_development_diagnostics.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(dest.rglob('*')):
        if p.is_file():z.write(p,arcname='model6_development_checkpoint/'+p.relative_to(dest).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'files':len(manifest)+1},indent=2))
