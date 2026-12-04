"""Launch local ECG work without Python startup hooks and with networking denied."""
import sys,os,json,runpy,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
assert sys.flags.isolated and sys.flags.no_site,'Invoke Python with -I -S'
sys.path.insert(0,str(ROOT/'work'))
from model6_offline_guard import install
audit=install(ROOT/'outputs/model6_record_swap_5min/offline_audits')
for key in ['APPLICATIONINSIGHTS_CONNECTION_STRING','APPINSIGHTS_INSTRUMENTATIONKEY']:
    os.environ.pop(key,None)
for key in ['APPLICATIONINSIGHTS_STATSBEAT_DISABLED','APPLICATIONINSIGHTS_NO_DIAGNOSTIC_CHANNEL','AZURE_TRACING_DISABLED','DISABLE_TELEMETRY']:
    os.environ[key]='true'
# Add only package directories; never execute .pth,sitecustomize,usercustomize.
venv=ROOT/'work/model6_tf_env';base=Path(sys.base_prefix)
sys.path.extend([str(venv/'Lib/site-packages'),str(base/'Lib/site-packages')])
handles=[]
if hasattr(os,'add_dll_directory'):
    for p in [base/'Library/bin',base/'DLLs']:
        if p.exists():handles.append(os.add_dll_directory(str(p)))
def check():
    denied=[]
    for family in [socket.AF_INET,socket.AF_INET6]:
        try:socket.socket(family,socket.SOCK_STREAM)
        except PermissionError:denied.append(str(family))
        else:raise AssertionError('Internet socket was not denied')
    try:socket.getaddrinfo('example.invalid',443)
    except PermissionError:denied.append('DNS')
    else:raise AssertionError('DNS was not denied')
    return denied
blocked=check()
if sys.argv[1:] == ['--check']:
    import tensorflow as tf
    result={'isolated':True,'site_disabled':True,'startup_hooks_loaded':[k for k in ['sitecustomize','usercustomize'] if k in sys.modules],
      'blocked':blocked,'tensorflow':tf.__version__,'tiny_matmul':tf.matmul([[2.]],[[3.]]).numpy().tolist(),'audit':str(audit)}
    target=ROOT/'outputs/model6_record_swap_5min/isolated_environment_check.json';target.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
else:
    target=Path(sys.argv[1]).resolve();assert target.parent==ROOT/'work'
    sys.argv=sys.argv[1:];runpy.run_path(str(target),run_name='__main__')
