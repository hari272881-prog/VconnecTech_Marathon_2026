"""Deny Python IPv4/IPv6 connections and DNS before importing ML packages.

This local ECG experiment has no network requirement. CPython audit hooks run
before socket connect/getaddrinfo system calls. Record blocked destinations only,
never request bodies or ECG data. No firewall or machine-wide setting is changed.
"""
import os,sys,json,socket
from pathlib import Path

def install(folder):
    for key,value in {'DO_NOT_TRACK':'1','OTEL_SDK_DISABLED':'true','WANDB_DISABLED':'true','WANDB_MODE':'disabled',
      'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','ANACONDA_ANON_USAGE':'false'}.items():os.environ[key]=value
    # This is local CPU training; no distributed service configuration is used.
    os.environ.pop('TF_CONFIG',None)
    path=Path(folder);path.mkdir(parents=True,exist_ok=True);audit=path/f'network_guard_{os.getpid()}.jsonl'
    def hook(event,args):
        denied=False;destination=None
        if event=='socket.__new__':
            if args[1] in (socket.AF_INET,socket.AF_INET6):denied=True;destination='internet socket creation'
        elif event=='socket.connect':
            sock,address=args
            if sock.family in (socket.AF_INET,socket.AF_INET6):denied=True;destination=str(address)
        elif event in ('socket.sendto','socket.sendmsg'):
            if args[0].family in (socket.AF_INET,socket.AF_INET6):denied=True;destination='internet datagram send'
        elif event=='socket.getaddrinfo':denied=True;destination=str(args[0])
        if denied:
            with audit.open('a',encoding='utf-8') as stream:stream.write(json.dumps({'event':event,'destination':destination,'blocked_before_system_call':True})+'\n')
            raise PermissionError('Offline ECG training: outbound connections and DNS are disabled.')
    sys.addaudithook(hook)
    return audit
