"""Execute the registered comparison once; interrupted runs retain their receipts."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import shutil

from cicids2017_comparison import RF_SEAL, final, fit, folder, rank, reserve
from cicids2017_preparation import CONFIG, CONFIG_SHA, protocol, require
from experiment import verify
from experiment_tracking import file_sha256, environment_metadata
from run_cicids2017 import disk_bytes,tree_rss
from utils import load_json,save_json


def execute(base):
    cfg,_=protocol()
    study=base/"comparison"
    root=base.parents[2]
    require(root.stat().st_dev!=Path(__file__).stat().st_dev and
            shutil.disk_usage(root).free>=16*1024**3,"SSD preflight")
    require(file_sha256(base/"rf42/complete.json")==RF_SEAL,"Unbound RF")
    verify(base/"rf42")
    control=load_json(base/"rf42/validation.json")
    require(control["preparation_sha256"]==file_sha256(base/"preparation/complete.json"),"Preparation binding")
    receipts=[load_json(base/(phase+"-resources.json")) for phase in ("prepare","control")]
    require(all(r["status"]=="complete" for r in receipts),"S8.3 incomplete")
    prior=sum(r["seconds"] for r in receipts)
    start=time.monotonic()
    study.mkdir()
    shutil.copy2(CONFIG,study/"protocol.json")
    for filename in ("cicids2017_comparison.py","run_cicids2017_comparison.py"):
        shutil.copy2(Path(__file__).with_name(filename),study/filename)
    save_json(environment_metadata(),study/"environment.json")

    def job(operation,*args):
        path=study/(operation+"".join(map(str,args))+"-receipt.json")
        reserve(path,dict(status="reserved",operation=operation,args=args))
        env=dict(os.environ,TMPDIR=str(study),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        begin=time.monotonic()
        peak=size=0
        p=subprocess.Popen([sys.executable,__file__,operation,*map(str,args)],env=env,start_new_session=True)
        record=dict(operation=operation,args=args,status="failed")
        try:
            while p.poll() is None:
                peak=max(peak,tree_rss(p.pid))
                size=max(size,disk_bytes(base))
                require(peak<=5*1024**3 and size<=12*1024**3 and
                        prior+time.monotonic()-start<=16*3600 and
                        (operation!="fit" or time.monotonic()-begin<=90*60),"Registered resource cap")
                time.sleep(.5)
            require(p.returncode==0,"Worker failure; slot spent")
            record["status"]="complete"
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
            record.update(seconds=time.monotonic()-begin,peak_rss_bytes=peak,peak_file_bytes=size)
            save_json(record,path)
            print(record,flush=True)
    for name in ("hgb","if"):
        job("fit",name,42)
    primary={name:load_json(folder(base,name,42)/"validation.json") for name in ("rf","hgb","if")}
    winner=max(primary.items(),key=rank)[0]
    reserve(study/"selection.json",dict(winner=winner,primary=primary))
    for seed in cfg["jobs"]["winner_repeat_seeds"]:
        job("fit",winner,seed)
    runs=[]
    for seed in cfg["jobs"]["final_seeds"]:
        r=folder(base,winner,seed)
        runs.append(dict(seed=seed,seal=file_sha256(r/"complete.json"),threshold=load_json(r/"validation.json")["threshold"]))
    reserve(study/"freeze.json",dict(winner=winner,runs=runs,protocol=CONFIG_SHA,
            preparation=control["preparation_sha256"],environment=file_sha256(study/"environment.json")))
    job("final")


if __name__=="__main__":
    base=Path(os.environ["ARGUS_DATA_ROOT"]).resolve()/"cicids2017/processed/s8-v1"
    if len(sys.argv)==1:
        execute(base)
    elif sys.argv[1]=="fit":
        # Worker requires an exclusive supervisor reservation.
        name,seed=sys.argv[2],int(sys.argv[3])
        require(load_json(base/"comparison"/f"fit{name}{seed}-receipt.json")["status"]=="reserved","Missing reservation")
        fit(base,name,seed)
    elif sys.argv[1]=="final":
        require(load_json(base/"comparison/final-receipt.json")["status"]=="reserved","Missing final reservation")
        final(base)
