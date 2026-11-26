"""Run a single registered S8.3 operation on the configured data SSD."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def disk_bytes(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def tree_rss(pid):
    listing = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True)
    processes = [tuple(map(int,line.split())) for line in listing.splitlines()]
    pending = {pid}
    kib = 0
    while pending:
        kib += sum(rss for p,_,rss in processes if p in pending)
        pending = {p for p,parent,_ in processes if parent in pending}
    return kib*1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare","control","replay"))
    args = parser.parse_args()
    root = Path(os.environ["ARGUS_DATA_ROOT"]).resolve()
    if not root.is_dir() or root.stat().st_dev == Path(__file__).stat().st_dev:
        raise ValueError("Mount the data SSD and set ARGUS_DATA_ROOT")
    scenario = root/"cicids2017"
    base = scenario/"processed"/"s8-v1"
    cfg = json.loads((Path(__file__).resolve().parents[1]/"configs/cicids2017_s8_protocol_v1.json").read_text())
    limits = cfg["limits"]
    if args.operation == "prepare":
        if shutil.disk_usage(root).free < limits["min_free_ssd_gib_at_start"]*1024**3:
            raise ValueError("Insufficient SSD space")
        base.mkdir(parents=True)
    if not base.is_dir():
        raise ValueError("Missing preparation")
    op = args.operation
    previous = []
    for phase in ("prepare","control","replay"):
        if phase == op:
            break
        previous.append(json.loads((base/(phase+"-resources.json")).read_text()))
    if any(x["status"] != "complete" for x in previous):
        raise ValueError("Prior registered phase incomplete")
    if op == "replay":
        # Replay is read-only and may be repeated after publication.
        import cicids2017_control
        cicids2017_control.replay(base)
        return
    start = time.monotonic()
    receipt = base/(op+"-resources.json")
    with receipt.open("x") as out:
        json.dump({"status":"reserved","operation":op},out)
        out.flush()
        os.fsync(out.fileno())
    env = dict(os.environ, TMPDIR=str(base), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    process = None
    peak = disk_peak = 0
    record = {"status":"interrupted","operation":op}
    try:
        process = subprocess.Popen([sys.executable, __file__, "_worker", op, str(base)],
                                   env=env, start_new_session=True)
        while process.poll() is None:
            peak = max(peak, tree_rss(process.pid))
            disk_peak = max(disk_peak, disk_bytes(base))
            elapsed = time.monotonic()-start
            if (peak > limits["peak_worker_rss_gib"]*1024**3 or disk_peak > limits["additional_disk_budget_gib"]*1024**3
                or elapsed + sum(x["seconds"] for x in previous) > limits["total_active_wall_hours"]*3600
                or (op == "control" and elapsed > limits["fit_and_validation_wall_minutes_per_job"]*60)):
                raise RuntimeError("Registered resource limit reached")
            time.sleep(0.5)
        if process.returncode:
            raise RuntimeError(f"{op} worker exited {process.returncode}")
        record["status"] = "complete"
    except BaseException as error:
        record.update(status="failed", reason=str(error))
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        record.update(seconds=time.monotonic()-start, peak_sampled_tree_rss_bytes=peak,
                      peak_sampled_disk_bytes=max(disk_peak,disk_bytes(base)))
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2))
        temp.replace(receipt)
        print(record, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        from cicids2017_preparation import prepare
        from audit_cicids2017 import MIRROR_REV
        base = Path(sys.argv[3])
        if sys.argv[2] == "prepare":
            archive = base.parents[1]/"raw"/("bencorn-"+MIRROR_REV)/"MachineLearningCSV.zip"
            prepare(archive, base/"preparation")
        elif sys.argv[2] == "control":
            from cicids2017_control import train
            train(base)
        else:
            raise ValueError("Unknown worker")
    else:
        main()
