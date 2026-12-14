"""Relay the 1032 MD runs and their PTM files to H200. No raw staging on Windows."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

RUN = Path("runs/liquid_v2")
OUT = RUN/"md_upload"
DATA = RUN/"liquid"
POINTS = DATA/"dense/points.csv"
SRC = "/home/tehbek/materials_rev_20261209"
DST = "/data/materials_rev_20261209"
SECONDARY = Path("/srv/materials_rev_20261209")
BLOCK = 1024*1024
SSH = ["ssh","-o","BatchMode=yes","-o","ConnectTimeout=45","-o","ServerAliveInterval=20",
       "-o","ServerAliveCountMax=6"]
S = SSH+["work-pc"]
H = SSH+["-p","40125","root@10.0.116.16"]


def plan():
    rows=json.loads((OUT/"manifest.json").read_text())
    main=json.loads((OUT/"cases.json").read_text())[234:]
    raw=list(dict.fromkeys(Path(x["path"].removeprefix("../../")) for x in main+rows))
    assert len(main)==172 and len(rows)==976 and len(raw)==1032
    assert all(p.parts[0]=="datasets" and p.parts[1] in ("liquid_8192_010ps","liquid_dense_010ps",
               "liquid_v2_010ps") and len(p.parts)==4 and p.parts[2] in ("Al","Ni") and
               p.suffix==".npz" and ".." not in p.parts for p in raw)
    labels=[DATA/"dense/manifest.json"]
    for row in rows:
        number=int(row["parent"])
        for ext in (".json",".npz"):
            labels.append(DATA/"dense"/(str(number)+ext))
            if row["reuse"] and row["n"]==8192:
                labels.append(DATA/"large"/(Path(row["path"]).stem+ext))
    assert len(set(labels))==2049
    return raw+labels+[POINTS]


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(BLOCK),b""):h.update(part)
    return h.hexdigest()


def ready(p):
    if p.parent==DATA/"dense" and p.stem.isdigit() or p.parent==DATA/"large":
        return p.with_suffix(".json").is_file() and p.with_suffix(".npz").is_file()
    return p.is_file()


def inventory(source):
    paths=plan()
    info={}
    for i,p in enumerate(paths):
        if not ready(p):continue
        if not source and not (OUT/f"ok/{i}").is_file():continue
        info[i]=p.stat().st_size
    complete=source and "COMPLETE 976" in (RUN/"logs/dense.log").read_text()
    print(json.dumps([info,complete]))


def send(indices):
    paths=plan()
    out=sys.stdout.buffer
    for i in indices:
        p=paths[i]
        h=hashlib.sha256()
        with p.open("rb") as f:
            out.write(f"{i} {os.fstat(f.fileno()).st_size}\n".encode())
            for part in iter(lambda:f.read(BLOCK),b""):
                h.update(part)
                out.write(part)
        out.write(h.digest())
    out.flush()


def receive(indices):
    paths=plan()
    ok=OUT/"ok"
    ok.mkdir(exist_ok=True)
    stream=sys.stdin.buffer
    for i in indices:
        p=paths[i]
        tag=ok/str(i)
        assert Path.cwd()==Path(DST) and Path.cwd() in p.parent.resolve().parents
        raw=p.parts[0]=="datasets"
        # Keep the canonical names in /data even when the file lives on the other NVMe.
        use_secondary=raw and SECONDARY.is_dir() and (not p.exists() or p.is_symlink())
        target=SECONDARY/p if use_secondary else p
        if p.is_symlink() and (not use_secondary or p.readlink()!=target):
            raise ValueError(f"Unexpected link {p}")
        if target.is_symlink() or (use_secondary and SECONDARY not in target.resolve().parents):
            raise ValueError(f"Unsafe target {target}")
        idx,n=map(int,stream.readline(100).split())
        if i!=idx or not 0<n<180000000:raise ValueError((i,idx,n))
        # The remaining small metadata files and receipts are kept on /data.
        if shutil.disk_usage(".").free<1_000_000_000:raise OSError("Insufficient metadata space")
        volume=SECONDARY if use_secondary else Path(".")
        if raw and shutil.disk_usage(volume).free<n+35_000_000_000:
            raise OSError(f"Keep 35GB free on {volume}")
        p.parent.mkdir(parents=True,exist_ok=True)
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix(".npz.part") if use_secondary else OUT/f"{i}.part"
        if tmp.is_symlink():raise ValueError(tmp)
        with tmp.open("wb") as f:
            left=n
            while left:
                chunk=stream.read(min(left,BLOCK))
                if not chunk:raise EOFError(str(p))
                f.write(chunk)
                left-=len(chunk)
            f.flush()
            os.fsync(f.fileno())
        expected=stream.read(32).hex()
        if sha(tmp)!=expected:raise ValueError(f"Hash failure {p}")
        if target.exists() and not (p==POINTS and tag.exists()):
            if sha(target)!=expected:raise FileExistsError(target)
            tmp.unlink()
        else:
            tmp.replace(target)
        if use_secondary and not p.is_symlink():
            p.symlink_to(target)
        if p.resolve()!=target.absolute():raise ValueError(p)
        marker=tag.with_suffix(".tmp")
        marker.write_text(expected)
        marker.replace(tag)
        if i<1032:print(time.strftime("%FT%TZ",time.gmtime()),"verified",i,n,p,flush=True)


def audit(final):
    checks=[]
    for row in json.loads((OUT/"cases.json").read_text())[234:]:
        p=DATA/"packets"/(str(int(row["parent"]))+".npz")
        digest=p.with_suffix(".sha").read_text().strip()
        if sha(p)!=digest:raise ValueError(p)
        checks.append(f"{digest}  {p}\n")
    if final:
        for i,p in enumerate(plan()):
            digest=(OUT/f"ok/{i}").read_text()
            if sha(p)!=digest:raise ValueError(p)
            checks.append(f"{digest}  {p}\n")
    out=OUT/("SHA256SUMS" if final else "packets.sha256")
    out.write_text("".join(checks))
    print("verified",len(checks),out)


def command(host,op,ids=()):
    root=SRC if host==S else DST
    return host+[f"cd {root} && python3 {OUT.as_posix()}/upload.py {op} "+" ".join(map(str,ids))]


def get(host):
    data=sp.check_output(command(host,"source" if host==S else "target"),timeout=150)
    items,done=json.loads(data)
    return {int(i):n for i,n in items.items()},done


def copy(ids):
    if not ids:return
    with sp.Popen(command(S,"send",ids),stdout=sp.PIPE,stdin=sp.DEVNULL) as src:
        try:
            with sp.Popen(command(H,"receive",ids),stdin=src.stdout) as dest:
                src.stdout.close()
                try:
                    if dest.wait(timeout=3600) or src.wait(timeout=60):raise RuntimeError("interrupted batch")
                finally:
                    if dest.poll() is None:dest.kill()
        finally:
            if src.poll() is None:src.kill()


def run():
    import msvcrt
    lock=(OUT/"relay.lock").open("a+b")
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    paths=plan()
    deadline=time.time()+72*3600
    while time.time()<deadline:
        try:
            with cf.ThreadPoolExecutor(3) as pool:
                source=pool.submit(get,S)
                target=pool.submit(get,H)
                sizes,complete=source.result()
                have,_=target.result()
                todo=[i for i in sorted(sizes) if i not in have or have[i]!=sizes[i]]
                ready_raw=sum(i<1032 for i in sizes)
                raw=sum(i<1032 for i in have)
                print(time.strftime("%FT%T"),"MD",raw,"of",ready_raw,"available, 1032 planned,",
                      sum(have.values()),"bytes, source complete",complete,flush=True)
                final=complete and len(sizes)==len(paths)
                if final and not todo:
                    copy([len(paths)-1])
                    sp.run(command(H,"final"),timeout=2400,check=True)
                    print("COMPLETE 1032 MD + PTM",flush=True)
                    return
                meta=[i for i in todo if i>=1032]
                if meta:copy(meta)
                files=[i for i in todo if i<1032][:30]
                if files:
                    list(pool.map(copy,[files[i::3] for i in range(3)]))
                    continue
        except (OSError,sp.SubprocessError,RuntimeError,ValueError) as e:
            print(time.strftime("%FT%T"),"RETRY",repr(e),flush=True)
        time.sleep(60)
    raise TimeoutError("Check MD producer, links and H200 space")


if __name__=="__main__":
    op=sys.argv[1]
    if op=="run":run()
    elif op in ("source","target"):inventory(op=="source")
    elif op in ("send","receive"):globals()[op](list(map(int,sys.argv[2:])))
    elif op in ("final","packets"):audit(op=="final")
    elif op=="list":print(len(plan()))
    else:raise ValueError(op)
