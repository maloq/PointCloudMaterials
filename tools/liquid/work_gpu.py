"""Use the project's CUDA EAM tables inside the original LAMMPS isotropic NPT."""
import ctypes as c
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import sys
import numpy as np
from lammps import lammps
from tools.paired_md.panel import PLAN,name
from fibwm.data import check_clock

PCM=Path(os.environ["pcm"])
ENGINE=PCM/"src/md/engine"
POT=PCM/"configs/simulation/potentials"
FILES={"Ni":POT/"ni_mendelev2012/Ni1_Mendelev_2012.eam.fs",
       "Al":POT/"al_mendelev2008/Al1.eam.fs"}
spec=importlib.util.spec_from_file_location("tables",ENGINE/"tables.py")
tables=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)
lib=c.CDLL(str(Path("bridge.so").resolve()))
lib.attach.argtypes=[c.c_void_p,c.c_char_p]+[c.c_int]*4+[c.c_float]*4+[c.c_void_p]*3
lib.attach.restype=c.c_void_p
lib.release.argtypes=[c.c_void_p]
lib.release.restype=None


def device_source():
    path=ENGINE/"kernels.cu"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="21ff52757f3bc4eed2a2e0ba9ca3c81f0d3c1449a52674b2d9f4455055732297"
    src=path.read_text().split("void build_neighbors(")[0]
    src="\n".join(line for line in src.splitlines() if not line.startswith("#include"))
    src="using T=float;\n"+src.replace("template<typename T> __global__", 'extern "C" __global__')
    # Force-only specialization. No tangent branches.
    src=src.replace("int dirs,","int unused,").replace("k<dirs","k<0").replace("k<3*dirs","k<0")
    src="constexpr int dirs=0;\n"+src
    return (src+"\n"+Path(__file__).with_name("bridge.cu").read_text()).encode()


def setup(mat,n,gpu,seed,skin=.6):
    assert hashlib.sha256(FILES[mat].read_bytes()).hexdigest()==PLAN[mat][2]
    a,hot,mass=(3.68,2300,58.71) if mat=="Ni" else (4.05,1600,26.9815385)
    assert n in (2048,8192)
    # A cubic 16^3 bcc packing at the same initial number density, melted before sampling.
    lat,a,cells=("fcc",a,8) if n==2048 else ("bcc",a/2**(1/3),16)
    l=lammps(cmdargs=["-log","none","-screen","none"])
    l.commands_string(f"""units metal
atom_style atomic
boundary p p p
atom_modify map array sort 0 0
lattice {lat} {a}
region cell block 0 {cells} 0 {cells} 0 {cells} units lattice
create_box 1 cell
create_atoms 1 box
mass 1 {mass}""")
    assert l.get_natoms()==n
    handle=None
    if gpu:
        l.commands_string("pair_style zero 1.0\npair_coeff * *\nfix pcm all external pf/callback 1 1\nfix_modify pcm energy yes virial yes")
        t=tables.read_eam_fs(FILES[mat])
        arrays=[np.ascontiguousarray(v,dtype=np.float32) for v in (t.density,t.embedding,t.pair_r)]
        handle=lib.attach(l.lmp,device_source(),n,4 if n==2048 else 6,len(t.density),len(t.embedding),
                          t.dr,t.drho,t.cutoff,skin,*(v.ctypes.data for v in arrays))
    else:
        l.commands_string(f"pair_style eam/fs/opt\npair_coeff * * {FILES[mat]} {mat}")
    loop=" loop all" if mat=="Ni" else ""
    l.commands_string(f"""neighbor 0.6 bin
neigh_modify delay 0 every 1 check yes
timestep 0.001
thermo 10000
thermo_style custom step temp press pe
velocity all create {hot} {seed} mom yes rot no dist gaussian{loop}
fix bath all npt temp {hot} {hot} 0.1 iso 0 0 1.0""")
    return l,handle,hot


def close(l,handle):
    l.close()
    if handle:lib.release(handle)


def read(l,key):
    return np.ctypeslib.as_array(l.gather_atoms(key,1,3)).reshape(-1,3).copy()


def benchmark(mat,n,skin=.6,steps=1500):
    cpu,_,hot=setup(mat,n,False,873451)
    gpu,h,_=setup(mat,n,True,873451,skin)
    cpu.command("run 800")
    def timed(l):
        start=time.perf_counter()
        l.command(f"run {steps}")
        return steps/(time.perf_counter()-start)
    # Move the GPU instance to the same hot cell, including NPT box offsets.
    gpu.command("unfix bath")
    lo,hi=cpu.extract_box()[:2]
    gpu.command("change_box all "+" ".join(f"{ax} final {a} {b}" for ax,a,b in zip("xyz",lo,hi))+" units box")
    for key in ("x","v"):
        values=read(cpu,key)
        gpu.scatter_atoms(key,1,3,values.ctypes.data_as(c.POINTER(c.c_double)))
    cpu.command("unfix bath")
    for l in (cpu,gpu):
        l.commands_string(f"reset_timestep 0\nfix bath all npt temp {hot} {hot} 0.1 iso 0 0 1.0\nrun 0")
    f=read(cpu,"f")
    de=abs(gpu.get_thermo("pe")-cpu.get_thermo("pe"))/n
    dp=abs(gpu.get_thermo("press")-cpu.get_thermo("press"))
    df=np.abs(read(gpu,"f")-f)
    print("CHECK",mat,n,skin,"eV/atom",de,"bar",dp,"max_force",df.max(),"rms",np.mean(df**2)**.5,flush=True)
    assert de<2e-5 and dp<2 and df.max()<.002
    rate=timed(cpu)
    gr=timed(gpu)
    print("RATE",mat,n,skin,round(rate),round(gr),round(gr/rate,2),flush=True)
    close(cpu,None)
    close(gpu,h)


def generate(mat,temp,rep,seed,split,n,*,destination=None):
    from tools.liquid.melts import COLD_ROOT
    folder=COLD_ROOT/mat if n==2048 else Path("../../datasets/liquid_8192_010ps")/mat
    if destination is not None:folder=destination/mat
    folder.mkdir(exist_ok=True,parents=True)
    tag=name(mat,temp,rep) if n==2048 else f"{mat}8192-T{temp}-melt{rep}"
    target=folder/(tag+".npz")
    if target.exists():
        with np.load(target) as data:
            meta=json.loads(str(data["metadata"]))
            assert (meta["seed"],meta["T"],meta["split"],meta["n_atoms"])==(seed,temp,split,n)
            check_clock(data["md_step"],.001)
        return
    start=time.monotonic()
    l,h,hot=setup(mat,n,True,seed)
    half=20000 if mat=="Ni" else 15000
    l.commands_string(f"""run {half}
compute melt all msd com yes
thermo_style custom step temp press pe c_melt[4]
run {half}""")
    msd=float(l.extract_compute("melt",0,1)[3])
    assert np.isfinite(msd) and msd>10,msd
    l.commands_string(f"""thermo_style custom step temp press pe
uncompute melt
unfix bath
reset_timestep 0
fix bath all npt temp {hot} {temp} 0.1 iso 0 0 1.0
run 0""")
    q,v=(np.empty((1401,n,3),np.float16) for _ in range(2))
    box=np.empty((1401,3),np.float32)
    th=np.empty((1401,3),float)
    ticks=np.empty(1401,np.int64)
    for i in range(1401):
        if i==201:
            l.commands_string(f"unfix bath\nfix bath all npt temp {temp} {temp} 0.1 iso 0 0 1.0\nrun 0")
        if i:
            a,b=(0,20000) if i<=200 else (20000,140000)
            l.command(f"run 100 start {a} stop {b} pre no post no")
        lo,hi=l.extract_box()[:2]
        box[i]=np.subtract(hi,lo)
        q[i]=np.mod(read(l,"x")-lo,np.subtract(hi,lo))
        v[i]=read(l,"v")
        ticks[i]=round(l.get_thermo("step"))
        th[i]=[l.get_thermo(k) for k in ("temp","press","pe")]
    version=l.version()
    close(l,h)
    check_clock(ticks,.001)
    np.testing.assert_array_equal(ticks,np.arange(1401)*100)
    assert all(np.isfinite(a).all() for a in (q,v,box,th)) and (box>0).all()
    meta=dict(source=tag,material=mat,T=temp,temperature_K=temp,rep=rep,replicate=rep,seed=seed,
              split=split,n=n,n_atoms=n,sha256=PLAN[mat][2],potential_sha256=PLAN[mat][2],
              dt=.001,md_step_ps=.001,step_ps=.1,dt_ps=.1,stride=100,hold_ps=120,cooling_ps=20,
              melt_ps=2*half*.001,melt_msd_A2=msd,ensemble="isotropic NPT",pressure_bar=0,
              thermostat_ps=.1,barostat_ps=1.,lammps_version=version,backend="pcm_cuda_graph_fp32",
              kernel_sha256=hashlib.sha256(device_source()).hexdigest(),
              initial_lattice="fcc" if n==2048 else "bcc",duration_s=time.monotonic()-start)
    tmp=target.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        save=np.savez_compressed if destination is not None else np.savez
        save(stream,positions_A=q,velocities_A_ps=v,box_A=box,thermo_T_P_PE=th,
                 md_step=ticks,types=np.ones(n,np.uint8),atom_id=np.arange(1,n+1),metadata=json.dumps(meta))
    tmp.replace(target)
    print("SAVED",tag,seed,round(msd,2),round(th[300:,0].mean(),2),round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    from tools.liquid.melts import CASES,large_cases
    if sys.argv[1:]:
        large=list(large_cases())
        for arg in sys.argv[1:]:
            i=int(arg)
            generate(*(large[-1-i] if i<0 else (*CASES[i],2048)))
    else:
        for m in ("Ni","Al"):
            for n in (2048,8192):
                benchmark(m,n)
