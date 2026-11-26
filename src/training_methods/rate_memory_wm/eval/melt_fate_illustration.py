"""Illustrate a predeclared pair of divergent native outcomes from the same spontaneous melt nucleus."""

import argparse

import h5py
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .melt_figures import lineage, write_figure


def choose(root, plan):
    for band in plan["anchors"]:
        for tag in sorted(plan["shards"]):
            source = root / tag / "anchors" / f"{band}.npz"
            with np.load(source) as inp:
                parents = inp["source_cell"].copy()
                frames = inp["frame"].copy()
            folder = root / "futures" / tag / band
            draws = [folder / f"draw-{d:02d}" / "history.h5" for d in range(plan["forecast"]["draws"])]
            for row, cell in enumerate(parents):
                curves, largest, tracked = [], [], []
                for path in draws:
                    with h5py.File(path) as f:
                        n = f.attrs["saved_frames"]
                        trace = lineage(f, row, 0, n - 1)
                        mass = (trace * f["w_core"][:,row]).sum(axis=1,dtype=np.float64)
                        mass[0] = f["n_core_pre"][0,row,0]
                        curves.append(mass)
                        largest.append(f["n_core_pre"][:,row,0])
                        tracked.append(trace)
                curves = np.asarray(curves)
                delta = curves[:,-1] - curves[:,0]
                # Illustrate physical shrinkage while the descendant remains identifiable at the endpoint.
                resolved = np.asarray([trace[-1].any() for trace in tracked])
                down = np.flatnonzero(resolved & (delta <= -10))
                up = np.flatnonzero(resolved & (delta >= 10))
                if len(down) and len(up):
                    low = int(down[np.argmin(delta[down])])
                    high = int(up[np.argmax(delta[up])])
                    return band, tag, row, int(cell), int(frames[row]), draws, curves, np.asarray(largest), tracked, low, high
    raise ValueError("No anchor with an identifiable endpoint and both prespecified native mass changes")


def atom_panel(ax, f, row, frame, mask, center, box):
    p = f["smoothed_positions"][frame,row].astype(np.float64)
    dx = (p-center+box/2)%box-box/2
    slab = np.abs(dx[:,2]) < 1.2
    core = mask & (f["w_core"][frame,row]>=0.5)
    pre = mask & ~core & (f["w_pre"][frame,row]>=0.5)
    marks = np.select((core,pre),(2,1),0)
    for k,(color,size) in enumerate(zip(("#cdd1d5","#50a99f","#714185"),(8,21,32))):
        select = slab & (marks==k)
        ax.scatter(dx[select,0],dx[select,1],s=size,c=color,edgecolors="none")
    ax.set(xlim=(-4,4),ylim=(-4,4),aspect="equal",xticks=[],yticks=[])
    for s in ax.spines.values(): s.set_color("#c3cbd0")


def draw(root, plan, output):
    band,tag,row,cell,frame,paths,curves,largest,tracked,low,high = choose(root,plan)
    with h5py.File(paths[0]) as f:
        pos = f["smoothed_positions"][0,row].astype(float)
        mask = f["initial_member"][row]
        box = float(f["box_length"][()])
        # Choose the slab solely on the shared launch. A precursor shell can surround a very small core.
        initial_core = mask & (f["w_core"][0,row] >= 0.5)
        indices = np.flatnonzero(initial_core)
        if not len(indices):
            indices = np.flatnonzero(mask)
        positions = pos[indices]
        dz = (positions[:,None,2] - positions[None,:,2] + box/2) % box - box/2
        inside = np.abs(dz) < 1.2
        best = np.flatnonzero(inside.sum(1) == inside.sum(1).max())
        # Put the initial hard core near the centre in x and y, keeping the slab stationary at all future times.
        origin = np.angle(np.exp(2j*np.pi*positions/box).mean(axis=0)) * box / (2*np.pi)
        dxy = (positions[best,:2] - origin[:2] + box/2) % box - box/2
        atom = int(indices[best[np.square(dxy).sum(1).argmin()]])
        center = np.array([origin[0],origin[1],pos[atom,2]])
        times = f["step"][:] * f.attrs["dt_md"]
    fig = plt.figure(figsize=(15,7.5))
    gs = fig.add_gridspec(2,4, width_ratios=(2,1,1,1),left=.055,right=.99,top=.82,bottom=.205,wspace=.15,hspace=.4)
    graph = fig.add_subplot(gs[:,0])
    cdown,cup = "#b45a46","#146b70"
    for d,curve in enumerate(curves):
        color=cdown if d==low else cup if d==high else "#a5a8ac"
        graph.plot(times,curve,color=color,lw=2.5 if d in (low,high) else 1,alpha=1 if d in (low,high) else .76)
    for d,color in ((low,cdown),(high,cup)):
        graph.plot(times,largest[d],color=color,lw=1.2,ls="--",alpha=.9)
    graph.scatter([0],[curves[0,0]],s=33,color="#353d42",zorder=5)
    graph.set(xlim=(0,times[-1]),ylim=(0,max(curves.max(),largest[[low,high]].max())*1.08),xlabel="Время после старта, τ",ylabel="Масса кристаллического ядра",title="Все восемь продолжений MD")
    graph.spines[["right","top"]].set_visible(False)
    graph.set_xticks([0,3.2,6.4,9.6,12.8],["0","3,2","6,4","9,6","12,8"])
    h=[Line2D([],[],c="#303940",lw=2,label="Потомок исходного зародыша"),
       Line2D([],[],c="#687179",ls="--",lw=1.5,label="Крупнейший в ячейке¹")]
    graph.legend(handles=h,loc="upper left",fontsize=9,frameon=False)
    one=fig.add_subplot(gs[:,1])
    with h5py.File(paths[0]) as f: atom_panel(one,f,row,0,mask,center,box)
    one.set_title("Общий старт",fontsize=12)
    one.set_xlabel(r"$n_{\rm core}$ = "+f"{curves[0,0]:.1f}".replace(".",","),fontsize=10)
    outputs=[]
    for r,(d,name,color) in enumerate(((low,"Уменьшение",cdown),(high,"Рост",cup))):
        with h5py.File(paths[d]) as f:
            for column,k in enumerate((16,32),start=2):
                ax=fig.add_subplot(gs[r,column])
                atom_panel(ax,f,row,k,tracked[d][k],center,box)
                ax.set_title(f"{name} · ветвь {d} · "+f"{times[k]:g}".replace(".",",")+" τ",fontsize=10.5,color=color)
                ax.set_xlabel(r"$n_{\rm core}$ = "+f"{curves[d,k]:.1f}".replace(".",","),fontsize=10)
        outputs.append(dict(draw=d,classification=name,initial_mass=float(curves[d,0]),terminal_mass=float(curves[d,-1]),terminal_largest_mass=float(largest[d,-1])))
    fig.text(.055,.958,"Один спонтанный зародыш в восьми продолжениях MD",fontsize=20,fontweight="bold",color="#233136")
    fig.text(.055,.902,f"Расплав {tag}/{cell}, время первичного старта "+f"{.4*frame:g}".replace(".",",")+" τ. Во всех ветвях начальные координаты и скорости совпадают.",fontsize=12,color="#46565d")
    dots=[Line2D([],[],marker='o',linestyle='none',color=c,markersize=7,label=s) for c,s in (("#cdd1d5","Остальные атомы"),("#50a99f","Преструктура потомка"),("#714185","Ядро потомка"))]
    fig.legend(handles=dots,loc="lower right",bbox_to_anchor=(.97,.095),ncol=3,frameon=False,fontsize=10)
    fig.text(.055,.072,"¹ Пунктир показан для двух выделенных ветвей. Массу потомка определяем по непрерывности атомов, даже когда другой кластер стал крупнейшим.",fontsize=10,color="#435159")
    fig.text(.055,.032,"Все снимки показывают одну неподвижную область 8 × 8 σ, толщиной 2,4 σ, через общий исходный зародыш. Масса под кадром учитывает всю ячейку.",fontsize=10,color="#435159")
    write_figure(fig,output / "plots/native-growth-and-shrinkage")
    save_json(output/"technical/selection.json",dict(
        selection="First (band small then medium, lexicographic shard, increasing cell) with at least one resolved descendant at delta core <= -10 and one at >= +10 by 12.8. Plot extreme changes among resolved qualifying paths. Initial largest component is followed by maximum previous-member overlap, at least three common atoms and at least half the smaller component. No recovery after a lost match. Every draw plotted.",
        parent=tag,source_cell=cell,row=row,band=band,native_anchor_frame=frame,native_anchor_time=.4*frame,
        initial_slab_center_z_atom=int(atom),center=center.tolist(),slab_placement="Only shared launch. Circular hard-core center in x/y; initial-core atom z maximizing visible core atoms in slab.",slab_thickness=2.4,field_width=8.,examples=outputs,
        times=times.tolist(),all_descendant_core_masses=curves.tolist(),all_largest_core_masses=largest.tolist(),
        endpoint_has_identifiable_descendant=[bool(q[-1].any()) for q in tracked],
        source_histories=[str(p) for p in paths]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/simulation/lj3d_spontaneous_fates_20261126.yaml")
    p.add_argument("--output",default="output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses/native-fates")
    a=p.parse_args();cfg=load_config(a.config,resolve_tokens=True)
    draw(resolve_path(cfg["output"]),cfg,resolve_path(a.output))
