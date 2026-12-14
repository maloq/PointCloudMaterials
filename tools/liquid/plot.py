"""Static TTT on the original or expanded temperature grid. The abscissa is always Kelvin."""
import csv
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


ARM = {
    "base":"Исходная модель", "cap":"Верхняя граница KL", "white":"Шаг в единицах шума",
    "lags":"Лаги в истории", "prior":"Условный приор", "both":"Лаги и условный приор",
    "gaunt":"Произведения Гаунта", "direction":"Направленные связи",
    "moments":"Ограничения моментов", "micro":"Шум декодера",
}
PANELS = (("Ni", "5%", "Ni  ·  5 % кристалла"), ("Al", "core30", "Al  ·  ядро из 30 атомов"))
STYLES = [
    dict(label="Молекулярная динамика", color="#202b3c", marker="s", ms=5, lw=2),
    dict(label="Сид 777", color="#036dba", marker="o", ms=5, lw=1.6, ls="--"),
    dict(label="Сид 137", color="#ba4e19", marker="^", ms=5, lw=1.6, ls="-."),
]


def table(root, arm, seed, material, event):
    d=root/"liquid"/"eval"/f"{arm}-{seed}"/"legacy"
    meta=json.loads((d/"done.json").read_text())
    assert (meta["draws"],meta["parents"],meta["step_ps"],meta["forecast_steps"])==(4,104,.1,960)

    def match(file):
        with (d/file).open() as stream:
            return [r for r in csv.DictReader(stream)
                    if (r["material"],r["meter"],r["event"])==(material,"structural",event)]

    rows=sorted(match("points.csv"),key=lambda r:int(r["temperature"]))
    assert all(int(r["n"])==8 for r in rows)
    x,md,y=np.array([[float(r[k]) for k in ("temperature","md","estimate")] for r in rows]).T
    s,=match("scores.csv")
    np.testing.assert_allclose([np.std(y-md),np.std(md)], [float(s["shape_ps"]),float(s["flat_ps"])])
    return x,md,y


def aggregate(root):
    """Matched parent bootstrap within temperature. Never resample simulated draws as melts."""
    import pandas as pd
    records=[]
    for arm in ARM:
        for seed in (777,137):
            folder=root/"liquid"/"eval"/f"{arm}-{seed}"/"legacy"
            frame=pd.read_csv(folder/"parents.csv")
            prices=pd.read_csv(folder/"prices.csv")
            assert frame.parent.nunique()==len(prices)==104
            assert (frame.step_ps==.1).all() and (frame.forecast_steps==960).all()
            for mat in ("Ni","Al"):
                for event in ("5%","core30"):
                    f=frame[(frame.meter=="structural") & (frame.material==mat) & (frame.event==event)]
                    f=f.sort_values(["temperature","parent"])
                    assert f.groupby("temperature").size().eq(8).all() and f.parent.is_unique
                    records.append((arm,seed,mat,event,f,prices.sample_step_bits.mean(),prices.sample_fixed_bits.mean()))
    base={}
    result=[]
    for arm,seed,mat,event,f,paid,fixed in records:
        parent=f.parent.to_numpy()
        truth=f.truth_ps.to_numpy().reshape(-1,8)
        sim=f.estimate_ps.to_numpy().reshape(-1,8)
        x,md,y=table(root,arm,seed,mat,event)
        np.testing.assert_allclose(truth.mean(1),md)
        np.testing.assert_allclose(sim.mean(1),y)
        ind=np.random.default_rng(71949).integers(8,size=(5000,len(x),8))
        def boot(arr):
            return arr[np.arange(len(x))[None,:,None],ind].mean(-1)
        err=boot(sim-truth).std(axis=1)
        key=(seed,mat,event)
        if arm=="base":base[key]=(parent,truth,err)
        same,reference,old=base[key]
        np.testing.assert_array_equal(parent,same)
        np.testing.assert_allclose(truth,reference)
        low,high=np.quantile(err-old,[.025,.975])
        result.append(dict(arm=arm,seed=seed,material=mat,event=event,shape_ps=np.std(y-md),
                           flat_ps=np.std(md),md_min=x[md.argmin()],sim_min=x[y.argmin()],
                           bias_ps=np.mean(y-md),vs_base_low=low,vs_base_high=high,
                           mean_paid_all=paid,mean_fixed_all=fixed,step_ps=.1,history_fields=16,
                           history_ps=1.6,forecast_steps=960,forecast_ps=96.))
    pd.DataFrame(result).to_csv(root/"pilot-summary.csv",index=False)


def curves(root, arm, mat, event, *, wide):
    result=[]
    for seed in (777,137):
        if wide:
            folder=root/"liquid"/"wide"/f"{arm}-{seed}"
            with (folder/"points.csv").open() as stream:
                pts=[r for r in csv.DictReader(stream)
                     if (r["material"],r["meter"],r["event"])==(mat,"structural",event)]
            pts.sort(key=lambda r:int(r["temperature"]))
            assert len(pts)==(17 if mat=="Ni" else 16)
            assert all(int(r["n"])==8 for r in pts)
            x,md,y=np.array([[float(r[k]) for k in ("temperature","md","estimate")] for r in pts]).T
            assert np.all(np.diff(x)>0)
            old=np.array([r["panel"]=="legacy" for r in pts])
            np.testing.assert_allclose([x[old],md[old],y[old]],table(root,arm,seed,mat,event))
        else:
            x,md,y=table(root,arm,seed,mat,event)
        if not result:
            result.extend((x,md))
        else:
            np.testing.assert_array_equal(x,result[0])
            np.testing.assert_allclose(md,result[1])
        result.append(y)
    return result


MATERIAL = {"Ni":"Никель", "Al":"Алюминий"}
TITLES = {**ARM, "long18":"Лаги и условный априор · до 96 пс", "both":"Лаги и условный априор · до 8 пс"}
EVENTS = {"core30":"Устойчивое ядро из 30 атомов", "5%":"Кристаллизация 5 % атомов"}
TICKS = {
    ("Ni",True):[125,350,600,850,1100,1400], ("Al",True):[120,300,480,650,825,1000],
    ("Ni",False):[125,300,460,650,850,1075,1175], ("Al",False):[270,320,375,425,480,535,585],
}
DARK = "#1b2b3f"
TEXT = "#405468"


def draw(ax, series, mat, wide, small=False):
    x,*values=series
    for style,v in zip(STYLES,values):
        # A single polyline per measured series. Use the actual temperatures in kelvin.
        ax.plot(x,v,**style)
    ax.set_xticks(TICKS[mat,wide])
    ax.set_yticks([0,20,40,60,80,100])
    ax.set_ylim(-1,103)
    pad=(x[-1]-x[0])*.025
    ax.set_xlim(x[0]-pad,x[-1]+pad)
    ax.grid(axis="y",color="#dbe4ec",linewidth=.65)
    ax.set_axisbelow(True)
    for name in ("left","right","top"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color("#bac8d4")
    ax.tick_params(axis="both",color="#c1ccd9",labelcolor=TEXT,labelsize=9 if small else 10)
    ax.tick_params(axis="y",length=0)
    ax.set_ylabel("Время, пс",fontsize=10,color=TEXT)
    ax.set_xlabel("Температура, К",fontsize=10,color=TEXT,labelpad=4)


def header(fig,ax,title,wide,footer=.03):
    height=fig.get_figheight()
    fig.text(.073,1-.34/height,title,fontsize=17,weight="bold",color=DARK)
    n=264 if wide else 104
    fig.text(.073,1-.665/height,
             f"{n} расплава    /    8 на температуру    /    4 реализации на расплав    /    Прогноз 96 пс, шаг 0,1 пс",
             fontsize=10.4,color=TEXT)
    fig.legend(handles=ax.lines[:3],loc="upper right",bbox_to_anchor=(.975,1-.079/height),
               ncol=3,fontsize=10,frameon=False,columnspacing=1.2,handlelength=2.3)
    fig.text(.073,footer,
             "Маркеры показывают рассчитанные точки. Линии соединяют соседние температуры. При отсутствии события в среднее входит 95,6 пс.",
             fontsize=9.6,color=TEXT)


def overview(root, arms, path, wide):
    h=1.42+3.38*len(arms)
    fig,axes=plt.subplots(len(arms),2,figsize=(14,h),squeeze=False)
    fig.subplots_adjust(left=.075,right=.975,bottom=.78/h,top=1-1.42/h,wspace=.16,hspace=.55)
    for row,arm in enumerate(arms):
        for col,(mat,event,_) in enumerate(PANELS):
            ax=axes[row,col]
            draw(ax,curves(root,arm,mat,event,wide=wide),mat,wide,small=True)
            ax.set_title(f"{MATERIAL[mat]}  ·  {TITLES[arm]}",fontsize=12,weight="bold",pad=9,color=DARK,loc="left")
    heading="TTT на полной сетке температур" if wide else "TTT после одной эпохи"
    header(fig,axes[0,0],heading,wide,footer=.15/h)
    fig.text(.075,1-.995/h,"Ni   /   Кристаллизация 5 % атомов",fontsize=11,color=TEXT)
    fig.text(.559,1-.995/h,"Al   /   Устойчивое ядро из 30 атомов",fontsize=11,color=TEXT)
    fig.savefig(path,dpi=135,facecolor="white")
    plt.close(fig)


def detail(root,arm,out,pages):
    fig,axes=plt.subplots(2,2,figsize=(14,8.8))
    fig.subplots_adjust(left=.075,right=.976,bottom=.104,top=.855,wspace=.17,hspace=.52)
    for row,(event,description) in enumerate(EVENTS.items()):
        for col,mat in enumerate(MATERIAL):
            ax=axes[row,col]
            draw(ax,curves(root,arm,mat,event,wide=True),mat,True)
            ax.set_title(f"{MATERIAL[mat]}  ·  {description.lower()}",fontsize=12,
                         weight="bold",loc="left",color=DARK,pad=10)
    header(fig,axes[0,0],"TTT  /  "+TITLES[arm],True)
    fig.savefig(out/f"{arm}.png",dpi=140,facecolor="white")
    pages.savefig(fig,facecolor="white")
    plt.close(fig)


def expanded(root,arms):
    import pandas as pd
    out=root/"wide-plots"
    out.mkdir(exist_ok=True)
    with matplotlib.rc_context({"pdf.fonttype":42}), PdfPages(out/"TTT-Ni-Al.pdf",
            metadata={"Title":"TTT · Никель и алюминий · 264 расплава"}) as pages:
        for arm in arms:
            detail(root,arm,out,pages)
    overview(root,arms,out/"all.png",True)
    for file in ("scores","points"):
        dfs=[]
        for arm in arms:
            for seed in (777,137):
                folder=root/"liquid"/"wide"/f"{arm}-{seed}"
                df=pd.read_csv(folder/(file+".csv"))
                dfs.append(df.assign(arm=arm,seed=seed,step_ps=.1,history_fields=16,history_ps=1.6,
                                     forecast_steps=960,forecast_ps=96.0))
        data=pd.concat(dfs,ignore_index=True)
        if file=="points":
            keys=["material","temperature","event"]
            assert data.groupby(keys).md.agg(lambda x:x.max()-x.min()).max()<1e-8
        data.to_csv(out/(file+".csv"),index=False)


if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)>2:
        assert sys.argv[2]=="wide"
        expanded(root,sys.argv[3:] or list(ARM))
    else:
        aggregate(root)
        overview(root,("base","cap","both"),root/"ttt.png",False)
        overview(root,("white","lags","prior"),root/"ttt-env.png",False)
        overview(root,("gaunt","direction","moments","micro"),root/"ttt-extra.png",False)
