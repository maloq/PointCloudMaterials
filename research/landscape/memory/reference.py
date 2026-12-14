"""Print a small reference table from final motion_v2 LJ evaluations. No training."""
import pandas as pd

for index, tag in enumerate(["base","loss","signed_loss"]):
    folder = f"motion/eval/lj-{tag}-42/lj/"
    a = pd.read_csv(folder+"physics.csv.gz")
    a = a.query("blind and channel=='q6' and kind=='sim'")
    assert a.parent.nunique() == len(a) == 32
    b = pd.read_csv(folder+"scores.csv.gz")
    b = b.query("size==30 and draw=='mean4' and physical==False and (level=='6_direct_joint' or (level=='4_state' and lag==320))")
    assert len(b)==2 and b.n.eq(128).all() and b.events.eq(39).all()
    b = b[['level','n','events','site','site_lo','site_hi','brier']].copy()
    for col in ['increment','d1','space_high','rmse80','copy80']:
        b[col+"_32"] = a[col].mean()
    print(b.assign(arm=tag,seed=42).to_csv(header=index==0,index=False,float_format="%.8g"),end="")
