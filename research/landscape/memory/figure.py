"""Make the static comparison for the Russian note."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

base = Path(__file__).resolve().parent
def read(file):
    with (base/file).open() as f:
        return list(csv.DictReader(f))

summary = {(r['model'],r['scale'],r['field'],r['metric']):r for r in read('summary.csv') if not r['minus']}
def get(tag,scale,field,metric):
    rec=summary[tag,scale,field,metric]
    return np.array([float(rec[key]) for key in ('mean','lo95','hi95')])
def fmt(x):
    return f'{x:.3f}'.replace('.',',').replace('-','−')

ink='#152f42'
teal='#087d74'
grey='#5c7184'
colors=[ink,'#758ca2',teal,'#c3612d']
names=['МД','Базовая модель','Потери на приращениях','Потери и память тенденции']
tags=['MD','base','loss','signed_loss']
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.labelcolor':ink,
                     'text.color':ink,'xtick.color':grey,'ytick.color':ink})
fig=plt.figure(figsize=(14,8.35),facecolor='white')
fig.text(.04,.927,'LJ    /    ПАМЯТЬ И ПРОСТРАНСТВЕННЫЕ КОРРЕЛЯЦИИ',color=teal,weight='bold',size=11)
fig.text(.04,.867,'Какая часть согласованности связана с перекрытием сфер?',weight='bold',size=21)
fig.text(.04,.816,'Изменения ориентационного порядка на 32 расплавах. Шаг 0,1 τ, прогноз 80 шагов (8 τ), по четыре реализации модели.',size=12,color=grey)

def bare(ax):
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#dbe4eb',lw=.8,zorder=-2)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: ('0' if x==0 else f'{x:.1f}').replace('.',',').replace('-','−')))
    ax.axvline(0,color='#98a9b5',linewidth=1,zorder=0)

for i,(metric,title) in enumerate([('self1','Изменения в одной сфере через 0,1 τ'),('inner0','Одновременные изменения у соседей')]):
    x=.236+.404*i
    ax=fig.add_axes([x,.525,.324,.183])
    fig.text(x-.012,.742,title,weight='bold',size=12.4)
    bare(ax)
    ax.set_xlim(-.18,.62)
    ax.set_xticks(np.arange(-.1,.51,.1))
    ax.set_yticks(range(4),names if i==0 else ['']*4)
    ax.set_ylim(3.55,-.55)
    for j,t in enumerate(tags):
        v,lo,hi=get(t,'wide','norm',metric)
        ax.plot([lo,hi],[j,j],color=colors[j],lw=2.3)
        ax.scatter(v,j,s=65,color=colors[j],zorder=3)
        ax.text(hi+.023,j,fmt(v),va='center',color=colors[j],weight='bold')
fig.text(.04,.424,'Вверху измерено изменение модуля q₆ в широких сферах. Внизу — изменение полного 13-компонентного вектора q₆ в МД.',color=grey,size=11.4)
sep=read('separation.csv')
for i,(scale,title) in enumerate([('wide','Широкая сфера'),('compact','Компактная сфера')]):
    x=.236+.404*i
    ax=fig.add_axes([x,.193,.324,.141])
    fig.text(x-.012,.366,title+'  ·  соседи через 0,1 τ',size=12.4,weight='bold')
    row=next(r for r in sep if r['model']=='MD' and r['scale']==scale and r['kernel']=='inner' and r['lag']=='1')
    bare(ax)
    ax.set_ylim(1.48,-.48)
    ax.set_xlim(0,.239)
    ax.set_xticks([0.,.1,.2])
    ax.set_yticks([0,1],['МД','Перекрытие и локальная\nавтокорреляция МД'] if not i else ['',''])
    for j,key in enumerate(['actual','overlap_local']):
        a=float(row[key])
        ax.barh(j,a,color=[ink,'#84bdb6'][j],height=.48)
        ax.text(a+.005,j,fmt(a),weight='bold',va='center')
fig.text(.04,.098,'Контроль предполагает независимые локальные процессы с одинаковой памятью. Разность с МД не устанавливает причину связи.',size=10.6,color=grey)
fig.text(.04,.059,'Серия motion_v2, сид обучения 42. Отрезки у точек — 95%-е интервалы по расплавам. Усреднение соседей в радиусе 2,4 r₀.',size=10.6,color=grey)
fig.savefig(base/'memory_lj.png',dpi=138,facecolor='white')
