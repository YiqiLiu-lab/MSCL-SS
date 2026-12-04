"""Paper-style process plots from saved states; no retraining or selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

ROOT=Path(__file__).resolve().parent/'results/gt_history_lr_20261014/process_visualization'
OUT=ROOT/'paper_style'

def style(ax,label,ylabel):
    ax.set_title(f'({label})',fontsize=13,fontweight='bold',pad=10)
    ax.set_xlabel('Samples',fontsize=13,fontweight='bold',labelpad=3)
    ax.set_ylabel(ylabel,fontsize=11,fontweight='bold')
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(which='major',color='blue',alpha=.40,linewidth=.45)
    ax.grid(which='minor',color='blue',alpha=.27,linewidth=.4,linestyle='-.')
    ax.tick_params(labelsize=10,direction='out',length=3,width=.7)
    for v in ax.spines.values():v.set_linewidth(.7)
    ax.legend(loc='upper left',fontsize=9,framealpha=1,fancybox=False,edgecolor='black',borderpad=.35)

def save(fig,name):
    fig.subplots_adjust(left=.115,right=.985,bottom=.065,top=.955,hspace=.80)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=350,bbox_inches='tight')
    plt.close(fig)

def mechanism(df,indices,name):
    x=indices+1;d=df.iloc[indices]
    fig,axes=plt.subplots(3,1,figsize=(7.2,7.3))
    for length,c in [(12,'blue'),(24,'#ff3028'),(48,'#252525')]:
        axes[0].plot(x,d[f'weight_{length}'],color=c,lw=.85,label=f'Window {length}')
    # Boundaries measured from start of window, in continuous sample coordinates.
    for ax,bound,reference in [(axes[1],d.length_48_1,16),(axes[2],d.length_48_1+d.length_48_2,32)]:
        ax.plot(x,bound,color='blue',lw=1.,label='Learned boundary')
        ax.axhline(reference,color='#ff3028',lw=1.,label='Equal-length boundary')
    for ax,l,y in zip(axes,'abc',['Fusion weight','Boundary 1','Boundary 2']):
        style(ax,l,y);ax.set_xlim(x[0],x[-1])
    axes[0].set_ylim(.18,.49)
    axes[1].set_ylim(14,22)
    axes[2].set_ylim(27,42)
    save(fig,name)

def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'svg.fonttype':'none','axes.unicode_minus':False})
    d=pd.read_csv(ROOT/'states_seed42.csv');n=len(d)
    mechanism(d,np.arange(n),'gt_mechanism_full')
    start=(n-200)//2
    mechanism(d,np.arange(start,start+200),'gt_mechanism_detail')
    x=np.arange(1,n+1);fig,ax=plt.subplots(3,1,figsize=(7.2,7.3))
    ax[0].plot(x,d.truth,color='blue',lw=.7,label='Ground truth')
    ax[0].plot(x,d.prediction,color='#ff3028',lw=.7,label='MSCL-SS')
    # Display contribution on its own axis, not compressed by the much larger residual.
    ax[1].plot(x,d.history_contribution,color='blue',lw=.85,label='Historical contribution')
    ax[1].axhline(0,color='#ff3028',lw=.8,label='Zero contribution')
    records=[]
    for start in range(0,n,100):
        block=d.iloc[start:start+100]
        records.append(dict(center=start+(len(block)+1)/2,count=len(block),
            current_mae=np.mean(abs(block.truth-block.current_prediction)),full_mae=np.mean(abs(block.truth-block.prediction))))
    b=pd.DataFrame(records);b.to_csv(OUT/'block_mae.csv',index=False)
    ax[2].plot(b.center,b.current_mae,color='blue',lw=1.,marker='o',ms=2.5,label='Current-state baseline')
    ax[2].plot(b.center,b.full_mae,color='#ff3028',lw=1.,marker='s',ms=2.5,label='MSCL-SS')
    for a,l,y in zip(ax,'abc',['NOX','Contribution','Block MAE']):
        style(a,l,y);a.set_xlim(1,n)
    save(fig,'gt_prediction_effect')
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{max-width:900px;margin:30px auto;font:16px Arial;line-height:1.6}img{width:100%}</style><h1>GT2011：论文统一风格</h1><p>原12/24/48窗口，学习率0.0001，固定种子42。保持真实输出，未重训、未平滑。</p><h2>全测试区间的内部状态</h2><img src="gt_mechanism_full.png"><p>(a) 三尺度融合权重；(b)(c) 48步窗口中两条学习边界，与等长边界16、32对照。边界坐标从窗口起点计，不代表物理阶段。</p><h2>固定中间200点的细节</h2><img src="gt_mechanism_detail.png"><p>展示完整测试序列中间200个点；位置按索引确定，没有按效果挑选。三幅子图保留与全局图相同的纵轴范围。</p><h2>预测与历史作用</h2><img src="gt_prediction_effect.png"><p>(a)完整测试预测；(b)历史贡献单独显示；(c)按连续100点计算块内MAE，最后一块77点，曲线连接块中心。这是汇总统计，并非逐点误差。所有图均为单种子解释性示例，不能替代多种子消融证据。</p>',encoding='utf-8')
    print(OUT)

if __name__=='__main__':main()
