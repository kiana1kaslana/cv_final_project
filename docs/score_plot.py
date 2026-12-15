"""Official paired scores. Use in a talk alongside the accuracy and loss curves."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
records=json.loads((root/'analysis/improvement_v6/api_latest.json').read_text())['submissions']
series=[r for r in reversed(records) if r['status']=='COMPLETE' and r['public_score']]
assert len(series)==8 and series[-1]['ref']==59873820
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
fig,ax=plt.subplots(figsize=(13.5,6.9))
fig.subplots_adjust(left=.18,bottom=.14,top=.78,right=.89)
c1,c2='#156f76','#b64828'
def text(x,y,label,size=12,color='#1d3646',align='left'):
    fig.text(x,y,label,ha=align,va='center',fontproperties=font,size=size,color=color)
text(.025,.93,'同一检查点经过四轮推理改进，公榜和私榜均超过 0.60',23)
text(.025,.85,'Kaggle 官方后补提交成绩    /    946 张测试图像    /    后六组沿用同一组训练权重',14,'#506879')
text(.745,.85,'●   Public',13,c1)
text(.848,.85,'◆   Private',13,c2)
labels=['列优先编码','同一掩码改为行优先','外观增强训练','八种旋转与翻转','双尺度屋顶筛选','加入树冠判断','加入大水面判断','修正边缘和窄水体']
for i,row in enumerate(series):
    a,b=float(row['public_score']),float(row['private_score'])
    ax.plot([a,b],[i,i],lw=2,color='#adc0c6',zorder=2)
    ax.scatter([a],[i+.07],s=65,c=c1,zorder=3)
    ax.scatter([b],[i-.07],s=65,c=c2,marker='D',zorder=3)
    ax.text(a-.007,i+.065,f'{a:.5f}',color=c1,size=12,ha='right',va='center')
    ax.text(b+.007,i-.065,f'{b:.5f}',color=c2,size=12,va='center')
ax.set_yticks(range(len(labels)),labels,fontproperties=font,fontsize=13)
ax.set_xlim(.193,.667);ax.set_ylim(7.55,-.55)
ax.tick_params(axis='both',length=0,labelcolor='#375460',pad=9)
ax.set_xticks([.2,.3,.4,.5,.6])
ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.grid(axis='x',color='#d6e0e7',linewidth=.8)
ax.axvline(.60,ymin=.027,ymax=.99,color='#809ca6',ls='--',lw=1)
ax.axhspan(6.55,7.5,facecolor='#eff7f6',zorder=0)
ax.set_axisbelow(True)
for side in ax.spines.values():side.set_visible(False)
text(.025,.045,'前两行只改变编码。最后一轮公榜提高 0.01673，私榜下降 0.00035。各阶段按提交顺序排列。',12,'#496575')
for ext in ['png','pdf']:fig.savefig(root/f'docs/figures/official_progress.{ext}',dpi=145)
plt.close(fig)
