from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.font_manager import FontProperties

root=Path(__file__).resolve().parents[1];out=root/'docs/figures';out.mkdir(exist_ok=True)
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
fig,ax=plt.subplots(figsize=(14,8));fig.patch.set_facecolor('white');ax.set(xlim=(0,14),ylim=(0,8));ax.axis('off')
def box(x,y,title,body,fill='#E9F2F4'):
 ax.add_patch(FancyBboxPatch((x,y),2.65,1.02,boxstyle='round,pad=.06,rounding_size=.07',facecolor=fill,edgecolor='#7EABB7',linewidth=1.2))
 ax.text(x+1.325,y+.70,title,ha='center',va='center',fontproperties=font,fontsize=14,color='#173947',weight='bold')
 ax.text(x+1.325,y+.28,body,ha='center',va='center',fontproperties=font,fontsize=10,color='#526774')
 return (x,y)
def arrow(a,b,sides='right'):
 if sides=='right':start=(a[0]+2.71,a[1]+.51);end=(b[0]-.06,b[1]+.51)
 elif sides=='left':start=(a[0]-.06,a[1]+.51);end=(b[0]+2.71,b[1]+.51)
 else:start=(a[0]+1.325,a[1]-.06);end=(b[0]+1.325,b[1]+1.08)
 ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=17,color='#1D7D8E',linewidth=1.5))
ax.text(.35,7.55,'航拍地表覆盖分割：项目总流程',fontproperties=font,fontsize=22,color='#173947',weight='bold')
xs=[.35,3.83,7.31,10.79]
steps=[box(xs[0],5.82,'下载指定数据','固定 Hugging Face 版本'),box(xs[1],5.82,'数据审计','校验、配对、类别与划分'),box(xs[2],5.82,'从零训练与增强','结构对照后继续外观训练'),box(xs[3],5.82,'独立验证','干净／扰动 Dice 与完整验证')]
for a,b in zip(steps,steps[1:]):arrow(a,b)
frozen=box(xs[3],3.55,'选择并冻结模型','源验证决定检查点与变体');arrow(steps[3],frozen,'down')
prediction=box(xs[2],3.55,'原尺寸推理','滑窗与源验证选定的 D4');arrow(frozen,prediction,'left')
test=box(xs[1],3.55,'官方测试图像','只进入冻结后的预测阶段','#FFF1DE');arrow(test,prediction)
csv=box(xs[2],1.28,'生成提交 CSV','C-order 编码、空格与回解');arrow(prediction,csv,'down')
delivery=box(xs[3],1.28,'官方评分与交付','API 评分、备份、关机');arrow(csv,delivery)
ax.text(.35,3.95,'不使用预训练权重',fontproperties=font,fontsize=14,color='#1D7D8E',weight='bold')
ax.text(.35,2.8,'验证集用于选模\n不参与反向传播\n\n测试集不参与训练\n不生成训练伪标签',fontproperties=font,fontsize=12,color='#526774',va='top',linespacing=1.8)
ax.text(.35,.55,'四组结构对照 + 两组外观鲁棒性训练。编码诊断单独记录，Kaggle 分数不参与检查点排序。',fontproperties=font,fontsize=11,color='#526774')
fig.subplots_adjust(left=.02,right=.99,bottom=.025,top=.99)
for ext in ['png','pdf','svg']:fig.savefig(out/f'项目流程图_v2.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
