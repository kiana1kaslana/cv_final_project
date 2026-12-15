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
ax.text(.35,7.48,'航拍图像地表覆盖分割',fontproperties=font,fontsize=22,color='#173947',weight='bold')
ax.text(13.44,7.48,'从零训练  /  跨域验证  /  官方评测',fontproperties=font,fontsize=13,color='#1D7D8E',ha='right')
xs=[.35,3.83,7.31,10.79]
def row(y,items,reverse=False,fill='#E9F2F4'):
 items=[box(x,y,*labels,fill) for x,labels in zip(xs[::-1] if reverse else xs,items)]
 for a,b in zip(items,items[1:]):arrow(a,b,'left' if reverse else 'right')
 return items
a=row(5.66,[('课程数据','SyntheWorld 四类掩码'),('划分与核验','训练 24,080 张，验证 6,020 张'),('随机初始化 U-Net','四组结构对照，各 40 轮'),('外观增强','两组各续训 12 轮')])
b=row(3.52,[('冻结训练权重','源验证选中增强模型第 12 轮'),('旋转与翻转','比较原图和 D4 概率均值'),('验证推理规则','独立 VAL 图和源域压力测试'),('确定推理方案','冻结规则、阈值和文件哈希')],True,'#E4F3ED')
c=row(1.38,[('加载官方测试图','只读 946 张原图'),('双尺度推理','512 与 320 两个尺度'),('按行编码与回解','逐图核对四类，共 3,784 行'),('Kaggle 官方计分','记录公榜和私榜回执')],False,'#FFF2DE')
arrow(a[-1],b[0],'down');arrow(b[-1],c[0],'down')
ax.text(.35,.49,'所有训练权重均来自课程训练集。独立验证图只用于检查推理规则，测试图不参与训练或伪标签生成。',fontproperties=font,fontsize=12,color='#375460')
fig.subplots_adjust(left=.02,right=.99,bottom=.025,top=.99)
for ext in ['png','pdf','svg']:fig.savefig(out/f'项目流程图_final.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
