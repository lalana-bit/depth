"""Draw a standalone chart from the sampling experiment's summary CSV."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'results/sampling'


def main(output=ROOT):
    with (output/'summary.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    styles=[('grid','均匀','#3676b6'),('random','随机','#e49b26'),
            ('stratified','分区随机','#32936f'),('edge_guided','分区随机＋边缘','#c34c78')]
    metrics=[('coverage_mean_px','平均覆盖距离（像素）↓'),('nn_mae_m','最近邻补全 MAE（米）↓'),
             ('nn_depth_edge_mae_m','深度边界 MAE（米）↓')]
    fig, axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for i,dataset in enumerate(['hypersim','vkitti']):
        name='室内 Hypersim' if dataset=='hypersim' else '室外 Virtual KITTI 2'
        for j,(metric,title) in enumerate(metrics):
            ax=axes[i,j]
            for strategy,label,color in styles:
                subset=[r for r in rows if r['dataset']==dataset and r['strategy']==strategy]
                values={int(r['points']):float(r[metric]) for r in subset}
                ax.plot(range(3),[values[n] for n in [100,500,2000]],marker='o',label=label,color=color)
            ax.set_xticks(range(3),['100','500','2000'])
            ax.set_xlabel('每张图保留的测量点数')
            ax.set_title(f'{name}\n{title}')
            ax.grid(alpha=.25)
            ax.set_ylim(bottom=0)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4)
    fig.suptitle('四种采样方法：多个场景、相同点数下的轻量对比\n先在每个场景内求平均，再给各场景相同权重；单一种子，最近邻结果不代表模型效果',fontsize=14)
    fig.savefig(output/'metrics.png',dpi=150)
    plt.close(fig)
    print(output/'metrics.png')


if __name__=='__main__':
    main()
