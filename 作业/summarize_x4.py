"""Rebuild the additional report tables from the CPU tests and original training logs."""
from pathlib import Path
from statistics import mean, median
import csv
import json

root = Path(__file__).resolve().parent
data = root / '结果图'
dest = root / 'tables_x4'
dest.mkdir(exist_ok=True)
sets = ['Set5', 'Set14', 'BSD100', 'Urban100']
sizes = [5, 14, 100, 100]


def read(file):
    with (data / file).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def table(name, caption, columns, header, rows, pad=4):
    with (dest / (name+'.tex')).open('w') as f:
        print(r'\begin{table}[t]', r'\centering', r'\caption{'+caption+'}', r'\label{tab:'+name+'}',
              r'\footnotesize', r'\setlength{\tabcolsep}{'+str(pad)+'pt}',
              r'\begin{tabular}{@{}'+columns+'@{}}', r'\toprule', header+r'\\',r'\midrule',sep='\n',file=f)
        for row in rows:
            print(' & '.join(map(str,row))+r'\\',file=f)
        print(r'\bottomrule',r'\end{tabular}',r'\end{table}',sep='\n',file=f)


def best(values, precision=2):
    rounded = [f'{v:.{precision}f}' for v in values]
    return [r'\textbf{'+v+'}' if float(v)==max(map(float,rounded)) else v for v in rounded]


def checkpoints():
    rows = []
    for tag, method in zip(['A0',"A0'",'A1','A2','A3','A4','A5'],
                           ['edsr','abl_naive','abl_skip','abl_mshf','abl_cca','abl_hfa','ours']):
        info=json.loads((data/'runs'/(method+'_x4')/'train_log.json').read_text())
        scores = {r['iter']:r['val_psnr'] for r in info['log']}
        rows.append([tag]+[f'{scores[s]:.3f}' for s in (2000, 4000, 8000, 18000)]+[f"{info['train_seconds']/60:.1f}"])
    table('checkpoints',r'Validation PSNR (dB) at four training steps for the $4\times$ variants. Minutes cover the full run.',
          'lrrrrr',r'Model & 2k & 4k & 8k & 18k & Min',rows,4.9)
    spec={(r['method'],r['dataset']):r for r in read('summary_ablation_loss.csv')}
    rows=[]
    for tag,m in zip(['Bicubic','A0','A1','A4','A5',r'$L_1$+LPIPS'],['bicubic','edsr','abl_skip','abl_hfa','ours','loss_lpips']):
        rows.append([tag]+[f'{100*float(spec[m,d][k]):.3f}' for d in sets[2:] for k in ('spec_low','spec_mid','spec_high')])
    table('bands',r'Mean Fourier error by band at $4\times$ ($\times 10^{-2}$). Lower values indicate a closer match.',
          'lrrrrrr',r'& \multicolumn{3}{c}{BSD100} & \multicolumn{3}{c}{Urban100}\\'+'\n'+
          r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}Model & Low & Mid & High & Low & Mid & High',rows,3.1)


def strength():
    raw=read('residual_gain.csv')
    scores={(r['image'],r['degradation'],float(r['gain'])):float(r['psnr_y']) for r in raw}
    assert len(scores)==len(raw)==490
    names=sorted({i for i,d,g in scores})
    cases=['clean','noise_5','noise_10','blur_1.2','jpeg_60']
    gains=[i/4 for i in range(7)]
    assert len(names)==14
    columns=[best([mean(scores[i,d,g] for i in names) for g in gains]) for d in cases]
    table('gain',r'Mean Set14 PSNR (dB) at $4\times$ as the output correction from A1 is scaled by $g$. Bold marks the best tested value in each column.',
          'lrrrrr',r'$g$ & Clean & $\sigma=5$ & $\sigma=10$ & Blur 1.2 & JPEG 60',
          [[f'{g:.2f}',*row] for g,row in zip(gains,zip(*columns))],4.5)
    for d in cases:
        print(d,'images above g=1', [sum(scores[i,d,g]>scores[i,d,1] for i in names) for g in gains])


def kernels():
    raw=read('test_x4.csv')
    scores={(r['dataset'],r['image'],r['downsample'],r['method']):
            (float(r['psnr_y']),float(r['ssim_y'])) for r in raw}
    assert len(scores)==len(raw)==1659
    images={d:sorted({i for ds,i,k,m in scores if ds==d}) for d in sets}
    assert list(map(len,images.values()))==sizes
    methods=['Keys -0.5','A1','A5']
    rows=[]
    for k in ['bicubic','bilinear','box','lanczos']:
        rows.append([k.title()]+[f"{mean(scores['Set14',i,k,m][j] for i in images['Set14']):.{p}f}"
                                 for j,p in enumerate((2,4)) for m in methods])
    table('filters',r'Set14 at $4\times$ with four downsampling filters. Keys denotes bicubic enlargement with $a=-0.5$.',
          'lrrr rrr',r'& \multicolumn{3}{c}{PSNR (dB)} & \multicolumn{3}{c}{SSIM}\\'+'\n'+
          r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}Input filter & Keys & A1 & A5 & Keys & A1 & A5', rows,3.3)
    params=[-1.0,-0.75,-0.5,-0.25,0.0]
    rows=[]
    for d in sets:
        for j,p in enumerate([3,4]):
            averages=[mean(scores[d,i,'bicubic',f'Keys {a}'][j] for i in images[d]) for a in params]
            rows.append([d if j==0 else '',('PSNR','SSIM')[j],*best(averages,p)])
    table('keys',r'Keys interpolation for five values of $a$ at $4\times$ with the same LR input. Bold marks the highest mean score in each row. PSNR is in dB.',
          'llrrrrr',r'Dataset & Metric & $-1$ & $-0.75$ & $-0.5$ & $-0.25$ & $0$',rows,2.8)
    rows=[]
    for d in sets:
        diffs={i:[scores[d,i,'bicubic','A1'][j]-scores[d,i,'bicubic','A5'][j] for j in range(2)] for i in images[d]}
        p,s=zip(*diffs.values())
        print(d, min(diffs.items(),key=lambda t:t[1]),max(diffs.items(),key=lambda t:t[1]))
        rows.append([d,len(p),f'{mean(p):.3f}',f'{median(p):.3f}',sum(v>0 for v in p),sum(v>0 for v in s),sum(abs(v)<.05 for v in p)])
    table('paired',r'CPU comparison at $4\times$. The difference is A1 minus A5 in dB. The two win counts use unrounded scores. The last column counts absolute PSNR differences below 0.05 dB.',
          'lr rr rrr',r'& & \multicolumn{2}{c}{$\Delta$PSNR} & \multicolumn{2}{c}{A1 wins} & $|\Delta|$\\'+'\n'+
          r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}Dataset & $N$ & Mean & Median & PSNR & SSIM & $<0.05$',rows,3.7)




def winners():
    from collections import Counter, defaultdict
    images = defaultdict(dict)
    for r in read('per_image.csv'):
        images[int(r['scale']), r['dataset'], r['image']][r['method']] = (
            float(r['psnr']),float(r['ssim']),-float(r['lpips']))
    assert len(images)==657 and all(len(group)==10 for group in images.values())
    results = Counter()
    for (scale,ds,img),scores in images.items():
        for j in range(3):
            order=sorted(scores,key=lambda m:scores[m][j],reverse=True)
            assert scores[order[0]][j]>scores[order[1]][j]
            results[order[0],scale,j]+=1
    rows = []
    for m,label in zip(['nearest','srcnn','fsrcnn','espcn','vdsr','edsr','rcan','ours'],
                       ['Nearest','SRCNN','FSRCNN','ESPCN','VDSR','EDSR-s','RCAN-l','MFERN']):
        rows.append([label]+[results[m,s,j] for j in range(3) for s in (2,3,4)])
    assert all(sum(row[k] for row in rows)==219 for k in range(1,10))
    table('winners',r'Number of first places among the ten main methods on 219 images per scale. Bilinear and bicubic had no first places.',
          'lrrr rrr rrr',r'& \multicolumn{3}{c}{PSNR} & \multicolumn{3}{c}{SSIM} & \multicolumn{3}{c}{LPIPS-Alex}\\'+'\n'+
          r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}Method'+r' & $2\times$ & $3\times$ & $4\times$'*3,rows,3.1)


if __name__=='__main__':
    checkpoints()
    strength()
    kernels()
    winners()
