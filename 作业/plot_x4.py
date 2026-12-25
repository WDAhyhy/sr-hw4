"""Make the paired score plot and two comparison grids for the 4x tests."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root / '结果图'
matplotlib.rcParams.update({'font.size':8.5, 'font.family':'DejaVu Serif', 'pdf.fonttype':42})


def grid(name, headings, rows):
    f,axes=plt.subplots(2,len(headings),figsize=(7.05,3.1))
    for j,row in enumerate(axes):
        for i,ax in enumerate(row):
            im,legend=rows[j][i]
            ax.imshow(im,interpolation='nearest')
            if j==0:
                ax.set_title(headings[i],pad=3,fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_linewidth(0.4)
            ax.set_xlabel(legend,labelpad=2)
    f.subplots_adjust(left=.01,right=.99,top=.93,bottom=.06,hspace=.20,wspace=.04)
    f.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.02)
    plt.close(f)


def gains():
    data={(r['degradation'],float(r['gain'])):float(r['psnr_y'])
          for r in csv.DictReader((out/'residual_gain.csv').open()) if r['image']=='img_013'}
    box=(27,234,155,362)
    hr=Image.open(root/'测试图/Set14/img_013.png').crop(box)
    rows=[]
    for key,tag in [('clean','Clean'),('noise_10','Noise, σ = 10')]:
        row=[(hr,tag)]
        for g in (0,0.5,1,1.5):
            pic=Image.open(out/'gain_crops'/f'{key}_{g}.png').crop(box)
            row.append((pic, f'{data[key,g]:.2f} dB'))
        rows.append(row)
    grid('gain_vis',['Reference','Bicubic','Half (0.5)','A1 (1.0)','Amplified (1.5)'],rows)


def distribution(scores):
    f,axes=plt.subplots(2,1,figsize=(3.45,2.5),sharex=True,sharey=True)
    for ax,d in zip(axes,['BSD100','Urban100']):
        delta=[v-scores[d,i,'A5'] for (ds,i,m),v in scores.items() if d==ds and m=='A1']
        bins=np.arange(-5,14)*.025
        counts,_,bars=ax.hist(delta,bins=bins,edgecolor='white',linewidth=.5)
        for j,b in enumerate(bars):
            b.set_facecolor('#406988' if bins[j]>=0 else '#b46240')
        ax.axvline(0,color='black',linewidth=.7)
        ax.set_ylabel('Images')
        ax.text(.95,.82,d,ha='right',va='center',transform=ax.transAxes)
        ax.set_xlim(-.1,.30)
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(length=2)
    axes[1].set_xlabel('PSNR difference, A1 − A5 (dB)')
    axes[1].set_xticks([-.10,-.05,0,.05,.10,.15,.20,.25,.30])
    axes[1].tick_params(axis='x',labelsize=7)
    f.subplots_adjust(hspace=.13)
    f.savefig(out/'paired.pdf',bbox_inches='tight',pad_inches=.02)
    plt.close(f)


def extremes(scores):
    import torch
    import sr_lib as sr
    torch.set_num_threads(3)
    nets={}
    for m,model in [('A1','abl_skip'),('A5','ours')]:
        net=sr.build_model(model,4)
        net.load_state_dict(torch.load(out/'runs'/f'{model}_x4/best.pt',map_location='cpu',weights_only=True))
        nets[m]=net.eval()
    ds='Urban100'
    delta={i:v-scores[d,i,'A5'] for (d,i,m),v in scores.items() if d==ds and m=='A1'}
    rows=[]
    for select in [min,max]:
        i=select(delta,key=delta.get)
        hr=sr.crop_to_scale(sr.load_rgb(root/'测试图'/ds/(i+'.png')),4)
        lr=sr.downscale(hr,4)
        a,b=[sr.to_uint8(sr.super_resolve(net,lr,'cpu')) for net in nets.values()]
        bi=sr.to_uint8(sr.bicubic_up(sr.to_tensor(lr)[None],4)[0])
        # Choose the most different 96-pixel square on a grid with a 16-pixel stride.
        gap=np.abs(sr.rgb_to_y(a)-sr.rgb_to_y(b))
        h,w=gap.shape
        avg,y,x=max((gap[y:y+96,x:x+96].mean(),y,x) for y in range(4,h-99,16) for x in range(4,w-99,16))
        print(i,x,y,avg)
        crops=[image[y:y+96,x:x+96] for image in (hr,bi,a,b)]
        diff=np.clip(gap[y:y+96,x:x+96]*16,0,255).astype('uint8')
        labels=[i]+[f'{scores[ds,i,m]:.2f} dB' for m in ('Keys -0.5','A1','A5')]+['16× difference']
        rows.append(list(zip(crops+[np.repeat(diff[...,None],3,axis=2)],labels)))
    grid('urban_pairs',['Reference','Bicubic','A1','A5','|A1 − A5|'],rows)


def nearest_examples():
    import sr_lib as sr
    import torch
    torch.set_num_threads(3)
    nets=[]
    for method in ['vdsr','ours']:
        net=sr.build_model(method,4)
        net.load_state_dict(torch.load(out/'runs'/f'{method}_x4/best.pt',map_location='cpu',weights_only=True))
        nets.append(net.eval())
    data={(r['image'],r['method']):r for r in csv.DictReader((out/'per_image.csv').open())
          if r['scale']=='4' and r['dataset']=='BSD100'}
    rows=[]
    for name,x,y in [('img_059',272,92),('img_096',77,52)]:
        hr=sr.crop_to_scale(sr.load_rgb(root/'测试图/BSD100'/(name+'.png')),4)
        lr=sr.downscale(hr,4)
        images=[sr.to_uint8(up(sr.to_tensor(lr)[None],4)[0]) for up in (sr.nearest_up,sr.bicubic_up)]
        images.extend(sr.to_uint8(sr.super_resolve(net,lr,'cpu')) for net in nets)
        cells=[(hr[y:y+128,x:x+128],name)]
        for m,pic in zip(['nearest','bicubic','vdsr','ours'],images):
            r=data[name,m]
            assert abs(sr.psnr_y(pic,hr,4)-float(r['psnr']))<.005
            cells.append((pic[y:y+128,x:x+128],f"{float(r['psnr']):.2f} / {float(r['lpips']):.4f}"))
        rows.append(cells)
    grid('nearest',['Reference','Nearest','Bicubic','VDSR','MFERN'],rows)


if __name__=='__main__':
    scores={(r['dataset'],r['image'],r['method']):float(r['psnr_y'])
            for r in csv.DictReader((out/'test_x4.csv').open()) if r['downsample']=='bicubic'}
    gains()
    distribution(scores)
    extremes(scores)
    nearest_examples()
