# 单幅图像超分辨率实验

Yi Huang · 高级图形与图像处理课程作业

[阅读报告（PDF）](HW4_Report.pdf) · [下载完整作业（RAR）](https://github.com/WDAhyhy/sr-hw4/releases/download/v1.0/HW4_Yi_Huang_12p.rar) · [查看发布文件](https://github.com/WDAhyhy/sr-hw4/releases/tag/v1.0)

实验比较了 3 种插值方法和 7 个神经网络在 2×、3×、4× 放大时的表现。以 Urban100 的 4× 结果为例，在 EDSR-small 上加入双三次跳连并调整残差缩放后，PSNR 从 23.85 dB 提高到 24.48 dB。再加入多尺度卷积等模块后，PSNR 为 24.43 dB。

## 查看实验结果

| 文件 | 内容 |
| --- | --- |
| [主实验](作业/结果图/summary.csv) · [逐图记录](作业/结果图/per_image.csv) | 四个测试集上的 PSNR、SSIM 和 LPIPS |
| [消融与损失函数](作业/结果图/summary_ablation_loss.csv) · [训练日志](作业/结果图/runs) | 模型配置和验证结果 |
| [鲁棒性](作业/结果图/summary_robustness.csv) | 噪声、模糊和 JPEG 压缩 |
| [插值与降采样](作业/结果图/test_x4.csv) · [残差系数](作业/结果图/residual_gain.csv) | 4× 补充实验 |

下载仓库后，在仓库根目录运行以下命令即可复核表 XIII 并生成七张补充实验表格。两条命令只依赖 Python 3 标准库。

```bash
cd 作业
python compare_images.py
python summarize_x4.py
```

## 使用训练好的模型

需要权重和图像时，请下载上方的**完整作业 RAR**。GitHub 的 Code → Download ZIP 仅提供仓库中的文件。完整包另含 29 组权重、219 张测试图、重建图、报告源文件和运行说明。

解压完整包后，进入其中的 `作业` 目录。以下示例先将同一张图缩小四倍，再分别用双三次插值和 A1 模型重建。

```bash
python -m pip install torch numpy Pillow scikit-image
python infer.py 测试图/Set5/img_003.png demo/bicubic.png --scale 4 --method bicubic --degrade
python infer.py 测试图/Set5/img_003.png demo/A1.png --scale 4 --method abl_skip --degrade
```

绘图另需 Matplotlib，计算 LPIPS 需安装 lpips 并下载相应特征网络权重。训练集 [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) 需单独下载。测试图来自 [SelfExSR](https://github.com/jbhuang0604/SelfExSR) 中的 Set5、Set14、BSD100 和 Urban100，数据来源和方法引用见报告。
