<p align="center">
  <img src="figures/header.svg" width="100%" alt="DESN · 利用深度图像先验进行磁共振图像去噪">
</p>

<h1 align="center">DESN · 基于深度图像先验的无监督磁共振图像去噪</h1>

<p align="center">
  <a href="https://yazhouzhu19.github.io/"><strong>Yazhou Zhu</strong></a> · Xiang Pan · Tianxu Lv · Yuan Liu · Lihua Li<br>
  <em>Theoretical Computer Science</em> · 880 · 97–110 · 2021
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.tcs.2021.06.005">论文</a> ·
  <a href="../README.md">English</a> ·
  <a href="protocol.md">实验细节</a> ·
  <a href="slice-matches.txt">切片比对记录</a> ·
  <a href="../README.md#citation">引用</a>
</p>

**仅凭一张含噪 MR 图像，能恢复多少解剖细节？** DESN 为每张切片独立初始化一个编码器与解码器。网络接收固定随机张量，以含噪图像为优化目标。干净切片用于模拟加噪和最终评价，不参与参数更新。

![原文图 7，T2 加权图像的损失消融实验](figures/ablation-t2.webp)

*原文图 7。从左至右为干净切片、含噪切片、仅用均方误差、加入结构相似性损失、再加入信息熵项。*

## 运行

本仓库依据正式论文重新实现。论文使用 TensorFlow 1.13，当前测试环境为 Python 3.12 和 TensorFlow 2.18.1 的 v1 兼容接口。在仓库根目录执行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m desn fetch
python -m desn fit --modality T1 --slice 2 --steps 10
```

最后一行只检查训练流程。去掉 `--steps 10` 后再次运行，可从检查点继续到 50,000 步。每个用例的目录包含模型和 Adam 状态、配置、各项损失、评价指标以及含噪图像和预测结果。

| 任务 | 命令 |
| :--- | :--- |
| 运行图 9–11 的 12 个 DESN 用例 | `python -m desn benchmark` |
| 在图 6–8 对应切片上比较三个损失组合 | `python -m desn ablate` |
| 核查数据、网络、梯度、公式和断点续训 | `python -m unittest discover -v` |

## 数据与复现范围

从 [BrainWeb 官网](https://brainweb.bic.mni.mcgill.ca/brainweb/) 下载 T1、T2 和 PD 三种模拟脑部 MR 体数据。程序校验解压后的原始字节。训练不读取论文插图。

- **论文明确给出**了三种模态、图 9–11 的加性白高斯噪声 σ = 15，以及 Adam 学习率 0.00001、β₁ = 0.9、β₂ = 0.999、熵项权重 0.1 和 50,000 步训练设置。
- **图像比对推断**使用标准正常脑模型、1 mm 层厚、无预置噪声、无强度不均匀性。图 9–11 的四行依次匹配零基索引 9、29、49、79。三个消融实验的干净图均匹配第 29 层。可运行[核查脚本](../tools/verify_slices.py)复查全部 15 个面板。
- **仍有不确定性**。重建噪声与图 9–11 的残差相关，但无法确认逐像素一致。图 6、7 的噪声没有匹配上，消融实验统一使用 σ = 15 做受控比较。填充方式、SSIM 窗口和直方图反向求导等细节见[复现说明](protocol.md)。

## 网络与目标函数

![DESN 编码器、五条跳跃连接和解码器](figures/architecture.svg)

图 1 上排从左向右编码，下排从右向左解码。图 3 从下向上读取，每个上采样块使用两次转置卷积、三次批归一化和一次双线性插值。正文对转置卷积数量的描述有出入，实现遵循图示。

训练使用均方误差、结构相似性损失和信息熵项。式 (26) 的前向值来自离散直方图，反向传播使用相邻灰度级线性分配的近似梯度。式 (27) 保留正号。可设置 `--ie-gradient none` 比较关闭熵项梯度时的行为。

## 论文报告结果

下表按原文表 1–4 转录，各模态均为四张切片的平均值。本仓库已做短程训练验证，尚未完成全部 50,000 步实验。

| 模态 | PSNR (dB) | SSIM | 信息熵 | 平均梯度 |
| :--- | ---: | ---: | ---: | ---: |
| T1 | 33.6917 | 0.8903 | 4.7916 | 0.2097 |
| T2 | 30.5760 | 0.9188 | 5.0285 | 0.2601 |
| PD | 32.4971 | 0.9078 | 4.7351 | 0.1778 |

[完整表格](published.csv)保留了 NLM、BM3D、DIP 和 DESN 的逐片结果及原表均值。代码实现范围为 DESN 及其损失消融。新实验的结果独立保存在 `runs/`。原文未注明计算平均梯度所用的差分算子和强度尺度，当前 AG 数值不能与表 4 直接比较。
