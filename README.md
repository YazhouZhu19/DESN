<p align="center">
  <img src="docs/figures/header.svg" width="100%" alt="DESN · MR image denoising with a deep image prior">
</p>

<h1 align="center">DESN: An unsupervised MR image denoising network<br>with deep image prior</h1>

<p align="center">
  <a href="https://yazhouzhu19.github.io/"><strong>Yazhou Zhu</strong></a> · Xiang Pan · Tianxu Lv · Yuan Liu · Lihua Li<br>
  <em>Theoretical Computer Science</em> &nbsp;·&nbsp; Volume 880 &nbsp;·&nbsp; Pages 97–110 &nbsp;·&nbsp; 2021
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.tcs.2021.06.005"><strong>Paper ↗</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#published-results">Results</a> &nbsp;·&nbsp;
  <a href="docs/protocol.md">Reproduction notes</a> &nbsp;·&nbsp;
  <a href="#citation">BibTeX</a> &nbsp;·&nbsp;
  <a href="docs/README.zh-CN.md">中文</a>
</p>

**How much can one noisy MR slice tell us about its clean counterpart?** DESN fits a
new encoder–decoder to each observation. A fixed random tensor drives the network.
The noisy slice supplies the training signal. The clean image is reserved for evaluation.

<p align="center">
  <a href="docs/figures/ablation-t2.webp"><img width="96%" src="docs/figures/ablation-t2.webp" alt="Published T2 ablation with magnified regions. From left to right, clean image, noisy observation, MSE, MSE plus structural similarity, and full DESN."></a><br>
  <em>Figure 7 from the paper · T2-weighted BrainWeb slice. The last three columns isolate the contributions of the loss terms.</em>
</p>

> **Reproduction status** · This is a new TensorFlow implementation reconstructed from the article.
> We matched the clean panels in Figures 6–11 to [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/)
> and tested the training pipeline on those slices. The original training files and exact
> noise draws are unavailable. Full 50,000-step scores remain unverified.

## Quick start

Use Python 3.12 in the repository root. The pinned environment runs the TensorFlow 1
graph API through `tf.compat.v1`. The paper used TensorFlow 1.13.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m desn fetch
python -m desn fit --modality T1 --slice 2 --steps 10
```

The last command checks the pipeline. Its output is an early iterate.
Run the same command without `--steps 10` to continue to 50,000 updates.
Each case saves the noisy input, raw prediction and clipped result in `images.npz`,
alongside its configuration, checkpoints, losses and metrics.

| Experiment | Command | Independent fits |
| :--- | :--- | ---: |
| Figure 9, second row | `python -m desn fit --modality T1 --slice 2` | 1 |
| DESN column of Figures 9–11 | `python -m desn benchmark` | 12 |
| Three objectives on the slices in Figures 6–8 | `python -m desn ablate` | 9 |

**Data.** The downloader verifies the raw bytes of all three official BrainWeb volumes.
The row numbers `1, 2, 3, 4` map to axial indices `9, 29, 49, 79` (zero-based).
These indices were inferred by [matching the published panels](docs/slice-matches.txt)
against every slice. The [data protocol](docs/protocol.md#brainweb-data) explains
the orientation, Gaussian noise and limits of this identification.

## Method

<p align="center">
  <a href="docs/figures/architecture.svg"><img width="96%" src="docs/figures/architecture.svg" alt="Five downsampling blocks, five four-channel skip connections and five bilinear upsampling blocks. Read the upper row left to right, then the lower row right to left."></a><br>
  <em>Figure 1, redrawn for the <a href="https://yazhouzhu19.github.io/">author’s website</a>. The decoder starts at 8 × 8 × 4.</em>
</p>

The [network](desn/model.py) compresses a 256 × 256 input to five spatial scales.
At each scale, a skip projection sends four channels to the decoder.
The [objective](desn/objective.py) combines fidelity to the noisy observation
$\hat y$ with a penalty on the output $y=F_\theta(X)$.

$$
\mathcal{L} = \mathcal{L}_{\mathrm{MSE}}(y,\hat y) +
\mathcal{L}_{S}(y,\hat y) + 0.1\,\mathcal{L}_{\mathrm{IE}}(y)
$$

The structural term compares local Gaussian statistics. The entropy term uses the
discrete intensity histogram in the forward pass. Its gradient is an explicit
[reconstruction choice](docs/protocol.md#loss-and-optimization).
Each slice starts with fresh weights and its own Adam state.

## Published results

**Tables 1–4 of the paper** report the following DESN averages over four slices per
modality with additive white Gaussian noise ($\sigma=15$).

| BrainWeb sequence | PSNR (dB) | SSIM | Information entropy | Average gradient |
| :--- | ---: | ---: | ---: | ---: |
| T1-weighted | 33.6917 | 0.8903 | 4.7916 | 0.2097 |
| T2-weighted | 30.5760 | 0.9188 | 5.0285 | 0.2601 |
| Proton density | 32.4971 | 0.9078 | 4.7351 | 0.1778 |

[All published values (CSV)](docs/published.csv) include NLM, BM3D, DIP and DESN.
The comparison methods are included as references. The executable experiments
cover DESN and its loss ablations. New measurements are written separately to
`runs/`. Read the [metric conventions](docs/protocol.md#evaluation) before comparing scores.

## Citation

```bibtex
@article{zhu2021desn,
  title   = {{DESN}: An unsupervised {MR} image denoising network with deep image prior},
  author  = {Zhu, Yazhou and Pan, Xiang and Lv, Tianxu and Liu, Yuan and Li, Lihua},
  journal = {Theoretical Computer Science},
  volume  = {880},
  pages   = {97--110},
  year    = {2021},
  doi     = {10.1016/j.tcs.2021.06.005}
}
```

Please also acknowledge the [BrainWeb creators](https://brainweb.bic.mni.mcgill.ca/brainweb/#references)
when using the simulated data. The figures above come from the
[author’s publication page](https://yazhouzhu19.github.io/).
