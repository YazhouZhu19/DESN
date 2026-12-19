# Reconstructing the DESN experiments

[Overview](../README.md) · [Article](https://doi.org/10.1016/j.tcs.2021.06.005) · [Panel matches](slice-matches.txt) · [Tables 1–4](published.csv)

This implementation follows the 14-page published article, *Theoretical Computer Science*
880 (2021), pp. 97–110. Three kinds of evidence matter when interpreting a run.

| Evidence | What it establishes |
| :--- | :--- |
| Reported in the article | Architecture diagrams, objective, Adam settings, BrainWeb sequences, four examples per modality, and noise level for Figures 9–11 |
| Inferred from published panels | A specific BrainWeb export, slice indices, orientation and likely shared noise pattern |
| Chosen for this implementation | Padding, initialization, intensity conventions, SSIM support, entropy gradient and evaluation details |

## BrainWeb data

Section 3 specifies simulated human brain MR images from [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/).
Section 3.2 adds white Gaussian noise to clean images. Figures 9–11 give σ = 15.
The protocol uses **no external training set**.

### Retrieve the volumes

```bash
python -m desn fetch --data data/brainweb
```

The [loader](../desn/brainweb.py) requests the [normal model](https://brainweb.bic.mni.mcgill.ca/brainweb/selection_normal.html)
for T1, T2 and PD with the ICBM protocol, 1 mm slices, 0% simulated noise and
0% intensity non-uniformity (`pn0 rf0`). The [export](https://brainweb.bic.mni.mcgill.ca/brainweb/about_data_formats.html)
is gzip-compressed unsigned raw bytes in C order. Each volume has 181 × 217 × 181
voxels (z, y, x). These settings were inferred from matching the figures.

For a manual download, select those settings on the official site and save the
three archives as `T1.rawb.gz`, `T2.rawb.gz` and `PD.rawb.gz` in the data directory.
Run the command again to verify them. Both download and loading check SHA-256
on the **decompressed bytes**. A missing or different volume stops the experiment.

### Verify the anatomy

The paper numbers the displayed examples from 1 to 4. These are figure rows.
The article does not provide absolute indices. We compared each clean panel with
all 181 axial planes in four in-plane orientations. The best matches all reverse
the y axis and preserve the x axis.

| Figure row | Raw z (zero-based) | T1 · Fig. 9 | T2 · Fig. 10 | PD · Fig. 11 |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.997517 | 0.990021 | 0.996970 |
| 2 | 29 | 0.997978 | 0.989371 | 0.996572 |
| 3 | 49 | 0.997424 | 0.988886 | 0.996756 |
| 4 | 79 | 0.997382 | 0.986841 | 0.995924 |

Each score is Pearson correlation after converting the embedded column (a)
image to grayscale and bilinearly resampling it to the 217 × 181 native grid.
The top two scores are closest for PD row 4 (margin 0.002232). The three clean
panels in Figures 6–8 independently match z = 29, including the red annotations.
No PDF pixels enter the optimizer or the evaluation references.

To repeat the check with the published PDF linked on the
[author’s homepage](https://yazhouzhu19.github.io/), run the following from the repository root.

```bash
python -m pip install -r requirements-audit.txt
python tools/verify_slices.py /path/to/1.pdf --data data/brainweb
```

The [script](../tools/verify_slices.py) reads PDF image object names from the
published layout. An author manuscript or reprocessed PDF may have a different
layout. The [recorded output](slice-matches.txt) includes the runner-up plane,
orientation, score and margin. The final status checks slice identity and a
correlation above 0.98. It makes no assertion about exact noise recovery.

### Reconstruct the observation

The original random state is unknown. The published noise patterns in Figures 9–11
are strongly correlated across rows and sequences. A candidate based on a
legacy normal sequence agrees with the spatial pattern in all twelve panels.

1. Start the Park–Miller recurrence at 1144108930. Multiply by 16807 modulo
   2147483647 and map each uniform draw to (−1, 1).
2. Use the first normal variate from each accepted pair in the polar method.
   Fill a 217 × 181 array in column-major order. Reuse the field for each slice.
3. Add 15 times the field to the original byte intensities, clip to [0, 255],
   then divide by 255. Keep the result in floating point.
4. Center the noisy slice on a zero-padded 256 × 256 canvas, with 19 and 20 rows
   above and below, 37 and 38 columns on the left and right. This preserves
   the original pixel grid. Figure 1 gives the canvas size but no resize rule.

The audit also resamples columns (a) and (b) with bicubic interpolation, excludes
colored outlines, and correlates their difference with the simulated noisy-minus-clean
residual. Across Figures 9–11, `noise_r` ranges from **0.8262 to 0.8307**.
The compressed figures cannot establish pixel identity or the original generator.

For Figures 6–8 the corresponding residual correlations are **0.0671, 0.1222
and 0.8336**. Section 3.2 does not specify the ablation noise level separately.
The `ablate` command holds the input, initialization and σ = 15 noise fixed for all
three objectives. This is a controlled comparison on the matched anatomy.
The exact T1 and T2 ablation observations remain unknown.

## Architecture

[Model](../desn/model.py) · [Shape and gradient tests](../tests/test_model.py)

| Diagram | Implemented operations |
| :--- | :--- |
| Fig. 1 | One fixed random 256 × 256 × 1 input. Encoder widths 8, 16, 32, 64, 128. A linear 1 × 1 head returns one channel. |
| Fig. 2 | Two 3 × 3 convolutions with strides 2 and 1. Each is followed by batch normalization and Leaky ReLU. |
| Fig. 3 | Read upward. Input normalization, 3 × 3 transposed convolution, normalization, Leaky ReLU, 1 × 1 transposed convolution, normalization, Leaky ReLU, bilinear upsampling by two. Both strides are one. |
| Fig. 4 | At each level a 3 × 3 convolution projects to four channels, followed by normalization and Leaky ReLU. |

Section 2.1 includes conflicting decoder descriptions. Figure 3 explicitly draws
**two transposed convolutions and three normalizations**. The implementation
uses those operations. The 8 × 8 × 4 skip starts the decoder. Concatenation
gives 132, 68, 36 and 20 channels at the next four resolutions.

Unspecified choices include Glorot-uniform kernels, zero biases, SAME padding,
Leaky ReLU slope 0.2, batch statistics over the current image with ε = 0.001,
and TensorFlow 1 bilinear coordinates with `align_corners=False`. The fixed input
is uniform on [0, 1). The default initialization seed is 42.

## Loss and optimization

[Objective](../desn/objective.py) · [Training loop](../desn/experiment.py) · [Numerical tests](../tests/test_objective.py)

- **Equations 4–17.** Compute mean squared error on each valid patch.
  Evaluate the Gaussian-weighted luminance and contrast-structure factors at
  the center. Average each loss over all valid centers, stride one. The window
  is 11 × 11 with Gaussian standard deviation 1.5, ζ = 1, C₁ = 0.01² and C₂ = 0.03².
  These values and the patch sampling rule are implementation choices.
- **Equations 26–27.** Evaluate the discrete entropy as −Σ p log p over occupied
  bins of the output on the full canvas. Use 256 rounded levels after clipping
  to [0, 1] and natural logarithms. Keep the printed **positive** coefficient
  +0.1. Minimizing this term penalizes higher entropy, despite the prose about
  retaining texture. No sign reversal is applied.
- **Backward pass.** A discrete histogram has zero derivative almost everywhere.
  With `--ie-gradient linear`, distribute each value between adjacent bins for
  backpropagation only. The scalar in the forward pass remains the hard-bin
  entropy. With `--ie-gradient none` the histogram contributes only to the
  reported loss. Use a fresh `--output` directory for this sensitivity check.
  The authors did not document a histogram gradient.
- **Section 3.1.** Adam, learning rate 0.00001, β₁ = 0.9, β₂ = 0.999,
  50,000 updates per image. Section 2.1 and the experiment settings specify
  Adam, while the derivation around Eq. 25 describes SGD. We follow Section 3.1
  and differentiate the complete network by automatic differentiation.

Every fit starts a new graph. Only the fixed random input and the noisy observation
enter training. The reference is used to synthesize the observation and, after fitting,
to compute metrics in a separate graph. No reference score selects a checkpoint.

## Evaluation

We crop away the padding and clip predictions to [0, 1]. The evaluation field
is the full 217 × 181 slice. PSNR uses unit peak. SSIM uses the training window.
IE is reported in nats. Average gradient (AG, Eq. 28) averages the Euclidean
magnitude of horizontal and vertical forward differences with zero outward
differences at the image boundary.

**AG is sensitive to the derivative operator and intensity scale.** The paper
does not specify these details. For example, the matched clean T1 row 1 has
AG 0.0428 in our convention. At 33.5816 dB the triangle inequality gives
an AG upper bound of 0.1021 under this same convention, whereas Table 4
reports 0.2054. Each forward difference has operator norm at most two, so the
increase in AG is at most 2√2 times the unit-range RMSE. Local AG values
therefore cannot be compared directly to Table 4. We apply no fitted scale factor.

[Published values](published.csv) preserve all printed digits, including means
that differ in the last decimal from the average of the four rounded entries.
The comparison methods are transcribed from the paper. No baseline outputs or
published values are loaded into training.

## Running and resuming

```bash
python -m unittest discover -v
python -m desn benchmark --steps 3 --output runs/check
python -m desn benchmark --output runs/check
python -m desn ablate
```

The second benchmark invocation resumes to 50,000 total steps per slice. Each
case has its own checkpoint with optimizer slots and step count. The loader
checks the fixed tensor, target, seed, TensorFlow version and objective before
resuming. Use a separate output directory after changing the model or protocol.
Only the two most recent checkpoints are retained by each active saver.

| Output | Contents |
| :--- | :--- |
| `config.json` | Input and target hashes, optimizer settings, seed and objective |
| `loss-*.json` | Post-update loss terms at checkpoint steps |
| `images.npz` | Native-size `noisy`, unclipped `raw` and clipped `denoised` arrays |
| `result.json` | Volume and noisy slice hashes, coordinates, run settings and metrics |
| `*.csv` | Measured per-case metrics and, for the benchmark, four-slice means |

## Data acknowledgments

BrainWeb is maintained at the McConnell Brain Imaging Centre, Montreal
Neurological Institute, McGill University. See the
[provider’s suggested citations](https://brainweb.bic.mni.mcgill.ca/brainweb/#references),
including Cocosco et al. (1997), Kwan et al. (1996, 1999) and Collins et al. (1998).
Volumes and the article PDF are obtained separately and are excluded from Git.
