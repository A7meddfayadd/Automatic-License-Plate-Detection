# Spatial Enhancement (Work Package 3)

*Author: haneen (Enhancement Engineer). Section for the team report; figure
and table numbers are local (E1, E2, ...) and are renumbered when the sections
are merged. Every number below is reproduced by `python -m src.enhancement_study`,
`python -m src.enhancement_ablation` and `python -m unittest discover -s tests`.*

## Role in the pipeline

The enhancement stage sits between the image loader and the gradient stage.
It receives the grayscale image as `uint8` in 0-255 from
`src.data.load_image(path, color=False)` and returns a `uint8` image of the same
size, so any stage after it can be swapped without changing data types. All
methods are implemented in `src/enhancement.py`; four of them are written in
NumPy and checked against OpenCV (Table E1).

## Methods

**Grayscale conversion.** `Y = 0.299 R + 0.587 G + 0.114 B` (ITU-R BT.601,
the weights OpenCV uses), rounded to the nearest integer. *Hand-worked:*
(R, G, B) = (100, 150, 200) gives 29.9 + 88.05 + 22.8 = 140.75 -> 141, which the
code prints. OpenCV evaluates the same formula in 14-bit fixed point, so the
two differ by at most one gray level (35 of 209 development images identical,
maximum difference 1).

**Point transformations** map every gray level `r` to `s = T(r)` through a
256-entry look-up table: negative `s = 255 - r`; log `s = c log(1 + r)` with
`c = 255 / log 256`; gamma `s = 255 (r / 255)^gamma`; contrast stretching
between the 2nd and 98th percentiles `a, b`: `s = 255 (r - a) / (b - a)`,
clipped; and histogram equalization
`s_k = round((cdf(k) - h(k0)) * 255 / (N - h(k0)))`, where `k0` is the darkest
level present. Percentiles are used for the stretch so that a few saturated
pixels cannot cancel it. *Hand-worked equalization* on the 3 x 3 patch
`[[1,1,2],[2,2,3],[3,3,3]]`: N = 9, h(k0) = 2, scale = 255 / 7 = 36.43, so
level 2 (cdf 5) -> (5 - 2) x 36.43 = 109.3 -> 109 and level 3 (cdf 9) -> 255;
the output `[[0,0,109],[109,109,255],[255,255,255]]` matches the code and is
identical to `cv2.equalizeHist` on all 209 development images.

**Smoothing.** All linear filters use one NumPy correlation `filter2d`, which
adds one shifted copy of the padded image per kernel weight. The image is
padded by `r = k // 2` pixels with reflect-101 borders (`dcb|abcd|cba`, the
OpenCV default), so the output keeps the input size:
`(N - k + 2r) / 1 + 1 = N`. The mean filter uses `ones(k, k) / k^2`
(*hand-worked:* centre of the patch above = 20 / 9 = 2.22 -> 2). The Gaussian
kernel is the outer product of `g(x) = exp(-x^2 / 2 sigma^2)`, normalised to sum 1,
with OpenCV's default `sigma = 0.3((k - 1)/2 - 1) + 0.8` (0.8 for 3 x 3, giving
1-D weights [0.239, 0.522, 0.239]). The median filter takes the middle value of
each `k x k` window (*hand-worked:* sorted centre window 1 1 2 2 **2** 3 3 3 3
-> 2) and uses replicated borders, as `cv2.medianBlur` does.

**Sharpening.** The Laplacian kernel `[[0,1,0],[1,-4,1],[0,1,0]]` gives the
second derivative; sharpening subtracts it, `g = f - lap(f)`, because the
kernel centre is negative (*hand-worked:* centre of the patch = 1 + 3 + 2 + 3 -
4 x 2 = 1, sharpened value 2 - 1 = 1). Gradient sharpening adds the Sobel
magnitude, `g = f + w |grad f|` (*hand-worked:* gx = 3, gy = 7,
|grad| = sqrt(58) = 7.62).

**Table E1.** NumPy implementations against the library (unit tests and dev
images).

| NumPy function | Library reference | Agreement |
|---|---|---|
| `to_grayscale` | `cv2.cvtColor(RGB2GRAY)` | max difference 1 level |
| `histogram_equalization` | `cv2.equalizeHist` | identical (`np.array_equal`), 209/209 dev images |
| `filter2d` | `cv2.filter2D` (float, reflect-101) | max difference < 1e-9 |
| `median_filter` | `cv2.medianBlur` | identical for k = 3, 5, 7 |
| mean / Gaussian (uint8) | `cv2.blur` / `cv2.GaussianBlur` | max difference 0 / 1 level (OpenCV rounds in fixed point) |
| Laplacian, Sobel | `cv2.Laplacian`, `cv2.Sobel` | max difference < 1e-9 |

## Experiments (development split only)

**E-1. Point transformations.** Each method was applied to the 209
development scenes and the gray-level standard deviation (contrast), its 5th
percentile (the low-contrast tail), the mean gray level and the histogram
entropy were averaged (Table E2, Fig. E1).

**Table E2.** Point transformations on the development split.

| Method | Mean std | p05 std | Brightness | Entropy (bits) |
|---|---:|---:|---:|---:|
| original | 66.3 | 48.5 | 109.9 | 7.40 |
| negative | 66.3 | 48.5 | 145.1 | 7.40 |
| log | 41.6 | 22.8 | 200.7 | 6.35 |
| gamma 0.6 | 59.6 | 42.9 | 144.1 | 7.12 |
| gamma 1.5 | 67.2 | 45.8 | 83.9 | 7.00 |
| contrast stretch 2-98 % | 74.4 | 60.0 | 110.5 | 7.28 |
| histogram equalization | 74.9 | 73.0 | 127.2 | 7.16 |

![Fig. E1](../../experiments/figures/enh_04_point_operations.png)

*Fig. E1. Image and histogram after each point transformation for the
lowest-contrast (Cars331) and the darkest street photo (Cars102) of the
development split.*

The negative only inverts the levels, so contrast and the Sobel magnitude are
unchanged. Log and gamma 0.6 brighten (useful for dark scenes such as Cars102)
but compress the bright range and lower contrast on this mostly mid-to-bright
dataset; gamma 1.5 does the opposite. Contrast stretching corrects the
low-contrast tail (p05 48.5 -> 60.0) without moving the brightness.
Histogram equalization gives the highest and most uniform contrast but pushes
every image to mid-gray, merges gray levels (entropy 7.40 -> 7.16) and
amplifies texture in road and foliage (Cars331). Contrast stretching is
therefore the preferred point transformation for contrast, with equalization as
the stronger alternative; experiment E-3 shows that neither raises plate IoU in
a gradient pipeline.

**E-2. Smoothing kernel-size study.** Each clean development image was
degraded with `src.data.degrade_image` (Gaussian sigma 10/20/30 and
salt-and-pepper 2/5/10 %, seed 42 + scene index), filtered with mean, Gaussian
and median filters of size 3, 5 and 7, and compared with the clean image by
PSNR = 10 log10(255^2 / MSE). One factor was changed at a time; the 54 runs are
logged as `W11-ENH-*` in `experiments/experiment_log.csv`.

**Table E3.** Best filter per noise setting (mean PSNR over 209 dev scenes).

| Noise | Level | Noisy input (dB) | Best filter | PSNR (dB) | Gain (dB) |
|---|---|---:|---|---:|---:|
| Gaussian | sigma 10 | 28.36 | Gaussian 3x3 | 29.55 | +1.19 |
| Gaussian | sigma 20 | 22.52 | Gaussian 3x3 | 27.30 | +4.79 |
| Gaussian | sigma 30 | 19.19 | Gaussian 3x3 | 25.19 | +6.00 |
| Salt-and-pepper | 2 % | 21.78 | median 3x3 | 30.12 | +8.34 |
| Salt-and-pepper | 5 % | 17.79 | median 3x3 | 29.66 | +11.87 |
| Salt-and-pepper | 10 % | 14.77 | median 3x3 | 28.65 | +13.88 |

![Fig. E2](../../experiments/figures/enh_01_kernel_size_study.png)

*Fig. E2. Mean PSNR against kernel size for each filter and noise setting;
the dashed line is the unfiltered noisy input.*

![Fig. E3](../../experiments/figures/enh_02_smoothing_examples.png)

*Fig. E3. Plate region of Cars233 after each 5 x 5 filter: the mean filter
over-smooths the characters, the median removes impulses but rounds the
strokes.*

Three results stand out. (i) The 3 x 3 kernel wins in every setting and PSNR
falls as k grows: a median plate is only 69 x 25 px with strokes a few pixels
wide, so larger windows remove real detail faster than noise. (ii) For
Gaussian noise the Gaussian filter beats the mean filter because its weights
favour the centre pixel; at sigma 10 the 3 x 3 mean filter (27.64 dB) is even
worse than not filtering (28.36 dB). (iii) For salt-and-pepper noise only the
median works (+8 to +14 dB): linear filters spread each 0/255 impulse over the
window instead of removing it. Runtime is small (Gaussian 3 x 3 about 9 ms,
median 3 x 3 about 20-26 ms per image in NumPy).

**E-3. Ablation: plate IoU with and without enhancement.** Every
development scene (clean, Gaussian sigma 20, salt-and-pepper 5 %, seed 42 +
scene index) was passed through one enhancement variant and then through each
localization pipeline; only the variant changes inside a column. Besides the two
Week-10 baselines, which threshold raw intensity, a *proxy Pipeline A* built
only from merged modules is used, as in Week 11:
|Sobel gx| -> Otsu threshold -> morphology (closing 15 x 3, opening 3 x 3,
plate-shaped boxes, from the morphology study). The proxy has no smoothing of
its own, so the variant "none" is Pipeline A without enhancement. The runs on
all seven pipelines are logged as `W11-ENH-ABL-*` (189 rows).

**Table E4.** Mean plate IoU on the development split (hit rate at IoU >= 0.5
in brackets) for the proxy Pipeline A.

| Enhancement | Clean | Gaussian sigma 20 | Salt-and-pepper 5 % |
|---|---:|---:|---:|
| none | 0.201 (0.230) | 0.113 (0.129) | 0.000 (0.000) |
| Gaussian 3x3 | **0.245 (0.268)** | **0.213 (0.239)** | 0.004 (0.000) |
| median 3x3 | 0.197 (0.225) | 0.197 (0.230) | **0.206 (0.239)** |
| contrast stretch | 0.191 (0.220) | 0.111 (0.124) | 0.000 (0.000) |
| stretch + Gaussian 3x3 | 0.239 (0.263) | 0.212 (0.234) | 0.004 (0.000) |
| histogram equalization | 0.161 (0.172) | 0.048 (0.053) | 0.001 (0.000) |
| Laplacian sharpening | 0.196 (0.225) | 0.000 (0.000) | 0.042 (0.024) |
| gradient sharpening | 0.174 (0.191) | 0.082 (0.077) | 0.010 (0.010) |
| Gaussian 3x3 + Laplacian | 0.184 (0.206) | 0.104 (0.110) | 0.000 (0.000) |

![Fig. E5](../../experiments/figures/enh_05_ablation_iou.png)

*Fig. E5. Mean IoU after each enhancement variant for the two baselines and
the proxy Pipeline A (note the different y-axis scales).*

The ablation confirms the PSNR study with the task metric. Gaussian 3 x 3
raises IoU on clean images (+0.044) and almost doubles it under Gaussian noise
(0.113 -> 0.213), because the Sobel derivative amplifies noise and the Otsu
threshold then keeps noise edges that the closing merges with the plate. Under
salt-and-pepper noise the pipeline fails without enhancement (IoU 0.000): every
impulse becomes a strong edge. Only the median filter removes the impulses and
recovers IoU 0.206; Gaussian smoothing spreads them instead (0.004). Point
transformations do not help: the gradient followed by an Otsu threshold is
almost unchanged by a monotonic stretch (-0.010), and histogram equalization
amplifies background texture and lowers IoU in every setting (-0.040 on clean,
-0.065 under Gaussian noise). On the intensity-threshold baselines the mean IoU
never exceeds 0.061 whatever the variant, as expected for pipelines that select
the largest bright region rather than the plate.

**Sharpening comparison.** The last three rows of Table E4 test Laplacian
sharpening `g = f - lap(f)`, gradient sharpening `g = f + 0.25 |grad f|`, and
the Laplacian after Gaussian 3 x 3. The defect they correct is blur: in Fig. E6
the Laplacian makes the strokes of the plate crisper and nearly doubles the mean
|gx| of the image, at the cost of more pixels clipped at 0 or 255. Gradient
sharpening only adds brightness, so it thickens the bright characters and closes
the gaps between them. Neither helps localization:

- *Clean images:* the Laplacian changes almost nothing (-0.005; 47 images better,
  60 worse) and gradient sharpening lowers IoU (-0.027). Stronger edges appear
  in the background as well as on the plate, and the Otsu threshold follows
  the overall edge strength, so the plate does not stand out more.
- *Gaussian noise:* the second derivative amplifies pixel noise, the closing
  joins the noise edges over the image, and no scene improves (0.113 -> 0.000).
  Gradient sharpening loses less (-0.031) because the Sobel kernel smooths along
  the edge.
- *Salt-and-pepper noise:* the Laplacian gives a small rise (0.000 -> 0.042), far
  below the median filter (0.206), so it is not a repair for impulses.
- *Smoothing first* does not rescue it: Gaussian + Laplacian stays below Gaussian
  alone on clean (0.184 against 0.245) and noisy images (0.104 against 0.213),
  because the sharpening restores part of the noise the Gaussian removed.

![Fig. E6](../../experiments/figures/enh_06_sharpening.png)

*Fig. E6. Plate region, histogram of the whole image and |Sobel gx| of Cars233
after each sharpening variant; the |gx| panels share one scale, and so do the
histograms.*

**The same ablation on the real pipelines.** After integration the command was
repeated on Pipelines A, B and C and on the final pipeline (Table E5).

**Table E5.** Mean plate IoU of the first box on the development split.

| Pipeline | Enhancement | Clean | Gaussian sigma 20 | Salt-and-pepper 5 % |
|---|---|---:|---:|---:|
| A | none | 0.091 | 0.079 | 0.000 |
| A | Gaussian 3x3 | 0.071 | 0.067 | 0.011 |
| A | median 3x3 | 0.071 | 0.088 | 0.076 |
| B | none | 0.220 | 0.206 | 0.010 |
| B | median 3x3 | 0.214 | 0.189 | 0.210 |
| B | histogram equalization | 0.168 | 0.111 | 0.032 |
| final | none | 0.402 | 0.358 | 0.373 |
| final | Gaussian 3x3 | 0.377 | 0.355 | 0.138 |
| final | contrast stretch | 0.405 | 0.349 | 0.373 |
| final | histogram equalization | 0.342 | 0.287 | 0.302 |
| final | Laplacian sharpening | 0.369 | 0.105 | 0.333 |

Two findings of the proxy hold everywhere: only the median repairs
salt-and-pepper noise (Pipeline B 0.010 -> 0.210), and histogram equalization
always costs IoU. One does not: Gaussian smoothing helped the proxy on clean
images but lowers Pipeline A, which uses the Sobel magnitude and returns its
largest candidate. Pipelines B, C and the final one already contain a Gaussian
3 x 3 filter, so a second smoothing only removes detail. The final pipeline
checks for impulses and applies the median only when it finds them, which is
why its score without extra enhancement stays at 0.373 under salt-and-pepper
noise.

## Decision

The gradient pipeline smooths with **Gaussian 3 x 3** before the Sobel gradient, because
the noise in the raw photos is Gaussian-like (Week-10 residual sigma about
13.6) and it gives the highest IoU on clean and Gaussian-noise images (Table
E4); **median 3 x 3** replaces it when impulse noise is expected. No point
transformation is added: contrast stretching does not change the gradient
result and histogram equalization lowers IoU.
Sharpening is not used before the gradient stage: no sharpening variant beats
Gaussian 3 x 3 on clean or Gaussian-noise images, and the Laplacian fails
completely under Gaussian noise (Table E4). Fig. E4 shows
the input and the Sobel magnitude with and without the chosen filter: the
background texture weakens while the plate edges remain.

![Fig. E4](../../experiments/figures/enh_03_pipeline_a_before_after.png)

*Fig. E4. Pipeline A enhancement stage on Cars233: grayscale input and
Gaussian 3 x 3 output (`uint8` 0-255), and their Sobel magnitudes (float).*

## Limitations

PSNR measures closeness to the clean image, not whether the plate is found,
and the "clean" photos already contain their own noise; the ablation (E-3)
therefore uses IoU. On the real Pipeline A the recommended Gaussian filter does
not raise IoU (Table E5), so the recommendation holds for pipelines based on
`|gx|`, not in general. The impulse check that switches to the median uses one
fixed limit (0.3 % of the pixels), set from the development images and not
tuned further. Sharpening was tested at one strength per method
(Laplacian 1.0, gradient 0.25); weaker settings were not tuned.

*Use of AI tools: an AI coding assistant (Claude) helped draft parts of the
code and of this text; all code was reviewed, tested and run by the author.*
