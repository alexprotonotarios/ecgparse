# ECGParse

Convert scanned ECGs, photographed paper ECGs, or PDFs into calibrated 12-lead
signals, a diagnostic overlay on the original image, and a clean ECG-paper
render. ECGParse runs locally via a CLI or a Python / JavaScript / TypeScript
API with no cloud upload during digitization.

- **Pure MIT-licensed neural stack (`v1.0.0`):**
  - **Default Fast Solo (`--quality fast`, `~434.2 MB` / `414.1 MiB` fp16):**
    3-stage clean-room pipeline — **`ECGParseGridRectifierV6`** (`208.7 MB`,
    `ConvNeXt-Base` high-resolution `1440×1824` sub-pixel 3D grid rectifier
    with Bayesian heteroscedastic thin-plate-spline warping),
    `ECGParseGridAlignerV10.1` (`10.6 MB`, dual-pass full-page sub-5-mm
    pinch-roller & raster-beat aligner), and
    **`ECGParseGridFormerV7.4 ConvNeXt-Base`** (`214.9 MB`, full-row lead
    decoder with exact-cycle `5-mm` Pass-2 quadrature).
  - **Optional Flagship Ensemble (`--quality flagship`, `+214.5 MB` / `648.7 MB`
    / `618.6 MiB` total fp16):** Adds
    **`ECGParseGridFormerV7.4 SwinV2-Base`** (`214.5 MB`) for dual-backbone
    (`0.60 ConvNeXt-Base + 0.40 SwinV2-Base`) waveform decoding and
    cross-backbone disagreement uncertainty gating.
  - Trained exclusively on open-license `CC0-1.0` / `CC-BY-4.0` data (`347,450`
    open ECG waveforms, calibrated synthetic paper renders, and `CC-BY-4.0`
    real ECG images used solely for self-supervised equivariance; zero
    `CC BY-ND`, `CC BY-SA`, or non-commercial datasets).
- **Fast local execution with zero accuracy sacrifice:**
  - **Automatic device selection (`--device auto`, default):** Automatically
    uses Apple Silicon MPS on `darwin-arm64` when available and CPU on
    `linux-x64` (explicit `--device cpu` or `--device mps` overrides are still
    supported).
  - **Single-read cryptographic integrity verification:** Single-shot calls
    verify the exact `.pt` checkpoint bytes as they load in-process alongside
    in-process RapidOCR ONNX SHA-256 verification, eliminating redundant
    subprocess doctor probes and double-reads on every call while preserving
    strict fail-closed integrity.
  - **Persistent warm `Digitizer` sessions:** Use `with Digitizer(...) as d:`
    (or `async with` in Python) or `new Digitizer({ ..., keepWarm: true })`
    with `await d.close()` in JavaScript/TypeScript to keep models and OCR
    loaded across consecutive ECGs.
  - **Bit-exact PyTorch inference optimizations:** Direct
    `F.scaled_dot_product_attention`, divider-free Black-K NCC skipping, shared
    2-backbone Pass-1 quadrature & incremental cache release, native MPS
    `F.grid_sample` inference warps, cached tall-QRS 1D refinement rescue,
    single-pass primary ConvNeXt decoding, and concurrent deterministic macOS
    OCR.
- **Multi-layout and native PDF support:** Routes planar and curved `3×4+1r`,
  `3×4+3r`, `6×2`, `Cabrera 6×2` (with automatic `-aVR` polarity inversion), and
  `12×1` pages, including tight top-edge row-0 label recovery, and extracts
  traces losslessly from native vector PDFs.
- **Clinical-fidelity safeguards & fail-closed refusal:** Corroborated physical
  speed/gain calibration (`25 mm/s`, `10 mm/mV`), Beer-Lambert ink-witness gap
  checks (occluded or missing segments stay missing rather than being
  fabricated), localized tall-QRS vertical rescue (`> 3.0 mV`), pre-projection
  Einthoven & short-vs-long lead II physics checks, calibrated `[0, 1]`
  uncertainty scoring (`uncertaintyScore01`), and an explicit fail-closed
  `refuseAutomaticInterpretation` gate with structured `refusalReasons`.
- **Standard local exports:** Untouched source copy, canonical 500 Hz 12-lead
  CSV, compact lead-segment CSV, uncertainty CSV, PhysioNet WFDB (`.hea` +
  `.dat`), structured JSON (`downstream-ecg.json`), source overlay PNG, clean
  ECG-paper render PNG, and provenance metadata.

## Accuracy and evaluation (`v1.0.0`)

`v1.0.0` promotes the verified pure-MIT (`0%` restricted-dataset overlap)
**`ECGParseGridRectifierV6` + `ECGParseGridAlignerV10.1` +
`ECGParseGridFormerV7.4`** stack (`runtimeId: ecgparse-1.0.0-mit`), together
with tight-rectified row-0 top-edge multi-character OCR recovery and
high-contrast multi-vendor grid masking.

### Prospective single-shot unseen hospital cohort (`n = 120`: `60` scans, `60` phone photos)

Evaluated in a pre-registered, single-shot blinded prospective study on `120`
never-touched hospital ECGs (`60` flatbed scans + `60` mobile phone photographs,
`1,440` leads; all model weights and code committed before acquiring any image
or truth bytes, and all `480` predicted CSV SHA-256 digests verified before
downloading truth):

| Model | Licence & size | Exact layout (`/120`) | Strict pass (`/120`, `scans` / `photos`) | Strict leads (`/1,440`) | Median RMSE (`scans` / `photos`) | Feature pass | Unflagged material errors | Clinical interval MAE (`HR` / `QRS` / `QT` / `QTc` / `ST`) · `T-pol` · `LVH` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **ECGParse `v1.0.0` (`flagship`, 2-backbone)** | MIT · `~648.7 MB` | `120/120` (`100%`) | `35/120` (`12` / `23`) | `1,171` (`81.3%`) | `14.27 µV` (`15.13` / `13.40`) | `93.94%` (`2` cov) | **`2/120` (`1.7%`)** | **`0.35 bpm` / `3.40 ms` / `2.74 ms` / `3.57 ms` / `5.78 µV`** · **`98.8%`** · **`119/120`** |
| **ECGParse `v1.0.0` (`fast`, default)** | MIT · `~434.2 MB` | `120/120` (`100%`) | `31/120` (`9` / `22`) | `1,161` (`80.6%`) | `14.40 µV` (`15.36` / `13.44`) | `93.77%` (`14` cov) | **`2/120` (`1.7%`)** | **`0.35 bpm` / `3.43 ms` / `4.73 ms` / `5.79 ms` / `4.80 µV`** · `98.6%` · **`119/120`** |
| *External ref:* `CoaT+VGG19` (`Hengck23+Dang`)¹ | Non-MIT · `~1.19 GB` (`3×4`-only) | N/A (`3×4` hardcoded) | `60/120` (`27` / `33`) | `1,245` (`86.5%`) | `12.30 µV` (`13.10` / `11.75`) | `95.91%` | `5/120` (`4.2%`) | `0.41 bpm` / `4.07 ms` / `4.72 ms` / `6.40 ms` / `10.62 µV` · `98.0%` · `116/118` |
| *Open peer:* `Open-ECG-Digitizer` | CC BY-SA 4.0 | — | `0/120` (`0` / `0`) | `56` (`3.9%`) | `63.99 µV` (`53.21` / `121.35`) | `33.18%` | `117/120` (`97.5%`) | `2.32 bpm` / `23.13 ms` / `40.24 ms` / `45.89 ms` / `29.60 µV` · `87.0%` · `63/63` |

- **Clinical fidelity, safety & open-source leadership:** On untouched hospital
  ECGs, ECGParse `v1.0.0` achieved `120/120` (`100%`) exact layouts, cut
  unflagged material errors by `2.5×` vs. `CoaT+VGG19` (`2/120` vs. `5/120`) and
  `58.5×` vs. `Open-ECG-Digitizer` (`117/120`), outperformed `CoaT+VGG19` on all
  `7/7` clinical interval & morphology endpoints (`QT −42%`, `QTc −44%`, `ST MAE
  −46%` to `−55%`), and outperformed `Open-ECG-Digitizer` on `119/120` cases
  (`p < 1e-20`). Between presets, `flagship` beat `fast` on `71/120` vs.
  `45/120` cases (`Wilcoxon p = 0.0071`), `+4` strict cases (`35` vs. `31`),
  `−30` failed features (`p = 0.019`), and `−42%` QT MAE (`2.74` vs. `4.73 ms`).
- **Honest sample-level trade-off vs. `CoaT+VGG19`:** On hardcoded `3×4+1r`
  sheets, non-MIT `CoaT+VGG19` remains ahead on strict sample-level timing
  (`60/120` vs. `35/120`, median `12.30` vs. `14.27 µV`; on the `116/120`
  non-artifact subset `12.15` vs. `14.12 µV`). Per-lead timing jitter is
  statistically indistinguishable (`p = 0.733`), whereas slow global page-level
  horizontal drift (`commonSd 0.621` vs. `0.346` samples at 500 Hz,
  `p = 0.0004`) explains the remaining gap and is the primary target for future
  full-width architectures. One `+76 ms`-shifted phone photo (`r = 0.9915`,
  `33.50 µV` wide-lag, automatically flagged `usable_with_warnings`) accounted
  for `71%` of the feature-failure delta.

### Complete external multi-capture evaluation (`n = 660` real & degraded multi-vendor ECGs)

Evaluated strictly read-only (`v1.0.0` Linux RapidOCR-only, zero training
overlap) across all **`660/660`** ECGs (`110` per capture modality) in the
public multi-vendor multi-layout dataset spanning digital renders, flatbed
scans, iPhone photographs, screen photographs, `8×` downscaled low-resolution
sheets, and crumpled paper photographs:

| Subset / capture family (`n`) | Completed (`fail %`) | Exact layout | `v1.0.0 fast` wide-lag (`±500`) med RMSE (`PCC` / `SNR` / `pass %`) | `v1.0.0 flagship` wide-lag (`±500`) med RMSE (`PCC` / `SNR` / `pass %`) | `v1.0.0 flagship` Selective-QA (`refuse=false`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All cases (`660`)** | `652/660` (`1.2%`) | `610/660` (`92.4%`) | **`19.48 µV`** (`0.9944` / `+19.19 dB` / **`73.3%`**) | `19.84 µV` (`0.9940` / `+18.86 dB` / `72.7%`) | `288/660` (`13.19 µV`, PCC `0.9968`, **`98.6%` pass**) |
| **4 clinical modalities combined (`440`)** | **`438/440` (`0.45%`)** | **`428/440` (`97.3%`)** | **`14.04 µV`** (`0.9967` / `+21.68 dB` / **`91.4%`**) | `14.52 µV` (`0.9965` / `+21.44 dB` / `90.2%`) | `276/440` (`12.91 µV`, **`99.3%` pass**) |
| Flatbed scans (`110`) | `110/110` (`0.0%`) | `108/110` | `14.01 µV` (`0.9964` / `+21.27 dB` / `94.5%`) | `13.81 µV` (`0.9965` / `+21.35 dB` / `93.6%`) | `75/110` (**`100.0%` pass**) |
| Digital renders (`110`) | `110/110` (`0.0%`) | `109/110` | `10.73 µV` (`0.9977` / `+23.45 dB` / `93.6%`) | `11.04 µV` (`0.9977` / `+23.33 dB` / `91.8%`) | `74/110` (**`100.0%` pass**) |
| iPhone photographs (`110`) | `109/110` (`0.9%`) | `106/110` | `14.30 µV` (`0.9968` / `+21.86 dB` / `91.8%`) | `14.79 µV` (`0.9967` / `+21.54 dB` / `89.1%`) | `71/110` (`98.6%` pass) |
| Screen photographs (`110`) | `109/110` (`0.9%`) | `105/110` | `16.43 µV` (`0.9950` / `+19.87 dB` / `85.5%`) | `16.71 µV` (`0.9951` / `+20.01 dB` / `86.4%`) | `56/110` (`98.2%` pass) |
| `8×` downscaled low-res (`110`) | `104/110` (`5.5%`) | `86/110` | `39.87 µV` (`0.9785` / `+13.28 dB` / `54.5%`) | `39.90 µV` (`0.9803` / `+13.50 dB` / `54.5%`) | `4/110` (`75.0%` pass) |
| Crumpled paper photos (`110`) | `110/110` (`0.0%`) | `96/110` | `69.60 µV` (`0.9313` / `+8.39 dB` / `20.0%`) | `68.77 µV` (`0.9307` / `+8.34 dB` / `20.9%`) | `8/110` (`87.5%` pass) |

Across all `660` cases, `v1.0.0` reduced overall failure rate to `1.2%` (`0.45%`
across the `440` standard clinical capture modalities; `0.7%` on single-page
ECGs), drove both `fast` (`19.48 µV`) and `flagship` (`19.84 µV`) below
`20 µV` overall median RMSE (`14.04` / `14.52 µV` across the 4 clinical
modalities), and achieved `98.6%` overall (`99.3%` clinical; `100%` on both
scans and digital renders) Selective-QA pass rate when
`refuseAutomaticInterpretation` is `false` (`fast` Selective-QA: `97.5%`
overall / `99.0%` clinical).

### Real physical ECG development set (`n = 40`: `20` scans, `20` phone photos)

Evaluated across the `40` real hospital development ECGs (`20` flatbed scans +
`20` mobile photographs; `40/40` completed, `0` failures, `5,285` assessed
morphological features, zero training overlap with ECGParse):

| Model | Weight licence & size | Supported layouts | Strict pass (`/40`) | Strict leads (`/480`) | All-12 pass (`/40`) | Feature pass | Median RMSE: all (`scans` / `photos`) | Mean RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ECGParse `v1.0.0` (`fast`, default)** | MIT · `~434.2 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | **`21/40` (`9/20` / `12/20`)** | `437/480` | `39/40` | `98.39%` (`5,200/5,285`) | `13.12 µV` (`14.88` / `10.57`) | `13.28 µV` |
| **ECGParse `v1.0.0` (`flagship`, 2-backbone)** | MIT · `~648.7 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | **`21/40` (`9/20` / `12/20`)** | `435/480` | `39/40` | `98.35%` (`5,198/5,285`) | `13.22 µV` (`15.17` / `10.51`) | `13.24 µV` |
| ECGParse `v0.8.0` (`fast`) | MIT · `~344.7 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `20/40` (`8/20` / `12/20`) | `437/480` | `39/40` | `98.49%` (`5,205/5,285`) | `12.96 µV` (`14.91` / `10.59`) | `13.33 µV` |
| ECGParse `v0.8.0` (`flagship`) | MIT · `~559.2 MB` (`CC0` / `CC-BY-4.0`) | Universal (planar & curved) | `20/40` (`9/20` / `11/20`) | `435/480` | `39/40` | `98.32%` (`5,196/5,285`) | `13.16 µV` (`15.19` / `10.62`) | `13.38 µV` |
| *External ref:* `CoaT+VGG19` (`Hengck23+Dang`)¹ | Non-MIT / unverified · `~1.19 GB` | `3×4+1r` only | `21/40` (`9/20` / `12/20`) | `448/480` | `39/40` | `98.66%` (`5,214/5,285`) | `11.96 µV` (`12.74` / `10.32`) | `12.08 µV` |

- ¹ **External research ceiling only — not bundled in or used to train ECGParse.**
  Combines publicly shared Kaggle PhysioNet ECG digitization competition
  checkpoints (Hengck23 dense-grid front-end + Stage-2 vertical overflow
  fallback paired with Dang et al.'s `CoaT-Lite-Medium + VGG19` decoder) whose
  redistribution licence and exact training-data provenance are unverified.
- **Cold clean/degraded numerical gate (`n = 25`: `15` clean electronic renders +
  `10` physical scans/photos/crumples/stains, zero training overlap):** Both
  `flagship` and `fast` passed **`25/25` (`100%`)** common lead-level checks and
  `97.70%` / `97.92%` of salient morphological features (`12.57` / `12.49 µV`
  median RMSE), with `8/10` (`80%`) clean renders passing strict all-feature
  checks in `flagship` (`2/10` / `3/10` on crumpled/stained physical captures).
  This automated numerical check does not substitute for human visual review
  against the source ECG.
- **Caveat:** The `n = 40` hospital set is a development and regression set
  (never trained on, but used to guide iteration). Always inspect the overlay,
  calibration, gaps, and uncertainty against the source ECG before quantitative
  or clinical use.

### Synthetic 7-layout evaluation (ECGParse `v1.0.0`)

Median waveform agreement across planar and curved 3D synthetic renders covering
layouts outside the standard `3×4+1r` grid (`CoaT+VGG19` is hardcoded to
`3×4+1r` and does not run on these layouts; `7/7` layouts detected accurately):

| Layout | Surface | `v1.0.0 fast` median RMSE (`SNR`) | `v1.0.0 flagship` median RMSE (`SNR`) |
| --- | --- | ---: | ---: |
| `standard 6×2` | Planar | `10.75 µV` | **`10.68 µV`** (`21.18 dB`) |
| `standard 6×2` | Curved 3D | `11.09 µV` | **`10.31 µV`** (`20.80 dB`) |
| `Cabrera 6×2` | Planar | `10.57 µV` | **`10.53 µV`** (`21.07 dB`) |
| `Cabrera 6×2` | Curved 3D | `10.86 µV` | **`10.15 µV`** (`20.82 dB`) |
| `standard 3×4+3r` | Planar | `10.38 µV` | **`10.23 µV`** (`20.97 dB`) |
| `standard 3×4+3r` | Curved 3D | `10.93 µV` | **`10.41 µV`** (`20.50 dB`) |
| `standard 12×1` | Planar | `10.36 µV` (`21.24 dB`) | **`10.33 µV`** (`21.19 dB`) |

## Requirements

- CPython **3.12.9** and Node.js **22.22.2** (both are required).
- Apple Silicon macOS (`darwin-arm64`) or Linux x86-64 (`linux-x64`) with
  glibc 2.28 or newer.
- At least **20 GB of free disk space** (preserved during setup and runtime writes).
- Internet access for initial runtime setup (downloads the pinned Python
  environment, the `~434.2 MB` default MIT clean-room weights—or `~648.7 MB`
  with `--quality flagship`—and Apache-2.0 RapidOCR models with SHA-256
  verification). Digitization runs locally.

On Debian/Ubuntu, install `libgl1` and `libglib2.0-0`. `--device auto` is the
default (automatically selects Apple Silicon MPS on `darwin-arm64` when
available, and CPU on `linux-x64`; pass `--device cpu` or `--device mps` to
override). Windows, Linux ARM and packaged CUDA runtimes are not currently
supported.

## Install and run

Download the wheel or npm archive from the
[GitHub releases page](https://github.com/alexprotonotarios/ecgparse/releases).
Choose either installation method. Each package includes the shared runner;
you do not need to install both packages.

Release downloads contain the code from their release tag. To use the code in
your current Git checkout, follow [Build from source](#build-from-source).

Python, in a virtual environment:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install ./ecgparse-1.0.0-py3-none-any.whl
python -m ecgparse setup
python -m ecgparse doctor --workspace-dir ./ecg-results
python -m ecgparse digitize --input ./ECG.png --workspace-dir ./ecg-results
```

To also install and run the optional 2-backbone flagship ensemble (`+214.5 MB`,
`ConvNeXt-Base + SwinV2-Base` with cross-backbone disagreement QA):

```sh
python -m ecgparse setup --quality flagship
python -m ecgparse doctor --quality flagship --workspace-dir ./ecg-results
python -m ecgparse digitize --input ./ECG.png --workspace-dir ./ecg-results --quality flagship
```

JavaScript / TypeScript, from your application directory:

```sh
npm install ./ecgparse-1.0.0.tgz
npx --no-install ecgparse setup --python /path/to/python3.12
npx --no-install ecgparse doctor --python /path/to/python3.12 --workspace-dir ./ecg-results
npx --no-install ecgparse digitize --input ./ECG.png --workspace-dir ./ecg-results
```

Replace `/path/to/python3.12` with your CPython 3.12.9 executable. The installed
runtime uses its own environment. `setup` explicitly downloads the pinned
engine, model weights and dependencies and verifies their hashes. It can take
several minutes. Running `setup --quality flagship` against an existing `fast`
runtime incrementally downloads only the optional `SwinV2-Base` checkpoint.
Subsequent `doctor` and digitization calls do not download models.

The runtime defaults to a versioned directory under `~/Library/Caches/ecgparse`
on macOS or `${XDG_CACHE_HOME:-~/.cache}/ecgparse` on Linux. To store it
elsewhere, pass the same `--runtime-dir /absolute/path` to setup, doctor and
digitize. A workspace contains private source images and extracted signals;
choose a directory you control.

## Use the API

Python (use `with Digitizer(...) as digitizer:` to keep models warm across
multiple ECGs):

```python
from ecgparse import Digitizer

with Digitizer(workspace_dir="./ecg-results") as digitizer:
    result = digitizer.digitize("./ECG.png")  # device="auto", quality="fast" (or "flagship")
    print(
        result["status"],
        result["ecgparse"]["device"],
        result["reliability"]["refuseAutomaticInterpretation"],
        result["reliability"].get("uncertaintyScore01"),
        result["assets"],
    )
```

JavaScript / TypeScript (pass `keepWarm: true` and call `await digitizer.close()`
when digitizing multiple ECGs):

```js
import { Digitizer } from "ecgparse";

const digitizer = new Digitizer({ workspaceDir: "./ecg-results", keepWarm: true });
try {
  const result = await digitizer.digitize("./ECG.png", { quality: "fast" }); // or "flagship"
  console.log(
    result.status,
    result.ecgparse.device,
    result.reliability?.refuseAutomaticInterpretation,
    result.reliability?.uncertaintyScore01,
    result.assets,
  );
} finally {
  await digitizer.close();
}
```

See [the API reference](docs/API.md) for asynchronous Python calls, persistent
warm sessions, quality presets, fail-closed clinical refusal fields, progress,
cancellation, retained evidence and recording a human review.

## Inputs and outputs

Inputs are PNG, JPEG, WebP, single-frame TIFF, or PDF (native vector PDFs or scanned PDFs) files up to 50 MB, 80 million
decoded pixels and 32,768 pixels on either edge. Supported layouts include `3x4+1r`, `3x4+3r`, `6x2`, `Cabrera 6x2` (with automatic `-aVR` polarity inversion), and `12x1`. Use the original scan, PDF, or photograph
where possible, with the full sheet, readable labels and visible calibration.

A returned quantitative result includes the untouched source, canonical
12-lead CSV, compact lead-segment CSV, uncertainty CSV, PhysioNet WFDB (`.hea` +
`.dat`), structured downstream JSON (`downstream-ecg.json`), source
overlay, ECG-paper render, and metadata with file identities, calibration,
reference-free clinical physics checks, calibrated uncertainty score, and
`refuseAutomaticInterpretation` flags.
Unavailable samples remain missing; a 500 Hz export does not imply that the
image contained 500 Hz of information. The paper render uses 25 mm/s and
10 mm/mV and is baseline-centred for inspection.

Check `status` and `reliability.refuseAutomaticInterpretation` before using an output:

| Status | Meaning |
| --- | --- |
| `needs_review` | A result is available for comparison with the original image (also check `reliability.refuseAutomaticInterpretation` and `reliability.refusalReasons`). |
| `partial` | Incomplete diagnostic output; not an eligible full quantitative result. |
| `failed` | Extraction was refused or failed; inspect the recorded reason. |
| `timed_out` | Processing exceeded its time limit; the admitted source is preserved. |

ECGParse does not diagnose ECGs. Compare the source and overlay, lead identity,
scale, gaps and uncertainty before quantitative use. Use the CSV and source
evidence for measurements; a plausible paper render alone does not establish
fidelity. Human acceptance or rejection preserves the extracted samples and
their uncertainty.

## Troubleshooting

- **Runtime unavailable:** run `setup` (or `setup --quality flagship` if using
  the 2-backbone ensemble), then `doctor` with the same runtime path and
  quality flag. Verify the exact Node and Python versions above.
- **Runtime integrity error:** preserve the existing directory and set up a new
  runtime directory. Do not replace a model or dependency manually.
- **No quantitative CSV:** inspect the result's status and reason. Check source
  quality, lead labels and calibration; a refused extraction is a valid outcome.
- **Timeout or high memory use:** run one image at a time. The default timeout is
  30 minutes; `--timeout-ms` accepts 60,000–7,200,000. High-resolution images can
  require substantial memory and CPU time.

## Build from source

Use the source archive from the same release, or clone this repository. In the
checkout, with the required Node and Python versions:

```sh
corepack pnpm install --frozen-lockfile
python3.12 -m venv .build-venv
. .build-venv/bin/activate
python -m pip install -r requirements-ecgparse-build.txt
corepack pnpm ecgparse:build
python -m build --no-isolation packages/python --outdir dist
```

The `dist` directory contains the npm archive, Python wheel and source archives.
For example, install the newly built wheel from the checkout root into the active
virtual environment:

```sh
python -m pip install ./dist/ecgparse-1.0.0-py3-none-any.whl
```

For a separate JavaScript application, install the archive at
`/absolute/path/to/checkout/dist/ecgparse-1.0.0.tgz`. Then run the setup,
doctor and digitize commands in [Install and run](#install-and-run).
Building packages does not download the inference models. To verify the built packages, run
`ECGPARSE_PYTHON=python corepack pnpm ecgparse:verify`.

Build and package checks run locally. This repository does not include GitHub
Actions workflows; run these checks before submitting source changes.

## Licence

All distributed ECGParse code and its clean-room `v1.0.0` neural model
weights (`ECGParseGridRectifierV6`, `ECGParseGridAlignerV10.1`,
`ECGParseGridFormerV7.4 ConvNeXt-Base`, and optional
`ECGParseGridFormerV7.4 SwinV2-Base`, trained exclusively on `CC0-1.0` /
`CC-BY-4.0` data) are **MIT-licensed** (see [LICENSE](LICENSE)). Runtime
setup separately installs locked third-party Python dependencies (including
`RapidOCR` `3.9.2` and its three SHA-256-pinned ONNX OCR models under
**Apache-2.0**) and downloads the MIT model weights with SHA-256 verification.
No `CC BY-SA` or `CC BY-ND` components or weights are bundled, downloaded, or
required. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset
attributions, backbone notices, and the removal record for earlier releases.
