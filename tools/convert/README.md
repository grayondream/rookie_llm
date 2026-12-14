# Model Conversion

Install the Python dependencies:

```bash
python3 -m pip install -r tools/convert/requirements.txt
python3 -m pip install -r tools/convert/requirements-reference.txt
```

Download the models listed in `res/model.json`:

```bash
python3 scripts/python/download_models.py
```

## UPerNet ConvNeXt-Base car model

This is the default `rookie_app` model. It is an ADE20K semantic
segmenter; the app keeps class `20 = car`. Input is stretched to
`512x512`, normalized with ImageNet mean/std, and the output mask is
resized back to the source image.

```bash
python3 tools/convert/export_upernet.py --export-reference
xmake run rookie_app --input res/imgs/su7ultra.png
```

The converter writes `res/models/upernet-convnext-base/model.rkweight`
and 64x64 reference tensors. The model has 122M parameters and 374
tensors. CPU inference uses runtime-dispatched AVX2+FMA kernels when
available and falls back to scalar otherwise; set `ROOKIE_DISABLE_AVX2=1`
to force the scalar path. A 512x512 Release run takes about a minute on
the current machine, while the scalar fallback takes about 10 minutes.
Use `--width 128 --height 128` for a quick smoke test.

By default `rookie_app` writes outputs to `res/result/<input-stem>_mask.png`
and `res/result/<input-stem>_overlay.png`. Pass `--output-prefix <path>` to
override the destination.

## Carvana car model

The Qualcomm model card points at `milesial/Pytorch-UNet` and does not
distribute the checkpoint itself. Download the upstream Carvana checkpoint
referenced by Qualcomm, then convert it:

```bash
python3 tools/convert/export_carvana_unet.py --download --export-reference
xmake run rookie_app --model-type carvana --input res/imgs/su7ultra.png
```

It uses RGB `[0,1]` input and outputs two logits; the app keeps class 1
(foreground/car). The default input is `288x160` for scalar CPU speed.
The checkpoint was trained on Carvana product images, so in-the-wild
race-track photos can produce background false positives.

## SMP test model

`unet-tu-resnet18` is the SMP numerical test model. It is useful for
checking the inference implementation, but its output is not a meaningful
segmentation. Select it explicitly when needed:

```bash
python3 tools/convert/export_smp_unet.py
xmake run rookie_app \
  --model-type faceocc \
  --model res/models/unet-tu-resnet18/model.rkweight \
  --normalization none \
  --input res/imgs/wallhaven-3q6m6y.png
```

## FaceOcc face model

FaceOcc is a trained U-Net/ResNet18 visible-face segmenter. The encoder
uses ImageNet normalization, and the best results come from a face-sized
crop.

```bash
python3 tools/convert/export_faceocc.py
xmake run rookie_app \
  --model-type faceocc \
  --input res/imgs/wallhaven-3q6m6y.png \
  --crop 1100,450,650,650 \
  --width 256 \
  --height 256
```

The crop `1100,450,650,650` is specific to the downloaded wallpaper.
For other images, pass the face bounding box as `x,y,w,h`; without
`--crop`, the whole image is letterboxed to the requested model size.
