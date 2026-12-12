# Model Conversion

Install the Python dependencies:

```bash
python3 -m pip install -r tools/convert/requirements.txt
```

Download the models listed in `res/model.json`:

```bash
python3 scripts/python/download_models.py
```

## SMP test model

`unet-tu-resnet18` is the SMP numerical test model. It is useful for
checking the inference implementation, but its output is not a meaningful
face segmentation. The CLI uses FaceOcc by default; select the test model
explicitly when needed.

```bash
python3 tools/convert/export_smp_unet.py
xmake run rookie_app \
  --input res/imgs/wallhaven-3q6m6y.png \
  --model res/models/unet-tu-resnet18/model.rkweight \
  --normalization none
```

## FaceOcc face model

FaceOcc is a trained U-Net/ResNet18 visible-face segmenter. The encoder
uses ImageNet normalization, and the best results come from a face-sized
crop. It is the default model and normalization.

```bash
python3 tools/convert/export_faceocc.py
xmake run rookie_app \
  --input res/imgs/wallhaven-3q6m6y.png \
  --crop 1100,450,650,650 \
  --width 256 \
  --height 256
```

The crop `1100,450,650,650` is specific to the downloaded wallpaper.
For other images, pass the face bounding box as `x,y,w,h`; without
`--crop`, the whole image is letterboxed to the requested model size.
