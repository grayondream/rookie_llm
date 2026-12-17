# Rookie UI

Node graph front-end for the existing segmentation models, built with Dear ImGui and SDL2 renderer backend.

## Isolation

- `rookie_ui` does not link `rookie_core`, `rookie_infer`, or any inference/model code at build time.
- `src/ui/*.h/.cpp` contains pure C++ graph, pipeline planning, model catalog, and runtime library loader logic (`rookie_ui_logic`).
- `src/ui/gui/` contains SDL2 + Dear ImGui rendering.
- Inference is implemented by the shared library `librookie_infer.so` (target `rookie_infer`) exposing a C ABI. `rookie_ui` loads it at runtime with `dlopen` on a background thread and calls `rookie_infer_run`.
- Running the graph writes inference output into a temporary cache prefix first.
- The `输出预览` node reads the cached overlay image; each `写文件` node copies `_mask.png` and `_overlay.png` to its own output prefix.
- `ROOKIE_INFER_LIB` can override the shared library path; the default is `librookie_infer.so` next to `rookie_ui`.
- `rookie_app` is a thin CLI wrapper around the same shared library; crop, normalization, and other CLI options remain available.

## Nodes

Parameters can be edited directly on the node or in the right-side inspector.

- `图像输入`: input image path; click `选择输入文件` on the node (or double-click the node) to open the built-in image browser.
- `Resize`: target width/height passed to the inference library; must be positive multiples of 32. Editable directly on the node.
- `模型`: model type (`upernet`, `carvana`, `faceocc`), weight path, threshold. Supports inline model type selection, threshold slider, weight path editing and `.rkweight` weight file picker. Double-click the node to open the full model structure panel and latest result preview. Unsupported model types or model files report an error directly.
- `输出预览`: displays the latest inference overlay inside the node.
- `写文件`: writes `<prefix>_mask.png` and `<prefix>_overlay.png`; an empty prefix resolves to `res/result/<input-stem>`. Editable directly on the node.

The default graph is `图像输入 -> Resize -> 模型 -> 输出预览` and `模型 -> 写文件`.

## Build and run

```bash
xmake build rookie_ui
xmake build rookie_infer
xmake build rookie_app
xmake run rookie_ui
```

Options:

```bash
xmake f --with_ui=n
./build/linux/x86_64/debug/rookie_ui --self-check
./build/linux/x86_64/debug/rookie_ui --help
```

## Canvas controls

- Right-click the canvas to open the add-node menu at the mouse position.
- Right-click a node to open its menu with `编辑` and `删除`; `编辑` opens the node edit dialog.
- Drag a node title/body to move it; drag from an output socket to an input socket to connect.
- Drag empty canvas or middle-drag to pan; mouse wheel zooms.
- `Delete` removes the selected node.
- Double-click an `图像输入` node to choose an input image; double-click a `模型` node to open the full model structure panel.
- `运行` launches inference in a background thread; the UI stays responsive while the dynamic library performs inference.
