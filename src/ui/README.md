# Rookie UI

Node graph front-end for the existing segmentation models, built with Dear ImGui and SDL2 renderer backend.

## Isolation

- `rookie_ui` does not link `rookie_core` or any inference/model code.
- `src/ui/*.h/.cpp` contains pure C++ graph, pipeline planning, and process runner logic (`rookie_ui_logic`).
- `src/ui/gui/` contains SDL2 + Dear ImGui rendering.
- Running the graph invokes the existing `rookie_app` executable as a child process and writes inference output into a temporary cache prefix first.
- The `输出预览` node reads the cached overlay image; each `写文件` node copies `_mask.png` and `_overlay.png` to its own output prefix.
- `ROOKIE_APP` can override the inference executable path; the default is the `rookie_app` binary next to `rookie_ui`.

## Nodes

- `图像输入`: input image path; `选择输入文件...` opens the built-in image browser.
- `Resize`: target width/height for `rookie_app --width/--height`; must be positive multiples of 32.
- `模型`: model type (`upernet`, `carvana`, `faceocc`), weight path, threshold. Double-click the node on the canvas to open the enlarged result panel (reserved hook is wired; it also shows the current result if available).
- `输出预览`: displays the latest inference overlay inside the node.
- `写文件`: writes `<prefix>_mask.png` and `<prefix>_overlay.png`; an empty prefix resolves to `res/result/<input-stem>`.

The default graph is `图像输入 -> Resize -> 模型 -> 输出预览` and `模型 -> 写文件`.

## Build and run

```bash
xmake build rookie_ui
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

- Drag a node to move it; drag from an output socket to an input socket to connect.
- Drag empty canvas or right-drag to pan; mouse wheel zooms.
- `Delete` removes the selected node.
- Double-click a `模型` node to open the result zoom panel.
- `运行` launches inference in a background thread; the UI stays responsive while the child process runs.
