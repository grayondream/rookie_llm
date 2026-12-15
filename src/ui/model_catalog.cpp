#include "ui/model_catalog.h"

namespace rookie::ui {

namespace {

std::vector<ModelInfo> make_models() {
    ModelInfo upernet;
    upernet.type = "upernet";
    upernet.display_name = "UPerNet ConvNeXt-Base";
    upernet.default_path = "res/models/upernet-convnext-base/model.rkweight";
    upernet.default_width = 512;
    upernet.default_height = 512;
    upernet.normalization = "ImageNet";
    upernet.architecture_lines = {
        "输入: NCHW [1, 3, H, W], H/W 必须为 32 的正整数倍; 默认 512x512",
        "预处理: 直接拉伸到目标尺寸; ImageNet mean=[0.485,0.456,0.406], "
        "std=[0.229,0.224,0.225]",
        "Backbone: ConvNeXt-Base (4 stages, 4x patch embedding)",
        "  Patch Embedding: Conv2d 3->128, kernel 4, stride 4 + LayerNorm",
        "  Stage 1 (stride 4): 3 x ConvNeXt Block, 128 channels",
        "  Stage 2 (stride 8): LayerNorm + Conv2d 128->256, kernel 2, stride 2; "
        "3 x ConvNeXt Block, 256 channels",
        "  Stage 3 (stride 16): LayerNorm + Conv2d 256->512, kernel 2, stride 2; "
        "27 x ConvNeXt Block, 512 channels",
        "  Stage 4 (stride 32): LayerNorm + Conv2d 512->1024, kernel 2, stride 2; "
        "3 x ConvNeXt Block, 1024 channels",
        "  ConvNeXt Block: 7x7 depthwise Conv2d (groups=C) -> LayerNorm -> "
        "1x1 Conv2d C->4C -> GELU -> 1x1 Conv2d 4C->C -> 残差相加",
        "  每级输出经过独立 LayerNorm; 输出特征 [128, 256, 512, 1024]",
        "Decode Head: UPerNet (hidden_size=512, num_classes=150)",
        "  Lateral P2/P3/P4: 1x1 Conv2d 128/256/512 -> 512 + BN + ReLU",
        "  PSP Module (P5): AdaptiveAvgPool2d 输出 [1,1],[2,2],[3,3],[6,6] -> "
        "1x1 Conv2d 1024->512 + BN + ReLU -> bilinear 上采样到 P5 尺寸",
        "  P5 特征与 4 个 PSP 输出通道拼接 (3072) -> 3x3 Conv2d 3072->512 + BN + ReLU",
        "  FPN 自顶向下: 逐级 bilinear 上采样后与 lateral 特征相加",
        "  FPN 输出: P2/P3/P4 各 3x3 Conv2d 512->512 + BN + ReLU; P5 保持 512",
        "  四级 FPN 通道拼接 (2048) -> 3x3 Conv2d 2048->512 + BN + ReLU",
        "  Classifier: 1x1 Conv2d 512->150",
        "  Output: bilinear 上采样 logits 到输入 HxW; ADE20K class 20 = car",
        "后处理: class-20 概率阈值 (默认 0.5) -> 二值 mask + overlay",
    };

    ModelInfo carvana;
    carvana.type = "carvana";
    carvana.display_name = "Carvana UNet";
    carvana.default_path = "res/models/carvana/model.rkweight";
    carvana.default_width = 288;
    carvana.default_height = 160;
    carvana.normalization = "RGB [0,1]";
    carvana.architecture_lines = {
        "输入: NCHW [1, 3, H, W], H/W 必须为 16 的正整数倍; 默认 288x160",
        "预处理: letterbox 保持宽高比; RGB [0,1], 不做 ImageNet 归一化",
        "Backbone/UNet: Carvana Pytorch-UNet (Milesial)",
        "  inc: DoubleConv 3->64 (3x3 Conv2d + BN + ReLU x2)",
        "  down1: MaxPool2d 2x2 -> DoubleConv 64->128",
        "  down2: MaxPool2d 2x2 -> DoubleConv 128->256",
        "  down3: MaxPool2d 2x2 -> DoubleConv 256->512",
        "  down4: MaxPool2d 2x2 -> DoubleConv 512->1024",
        "  up1: ConvTranspose2d 1024->512, kernel 2, stride 2 -> 拼接 down3 skip (512) "
        "-> DoubleConv 1024->512",
        "  up2: ConvTranspose2d 512->256, kernel 2, stride 2 -> 拼接 down2 skip (256) "
        "-> DoubleConv 512->256",
        "  up3: ConvTranspose2d 256->128, kernel 2, stride 2 -> 拼接 down1 skip (128) "
        "-> DoubleConv 256->128",
        "  up4: ConvTranspose2d 128->64, kernel 2, stride 2 -> 拼接 inc skip (64) "
        "-> DoubleConv 128->64",
        "  outc: 1x1 Conv2d 64->2",
        "  DoubleConv: 3x3 Conv2d + BN + ReLU 两次; 每级下采样 2x, 上采样 2x, "
        "包含 4 个 skip connection",
        "后处理: 2 类 logits, 取 class 1 概率阈值 (默认 0.5) -> mask + overlay",
    };

    ModelInfo faceocc;
    faceocc.type = "faceocc";
    faceocc.display_name = "FaceOcc ResNet18 UNet";
    faceocc.default_path = "res/models/faceocc/model.rkweight";
    faceocc.default_width = 512;
    faceocc.default_height = 288;
    faceocc.normalization = "ImageNet";
    faceocc.architecture_lines = {
        "输入: NCHW [1, 3, H, W], H/W 必须为 32 的正整数倍; 默认 512x288",
        "预处理: letterbox 保持宽高比; ImageNet mean=[0.485,0.456,0.406], "
        "std=[0.229,0.224,0.225]",
        "Encoder: ResNet18 (timm)",
        "  stem: Conv2d 3->64, kernel 7, stride 2, pad 3 + BN + ReLU",
        "  MaxPool2d: kernel 3, stride 2, pad 1",
        "  Layer1: 2 x BasicBlock, 64 channels, stride 1",
        "  Layer2: 2 x BasicBlock, 128 channels, 首块 stride 2 + 1x1 downsample",
        "  Layer3: 2 x BasicBlock, 256 channels, 首块 stride 2 + 1x1 downsample",
        "  Layer4: 2 x BasicBlock, 512 channels, 首块 stride 2 + 1x1 downsample",
        "  BasicBlock: 3x3 Conv+BN+ReLU -> 3x3 Conv+BN -> 加残差 -> ReLU",
        "Decoder: SMP UNet (5 个 DecoderBlock)",
        "  Block1: nearest 2x 上采样 -> 拼接 f4+f3 (512+256=768) -> "
        "2x(3x3 Conv+BN+ReLU) 768->256",
        "  Block2: nearest 2x 上采样 -> 拼接 f3+f2 (256+128=384) -> "
        "2x(3x3 Conv+BN+ReLU) 384->128",
        "  Block3: nearest 2x 上采样 -> 拼接 f2+f1 (128+64=192) -> "
        "2x(3x3 Conv+BN+ReLU) 192->64",
        "  Block4: nearest 2x 上采样 -> 拼接 f1+f0 (64+64=128) -> "
        "2x(3x3 Conv+BN+ReLU) 128->32",
        "  Block5: nearest 2x 上采样 -> 2x(3x3 Conv+BN+ReLU) 32->16",
        "Head: 3x3 Conv2d 16->1, pad 1",
        "后处理: 单通道 logits 阈值 (默认 0.5) -> mask + overlay",
    };

    return {upernet, carvana, faceocc};
}

}

const std::vector<ModelInfo>& supported_models() {
    static const std::vector<ModelInfo> models = make_models();
    return models;
}

const ModelInfo* find_model_info(std::string_view type) {
    for (const ModelInfo& model : supported_models()) {
        if (model.type == type) {
            return &model;
        }
    }
    return nullptr;
}

std::string model_display_name(std::string_view type) {
    if (const ModelInfo* info = find_model_info(type); info != nullptr) {
        return info->display_name;
    }
    return std::string{type};
}

std::vector<std::string> model_architecture_lines(std::string_view type) {
    if (const ModelInfo* info = find_model_info(type); info != nullptr) {
        return info->architecture_lines;
    }
    return {};
}

}
