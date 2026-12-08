#pragma once

#include <string>

#include "common/result.h"
#include "models/resnet18_unet.h"

namespace rookie::io {

[[nodiscard]] common::Result<models::Resnet18Unet> load_resnet18_unet(
    const std::string& weight_path);

}
