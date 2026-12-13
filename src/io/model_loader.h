#pragma once

#include <string>

#include "common/result.h"
#include "models/carvana_unet.h"
#include "models/resnet18_unet.h"
#include "models/upernet.h"

namespace rookie::io {

[[nodiscard]] common::Result<models::Resnet18Unet> load_resnet18_unet(
    const std::string& weight_path);

[[nodiscard]] common::Result<models::CarvanaUnet> load_carvana_unet(
    const std::string& weight_path);

[[nodiscard]] common::Result<models::UPerNet> load_upernet(
    const std::string& weight_path);

}
