#include "ui/pipeline.h"

#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>

namespace rookie::ui {

namespace {

bool valid_model_type(const std::string& model_type) {
    return model_type == "upernet" || model_type == "carvana" || model_type == "faceocc";
}

bool valid_resize_dimension(int dimension) {
    return dimension > 0 && dimension % 32 == 0;
}

std::string format_float(float value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(6) << value;
    return stream.str();
}

}

common::Result<PipelinePlan> plan_pipeline(const NodeGraph& graph) {
    std::vector<const Node*> models;
    for (const Node& node : graph.nodes()) {
        if (node.type == NodeType::Model) {
            models.push_back(&node);
        }
    }
    if (models.empty()) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "graph does not contain a model node");
    }
    if (models.size() > 1U) {
        return common::Status::error(common::StatusCode::Unsupported,
                                     "only one model node is supported");
    }
    const Node& model = *models[0];
    PipelinePlan plan;
    plan.model_node = model.id;
    plan.model_type = model.model_type;
    plan.model_path = model.model_path;
    plan.threshold = model.threshold;
    if (!valid_model_type(plan.model_type)) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "unsupported model type: " + plan.model_type);
    }
    if (!std::isfinite(plan.threshold) || plan.threshold < 0.0F || plan.threshold > 1.0F) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "threshold must be in [0, 1]");
    }

    const Link* model_input = graph.incoming_link(model.id, 0);
    if (model_input == nullptr) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "model input is not connected");
    }
    const Node* model_source = graph.find_node(model_input->from_node);
    if (model_source == nullptr) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "model input source node not found");
    }
    if (model_source->type == NodeType::ImageInput) {
        plan.input_path = model_source->input_path;
    } else if (model_source->type == NodeType::Resize) {
        const Link* resize_input = graph.incoming_link(model_source->id, 0);
        if (resize_input == nullptr) {
            return common::Status::error(common::StatusCode::InvalidArgument,
                                         "resize input is not connected");
        }
        const Node* image_source = graph.find_node(resize_input->from_node);
        if (image_source == nullptr || image_source->type != NodeType::ImageInput) {
            return common::Status::error(common::StatusCode::InvalidArgument,
                                         "resize input must come from an image input");
        }
        if (!valid_resize_dimension(model_source->width) ||
            !valid_resize_dimension(model_source->height)) {
            return common::Status::error(common::StatusCode::InvalidArgument,
                                         "resize width and height must be positive "
                                         "multiples of 32");
        }
        plan.input_path = image_source->input_path;
        plan.has_resize = true;
        plan.width = model_source->width;
        plan.height = model_source->height;
        plan.resize_node = model_source->id;
    } else {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "model input must come from an image input or resize");
    }
    if (plan.input_path.empty()) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "input image path is empty");
    }

    for (const Link& link : graph.links()) {
        if (link.from_node != model.id || link.from_output != 0) {
            continue;
        }
        const Node* target = graph.find_node(link.to_node);
        if (target == nullptr) {
            return common::Status::error(common::StatusCode::NotFound,
                                         "output target node not found");
        }
        if (target->type == NodeType::OutputPreview) {
            plan.preview_nodes.push_back(target->id);
        } else if (target->type == NodeType::WriteFile) {
            plan.write_targets.push_back(WriteTarget{target->id, target->output_prefix});
        }
    }
    if (plan.preview_nodes.empty() && plan.write_targets.empty()) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "model output is not connected to any output node");
    }
    return plan;
}

common::Result<InferenceCommand> build_inference_command(
    const PipelinePlan& plan, const std::filesystem::path& cache_prefix) {
    if (cache_prefix.empty()) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "cache prefix is empty");
    }
    InferenceCommand command;
    command.cache_prefix = cache_prefix;
    command.arguments.push_back("--input");
    command.arguments.push_back(plan.input_path);
    command.arguments.push_back("--model-type");
    command.arguments.push_back(plan.model_type);
    command.arguments.push_back("--threshold");
    command.arguments.push_back(format_float(plan.threshold));
    if (!plan.model_path.empty()) {
        command.arguments.push_back("--model");
        command.arguments.push_back(plan.model_path);
    }
    if (plan.has_resize) {
        command.arguments.push_back("--width");
        command.arguments.push_back(std::to_string(plan.width));
        command.arguments.push_back("--height");
        command.arguments.push_back(std::to_string(plan.height));
    }
    command.arguments.push_back("--output-prefix");
    command.arguments.push_back(cache_prefix.string());
    return command;
}

std::string resolve_output_prefix(const PipelinePlan& plan,
                                  const std::string& configured_prefix) {
    if (!configured_prefix.empty()) {
        return configured_prefix;
    }
    const std::filesystem::path input_path{plan.input_path};
    const std::string stem = input_path.stem().string();
    return (std::filesystem::path("res/result") / (stem.empty() ? "result" : stem))
        .string();
}

common::Status copy_inference_outputs(const std::filesystem::path& cache_prefix,
                                      const std::vector<std::string>& output_prefixes) {
    const std::filesystem::path cache_mask{cache_prefix.string() + "_mask.png"};
    const std::filesystem::path cache_overlay{cache_prefix.string() + "_overlay.png"};
    std::error_code error;
    if (!std::filesystem::exists(cache_mask, error) ||
        !std::filesystem::exists(cache_overlay, error)) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "inference cache outputs are missing");
    }
    for (const std::string& prefix : output_prefixes) {
        const std::filesystem::path mask_path{prefix + "_mask.png"};
        const std::filesystem::path overlay_path{prefix + "_overlay.png"};
        const std::filesystem::path parent = mask_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent, error);
            if (error) {
                return common::Status::error(common::StatusCode::IoError,
                                             "failed to create output directory: " +
                                                 error.message());
            }
        }
        std::filesystem::copy_file(cache_mask, mask_path,
                                   std::filesystem::copy_options::overwrite_existing,
                                   error);
        if (error) {
            return common::Status::error(common::StatusCode::IoError,
                                         "failed to write mask: " + error.message());
        }
        std::filesystem::copy_file(cache_overlay, overlay_path,
                                   std::filesystem::copy_options::overwrite_existing,
                                   error);
        if (error) {
            return common::Status::error(common::StatusCode::IoError,
                                         "failed to write overlay: " + error.message());
        }
    }
    return common::Status::success();
}

}
