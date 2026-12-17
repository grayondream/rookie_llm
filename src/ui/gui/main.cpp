#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "app.h"
#include "ui/graph.h"
#include "ui/inference_library.h"
#include "ui/pipeline.h"

namespace {

void print_usage(std::ostream& stream) {
    stream << "Usage: rookie_ui [options]\n"
              "\n"
              "Options:\n"
              "  --self-check   Validate the default node graph and pipeline plan\n"
              "  -h, --help     Show this help\n";
}

int run_self_check() {
    using rookie::ui::build_inference_request;
    using rookie::ui::make_default_graph;
    using rookie::ui::resolve_inference_library_path;
    using rookie::ui::plan_pipeline;
    const rookie::ui::NodeGraph graph = make_default_graph();
    const auto plan = plan_pipeline(graph);
    if (!plan.ok()) {
        std::cerr << "plan failed: " << plan.status().message << '\n';
        return 1;
    }
    const auto request =
        build_inference_request(plan.value(), "/tmp/rookie_ui_self_check/result");
    if (!request.ok()) {
        std::cerr << "request failed: " << request.status().message << '\n';
        return 1;
    }
    std::cout << "nodes: " << graph.nodes().size()
              << " links: " << graph.links().size() << '\n';
    std::cout << "input: " << plan.value().input_path << '\n';
    std::cout << "resize: " << plan.value().width << 'x' << plan.value().height
              << " enabled=" << (plan.value().has_resize ? "true" : "false") << '\n';
    std::cout << "model: " << plan.value().model_type << " " << plan.value().model_path
              << '\n';
    std::cout << "preview nodes: " << plan.value().preview_nodes.size()
              << " write nodes: " << plan.value().write_targets.size() << '\n';
    std::cout << "request: input=" << request.value().input_path
              << " model=" << request.value().model_type << " "
              << request.value().model_path
              << " resize=" << request.value().width << 'x' << request.value().height
              << " threshold=" << request.value().threshold << '\n';
    const std::filesystem::path library_path = resolve_inference_library_path();
    std::error_code error;
    std::cout << "inference library: " << library_path.string()
              << " exists=" << (std::filesystem::exists(library_path, error) ? "true" : "false")
              << '\n';
    return 0;
}

}

int main(int argc, char** argv) {
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument = argv[index];
        if (argument == "-h" || argument == "--help") {
            print_usage(std::cout);
            return 0;
        }
        if (argument == "--self-check") {
            return run_self_check();
        }
        std::cerr << "error: unknown argument: " << argument << "\n\n";
        print_usage(std::cerr);
        return 2;
    }
    return rookie::ui::gui::run_application();
}
