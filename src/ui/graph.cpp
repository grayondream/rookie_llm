#include "ui/graph.h"

#include <algorithm>
#include <utility>

namespace rookie::ui {

namespace {

bool node_reaches(const NodeGraph& graph, NodeId start, NodeId target) {
    std::vector<NodeId> stack{start};
    std::vector<NodeId> visited;
    while (!stack.empty()) {
        const NodeId current = stack.back();
        stack.pop_back();
        if (current == target) {
            return true;
        }
        if (std::find(visited.begin(), visited.end(), current) != visited.end()) {
            continue;
        }
        visited.push_back(current);
        for (const Link& link : graph.links()) {
            if (link.from_node == current) {
                stack.push_back(link.to_node);
            }
        }
    }
    return false;
}

}

NodeSockets sockets_for(NodeType type) {
    switch (type) {
        case NodeType::ImageInput:
            return NodeSockets{.inputs = {}, .outputs = {{SocketKind::Image, "图像"}}};
        case NodeType::Resize:
            return NodeSockets{.inputs = {{SocketKind::Image, "图像"}},
                               .outputs = {{SocketKind::Image, "图像"}}};
        case NodeType::Model:
            return NodeSockets{.inputs = {{SocketKind::Image, "图像"}},
                               .outputs = {{SocketKind::Result, "结果"}}};
        case NodeType::OutputPreview:
            return NodeSockets{.inputs = {{SocketKind::Result, "结果"}}, .outputs = {}};
        case NodeType::WriteFile:
            return NodeSockets{.inputs = {{SocketKind::Result, "结果"}}, .outputs = {}};
    }
    return {};
}

std::string_view to_string(NodeType type) {
    switch (type) {
        case NodeType::ImageInput:
            return "图像输入";
        case NodeType::Resize:
            return "Resize";
        case NodeType::Model:
            return "模型";
        case NodeType::OutputPreview:
            return "输出预览";
        case NodeType::WriteFile:
            return "写文件";
    }
    return "未知";
}

std::string default_model_path(std::string_view model_type) {
    if (model_type == "upernet") {
        return "res/models/upernet-convnext-base/model.rkweight";
    }
    if (model_type == "carvana") {
        return "res/models/carvana/model.rkweight";
    }
    if (model_type == "faceocc") {
        return "res/models/faceocc/model.rkweight";
    }
    return {};
}

common::Status connect_sockets(SocketKind from, SocketKind to) {
    if (from != to) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "socket types do not match");
    }
    return common::Status::success();
}

NodeId NodeGraph::add_node(NodeType type) {
    Node node;
    node.id = next_node_id_++;
    node.type = type;
    node.model_type = "upernet";
    node.model_path = default_model_path(node.model_type);
    nodes_.push_back(std::move(node));
    return nodes_.back().id;
}

common::Status NodeGraph::remove_node(NodeId id) {
    const auto iterator =
        std::find_if(nodes_.begin(), nodes_.end(),
                     [id](const Node& node) { return node.id == id; });
    if (iterator == nodes_.end()) {
        return common::Status::error(common::StatusCode::NotFound, "node not found");
    }
    nodes_.erase(iterator);
    links_.erase(std::remove_if(links_.begin(), links_.end(),
                                [id](const Link& link) {
                                    return link.from_node == id || link.to_node == id;
                                }),
                 links_.end());
    return common::Status::success();
}

common::Result<LinkId> NodeGraph::connect(NodeId from_node, int from_output,
                                          NodeId to_node, int to_input) {
    const Node* source = find_node(from_node);
    if (source == nullptr) {
        return common::Status::error(common::StatusCode::NotFound, "source node not found");
    }
    const Node* destination = find_node(to_node);
    if (destination == nullptr) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "destination node not found");
    }
    const NodeSockets source_sockets = sockets_for(source->type);
    const NodeSockets destination_sockets = sockets_for(destination->type);
    if (from_output < 0 ||
        static_cast<std::size_t>(from_output) >= source_sockets.outputs.size()) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "source socket index is out of range");
    }
    if (to_input < 0 ||
        static_cast<std::size_t>(to_input) >= destination_sockets.inputs.size()) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "destination socket index is out of range");
    }
    const common::Status compatible =
        connect_sockets(source_sockets.outputs[static_cast<std::size_t>(from_output)].kind,
                        destination_sockets.inputs[static_cast<std::size_t>(to_input)].kind);
    if (!compatible.ok()) {
        return compatible;
    }
    if (from_node == to_node || node_reaches(*this, to_node, from_node)) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "connection would create a cycle");
    }
    links_.erase(std::remove_if(links_.begin(), links_.end(),
                                [to_node, to_input](const Link& link) {
                                    return link.to_node == to_node &&
                                           link.to_input == to_input;
                                }),
                 links_.end());
    const LinkId link_id = next_link_id_++;
    links_.push_back(Link{link_id, from_node, from_output, to_node, to_input});
    return link_id;
}

common::Status NodeGraph::disconnect(LinkId link_id) {
    const auto iterator =
        std::find_if(links_.begin(), links_.end(),
                     [link_id](const Link& link) { return link.id == link_id; });
    if (iterator == links_.end()) {
        return common::Status::error(common::StatusCode::NotFound, "link not found");
    }
    links_.erase(iterator);
    return common::Status::success();
}

common::Status NodeGraph::disconnect_input(NodeId node, int input) {
    const auto iterator =
        std::find_if(links_.begin(), links_.end(),
                     [node, input](const Link& link) {
                         return link.to_node == node && link.to_input == input;
                     });
    if (iterator == links_.end()) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "input connection not found");
    }
    links_.erase(iterator);
    return common::Status::success();
}

const Node* NodeGraph::find_node(NodeId id) const {
    const auto iterator =
        std::find_if(nodes_.begin(), nodes_.end(),
                     [id](const Node& node) { return node.id == id; });
    return iterator == nodes_.end() ? nullptr : &*iterator;
}

Node* NodeGraph::find_node(NodeId id) {
    const auto iterator =
        std::find_if(nodes_.begin(), nodes_.end(),
                     [id](const Node& node) { return node.id == id; });
    return iterator == nodes_.end() ? nullptr : &*iterator;
}

const Link* NodeGraph::find_link(LinkId id) const {
    const auto iterator =
        std::find_if(links_.begin(), links_.end(),
                     [id](const Link& link) { return link.id == id; });
    return iterator == links_.end() ? nullptr : &*iterator;
}

const std::vector<Node>& NodeGraph::nodes() const noexcept {
    return nodes_;
}

const std::vector<Link>& NodeGraph::links() const noexcept {
    return links_;
}

const Link* NodeGraph::incoming_link(NodeId node, int input) const {
    const auto iterator =
        std::find_if(links_.begin(), links_.end(),
                     [node, input](const Link& link) {
                         return link.to_node == node && link.to_input == input;
                     });
    return iterator == links_.end() ? nullptr : &*iterator;
}

std::vector<LinkId> NodeGraph::outgoing_links(NodeId node, int output) const {
    std::vector<LinkId> result;
    for (const Link& link : links_) {
        if (link.from_node == node && link.from_output == output) {
            result.push_back(link.id);
        }
    }
    return result;
}

void NodeGraph::clear() {
    nodes_.clear();
    links_.clear();
    next_node_id_ = 1;
    next_link_id_ = 1;
}

NodeGraph make_default_graph() {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    graph.find_node(input)->input_path = "res/imgs/su7ultra.png";
    const NodeId resize = graph.add_node(NodeType::Resize);
    const NodeId model = graph.add_node(NodeType::Model);
    const NodeId preview = graph.add_node(NodeType::OutputPreview);
    const NodeId write = graph.add_node(NodeType::WriteFile);
    static_cast<void>(graph.connect(input, 0, resize, 0));
    static_cast<void>(graph.connect(resize, 0, model, 0));
    static_cast<void>(graph.connect(model, 0, preview, 0));
    static_cast<void>(graph.connect(model, 0, write, 0));
    return graph;
}

std::vector<NodeId> node_ids_of_type(const NodeGraph& graph, NodeType type) {
    std::vector<NodeId> result;
    for (const Node& node : graph.nodes()) {
        if (node.type == type) {
            result.push_back(node.id);
        }
    }
    return result;
}

std::vector<const Node*> find_nodes(const NodeGraph& graph, NodeType type) {
    std::vector<const Node*> result;
    for (const Node& node : graph.nodes()) {
        if (node.type == type) {
            result.push_back(&node);
        }
    }
    return result;
}

}
