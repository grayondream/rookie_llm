#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "common/result.h"
#include "common/status.h"

namespace rookie::ui {

enum class NodeType {
    ImageInput,
    Resize,
    Model,
    OutputPreview,
    WriteFile,
};

enum class SocketKind {
    Image,
    Result,
};

struct SocketSpec {
    SocketKind kind;
    std::string_view name;
};

struct NodeSockets {
    std::vector<SocketSpec> inputs;
    std::vector<SocketSpec> outputs;
};

[[nodiscard]] NodeSockets sockets_for(NodeType type);

[[nodiscard]] std::string_view to_string(NodeType type);

[[nodiscard]] std::string default_model_path(std::string_view model_type);

[[nodiscard]] common::Status connect_sockets(SocketKind from, SocketKind to);

using NodeId = std::int64_t;
using LinkId = std::int64_t;

struct Node {
    NodeId id{};
    NodeType type{};
    std::string input_path;
    int width{512};
    int height{512};
    std::string model_type{"upernet"};
    std::string model_path{"res/models/upernet-convnext-base/model.rkweight"};
    float threshold{0.5F};
    std::string output_prefix;
};

struct Link {
    LinkId id{};
    NodeId from_node{};
    int from_output{0};
    NodeId to_node{};
    int to_input{0};
};

class NodeGraph {
public:
    NodeId add_node(NodeType type);
    common::Status remove_node(NodeId id);
    common::Result<LinkId> connect(NodeId from_node, int from_output, NodeId to_node,
                                   int to_input);
    common::Status disconnect(LinkId link_id);
    common::Status disconnect_input(NodeId node, int input);
    [[nodiscard]] const Node* find_node(NodeId id) const;
    [[nodiscard]] Node* find_node(NodeId id);
    [[nodiscard]] const Link* find_link(LinkId id) const;
    [[nodiscard]] const std::vector<Node>& nodes() const noexcept;
    [[nodiscard]] const std::vector<Link>& links() const noexcept;
    [[nodiscard]] const Link* incoming_link(NodeId node, int input) const;
    [[nodiscard]] std::vector<LinkId> outgoing_links(NodeId node, int output) const;
    void clear();

private:
    NodeId next_node_id_{1};
    LinkId next_link_id_{1};
    std::vector<Node> nodes_;
    std::vector<Link> links_;
};

[[nodiscard]] NodeGraph make_default_graph();

[[nodiscard]] std::vector<NodeId> node_ids_of_type(const NodeGraph& graph, NodeType type);

[[nodiscard]] std::vector<const Node*> find_nodes(const NodeGraph& graph, NodeType type);

}
