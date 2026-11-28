/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX channel-extract family: ND_extract_* selects one channel of a
 * color3/color4/vector2/vector3/vector4 value as a Float. The fourth channel
 * of a color4/vector4 producer is represented internally as a parallel
 * ".Alpha"/".W" scalar, so index 3 delegates to the sidecar resolution
 * chains (lowered_color4_alpha_output / lowered_vector4_w_output) through
 * the context forwarders instead of reading a channel socket. */
constexpr const char *extract_color3_id = "ND_extract_color3";
constexpr const char *extract_color4_id = "ND_extract_color4";
constexpr const char *extract_vector2_id = "ND_extract_vector2";
constexpr const char *extract_vector3_id = "ND_extract_vector3";
constexpr const char *extract_vector4_id = "ND_extract_vector4";

/* Attribute-reader ids for the family-local is_linked_attribute_fallback
 * copy below. */
constexpr const char *geompropvalue_float_id = "ND_geompropvalue_float";
constexpr const char *geompropvalue_color3_id = "ND_geompropvalue_color3";
constexpr const char *geompropvalue_color4_id = "ND_geompropvalue_color4";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
constexpr const char *geompropvalue_vector3_id = "ND_geompropvalue_vector3";
constexpr const char *geompropvalue_vector4_id = "ND_geompropvalue_vector4";
constexpr const char *usdprimvarreader_float_id = "ND_UsdPrimvarReader_float";
constexpr const char *usdprimvarreader_vector2_id = "ND_UsdPrimvarReader_vector2";
constexpr const char *usdprimvarreader_vector3_id = "ND_UsdPrimvarReader_vector3";
constexpr const char *usd_primvar_reader_vector4_id = "ND_UsdPrimvarReader_vector4";

/* A named-attribute reader whose 'default'/'fallback' is a typed link.
 * Family-local copy: the graph.cpp original stays for the shared validate
 * branches that inspect neighbor nodes of any nodedef through it. */
bool is_linked_attribute_fallback(const Node &node)
{
  if (!node.links.contains("fallback")) {
    return false;
  }
  return node.nodedef == usdprimvarreader_float_id ||
         node.nodedef == usdprimvarreader_vector2_id ||
         node.nodedef == usdprimvarreader_vector3_id ||
         node.nodedef == usd_primvar_reader_vector4_id || node.nodedef == geompropvalue_float_id ||
         node.nodedef == geompropvalue_vector2_id || node.nodedef == geompropvalue_color3_id ||
         node.nodedef == geompropvalue_color4_id || node.nodedef == geompropvalue_vector3_id ||
         node.nodedef == geompropvalue_vector4_id;
}

/* ND_extract_vector4 keeps a NULL validate hook: its index-3 admission is a
 * has_native_w neighbor check on arbitrary vector4 producers through the
 * shared vector4 predicate surface in graph.cpp, which this family does not
 * own (the separate4_vector4 / convert_vector4_color4 deviation). Its
 * staying chain branch validates it; create/connect/resolve dispatch here. */
bool validate_extract(const Node &node, const ValidateContext &ctx)
{
  if (node.nodedef == extract_color3_id) {
    const auto index = node.int_inputs.find("index");
    const auto input_link = node.links.find("in");
    const auto input = node.color3_inputs.find("in");
    const auto output = node.outputs.find("out");
    if (index == node.int_inputs.end() || index->second < 0 || index->second > 2 ||
        (input == node.color3_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.color3_inputs.end() && !ctx.finite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Color3)) ||
        output == node.outputs.end() || output->second != Type::Float ||
        node.links.size() != size_t(input_link != node.links.end()) ||
        node.color3_inputs.size() != size_t(input != node.color3_inputs.end()) ||
        node.outputs.size() != 1 || node.int_inputs.size() != 1 || !node.inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == extract_vector2_id) {
    const auto index = node.int_inputs.find("index");
    const auto input_link = node.links.find("in");
    const auto input = node.vector2_inputs.find("in");
    const Type *output = ValidateContext::find(node.outputs, "out");
    if (index == node.int_inputs.end() || index->second < 0 || index->second > 1 ||
        (input == node.vector2_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.vector2_inputs.end() && !ctx.finite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector2)) ||
        node.outputs.size() != 1 || output == nullptr || *output != Type::Float ||
        node.links.size() != size_t(input_link != node.links.end()) ||
        node.vector2_inputs.size() != size_t(input != node.vector2_inputs.end()) ||
        node.int_inputs.size() != 1 || !node.inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == extract_vector3_id) {
    const auto index = node.int_inputs.find("index");
    const auto input_link = node.links.find("in");
    const auto input = node.vector3_inputs.find("in");
    const Type *output = ValidateContext::find(node.outputs, "out");
    if (index == node.int_inputs.end() || index->second < 0 || index->second > 2 ||
        (input == node.vector3_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.vector3_inputs.end() && !ctx.finite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector3)) ||
        node.outputs.size() != 1 || output == nullptr || *output != Type::Float ||
        node.links.size() != size_t(input_link != node.links.end()) ||
        node.vector3_inputs.size() != size_t(input != node.vector3_inputs.end()) ||
        node.int_inputs.size() != 1 || !node.inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  /* ND_extract_color4. */
  const auto index = node.int_inputs.find("index");
  const auto input_link = node.links.find("in");
  const auto input = node.float4_inputs.find("in");
  const auto output = node.outputs.find("out");
  if (index == node.int_inputs.end() || index->second < 0 || index->second > 3 ||
      (input == node.float4_inputs.end()) == (input_link == node.links.end()) ||
      (input != node.float4_inputs.end() && !ctx.finite(input->second)) ||
      (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Color4)) ||
      output == node.outputs.end() || output->second != Type::Float ||
      node.int_inputs.size() != 1 ||
      node.links.size() != size_t(input_link != node.links.end()) ||
      node.float4_inputs.size() != size_t(input != node.float4_inputs.end()) ||
      node.outputs.size() != 1 || !node.inputs.empty() || !node.color3_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool lower_create_extract(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  bool preserve_lowered_name = false;
  if (node.nodedef == extract_vector4_id) {
    const int *index = ctx.require(node.int_inputs, "index", node, "input");
    if (index == nullptr) {
      return false;
    }
    if (*index == 3) {
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        /* Nullable by contract -- fail the graph closed rather than
         * dereferencing null and taking the renderer down with it. */
        ShaderOutput *w = ctx.resolve_vector4_w(input->second);
        if (w == nullptr) {
          return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                          "): its source has no lowerable Cycles W output socket");
        }
        lowered = w->parent;
      }
      else {
        const float4 *literal = ctx.require(node.vector4_inputs, "in", node, "input");
        if (literal == nullptr) {
          return false;
        }
        ValueNode *w = graph->create_node<ValueNode>();
        w->name = node.name;
        w->set_value(literal->w);
        lowered = w;
      }
    }
    else {
      SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
      if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
        separate->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
      }
      lowered = separate;
      lowered->name = node.name;
    }
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == extract_color3_id) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end()) {
      separate->set_color(input->second);
    }
    lowered = separate;
  }
  else if (node.nodedef == extract_vector3_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      separate->set_vector(input->second);
    }
    lowered = separate;
  }
  else if (node.nodedef == extract_vector2_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
      separate->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
    }
    lowered = separate;
  }
  else if (node.nodedef == extract_color4_id) {
    const int *index = ctx.require(node.int_inputs, "index", node, "input");
    if (index == nullptr) {
      return false;
    }
    if (*index == 3) {
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        ShaderOutput *alpha = ctx.resolve_color4_alpha(input->second);
        if (alpha == nullptr) {
          return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                          "): its source has no lowerable Cycles alpha output socket");
        }
        lowered = alpha->parent;
        preserve_lowered_name = true;
      }
      else {
        const float4 *literal = ctx.require(node.float4_inputs, "in", node, "input");
        if (literal == nullptr) {
          return false;
        }
        ValueNode *alpha = graph->create_node<ValueNode>();
        alpha->set_value(literal->w);
        lowered = alpha;
      }
    }
    else {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      if (const auto input = node.float4_inputs.find("in"); input != node.float4_inputs.end()) {
        separate->set_color(make_float3(input->second.x, input->second.y, input->second.z));
      }
      lowered = separate;
    }
  }
  /* The creation chain's shared finish for the segment-2 arms above. */
  if (!preserve_lowered_name) {
    lowered->name = node.name;
  }
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_extract(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (node.nodedef == extract_color3_id) {
    ShaderNode *separate = ctx.require_lowered(node.name, node);
    if (separate == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Color"));
    }
    return true;
  }
  if (node.nodedef == extract_vector3_id || node.nodedef == extract_vector2_id ||
      node.nodedef == extract_vector4_id)
  {
    if (node.nodedef == extract_vector4_id) {
      const int *index = ctx.require(node.int_inputs, "index", node, "input");
      if (index == nullptr) {
        return false;
      }
      if (*index >= 3) {
        /* Index 3 reuses (or created) the source's ".W" companion in the
         * creation pass; there is nothing to wire, exactly as the chain's
         * fall-through did. */
        return true;
      }
    }
    ShaderNode *separate = ctx.require_lowered(node.name, node);
    if (separate == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    return true;
  }
  if (node.nodedef == extract_color4_id) {
    const int *index = ctx.require(node.int_inputs, "index", node, "input");
    if (index == nullptr) {
      return false;
    }
    if (*index != 3) {
      ShaderNode *separate = ctx.require_lowered(node.name, node);
      if (separate == nullptr) {
        return false;
      }
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        ShaderNode *image = ctx.require_lowered(input->second.source_node, node);
        if (image == nullptr) {
          return false;
        }
        /* Not every color4 producer lowers to a node with a "Color" socket --
         * a hextiled image's RGB is a VectorMathNode "Vector" (measured as a
         * ShaderGraph::connect access violation). Resolve through the output
         * resolution chain and refuse rather than dereference a missing
         * socket. A linked-'default' attribute reader registers its
         * zero-fallback AttributeNode under the node's own name, so its
         * "Color" is the raw read (0 where the attribute is absent); the
         * selected value is the ".fallback_result" the resolution chain
         * returns (measured: packed color4 attribute reads were 0 in all
         * regions without it). */
        const Node *const *source_entry = ctx.require(
            ctx.nodes_by_name, input->second.source_node, node, "node");
        if (source_entry == nullptr) {
          return false;
        }
        const Node &source = **source_entry;
        ShaderOutput *rgb = is_linked_attribute_fallback(source) ?
                                ctx.resolve_output(input->second) :
                                image->output("Color");
        if (rgb == nullptr) {
          rgb = ctx.resolve_output(input->second);
        }
        if (rgb == nullptr) {
          return ctx.fail("MaterialX link '" + node.name + ".in <- " +
                          input->second.source_node + "." + input->second.source_output +
                          "' has no lowerable Cycles RGB output socket");
        }
        graph->connect(rgb, separate->input("Color"));
      }
    }
    return true;
  }
  return true;
}

ShaderOutput *resolve_extract_output(const Link &link,
                                     const Node &source,
                                     const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (source.nodedef == extract_color3_id) {
    static const char *channels[] = {"Red", "Green", "Blue"};
    const int *index = ctx.find(source.int_inputs, "index");
    return index == nullptr ? nullptr : lowered->output(channels[*index]);
  }
  if (source.nodedef == extract_color4_id) {
    const int *index = ctx.find(source.int_inputs, "index");
    if (index == nullptr) {
      return nullptr;
    }
    if (*index == 3) {
      if (const auto input = source.links.find("in"); input != source.links.end()) {
        return ctx.resolve_color4_alpha(input->second);
      }
      return lowered->output("Value");
    }
    static const char *channels[] = {"Red", "Green", "Blue"};
    return lowered->output(channels[*index]);
  }
  if (source.nodedef == extract_vector3_id || source.nodedef == extract_vector4_id ||
      source.nodedef == extract_vector2_id)
  {
    const int *index = ctx.find(source.int_inputs, "index");
    if (index == nullptr) {
      return nullptr;
    }
    if (source.nodedef == extract_vector3_id ||
        (source.nodedef == extract_vector4_id && *index < 3))
    {
      static const char *channels[] = {"X", "Y", "Z"};
      return lowered->output(channels[*index]);
    }
    if (source.nodedef == extract_vector4_id) {
      if (const auto input = source.links.find("in"); input != source.links.end()) {
        return ctx.resolve_vector4_w(input->second);
      }
      return lowered->output("Value");
    }
    static const char *channels[] = {"X", "Y"};
    return lowered->output(channels[*index]);
  }
  return nullptr;
}

}  // namespace

void register_extract_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_extract,
                           lower_create_extract,
                           lower_connect_extract,
                           resolve_extract_output};
  for (const char *id :
       {extract_color3_id, extract_color4_id, extract_vector2_id, extract_vector3_id})
  {
    registry.add(id, handlers);
  }
  /* ND_extract_vector4 keeps a NULL validate hook: its index-3 admission is
   * a has_native_w neighbor check on arbitrary vector4 producers through the
   * shared vector4 predicate surface, which stays in graph.cpp -- the same
   * deviation as separate4_vector4 and convert_vector4_color4. Its staying
   * validate branch is annotated in graph.cpp. */
  handlers.validate = nullptr;
  registry.add(extract_vector4_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
