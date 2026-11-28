/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX channel combine/separate and 2D placement family (see
 * lower_vector.cpp for the vector-math siblings): the vector2/vector3/
 * color3/vector4 channel builders and splitters, and the place2d texture
 * placement pair (ND_place2d_vector2 and ND_UsdTransform2d share one
 * lowering). Vector4 values are represented internally as XYZ plus a
 * parallel ".W" scalar; the Vector4 combines build that companion and
 * separate4 reads it back. */
constexpr const char *combine2_vector2_id = "ND_combine2_vector2";
constexpr const char *separate2_vector2_id = "ND_separate2_vector2";
constexpr const char *combine3_vector3_id = "ND_combine3_vector3";
constexpr const char *separate3_vector3_id = "ND_separate3_vector3";
constexpr const char *combine3_color3_id = "ND_combine3_color3";
constexpr const char *separate3_color3_id = "ND_separate3_color3";
constexpr const char *combine2_vector4vf_id = "ND_combine2_vector4VF";
constexpr const char *combine2_vector4vv_id = "ND_combine2_vector4VV";
constexpr const char *combine4_vector4_id = "ND_combine4_vector4";
constexpr const char *separate4_vector4_id = "ND_separate4_vector4";
constexpr const char *place2d_vector2_id = "ND_place2d_vector2";
constexpr const char *usd_transform2d_id = "ND_UsdTransform2d";

/* Family-domain predicate copies. The graph.cpp original of
 * is_vector4_combine STAYS: the staying separate4_vector4 and
 * convert_color4<->vector4 validate branches read it through their
 * has_native_w neighbor checks, as does the Vector4 literal-payload
 * admission allow-list. */
bool is_vector4_combine(const string &nodedef)
{
  return nodedef == combine2_vector4vf_id || nodedef == combine2_vector4vv_id ||
         nodedef == combine4_vector4_id;
}

bool is_place2d_lowering(const string &nodedef)
{
  return nodedef == place2d_vector2_id || nodedef == usd_transform2d_id;
}

/* --- Validation (verbatim from validate()'s chain branches).
 * separate4_vector4 keeps a NULL validate hook: its chain branch stays in
 * graph.cpp because its outw admission is a has_native_w neighbor check on
 * arbitrary vector4 producers through the shared vector4 predicate surface,
 * which spans several families and stays in graph.cpp (the same deviation as
 * convert_vector4_color4 in lower_color4_adapters.cpp). --- */

bool validate_vector4_combine(const Node &node, const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto valid_float = [&](const char *name) {
    const auto literal = node.inputs.find(name);
    const auto link = node.links.find(name);
    return (literal != node.inputs.end()) != (link != node.links.end()) &&
           (literal != node.inputs.end() ? std::isfinite(literal->second) :
                                           ctx.valid_link(link->second, Type::Float));
  };
  const auto valid_vector2 = [&](const char *name) {
    const auto literal = node.vector2_inputs.find(name);
    const auto link = node.links.find(name);
    return (literal != node.vector2_inputs.end()) != (link != node.links.end()) &&
           (literal != node.vector2_inputs.end() ?
                (std::isfinite(literal->second.x) && std::isfinite(literal->second.y)) :
                ctx.valid_link(link->second, Type::Vector2));
  };
  const auto valid_vector3 = [&](const char *name) {
    const auto literal = node.vector3_inputs.find(name);
    const auto link = node.links.find(name);
    return (literal != node.vector3_inputs.end()) != (link != node.links.end()) &&
           (literal != node.vector3_inputs.end() ?
                (std::isfinite(literal->second.x) && std::isfinite(literal->second.y) &&
                 std::isfinite(literal->second.z)) :
                ctx.valid_link(link->second, Type::Vector3));
  };
  bool ok = false;
  if (node.nodedef == combine2_vector4vf_id) {
    ok = valid_vector3("in1") && valid_float("in2") &&
         node.vector3_inputs.size() + node.links.size() + node.inputs.size() == 2 &&
         node.vector2_inputs.empty();
  }
  else if (node.nodedef == combine2_vector4vv_id) {
    ok = valid_vector2("in1") && valid_vector2("in2") &&
         node.vector2_inputs.size() + node.links.size() == 2 && node.inputs.empty();
  }
  else {
    ok = valid_float("in1") && valid_float("in2") && valid_float("in3") && valid_float("in4") &&
         node.inputs.size() + node.links.size() == 4;
  }
  if (!ok || output == node.outputs.end() || output->second != Type::Vector4 ||
      node.outputs.size() != 1 || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.float4_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_combine2_vector2(const Node &node, const ValidateContext &ctx)
{
  for (const char *component : {"in1", "in2"}) {
    const float *literal = ValidateContext::find(node.inputs, component);
    const Link *link = ValidateContext::find(node.links, component);
    const bool has_value = literal != nullptr;
    const bool has_link = link != nullptr;
    if (has_value == has_link || (has_link && !ctx.valid_link(*link, Type::Float)))
      return false;
  }
  const Type *out = ValidateContext::find(node.outputs, "out");
  if (node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
      node.links.size() + node.inputs.size() != 2 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() || !node.asset_inputs.empty())
    return false;
  return true;
}

bool validate_place2d_vector2(const Node &node, const ValidateContext &ctx)
{
  size_t vector_links = 0, vector_literals = 0;
  for (const char *name : {"texcoord", "pivot", "scale", "offset"}) {
    const auto link = node.links.find(name);
    const auto literal = node.vector2_inputs.find(name);
    const bool has_link = link != node.links.end();
    const bool has_literal = literal != node.vector2_inputs.end();
    if (has_link == has_literal || (has_link && !ctx.valid_link(link->second, Type::Vector2)) ||
        (has_literal && !ctx.finite(literal->second)) ||
        (has_literal && string(name) == "scale" &&
         (literal->second.x == 0.0f || literal->second.y == 0.0f)))
    {
      return false;
    }
    vector_links += size_t(has_link);
    vector_literals += size_t(has_literal);
  }
  const auto rotate_link = node.links.find("rotate");
  const auto rotate_value = node.inputs.find("rotate");
  const bool has_rotate_link = rotate_link != node.links.end();
  const bool has_rotate_value = rotate_value != node.inputs.end();
  const auto operationorder = node.inputs.find("operationorder");
  const auto order_link = node.links.find("operationorder");
  const bool has_order_value = operationorder != node.inputs.end();
  const bool has_order_link = order_link != node.links.end();
  const auto output = node.outputs.find("out");
  if (has_rotate_link == has_rotate_value ||
      (has_rotate_link && !ctx.valid_link(rotate_link->second, Type::Float)) ||
      (has_rotate_value && !std::isfinite(rotate_value->second)) ||
      has_order_link == has_order_value ||
      (has_order_value && !std::isfinite(operationorder->second)) ||
      (has_order_link && !ctx.valid_link(order_link->second, Type::Integer)) ||
      node.links.size() != vector_links + size_t(has_rotate_link) + size_t(has_order_link) ||
      node.vector2_inputs.size() != vector_literals ||
      node.inputs.size() != size_t(has_order_value) + size_t(has_rotate_value) ||
      output == node.outputs.end() || output->second != Type::Vector2 ||
      node.outputs.size() != 1 || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.float4_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* Verbatim copy of the fused place2d-lowering validate branch; only
 * ND_UsdTransform2d registers this hook (ND_place2d_vector2 validated
 * through its own branch above it in the old chain), so the !usd_transform
 * arms are preserved dead weight. */
bool validate_usd_transform2d(const Node &node, const ValidateContext &ctx)
{
  const bool usd_transform = node.nodedef == usd_transform2d_id;
  const char *texcoord_name = usd_transform ? "in" : "texcoord";
  const auto texcoord = node.links.find(texcoord_name);
  const auto texcoord_value = node.vector2_inputs.find(texcoord_name);
  const auto pivot = usd_transform ? node.vector2_inputs.end() :
                                     node.vector2_inputs.find("pivot");
  const auto scale = node.vector2_inputs.find("scale");
  const auto offset = node.vector2_inputs.find(usd_transform ? "translation" : "offset");
  const auto rotate = node.inputs.find(usd_transform ? "rotation" : "rotate");
  const auto operationorder = node.inputs.find("operationorder");
  const Type *out = ValidateContext::find(node.outputs, "out");
  if ((texcoord == node.links.end()) == (texcoord_value == node.vector2_inputs.end()) ||
      (texcoord != node.links.end() && !ctx.valid_link(texcoord->second, Type::Vector2)) ||
      (texcoord_value != node.vector2_inputs.end() &&
       (!std::isfinite(texcoord_value->second.x) || !std::isfinite(texcoord_value->second.y))) ||
      (!usd_transform && pivot == node.vector2_inputs.end()) ||
      scale == node.vector2_inputs.end() || offset == node.vector2_inputs.end() ||
      (!usd_transform && (!std::isfinite(pivot->second.x) || !std::isfinite(pivot->second.y))) ||
      !std::isfinite(scale->second.x) || !std::isfinite(scale->second.y) ||
      !std::isfinite(offset->second.x) || !std::isfinite(offset->second.y) ||
      scale->second.x == 0.0f || scale->second.y == 0.0f || rotate == node.inputs.end() ||
      (!usd_transform && operationorder == node.inputs.end()) ||
      !std::isfinite(rotate->second) ||
      (!usd_transform && !std::isfinite(operationorder->second)) ||
      node.links.size() != (texcoord == node.links.end() ? 0u : 1u) ||
      node.vector2_inputs.size() !=
          ((usd_transform ? 2u : 3u) + (texcoord_value == node.vector2_inputs.end() ? 0u : 1u)) ||
      node.inputs.size() != (usd_transform ? 1u : 2u) || node.outputs.size() != 1 ||
      out == nullptr || *out != Type::Vector2 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
    return false;
  return true;
}

bool validate_separate2_vector2(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.links.find("in");
  const auto literal = node.vector2_inputs.find("in");
  const Type *outx = ValidateContext::find(node.outputs, "outx");
  const Type *outy = ValidateContext::find(node.outputs, "outy");
  if ((input == node.links.end()) == (literal == node.vector2_inputs.end()) ||
      (input != node.links.end() && !ctx.valid_link(input->second, Type::Vector2)) ||
      (literal != node.vector2_inputs.end() && !ctx.finite(literal->second)) ||
      node.links.size() != size_t(input != node.links.end()) ||
      node.vector2_inputs.size() != size_t(literal != node.vector2_inputs.end()) ||
      node.outputs.size() != 2 || outx == nullptr || outy == nullptr || *outx != Type::Float ||
      *outy != Type::Float || !node.inputs.empty() || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_combine3_color3(const Node &node, const ValidateContext &ctx)
{
  for (const char *component : {"in1", "in2", "in3"}) {
    const Link *link_entry = ValidateContext::find(node.links, component);
    const bool value = node.inputs.contains(component), link = link_entry != nullptr;
    if (value == link || (link && !ctx.valid_link(*link_entry, Type::Float)))
      return false;
  }
  const Type *out = ValidateContext::find(node.outputs, "out");
  if (node.inputs.size() + node.links.size() != 3 || node.outputs.size() != 1 ||
      out == nullptr || *out != Type::Color3 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() || !node.asset_inputs.empty())
    return false;
  return true;
}

bool validate_separate3_color3(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.links.find("in");
  const auto literal = node.color3_inputs.find("in");
  const Type *outr = ValidateContext::find(node.outputs, "outr");
  const Type *outg = ValidateContext::find(node.outputs, "outg");
  const Type *outb = ValidateContext::find(node.outputs, "outb");
  if ((input == node.links.end()) == (literal == node.color3_inputs.end()) ||
      (input != node.links.end() && !ctx.valid_link(input->second, Type::Color3)) ||
      (literal != node.color3_inputs.end() && !ctx.finite(literal->second)) ||
      node.links.size() != size_t(input != node.links.end()) ||
      node.color3_inputs.size() != size_t(literal != node.color3_inputs.end()) ||
      node.outputs.size() != 3 || outr == nullptr || outg == nullptr || outb == nullptr ||
      *outr != Type::Float || *outg != Type::Float || *outb != Type::Float ||
      !node.inputs.empty() || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
    return false;
  return true;
}

bool validate_combine3_vector3(const Node &node, const ValidateContext &ctx)
{
  size_t component_count = 0;
  for (const char *component : {"in1", "in2", "in3"}) {
    const float *literal = ValidateContext::find(node.inputs, component);
    const Link *link_entry = ValidateContext::find(node.links, component);
    const bool has_value = literal != nullptr;
    const bool has_link = link_entry != nullptr;
    if (has_value == has_link || (has_link && !ctx.valid_link(*link_entry, Type::Float))) {
      return false;
    }
    component_count += size_t(has_value || has_link);
  }
  const Type *out = ValidateContext::find(node.outputs, "out");
  if (component_count != 3 || node.outputs.size() != 1 || out == nullptr ||
      *out != Type::Vector3 || node.links.size() + node.inputs.size() != 3 ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
    return false;
  return true;
}

bool validate_separate3_vector3(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.links.find("in");
  const auto literal = node.vector3_inputs.find("in");
  const Type *outx = ValidateContext::find(node.outputs, "outx");
  const Type *outy = ValidateContext::find(node.outputs, "outy");
  const Type *outz = ValidateContext::find(node.outputs, "outz");
  if ((input == node.links.end()) == (literal == node.vector3_inputs.end()) ||
      (input != node.links.end() && !ctx.valid_link(input->second, Type::Vector3)) ||
      (literal != node.vector3_inputs.end() && !ctx.finite(literal->second)) ||
      node.links.size() != size_t(input != node.links.end()) ||
      node.vector3_inputs.size() != size_t(literal != node.vector3_inputs.end()) ||
      node.outputs.size() != 3 || outx == nullptr || outy == nullptr || outz == nullptr ||
      *outx != Type::Float || *outy != Type::Float || *outz != Type::Float ||
      !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* --- Creation handlers (verbatim from lower_nodes()'s creation pass; the
 * Vector4 combines and separate4 were hoisted C1061 members carrying their
 * own name/registration tails). --- */

bool lower_create_combine_separate(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (node.nodedef == combine2_vector4vf_id) {
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + ".first";
    lowered_nodes.emplace(first->name, first);
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    if (const auto input = node.vector3_inputs.find("in1"); input != node.vector3_inputs.end()) {
      vector->set_x(input->second.x);
      vector->set_y(input->second.y);
      vector->set_z(input->second.z);
      first->set_vector(input->second);
    }
    MathNode *w = graph->create_node<MathNode>();
    w->name = node.name + ".W";
    w->set_math_type(NODE_MATH_ADD);
    const float *in2 = ctx.find(node.inputs, "in2");
    w->set_value1(in2 != nullptr ? *in2 : 0.0f);
    w->set_value2(0.0f);
    lowered_nodes.emplace(w->name, w);
    lowered = vector;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == combine2_vector4vv_id) {
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + ".first";
    SeparateXYZNode *second = graph->create_node<SeparateXYZNode>();
    second->name = node.name + ".second";
    lowered_nodes.emplace(first->name, first);
    lowered_nodes.emplace(second->name, second);
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    if (const auto input = node.vector2_inputs.find("in1"); input != node.vector2_inputs.end()) {
      vector->set_x(input->second.x);
      vector->set_y(input->second.y);
      first->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
    }
    if (const auto input = node.vector2_inputs.find("in2"); input != node.vector2_inputs.end()) {
      vector->set_z(input->second.x);
      second->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
    }
    MathNode *w = graph->create_node<MathNode>();
    w->name = node.name + ".W";
    w->set_math_type(NODE_MATH_ADD);
    const float2 *in2 = ctx.find(node.vector2_inputs, "in2");
    w->set_value1(in2 != nullptr ? in2->y : 0.0f);
    w->set_value2(0.0f);
    lowered_nodes.emplace(w->name, w);
    lowered = vector;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == combine4_vector4_id) {
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    if (const auto input = node.inputs.find("in1"); input != node.inputs.end()) {
      vector->set_x(input->second);
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      vector->set_y(input->second);
    }
    if (const auto input = node.inputs.find("in3"); input != node.inputs.end()) {
      vector->set_z(input->second);
    }
    MathNode *w = graph->create_node<MathNode>();
    w->name = node.name + ".W";
    w->set_math_type(NODE_MATH_ADD);
    const float *in4 = ctx.find(node.inputs, "in4");
    w->set_value1(in4 != nullptr ? *in4 : 0.0f);
    w->set_value2(0.0f);
    lowered_nodes.emplace(w->name, w);
    lowered = vector;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == separate4_vector4_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
      separate->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
      ValueNode *w = graph->create_node<ValueNode>();
      w->name = node.name + ".W";
      w->set_value(input->second.w);
      lowered_nodes.emplace(w->name, w);
    }
    lowered = separate;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == combine3_color3_id) {
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    for (const auto &[input, channel] :
         {std::pair{"in1", 0}, std::pair{"in2", 1}, std::pair{"in3", 2}})
    {
      if (const auto value = node.inputs.find(input); value != node.inputs.end()) {
        if (channel == 0)
          combine->set_r(value->second);
        else if (channel == 1)
          combine->set_g(value->second);
        else
          combine->set_b(value->second);
      }
    }
    lowered = combine;
  }
  else if (node.nodedef == separate3_color3_id) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end()) {
      separate->set_color(input->second);
    }
    lowered = separate;
  }
  else if (node.nodedef == separate3_vector3_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      separate->set_vector(input->second);
    }
    lowered = separate;
  }
  else if (node.nodedef == combine3_vector3_id) {
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    if (const auto input = node.inputs.find("in1"); input != node.inputs.end()) {
      combine->set_x(input->second);
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      combine->set_y(input->second);
    }
    if (const auto input = node.inputs.find("in3"); input != node.inputs.end()) {
      combine->set_z(input->second);
    }
    lowered = combine;
  }
  else if (node.nodedef == combine2_vector2_id) {
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    if (const auto input = node.inputs.find("in1"); input != node.inputs.end())
      combine->set_x(input->second);
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end())
      combine->set_y(input->second);
    combine->set_z(0.0f);
    lowered = combine;
  }
  else if (node.nodedef == separate2_vector2_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
      separate->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
    }
    lowered = separate;
  }
  else if (is_place2d_lowering(node.nodedef)) {
    const bool usd_transform = node.nodedef == usd_transform2d_id;
    const auto vector = [&](const char *suffix, const float2 *value) -> CombineXYZNode * {
      if (!value)
        return nullptr;
      CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
      combine->name = node.name + suffix;
      combine->set_x(value->x);
      combine->set_y(value->y);
      combine->set_z(0.0f);
      lowered_nodes.emplace(combine->name, combine);
      return combine;
    };
    const auto literal_vector = [&](const char *name) -> const float2 * {
      const auto value = node.vector2_inputs.find(name);
      return value == node.vector2_inputs.end() ? nullptr : &value->second;
    };
    const float2 default_pivot = zero_float2();
    CombineXYZNode *pivot = vector(".pivot",
                                   usd_transform ? &default_pivot : literal_vector("pivot"));
    CombineXYZNode *scale = vector(".scale", literal_vector("scale"));
    CombineXYZNode *offset = vector(".offset",
                                    literal_vector(usd_transform ? "translation" : "offset"));
    VectorMathNode *subpivot = graph->create_node<VectorMathNode>();
    subpivot->name = node.name + ".subpivot";
    subpivot->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    if (const auto texcoord = node.vector2_inputs.find(usd_transform ? "in" : "texcoord");
        texcoord != node.vector2_inputs.end())
    {
      subpivot->set_vector1(make_float3(texcoord->second.x, texcoord->second.y, 0.0f));
    }
    VectorMathNode *applyscale = graph->create_node<VectorMathNode>();
    applyscale->name = node.name + ".applyscale";
    applyscale->set_math_type(NODE_VECTOR_MATH_DIVIDE);
    VectorMathNode *applyoffset = graph->create_node<VectorMathNode>();
    applyoffset->name = node.name + ".applyoffset";
    applyoffset->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    VectorMathNode *applyoffset2 = graph->create_node<VectorMathNode>();
    applyoffset2->name = node.name + ".applyoffset2";
    applyoffset2->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    VectorMathNode *applyscale2 = graph->create_node<VectorMathNode>();
    applyscale2->name = node.name + ".applyscale2";
    applyscale2->set_math_type(NODE_VECTOR_MATH_DIVIDE);
    VectorMathNode *addpivot = graph->create_node<VectorMathNode>();
    addpivot->name = node.name + ".addpivot";
    addpivot->set_math_type(NODE_VECTOR_MATH_ADD);
    VectorMathNode *addpivot2 = graph->create_node<VectorMathNode>();
    addpivot2->name = node.name + ".addpivot2";
    addpivot2->set_math_type(NODE_VECTOR_MATH_ADD);
    MathNode *radians = graph->create_node<MathNode>();
    radians->name = node.name + ".radians";
    radians->set_math_type(NODE_MATH_RADIANS);
    if (const auto value = node.inputs.find(usd_transform ? "rotation" : "rotate");
        value != node.inputs.end())
    {
      radians->set_value1(value->second);
    }
    MaterialXVectorRotateNode *rotate = graph->create_node<MaterialXVectorRotateNode>();
    rotate->name = node.name + ".rotate";
    rotate->set_rotate_type(NODE_VECTOR_ROTATE_TYPE_AXIS_Z);
    rotate->set_invert(true);
    MaterialXVectorRotateNode *rotate2 = graph->create_node<MaterialXVectorRotateNode>();
    rotate2->name = node.name + ".rotate2";
    rotate2->set_rotate_type(NODE_VECTOR_ROTATE_TYPE_AXIS_Z);
    rotate2->set_invert(true);
    const bool linked_order = !usd_transform && node.links.contains("operationorder");
    MixVectorNode *operation = graph->create_node<MixVectorNode>();
    const float *order_literal = ctx.find(node.inputs, "operationorder");
    operation->set_fac(usd_transform || linked_order || order_literal == nullptr ?
                           0.0f :
                           *order_literal);
    if (linked_order) {
      /* SDK switch integer thresholds: q <= 0 selects SRT, q == 1 selects TRS,
       * and q >= 2 selects an unauthored arm's zero vector. Only binary masks
       * reach MixVector factors. The Integer numeric lane may round large
       * int32 values, but cannot cross either of these branch boundaries. */
      MathNode *is_srt = graph->create_node<MathNode>();
      is_srt->name = node.name + ".order.is_srt";
      is_srt->set_math_type(NODE_MATH_LESS_THAN);
      is_srt->set_value2(1.0f);
      MathNode *is_trs = graph->create_node<MathNode>();
      is_trs->name = node.name + ".order.is_trs";
      is_trs->set_math_type(NODE_MATH_COMPARE);
      is_trs->set_value2(1.0f);
      is_trs->set_value3(0.0f);
      MixVectorNode *srt_or_zero = graph->create_node<MixVectorNode>();
      srt_or_zero->name = node.name + ".order.srt_or_zero";
      srt_or_zero->set_a(zero_float3());
      lowered_nodes.emplace(is_srt->name, is_srt);
      lowered_nodes.emplace(is_trs->name, is_trs);
      lowered_nodes.emplace(srt_or_zero->name, srt_or_zero);
    }
    for (ShaderNode *aux : {static_cast<ShaderNode *>(pivot),
                            static_cast<ShaderNode *>(scale),
                            static_cast<ShaderNode *>(offset),
                            static_cast<ShaderNode *>(subpivot),
                            static_cast<ShaderNode *>(applyscale),
                            static_cast<ShaderNode *>(applyoffset),
                            static_cast<ShaderNode *>(applyoffset2),
                            static_cast<ShaderNode *>(applyscale2),
                            static_cast<ShaderNode *>(addpivot),
                            static_cast<ShaderNode *>(addpivot2),
                            static_cast<ShaderNode *>(radians),
                            static_cast<ShaderNode *>(rotate),
                            static_cast<ShaderNode *>(rotate2)})
      if (aux)
        lowered_nodes.emplace(aux->name, aux);
    lowered = operation;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") reached the combine/separate family with no creation handler");
  }
  /* The creation pass's shared registration tail. */
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection handlers (verbatim from lower_nodes()'s connection pass) --- */

bool lower_connect_combine_separate(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  bool stage_missing = false;
  const auto lookup = [&](const string &key) -> ShaderNode * {
    ShaderNode *found = ctx.require_lowered(key, node);
    if (found == nullptr) {
      stage_missing = true;
    }
    return found;
  };
  if (node.nodedef == combine2_vector4vf_id) {
    ShaderNode *first = lookup(node.name + ".first");
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), first->input("Vector"));
    }
    graph->connect(first->output("X"), combine->input("X"));
    graph->connect(first->output("Y"), combine->input("Y"));
    graph->connect(first->output("Z"), combine->input("Z"));
    if (const auto input = node.links.find("in2"); input != node.links.end()) {
      ShaderNode *w = lookup(node.name + ".W");
      if (stage_missing) {
        return false;
      }
      graph->connect(ctx.resolve_output(input->second), w->input("Value1"));
    }
    return true;
  }
  if (node.nodedef == combine2_vector4vv_id) {
    ShaderNode *first = lookup(node.name + ".first");
    ShaderNode *second = lookup(node.name + ".second");
    ShaderNode *combine = lookup(node.name);
    ShaderNode *w = lookup(node.name + ".W");
    if (stage_missing) {
      return false;
    }
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), first->input("Vector"));
    }
    graph->connect(first->output("X"), combine->input("X"));
    graph->connect(first->output("Y"), combine->input("Y"));
    if (const auto input = node.links.find("in2"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), second->input("Vector"));
    }
    graph->connect(second->output("X"), combine->input("Z"));
    graph->connect(second->output("Y"), w->input("Value1"));
    return true;
  }
  if (node.nodedef == combine4_vector4_id) {
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    for (const auto &[input_name, socket_name] :
         {std::pair{"in1", "X"}, std::pair{"in2", "Y"}, std::pair{"in3", "Z"}})
    {
      if (const auto input = node.links.find(input_name); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), combine->input(socket_name));
      }
    }
    if (const auto input = node.links.find("in4"); input != node.links.end()) {
      ShaderNode *w = lookup(node.name + ".W");
      if (stage_missing) {
        return false;
      }
      graph->connect(ctx.resolve_output(input->second), w->input("Value1"));
    }
    return true;
  }
  if (node.nodedef == separate4_vector4_id) {
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      ShaderNode *separate = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    return true;
  }
  if (node.nodedef == combine3_color3_id) {
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    for (const auto &[input, channel] :
         {std::pair{"in1", "Red"}, std::pair{"in2", "Green"}, std::pair{"in3", "Blue"}})
    {
      if (const auto link = node.links.find(input); link != node.links.end())
        graph->connect(ctx.resolve_output(link->second), combine->input(channel));
    }
    return true;
  }
  if (node.nodedef == separate3_color3_id) {
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      ShaderNode *separate = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Color"));
    }
    return true;
  }
  if (node.nodedef == separate3_vector3_id) {
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      ShaderNode *separate = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    return true;
  }
  if (node.nodedef == combine3_vector3_id) {
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    for (const auto &[component, socket] :
         {std::pair{"in1", "X"}, std::pair{"in2", "Y"}, std::pair{"in3", "Z"}})
    {
      if (const auto input = node.links.find(component); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), combine->input(socket));
      }
    }
    return true;
  }
  if (node.nodedef == combine2_vector2_id) {
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    for (const auto &[component, socket] : {std::pair{"in1", "X"}, std::pair{"in2", "Y"}}) {
      if (const auto input = node.links.find(component); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), combine->input(socket));
      }
    }
    return true;
  }
  if (node.nodedef == separate2_vector2_id) {
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      ShaderNode *separate = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    return true;
  }
  if (is_place2d_lowering(node.nodedef)) {
    const bool usd_transform = node.nodedef == usd_transform2d_id;
    const auto vector_output = [&](const char *name, const char *suffix) -> ShaderOutput * {
      const auto input = node.links.find(name);
      if (!usd_transform && input != node.links.end()) {
        return ctx.resolve_output(input->second);
      }
      ShaderNode *aux = lookup(node.name + suffix);
      return aux == nullptr ? nullptr : aux->output("Vector");
    };
    ShaderOutput *pivot = vector_output("pivot", ".pivot");
    ShaderOutput *scale = vector_output("scale", ".scale");
    ShaderOutput *offset = vector_output(usd_transform ? "translation" : "offset", ".offset");
    ShaderNode *subpivot = lookup(node.name + ".subpivot");
    ShaderNode *applyscale = lookup(node.name + ".applyscale");
    ShaderNode *applyoffset = lookup(node.name + ".applyoffset");
    ShaderNode *applyoffset2 = lookup(node.name + ".applyoffset2");
    ShaderNode *applyscale2 = lookup(node.name + ".applyscale2");
    ShaderNode *addpivot = lookup(node.name + ".addpivot");
    ShaderNode *addpivot2 = lookup(node.name + ".addpivot2");
    ShaderNode *radians = lookup(node.name + ".radians");
    ShaderNode *rotate = lookup(node.name + ".rotate");
    ShaderNode *rotate2 = lookup(node.name + ".rotate2");
    ShaderNode *operation = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    if (const auto texcoord_link = node.links.find(
            node.nodedef == usd_transform2d_id ? "in" : "texcoord");
        texcoord_link != node.links.end())
    {
      ShaderOutput *texcoord = ctx.resolve_output(texcoord_link->second);
      graph->connect(texcoord, subpivot->input("Vector1"));
    }
    if (!usd_transform) {
      if (const auto input = node.links.find("rotate"); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), radians->input("Value1"));
      }
    }
    graph->connect(pivot, subpivot->input("Vector2"));
    graph->connect(subpivot->output("Vector"), applyscale->input("Vector1"));
    graph->connect(scale, applyscale->input("Vector2"));
    graph->connect(applyscale->output("Vector"), rotate->input("Vector"));
    graph->connect(radians->output("Value"), rotate->input("Angle"));
    graph->connect(rotate->output("Vector"), applyoffset->input("Vector1"));
    graph->connect(offset, applyoffset->input("Vector2"));
    graph->connect(applyoffset->output("Vector"), addpivot->input("Vector1"));
    graph->connect(pivot, addpivot->input("Vector2"));
    graph->connect(subpivot->output("Vector"), applyoffset2->input("Vector1"));
    graph->connect(offset, applyoffset2->input("Vector2"));
    graph->connect(applyoffset2->output("Vector"), rotate2->input("Vector"));
    graph->connect(radians->output("Value"), rotate2->input("Angle"));
    graph->connect(rotate2->output("Vector"), applyscale2->input("Vector1"));
    graph->connect(scale, applyscale2->input("Vector2"));
    graph->connect(applyscale2->output("Vector"), addpivot2->input("Vector1"));
    graph->connect(pivot, addpivot2->input("Vector2"));
    const Link *order_link = ctx.find(node.links, "operationorder");
    if (!usd_transform && order_link != nullptr) {
      ShaderOutput *order = ctx.resolve_output(*order_link);
      ShaderNode *is_srt = lookup(node.name + ".order.is_srt");
      ShaderNode *is_trs = lookup(node.name + ".order.is_trs");
      ShaderNode *srt_or_zero = lookup(node.name + ".order.srt_or_zero");
      if (stage_missing) {
        return false;
      }
      graph->connect(order, is_srt->input("Value1"));
      graph->connect(order, is_trs->input("Value1"));
      graph->connect(is_srt->output("Value"), srt_or_zero->input("Factor"));
      graph->connect(addpivot->output("Vector"), srt_or_zero->input("B"));
      graph->connect(srt_or_zero->output("Result"), operation->input("A"));
      graph->connect(is_trs->output("Value"), operation->input("Factor"));
    }
    else {
      graph->connect(addpivot->output("Vector"), operation->input("A"));
    }
    graph->connect(addpivot2->output("Vector"), operation->input("B"));
    return true;
  }
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") reached the combine/separate family with no connection handler");
}

/* --- Output resolution (verbatim from lowered_output()'s pre-section
 * separate branches and its typed sections; the Vector2/Color3 sections'
 * generic tails are the behavior the combines relied on). --- */

ShaderOutput *resolve_combine_separate_output(const Link &link,
                                              const Node &source,
                                              const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (source.nodedef == separate3_vector3_id) {
    if (link.source_output == "outx")
      return lowered->output("X");
    if (link.source_output == "outy")
      return lowered->output("Y");
    if (link.source_output == "outz")
      return lowered->output("Z");
    return nullptr;
  }
  if (source.nodedef == separate2_vector2_id) {
    if (link.source_output == "outx")
      return lowered->output("X");
    if (link.source_output == "outy")
      return lowered->output("Y");
    return nullptr;
  }
  if (source.nodedef == separate4_vector4_id) {
    if (link.source_output == "outx")
      return lowered->output("X");
    if (link.source_output == "outy")
      return lowered->output("Y");
    if (link.source_output == "outz")
      return lowered->output("Z");
    if (link.source_output == "outw") {
      if (const auto input = source.links.find("in"); input != source.links.end()) {
        return ctx.resolve_vector4_w(input->second);
      }
      ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
      return w == nullptr ? nullptr : (*w)->output("Value");
    }
    return nullptr;
  }
  if (source.nodedef == separate3_color3_id) {
    if (link.source_output == "outr")
      return lowered->output("Red");
    if (link.source_output == "outg")
      return lowered->output("Green");
    if (link.source_output == "outb")
      return lowered->output("Blue");
    return nullptr;
  }
  if (link.type == Type::Color3) {
    /* The Color3 section's generic tail serves combine3_color3. */
    return lowered->output("Color");
  }
  if (link.type == Type::Vector2) {
    if (is_place2d_lowering(source.nodedef)) {
      return lowered->output("Result");
    }
    /* The Vector2 section's generic tail serves combine2_vector2. */
    return lowered->output("Vector");
  }
  if (link.type == Type::Vector3) {
    if (source.nodedef == combine3_vector3_id) {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  if (link.type == Type::Vector4) {
    if (is_vector4_combine(source.nodedef)) {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  return nullptr;
}

/* Replaces the Vector4 combines' is_vector4_combine membership term in
 * graph.cpp's lowered_vector4_w_output() chain: each combine's creation
 * builds a real ".W" MathNode companion. */
ShaderOutput *lowered_combine_vector4_w(const Link &link,
                                        const Node & /*source*/,
                                        const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_combine_separate_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_vector4_combine,
                           lower_create_combine_separate,
                           lower_connect_combine_separate,
                           resolve_combine_separate_output};
  /* Only the Vector4 combines own a W sidecar. */
  handlers.lowered_vector4_w = lowered_combine_vector4_w;
  for (const char *id : {combine2_vector4vf_id, combine2_vector4vv_id, combine4_vector4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;

  /* separate4_vector4 keeps a NULL validate hook: its chain branch stays in
   * graph.cpp because its outw admission is a has_native_w neighbor check on
   * arbitrary vector4 producers through the shared vector4 predicate
   * surface, which this family does not own (its outw instead resolves
   * through this family's resolve_output above). */
  handlers.validate = nullptr;
  registry.add(separate4_vector4_id, handlers);

  handlers.validate = validate_combine2_vector2;
  registry.add(combine2_vector2_id, handlers);
  handlers.validate = validate_separate2_vector2;
  registry.add(separate2_vector2_id, handlers);
  handlers.validate = validate_combine3_vector3;
  registry.add(combine3_vector3_id, handlers);
  handlers.validate = validate_separate3_vector3;
  registry.add(separate3_vector3_id, handlers);
  handlers.validate = validate_combine3_color3;
  registry.add(combine3_color3_id, handlers);
  handlers.validate = validate_separate3_color3;
  registry.add(separate3_color3_id, handlers);
  handlers.validate = validate_place2d_vector2;
  registry.add(place2d_vector2_id, handlers);
  handlers.validate = validate_usd_transform2d;
  registry.add(usd_transform2d_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
