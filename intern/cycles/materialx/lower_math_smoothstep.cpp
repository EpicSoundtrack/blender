/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX <smoothstep> family over every type: float lowers to one
 * smoothstep MapRange; color3/color4/vector4 lower per channel (the fourth
 * channel is the parallel ".Alpha"/".W" scalar); vector2/vector3 lower to an
 * explicit per-channel 3t^2-2t^3 network. The color4 variants were
 * registered by the color4 family and are NOT retaken; their ids in copied
 * fused conditions below are dead terms kept for byte parity. */
constexpr const char *smoothstep_float_id = "ND_smoothstep_float";
constexpr const char *smoothstep_color3_id = "ND_smoothstep_color3";
constexpr const char *smoothstep_color3fa_id = "ND_smoothstep_color3FA";
constexpr const char *smoothstep_vector2_id = "ND_smoothstep_vector2";
constexpr const char *smoothstep_vector2_fa_id = "ND_smoothstep_vector2FA";
constexpr const char *smoothstep_vector3_id = "ND_smoothstep_vector3";
constexpr const char *smoothstep_vector3_fa_id = "ND_smoothstep_vector3FA";
constexpr const char *smoothstep_vector4_id = "ND_smoothstep_vector4";
constexpr const char *smoothstep_vector4_fa_id = "ND_smoothstep_vector4FA";
/* Dead terms in copied fused conditions (registered color4 ids). */
constexpr const char *smoothstep_color4_id = "ND_smoothstep_color4";
constexpr const char *smoothstep_color4fa_id = "ND_smoothstep_color4FA";

/* Family-domain predicate copies. The graph.cpp originals STAY: the shared
 * Color4/Vector4 admission allow-lists and the staying has_native_w neighbor
 * checks inspect nodes of any nodedef through the color4/vector4 members. */
bool is_smoothstep_float(const string &nodedef)
{
  return nodedef == smoothstep_float_id;
}

bool is_smoothstep_color3(const string &nodedef)
{
  return nodedef == smoothstep_color3_id || nodedef == smoothstep_color3fa_id;
}

bool is_smoothstep_color4(const string &nodedef)
{
  return nodedef == smoothstep_color4_id || nodedef == smoothstep_color4fa_id;
}

bool smoothstep_uses_scalar_edges(const string &nodedef)
{
  return nodedef == smoothstep_color3fa_id || nodedef == smoothstep_color4fa_id ||
         nodedef == smoothstep_vector2_fa_id || nodedef == smoothstep_vector3_fa_id ||
         nodedef == smoothstep_vector4_fa_id;
}

bool vector2_smoothstep_type(const string &nodedef, bool *scalar_edges)
{
  if (nodedef == smoothstep_vector2_id) {
    if (scalar_edges)
      *scalar_edges = false;
    return true;
  }
  if (nodedef == smoothstep_vector2_fa_id) {
    if (scalar_edges)
      *scalar_edges = true;
    return true;
  }
  return false;
}

bool vector3_smoothstep_type(const string &nodedef, bool *scalar_edges)
{
  if (nodedef == smoothstep_vector3_id) {
    if (scalar_edges)
      *scalar_edges = false;
    return true;
  }
  if (nodedef == smoothstep_vector3_fa_id) {
    if (scalar_edges)
      *scalar_edges = true;
    return true;
  }
  return false;
}

bool vector4_smoothstep_type(const string &nodedef, bool *scalar_edges)
{
  if (nodedef == smoothstep_vector4_id) {
    if (scalar_edges)
      *scalar_edges = false;
    return true;
  }
  if (nodedef == smoothstep_vector4_fa_id) {
    if (scalar_edges)
      *scalar_edges = true;
    return true;
  }
  return false;
}

/* Channel-value selectors. color3_channel_value MOVED whole (this family
 * owned its remaining callers); the color4/vector4 originals stay in
 * graph.cpp for the vector4-math arms, as with lower_math_range.cpp. */
float color3_channel_value(const float3 &value, const char *channel)
{
  if (channel[0] == 'R') {
    return value.x;
  }
  if (channel[0] == 'G') {
    return value.y;
  }
  return value.z;
}

float color4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'R') {
    return value.x;
  }
  if (channel[0] == 'G') {
    return value.y;
  }
  if (channel[0] == 'B') {
    return value.z;
  }
  return value.w;
}

float vector4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'X') {
    return value.x;
  }
  if (channel[0] == 'Y') {
    return value.y;
  }
  if (channel[0] == 'Z') {
    return value.z;
  }
  return value.w;
}

/* MOVED whole with the family (its only callers are the smoothstep arms
 * below). The reads are checked via hoisted pointers; every deref sits
 * behind the same short-circuit guards as the original raw reads. */
bool validate_smoothstep_typed(const Node &node,
                               const Type type,
                               const bool scalar_edges,
                               const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto input_link = node.links.find("in");
  const bool has_link = input_link != node.links.end();
  const auto finite_edge = [&](const char *name) {
    if (scalar_edges) {
      const auto value = node.inputs.find(name);
      return value != node.inputs.end() && std::isfinite(value->second);
    }
    if (type == Type::Color3) {
      const auto value = node.color3_inputs.find(name);
      return value != node.color3_inputs.end() && ctx.finite(value->second);
    }
    if (type == Type::Color4) {
      const auto value = node.float4_inputs.find(name);
      return value != node.float4_inputs.end() && ctx.finite(value->second);
    }
    if (type == Type::Vector2) {
      const auto value = node.vector2_inputs.find(name);
      return value != node.vector2_inputs.end() && ctx.finite(value->second);
    }
    if (type == Type::Vector3) {
      const auto value = node.vector3_inputs.find(name);
      return value != node.vector3_inputs.end() && ctx.finite(value->second);
    }
    const auto value = node.vector4_inputs.find(name);
    return value != node.vector4_inputs.end() && ctx.finite(value->second);
  };
  const auto finite_literal = [&]() {
    if (type == Type::Color3) {
      const float3 *in = ValidateContext::find(node.color3_inputs, "in");
      return in != nullptr && ctx.finite(*in);
    }
    if (type == Type::Color4) {
      const float4 *in = ValidateContext::find(node.float4_inputs, "in");
      return in != nullptr && ctx.finite(*in);
    }
    if (type == Type::Vector2) {
      const float2 *in = ValidateContext::find(node.vector2_inputs, "in");
      return in != nullptr && ctx.finite(*in);
    }
    if (type == Type::Vector3) {
      const float3 *in = ValidateContext::find(node.vector3_inputs, "in");
      return in != nullptr && ctx.finite(*in);
    }
    const float4 *in = ValidateContext::find(node.vector4_inputs, "in");
    return in != nullptr && ctx.finite(*in);
  };
  const bool has_literal = finite_literal();
  if (output == node.outputs.end() || output->second != type || node.outputs.size() != 1 ||
      has_link == has_literal || (has_link && !ctx.valid_link(input_link->second, type)) ||
      !finite_edge("low") || !finite_edge("high") || !node.int_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty())
  {
    return false;
  }
  /* finite_edge() above guarantees the selected map entries exist. */
  if (scalar_edges) {
    const float *low = ValidateContext::find(node.inputs, "low");
    const float *high = ValidateContext::find(node.inputs, "high");
    if (*low >= *high) {
      return false;
    }
  }
  else if (type == Type::Color3) {
    const float3 low = *ValidateContext::find(node.color3_inputs, "low"),
                 high = *ValidateContext::find(node.color3_inputs, "high");
    if (low.x >= high.x || low.y >= high.y || low.z >= high.z) {
      return false;
    }
  }
  else if (type == Type::Color4) {
    const float4 low = *ValidateContext::find(node.float4_inputs, "low"),
                 high = *ValidateContext::find(node.float4_inputs, "high");
    if (low.x >= high.x || low.y >= high.y || low.z >= high.z || low.w >= high.w) {
      return false;
    }
  }
  else if (type == Type::Vector2) {
    const float2 low = *ValidateContext::find(node.vector2_inputs, "low"),
                 high = *ValidateContext::find(node.vector2_inputs, "high");
    if (low.x >= high.x || low.y >= high.y) {
      return false;
    }
  }
  else if (type == Type::Vector3) {
    const float3 low = *ValidateContext::find(node.vector3_inputs, "low"),
                 high = *ValidateContext::find(node.vector3_inputs, "high");
    if (low.x >= high.x || low.y >= high.y || low.z >= high.z) {
      return false;
    }
  }
  else {
    const float4 low = *ValidateContext::find(node.vector4_inputs, "low"),
                 high = *ValidateContext::find(node.vector4_inputs, "high");
    if (low.x >= high.x || low.y >= high.y || low.z >= high.z || low.w >= high.w) {
      return false;
    }
  }
  const size_t expected_typed_literals = scalar_edges ? size_t(has_literal) :
                                                        (has_literal ? 3 : 2);
  return node.links.size() == size_t(has_link) && node.inputs.size() == (scalar_edges ? 2 : 0) &&
         node.color3_inputs.size() == (type == Type::Color3 ? expected_typed_literals : 0) &&
         node.float4_inputs.size() == (type == Type::Color4 ? expected_typed_literals : 0) &&
         node.vector2_inputs.size() == (type == Type::Vector2 ? expected_typed_literals : 0) &&
         node.vector3_inputs.size() == (type == Type::Vector3 ? expected_typed_literals : 0) &&
         node.vector4_inputs.size() == (type == Type::Vector4 ? expected_typed_literals : 0);
}

bool validate_math_smoothstep(const Node &node, const ValidateContext &ctx)
{
  if (is_smoothstep_float(node.nodedef)) {
    const auto input = node.inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto low = node.inputs.find("low");
    const auto high = node.inputs.find("high");
    const auto output = node.outputs.find("out");
    const auto valid_edge = [&](const char *name) {
      const auto literal = node.inputs.find(name);
      const auto link = node.links.find(name);
      return (literal != node.inputs.end()) != (link != node.links.end()) &&
             (literal == node.inputs.end() || std::isfinite(literal->second)) &&
             (link == node.links.end() || ctx.valid_link(link->second, Type::Float));
    };
    /* Non-increasing literal edges are outside the defined target domain.
     * Dynamic edges preserve their links; ordering is evaluated at runtime. */
    if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
        (input != node.inputs.end() && !std::isfinite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Float)) ||
        !valid_edge("low") || !valid_edge("high") ||
        (low != node.inputs.end() && high != node.inputs.end() && low->second >= high->second) ||
        node.inputs.size() + node.links.size() != 3 || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Float || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }
  if (is_smoothstep_color3(node.nodedef) || is_smoothstep_color4(node.nodedef) ||
      vector4_smoothstep_type(node.nodedef, nullptr))
  {
    const Type type = is_smoothstep_color3(node.nodedef) ? Type::Color3 :
                      is_smoothstep_color4(node.nodedef) ? Type::Color4 :
                                                           Type::Vector4;
    if (!validate_smoothstep_typed(
            node, type, smoothstep_uses_scalar_edges(node.nodedef), ctx))
    {
      return false;
    }
    return true;
  }
  if (bool scalar_edges; vector2_smoothstep_type(node.nodedef, &scalar_edges)) {
    return validate_smoothstep_typed(node, Type::Vector2, scalar_edges, ctx);
  }
  bool scalar_edges = false;
  vector3_smoothstep_type(node.nodedef, &scalar_edges);
  return validate_smoothstep_typed(node, Type::Vector3, scalar_edges, ctx);
}

bool lower_create_math_smoothstep(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (is_smoothstep_color3(node.nodedef) || is_smoothstep_color4(node.nodedef) ||
      vector4_smoothstep_type(node.nodedef, nullptr))
  {
    const bool color3 = is_smoothstep_color3(node.nodedef);
    const bool color4 = is_smoothstep_color4(node.nodedef);
    const bool scalar_edges = smoothstep_uses_scalar_edges(node.nodedef);
    const Type type = color3 ? Type::Color3 : color4 ? Type::Color4 : Type::Vector4;
    ShaderNode *separate = color3 || color4 ?
                               static_cast<ShaderNode *>(
                                   graph->create_node<SeparateColorNode>()) :
                               static_cast<ShaderNode *>(graph->create_node<SeparateXYZNode>());
    separate->name = node.name + ".separate";
    if (color3 || color4) {
      static_cast<SeparateColorNode *>(separate)->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    ShaderNode *combine = color3 || color4 ?
                              static_cast<ShaderNode *>(graph->create_node<CombineColorNode>()) :
                              static_cast<ShaderNode *>(graph->create_node<CombineXYZNode>());
    if (color3 || color4) {
      static_cast<CombineColorNode *>(combine)->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    lowered_nodes.emplace(separate->name, separate);
    bool missing_input = false;
    const auto component = [&](const char *name, const char *channel) {
      if (scalar_edges) {
        const float *value = ctx.require(node.inputs, name, node, "input");
        if (value == nullptr) {
          missing_input = true;
          return 0.0f;
        }
        return *value;
      }
      if (color3) {
        const float3 *value = ctx.require(node.color3_inputs, name, node, "input");
        if (value == nullptr) {
          missing_input = true;
          return 0.0f;
        }
        return color3_channel_value(*value, channel);
      }
      if (color4) {
        const float4 *value = ctx.require(node.float4_inputs, name, node, "input");
        if (value == nullptr) {
          missing_input = true;
          return 0.0f;
        }
        return color4_channel_value(*value, channel);
      }
      const float4 *value = ctx.require(node.vector4_inputs, name, node, "input");
      if (value == nullptr) {
        missing_input = true;
        return 0.0f;
      }
      return vector4_channel_value(*value, channel);
    };
    const auto input_component = [&](const char *channel) {
      const float3 *color3_in = ctx.find(node.color3_inputs, "in");
      const float4 *color4_in = ctx.find(node.float4_inputs, "in");
      const float4 *vector4_in = ctx.find(node.vector4_inputs, "in");
      if (color3 && color3_in != nullptr) {
        return color3_channel_value(*color3_in, channel);
      }
      if (color4 && color4_in != nullptr) {
        return color4_channel_value(*color4_in, channel);
      }
      if (!color3 && !color4 && vector4_in != nullptr) {
        return vector4_channel_value(*vector4_in, channel);
      }
      return 0.0f;
    };
    const char *channels[] = {color3 || color4 ? "Red" : "X",
                              color3 || color4 ? "Green" : "Y",
                              color3 || color4 ? "Blue" : "Z",
                              color3 || color4 ? "Alpha" : "W"};
    for (const char *channel : channels) {
      if (type == Type::Color3 && channel[0] == 'A') {
        continue;
      }
      MapRangeNode *range = graph->create_node<MapRangeNode>();
      range->name = node.name + "." + channel;
      range->set_range_type(NODE_MAP_RANGE_SMOOTHSTEP);
      range->set_clamp(false);
      range->set_from_min(component("low", channel));
      range->set_from_max(component("high", channel));
      range->set_to_min(0.0f);
      range->set_to_max(1.0f);
      range->set_value(input_component(channel));
      lowered_nodes.emplace(range->name, range);
    }
    if (missing_input) {
      return false;
    }
    lowered = combine;
    if (color4 || type == Type::Vector4) {
      ShaderNode *fourth = ctx.require_lowered(node.name + "." + channels[3], node);
      if (fourth == nullptr) {
        return false;
      }
      lowered_nodes.emplace(node.name + (color4 ? ".Alpha" : ".W"), fourth);
    }
  }
  else if (is_smoothstep_float(node.nodedef)) {
    MapRangeNode *range = graph->create_node<MapRangeNode>();
    range->set_range_type(NODE_MAP_RANGE_SMOOTHSTEP);
    range->set_clamp(false);
    if (const auto low = node.inputs.find("low"); low != node.inputs.end()) {
      range->set_from_min(low->second);
    }
    if (const auto high = node.inputs.find("high"); high != node.inputs.end()) {
      range->set_from_max(high->second);
    }
    range->set_to_min(0.0f);
    range->set_to_max(1.0f);
    if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
      range->set_value(input->second);
    }
    lowered = range;
  }
  else if (bool scalar_edges2; vector2_smoothstep_type(node.nodedef, &scalar_edges2)) {
    SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
    input->name = node.name + ".in.separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_z(0.0f);
    lowered_nodes.emplace(input->name, input);
    bool missing_edge = false;
    for (const char *channel : {"X", "Y"}) {
      const auto value = [channel](const float2 &v) { return channel[0] == 'X' ? v.x : v.y; };
      MathNode *numerator = graph->create_node<MathNode>();
      numerator->name = node.name + "." + channel + ".numerator";
      numerator->set_math_type(NODE_MATH_SUBTRACT);
      MathNode *denominator = graph->create_node<MathNode>();
      denominator->name = node.name + "." + channel + ".denominator";
      denominator->set_math_type(NODE_MATH_SUBTRACT);
      MathNode *divide = graph->create_node<MathNode>();
      divide->name = node.name + "." + channel + ".divide";
      divide->set_math_type(NODE_MATH_DIVIDE);
      MathNode *maximum = graph->create_node<MathNode>();
      maximum->name = node.name + "." + channel + ".maximum";
      maximum->set_math_type(NODE_MATH_MAXIMUM);
      maximum->set_value2(0.0f);
      MathNode *minimum = graph->create_node<MathNode>();
      minimum->name = node.name + "." + channel + ".minimum";
      minimum->set_math_type(NODE_MATH_MINIMUM);
      minimum->set_value2(1.0f);
      MathNode *square = graph->create_node<MathNode>();
      square->name = node.name + "." + channel + ".square";
      square->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *twice = graph->create_node<MathNode>();
      twice->name = node.name + "." + channel + ".twice";
      twice->set_math_type(NODE_MATH_MULTIPLY);
      twice->set_value2(2.0f);
      MathNode *cubic = graph->create_node<MathNode>();
      cubic->name = node.name + "." + channel + ".cubic";
      cubic->set_math_type(NODE_MATH_SUBTRACT);
      cubic->set_value1(3.0f);
      MathNode *result = graph->create_node<MathNode>();
      result->name = node.name + "." + channel + ".result";
      result->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto in = node.vector2_inputs.find("in"); in != node.vector2_inputs.end())
        numerator->set_value1(value(in->second));
      const float *low_scalar = scalar_edges2 ? ctx.require(node.inputs, "low", node, "input") :
                                                nullptr;
      const float2 *low_vector = scalar_edges2 ?
                                     nullptr :
                                     ctx.require(node.vector2_inputs, "low", node, "input");
      const float *high_scalar = scalar_edges2 ? ctx.require(node.inputs, "high", node, "input") :
                                                 nullptr;
      const float2 *high_vector = scalar_edges2 ?
                                      nullptr :
                                      ctx.require(node.vector2_inputs, "high", node, "input");
      if ((scalar_edges2 && (low_scalar == nullptr || high_scalar == nullptr)) ||
          (!scalar_edges2 && (low_vector == nullptr || high_vector == nullptr)))
      {
        missing_edge = true;
        break;
      }
      const float low = scalar_edges2 ? *low_scalar : value(*low_vector);
      const float high = scalar_edges2 ? *high_scalar : value(*high_vector);
      numerator->set_value2(low);
      denominator->set_value1(high);
      denominator->set_value2(low);
      for (ShaderNode *part : {static_cast<ShaderNode *>(numerator),
                               static_cast<ShaderNode *>(denominator),
                               static_cast<ShaderNode *>(divide),
                               static_cast<ShaderNode *>(maximum),
                               static_cast<ShaderNode *>(minimum),
                               static_cast<ShaderNode *>(square),
                               static_cast<ShaderNode *>(twice),
                               static_cast<ShaderNode *>(cubic),
                               static_cast<ShaderNode *>(result)})
        lowered_nodes.emplace(part->name, part);
    }
    if (missing_edge) {
      return false;
    }
    lowered = combine;
  }
  else {
    bool scalar_edges3 = false;
    vector3_smoothstep_type(node.nodedef, &scalar_edges3);
    SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
    input->name = node.name + ".in.separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(input->name, input);
    bool missing_edge = false;
    for (const char *channel : {"X", "Y", "Z"}) {
      const auto value = [channel](const float3 &v) {
        return channel[0] == 'X' ? v.x : channel[0] == 'Y' ? v.y : v.z;
      };
      MathNode *numerator = graph->create_node<MathNode>();
      numerator->name = node.name + "." + channel + ".numerator";
      numerator->set_math_type(NODE_MATH_SUBTRACT);
      MathNode *denominator = graph->create_node<MathNode>();
      denominator->name = node.name + "." + channel + ".denominator";
      denominator->set_math_type(NODE_MATH_SUBTRACT);
      MathNode *divide = graph->create_node<MathNode>();
      divide->name = node.name + "." + channel + ".divide";
      divide->set_math_type(NODE_MATH_DIVIDE);
      MathNode *maximum = graph->create_node<MathNode>();
      maximum->name = node.name + "." + channel + ".maximum";
      maximum->set_math_type(NODE_MATH_MAXIMUM);
      maximum->set_value2(0.0f);
      MathNode *minimum = graph->create_node<MathNode>();
      minimum->name = node.name + "." + channel + ".minimum";
      minimum->set_math_type(NODE_MATH_MINIMUM);
      minimum->set_value2(1.0f);
      MathNode *square = graph->create_node<MathNode>();
      square->name = node.name + "." + channel + ".square";
      square->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *twice = graph->create_node<MathNode>();
      twice->name = node.name + "." + channel + ".twice";
      twice->set_math_type(NODE_MATH_MULTIPLY);
      twice->set_value2(2.0f);
      MathNode *cubic = graph->create_node<MathNode>();
      cubic->name = node.name + "." + channel + ".cubic";
      cubic->set_math_type(NODE_MATH_SUBTRACT);
      cubic->set_value1(3.0f);
      MathNode *result = graph->create_node<MathNode>();
      result->name = node.name + "." + channel + ".result";
      result->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto in = node.vector3_inputs.find("in"); in != node.vector3_inputs.end())
        numerator->set_value1(value(in->second));
      const float *low_scalar = scalar_edges3 ? ctx.require(node.inputs, "low", node, "input") :
                                                nullptr;
      const float3 *low_vector = scalar_edges3 ?
                                     nullptr :
                                     ctx.require(node.vector3_inputs, "low", node, "input");
      const float *high_scalar = scalar_edges3 ? ctx.require(node.inputs, "high", node, "input") :
                                                 nullptr;
      const float3 *high_vector = scalar_edges3 ?
                                      nullptr :
                                      ctx.require(node.vector3_inputs, "high", node, "input");
      if ((scalar_edges3 && (low_scalar == nullptr || high_scalar == nullptr)) ||
          (!scalar_edges3 && (low_vector == nullptr || high_vector == nullptr)))
      {
        missing_edge = true;
        break;
      }
      const float low = scalar_edges3 ? *low_scalar : value(*low_vector);
      const float high = scalar_edges3 ? *high_scalar : value(*high_vector);
      numerator->set_value2(low);
      denominator->set_value1(high);
      denominator->set_value2(low);
      for (ShaderNode *part : {static_cast<ShaderNode *>(numerator),
                               static_cast<ShaderNode *>(denominator),
                               static_cast<ShaderNode *>(divide),
                               static_cast<ShaderNode *>(maximum),
                               static_cast<ShaderNode *>(minimum),
                               static_cast<ShaderNode *>(square),
                               static_cast<ShaderNode *>(twice),
                               static_cast<ShaderNode *>(cubic),
                               static_cast<ShaderNode *>(result)})
        lowered_nodes.emplace(part->name, part);
    }
    if (missing_edge) {
      return false;
    }
    lowered = combine;
  }
  /* The creation chain's shared finish for the arms above. */
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_math_smoothstep(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  if (is_smoothstep_float(node.nodedef)) {
    ShaderNode *range = ctx.require_lowered(node.name, node);
    if (range == nullptr) {
      return false;
    }
    for (const auto &[input_name, socket] :
         {std::pair{"in", "Value"}, std::pair{"low", "From Min"}, std::pair{"high", "From Max"}})
    {
      if (const auto input = node.links.find(input_name); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), range->input(socket));
      }
    }
    return true;
  }
  if (is_smoothstep_color3(node.nodedef) || is_smoothstep_color4(node.nodedef) ||
      vector4_smoothstep_type(node.nodedef, nullptr))
  {
    const bool color3 = is_smoothstep_color3(node.nodedef);
    const bool color4 = is_smoothstep_color4(node.nodedef);
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    const Link *in_link = ctx.find(node.links, "in");
    if (in_link != nullptr) {
      graph->connect(ctx.resolve_output(*in_link),
                     separate->input(color3 || color4 ? "Color" : "Vector"));
    }
    const char *channels[] = {color3 || color4 ? "Red" : "X",
                              color3 || color4 ? "Green" : "Y",
                              color3 || color4 ? "Blue" : "Z",
                              color3 || color4 ? "Alpha" : "W"};
    for (const char *channel : channels) {
      if (color3 && channel[0] == 'A') {
        continue;
      }
      ShaderNode *range = ctx.require_lowered(node.name + "." + channel, node);
      if (range == nullptr) {
        return false;
      }
      if (in_link != nullptr) {
        ShaderOutput *source = nullptr;
        if (channel[0] == 'A') {
          source = ctx.resolve_color4_alpha(*in_link);
        }
        else if (channel[0] == 'W') {
          source = ctx.resolve_vector4_w(*in_link);
        }
        else {
          source = separate->output(channel);
        }
        graph->connect(source, range->input("Value"));
      }
      if (channel[0] != 'A' && channel[0] != 'W') {
        graph->connect(range->output("Result"), combine->input(channel));
      }
    }
    return true;
  }
  /* vector2/vector3 smoothstep. */
  const bool vector2 = vector2_smoothstep_type(node.nodedef, nullptr);
  ShaderNode *input = ctx.require_lowered(node.name + ".in.separate", node);
  ShaderNode *combine = ctx.require_lowered(node.name, node);
  if (input == nullptr || combine == nullptr) {
    return false;
  }
  if (const auto link = node.links.find("in"); link != node.links.end())
    graph->connect(ctx.resolve_output(link->second), input->input("Vector"));
  bool missing_stage = false;
  const auto stage = [&](const string &name) {
    ShaderNode *part = ctx.require_lowered(name, node);
    if (part == nullptr) {
      missing_stage = true;
    }
    return part;
  };
  const char *channels2[] = {"X", "Y"};
  const char *channels3[] = {"X", "Y", "Z"};
  for (const char *channel : vector2 ? channels2 : channels3) {
    if (vector2 && channel[0] == 'Z') {
      break;
    }
    ShaderNode *numerator = stage(node.name + "." + channel + ".numerator");
    ShaderNode *denominator = stage(node.name + "." + channel + ".denominator");
    ShaderNode *divide = stage(node.name + "." + channel + ".divide");
    ShaderNode *maximum = stage(node.name + "." + channel + ".maximum");
    ShaderNode *minimum = stage(node.name + "." + channel + ".minimum");
    ShaderNode *square = stage(node.name + "." + channel + ".square");
    ShaderNode *twice = stage(node.name + "." + channel + ".twice");
    ShaderNode *cubic = stage(node.name + "." + channel + ".cubic");
    ShaderNode *result = stage(node.name + "." + channel + ".result");
    if (missing_stage) {
      return false;
    }
    if (node.links.find("in") != node.links.end())
      graph->connect(input->output(channel), numerator->input("Value1"));
    graph->connect(numerator->output("Value"), divide->input("Value1"));
    graph->connect(denominator->output("Value"), divide->input("Value2"));
    graph->connect(divide->output("Value"), maximum->input("Value1"));
    graph->connect(maximum->output("Value"), minimum->input("Value1"));
    graph->connect(minimum->output("Value"), square->input("Value1"));
    graph->connect(minimum->output("Value"), square->input("Value2"));
    graph->connect(minimum->output("Value"), twice->input("Value1"));
    graph->connect(twice->output("Value"), cubic->input("Value2"));
    graph->connect(square->output("Value"), result->input("Value1"));
    graph->connect(cubic->output("Value"), result->input("Value2"));
    graph->connect(result->output("Value"), combine->input(channel));
  }
  return true;
}

ShaderOutput *resolve_math_smoothstep_output(const Link &link,
                                             const Node &source,
                                             const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  /* The typed sections of graph.cpp's output resolution, restricted to this
   * family's producers. */
  if (link.type == Type::Float) {
    return lowered->output("Result");
  }
  if (link.type == Type::Color3) {
    return lowered->output("Color");
  }
  if (link.type == Type::Vector2 || link.type == Type::Vector3 || link.type == Type::Vector4) {
    return lowered->output("Vector");
  }
  (void)source;
  return nullptr;
}

/* F5 sidecar hook: a vector4 smoothstep's W is the fourth channel's
 * smoothstep stage (the chain resolved it as `<name>.W -> "Result"`). */
ShaderOutput *lowered_math_smoothstep_vector4_w(const Link &link,
                                                const Node & /*source*/,
                                                const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Result");
}

}  // namespace

void register_math_smoothstep_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_math_smoothstep,
                           lower_create_math_smoothstep,
                           lower_connect_math_smoothstep,
                           resolve_math_smoothstep_output};
  /* Only the vector4 variants own a W sidecar. */
  handlers.lowered_vector4_w = lowered_math_smoothstep_vector4_w;
  for (const char *id : {smoothstep_vector4_id, smoothstep_vector4_fa_id}) {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after the id group: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_vector4_w = nullptr;
  for (const char *id : {smoothstep_float_id,
                         smoothstep_color3_id,
                         smoothstep_color3fa_id,
                         smoothstep_vector2_id,
                         smoothstep_vector2_fa_id,
                         smoothstep_vector3_id,
                         smoothstep_vector3_fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
