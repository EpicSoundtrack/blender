/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>
#include <tuple>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX linear remap/range family: <remap> and <range> over
 * float/color3/vector2/vector3/vector4 (the color4 variants were registered
 * by the color4 family and are NOT retaken; their ids in copied fused
 * conditions below are dead terms kept for byte parity). <range> may carry a
 * per-component gamma and a doclamp; both lower to the shared
 * normalize/abs-pow-sign/denormalize stage network. */
constexpr const char *remap_float_id = "ND_remap_float";
constexpr const char *range_float_id = "ND_range_float";
constexpr const char *remap_color3_id = "ND_remap_color3";
constexpr const char *remap_color3fa_id = "ND_remap_color3FA";
constexpr const char *range_color3_id = "ND_range_color3";
constexpr const char *range_color3fa_id = "ND_range_color3FA";
constexpr const char *remap_vector2_id = "ND_remap_vector2";
constexpr const char *remap_vector2fa_id = "ND_remap_vector2FA";
constexpr const char *range_vector2_id = "ND_range_vector2";
constexpr const char *range_vector2fa_id = "ND_range_vector2FA";
constexpr const char *remap_vector3_id = "ND_remap_vector3";
constexpr const char *remap_vector3fa_id = "ND_remap_vector3FA";
constexpr const char *range_vector3_id = "ND_range_vector3";
constexpr const char *range_vector3fa_id = "ND_range_vector3FA";
constexpr const char *remap_vector4_id = "ND_remap_vector4";
constexpr const char *remap_vector4fa_id = "ND_remap_vector4FA";
constexpr const char *range_vector4_id = "ND_range_vector4";
constexpr const char *range_vector4fa_id = "ND_range_vector4FA";
/* Dead terms in copied fused conditions (registered color4 ids). */
constexpr const char *remap_color4_id = "ND_remap_color4";
constexpr const char *remap_color4fa_id = "ND_remap_color4FA";
constexpr const char *range_color4_id = "ND_range_color4";
constexpr const char *range_color4fa_id = "ND_range_color4FA";

/* Family-domain predicate copies. The graph.cpp originals STAY: the shared
 * Color4/Vector4 admission allow-lists and the staying has_native_w neighbor
 * checks inspect nodes of any nodedef through them. */
bool is_linear_range_float(const string &nodedef)
{
  return nodedef == remap_float_id || nodedef == range_float_id;
}

bool is_linear_range_color3(const string &nodedef)
{
  return nodedef == remap_color3_id || nodedef == range_color3_id ||
         nodedef == remap_color3fa_id || nodedef == range_color3fa_id;
}

bool is_linear_range_color4(const string &nodedef)
{
  return nodedef == remap_color4_id || nodedef == range_color4_id ||
         nodedef == remap_color4fa_id || nodedef == range_color4fa_id;
}

bool is_linear_range_vector2(const string &nodedef)
{
  return nodedef == remap_vector2_id || nodedef == range_vector2_id ||
         nodedef == remap_vector2fa_id || nodedef == range_vector2fa_id;
}

bool is_linear_range_vector3(const string &nodedef)
{
  return nodedef == remap_vector3_id || nodedef == remap_vector3fa_id ||
         nodedef == range_vector3_id || nodedef == range_vector3fa_id;
}

bool is_linear_range_vector4(const string &nodedef)
{
  return nodedef == remap_vector4_id || nodedef == remap_vector4fa_id ||
         nodedef == range_vector4_id || nodedef == range_vector4fa_id;
}

bool is_linear_range_scalar_bounds(const string &nodedef)
{
  return nodedef == remap_color3fa_id || nodedef == range_color3fa_id ||
         nodedef == remap_color4fa_id || nodedef == range_color4fa_id ||
         nodedef == remap_vector2fa_id || nodedef == range_vector2fa_id ||
         nodedef == remap_vector3fa_id || nodedef == range_vector3fa_id ||
         nodedef == remap_vector4fa_id || nodedef == range_vector4fa_id;
}

/* Shared-helper copy (the graph.cpp original stays for the shared admission
 * checks; lower_geometric.cpp keeps its own copy too). */
bool fallback_maps_are_empty(const Node &node)
{
  return node.fallback_inputs.empty() && node.fallback_int_inputs.empty() &&
         node.fallback_color3_inputs.empty() && node.fallback_float4_inputs.empty() &&
         node.fallback_vector2_inputs.empty() && node.fallback_vector3_inputs.empty() &&
         node.fallback_vector4_inputs.empty();
}

/* Channel-value selector copies (the graph.cpp originals stay for the
 * vector4-math arms until that family moves). */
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

/* MOVED whole with the family (its only callers are the range arms below).
 * Builds one channel's normalize/abs-pow-sign/denormalize stage network; the
 * FINAL node is `prefix`, and `prefix + ".normalize"` exists only when there
 * is a gamma stage. */
void add_range_channel_lowering_nodes(ShaderGraph *graph,
                                      unordered_map<string, ShaderNode *> &lowered_nodes,
                                      const string &prefix,
                                      const float from_min,
                                      const float from_max,
                                      const float to_min,
                                      const float to_max,
                                      const float value,
                                      const float gamma,
                                      const bool clamp_result)
{
  if (gamma == 1.0f) {
    MapRangeNode *range = graph->create_node<MapRangeNode>();
    range->name = prefix;
    range->set_range_type(NODE_MAP_RANGE_LINEAR);
    range->set_clamp(clamp_result);
    range->set_from_min(from_min);
    range->set_from_max(from_max);
    range->set_to_min(to_min);
    range->set_to_max(to_max);
    range->set_value(value);
    lowered_nodes.emplace(range->name, range);
    return;
  }

  MapRangeNode *normalize = graph->create_node<MapRangeNode>();
  normalize->name = prefix + ".normalize";
  normalize->set_range_type(NODE_MAP_RANGE_LINEAR);
  normalize->set_clamp(false);
  normalize->set_from_min(from_min);
  normalize->set_from_max(from_max);
  normalize->set_to_min(0.0f);
  normalize->set_to_max(1.0f);
  normalize->set_value(value);
  /* abs/sign are load-bearing: pow() of a negative base is undefined, and the
   * normalised value leaves 0..1 exactly when `in` falls outside
   * inlow..inhigh -- the case doclamp exists for. */
  MathNode *absolute = graph->create_node<MathNode>();
  absolute->name = prefix + ".abs";
  absolute->set_math_type(NODE_MATH_ABSOLUTE);
  MathNode *power = graph->create_node<MathNode>();
  power->name = prefix + ".power";
  power->set_math_type(NODE_MATH_POWER);
  power->set_value2(1.0f / gamma);
  MathNode *sign = graph->create_node<MathNode>();
  sign->name = prefix + ".sign";
  sign->set_math_type(NODE_MATH_SIGN);
  MathNode *signed_power = graph->create_node<MathNode>();
  signed_power->name = prefix + ".gamma";
  signed_power->set_math_type(NODE_MATH_MULTIPLY);
  MapRangeNode *denormalize = graph->create_node<MapRangeNode>();
  denormalize->name = prefix;
  denormalize->set_range_type(NODE_MAP_RANGE_LINEAR);
  denormalize->set_clamp(clamp_result);
  denormalize->set_from_min(0.0f);
  denormalize->set_from_max(1.0f);
  denormalize->set_to_min(to_min);
  denormalize->set_to_max(to_max);

  graph->connect(normalize->output("Result"), absolute->input("Value1"));
  graph->connect(normalize->output("Result"), sign->input("Value1"));
  graph->connect(absolute->output("Value"), power->input("Value1"));
  graph->connect(power->output("Value"), signed_power->input("Value1"));
  graph->connect(sign->output("Value"), signed_power->input("Value2"));
  graph->connect(signed_power->output("Value"), denormalize->input("Value"));

  lowered_nodes.emplace(normalize->name, normalize);
  lowered_nodes.emplace(absolute->name, absolute);
  lowered_nodes.emplace(power->name, power);
  lowered_nodes.emplace(sign->name, sign);
  lowered_nodes.emplace(signed_power->name, signed_power);
  lowered_nodes.emplace(denormalize->name, denormalize);
}

/* MOVED whole with the family. Vector form of
 * add_range_channel_lowering_nodes(): vector2/vector3 range lowers to ONE
 * VectorMapRange rather than per channel, so the gamma stage is built from
 * vector math instead of decomposing into channels: Cycles has
 * NODE_VECTOR_MATH_{ABSOLUTE,POWER,SIGN}, which is exactly
 * sign(t) * pow(abs(t), 1/gamma) componentwise. Same naming contract as the
 * scalar helper. */
void add_vector_range_lowering_nodes(ShaderGraph *graph,
                                     unordered_map<string, ShaderNode *> &lowered_nodes,
                                     const string &prefix,
                                     const float3 &from_min,
                                     const float3 &from_max,
                                     const float3 &to_min,
                                     const float3 &to_max,
                                     const float3 &value,
                                     const float3 &gamma,
                                     const bool has_value,
                                     const bool clamp_result)
{
  const bool unit_gamma = gamma.x == 1.0f && gamma.y == 1.0f && gamma.z == 1.0f;
  if (unit_gamma) {
    VectorMapRangeNode *range = graph->create_node<VectorMapRangeNode>();
    range->name = prefix;
    range->set_range_type(NODE_MAP_RANGE_LINEAR);
    range->set_use_clamp(clamp_result);
    range->set_from_min(from_min);
    range->set_from_max(from_max);
    range->set_to_min(to_min);
    range->set_to_max(to_max);
    if (has_value)
      range->set_vector(value);
    lowered_nodes.emplace(range->name, range);
    return;
  }

  VectorMapRangeNode *normalize = graph->create_node<VectorMapRangeNode>();
  normalize->name = prefix + ".normalize";
  normalize->set_range_type(NODE_MAP_RANGE_LINEAR);
  normalize->set_use_clamp(false);
  normalize->set_from_min(from_min);
  normalize->set_from_max(from_max);
  normalize->set_to_min(zero_float3());
  normalize->set_to_max(one_float3());
  if (has_value)
    normalize->set_vector(value);
  VectorMathNode *absolute = graph->create_node<VectorMathNode>();
  absolute->name = prefix + ".abs";
  absolute->set_math_type(NODE_VECTOR_MATH_ABSOLUTE);
  VectorMathNode *power = graph->create_node<VectorMathNode>();
  power->name = prefix + ".power";
  power->set_math_type(NODE_VECTOR_MATH_POWER);
  power->set_vector2(make_float3(1.0f / gamma.x, 1.0f / gamma.y, 1.0f / gamma.z));
  VectorMathNode *sign = graph->create_node<VectorMathNode>();
  sign->name = prefix + ".sign";
  sign->set_math_type(NODE_VECTOR_MATH_SIGN);
  VectorMathNode *signed_power = graph->create_node<VectorMathNode>();
  signed_power->name = prefix + ".gamma";
  signed_power->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
  VectorMapRangeNode *denormalize = graph->create_node<VectorMapRangeNode>();
  denormalize->name = prefix;
  denormalize->set_range_type(NODE_MAP_RANGE_LINEAR);
  denormalize->set_use_clamp(clamp_result);
  denormalize->set_from_min(zero_float3());
  denormalize->set_from_max(one_float3());
  denormalize->set_to_min(to_min);
  denormalize->set_to_max(to_max);

  graph->connect(normalize->output("Vector"), absolute->input("Vector1"));
  graph->connect(normalize->output("Vector"), sign->input("Vector1"));
  graph->connect(absolute->output("Vector"), power->input("Vector1"));
  graph->connect(power->output("Vector"), signed_power->input("Vector1"));
  graph->connect(sign->output("Vector"), signed_power->input("Vector2"));
  graph->connect(signed_power->output("Vector"), denormalize->input("Vector"));

  for (ShaderNode *stage : {(ShaderNode *)normalize,
                            (ShaderNode *)absolute,
                            (ShaderNode *)power,
                            (ShaderNode *)sign,
                            (ShaderNode *)signed_power,
                            (ShaderNode *)denormalize})
  {
    lowered_nodes.emplace(stage->name, stage);
  }
}

/* MOVED whole with the family. Entry socket for a channel built by
 * add_range_channel_lowering_nodes(). The lookup is checked: a missing final
 * node returns nullptr for the caller to refuse. */
ShaderNode *range_channel_entry(unordered_map<string, ShaderNode *> &lowered_nodes,
                                const string &prefix)
{
  const auto normalize = lowered_nodes.find(prefix + ".normalize");
  if (normalize != lowered_nodes.end()) {
    return normalize->second;
  }
  const auto final_node = lowered_nodes.find(prefix);
  return final_node == lowered_nodes.end() ? nullptr : final_node->second;
}

/* MOVED whole with the family (its only caller was the color4/vector4 range
 * validate branch). The reads are checked via hoisted pointers; every deref
 * sits behind the same short-circuit guards as the original raw reads. */
bool validate_linear_range4(const Node &node,
                            const Type type,
                            const bool scalar_bounds,
                            const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto input_link = node.links.find("in");
  const bool has_link = input_link != node.links.end();
  const float4 *in_color4 = ValidateContext::find(node.float4_inputs, "in");
  const float4 *in_vector4 = ValidateContext::find(node.vector4_inputs, "in");
  const bool has_literal = type == Type::Color4 ?
                               in_color4 != nullptr && ctx.finite(*in_color4) :
                               in_vector4 != nullptr && ctx.finite(*in_vector4);
  const auto finite_bound = [&](const char *name) {
    if (scalar_bounds) {
      const auto value = node.inputs.find(name);
      return value != node.inputs.end() && std::isfinite(value->second);
    }
    if (type == Type::Color4) {
      const auto value = node.float4_inputs.find(name);
      return value != node.float4_inputs.end() && ctx.finite(value->second);
    }
    const auto value = node.vector4_inputs.find(name);
    return value != node.vector4_inputs.end() && ctx.finite(value->second);
  };
  if (output == node.outputs.end() || output->second != type || node.outputs.size() != 1 ||
      has_link == has_literal || (has_link && !ctx.valid_link(input_link->second, type)) ||
      !finite_bound("inlow") || !finite_bound("inhigh") || !finite_bound("outlow") ||
      !finite_bound("outhigh") || !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty())
  {
    return false;
  }
  const auto bound4 = [&](const char *name) {
    const float *scalar = ValidateContext::find(node.inputs, name);
    const float4 *color4 = ValidateContext::find(node.float4_inputs, name);
    const float4 *vector4 = ValidateContext::find(node.vector4_inputs, name);
    /* finite_bound() above guarantees the selected map entry exists. */
    return scalar_bounds        ? make_float4(scalar != nullptr ? *scalar : 0.0f) :
           type == Type::Color4 ? (color4 != nullptr ? *color4 : zero_float4()) :
                                  (vector4 != nullptr ? *vector4 : zero_float4());
  };
  const float4 inlow = bound4("inlow");
  const float4 inhigh = bound4("inhigh");
  if (inlow.x == inhigh.x || inlow.y == inhigh.y || inlow.z == inhigh.z || inlow.w == inhigh.w) {
    return false;
  }
  const bool is_range = node.nodedef == range_color4_id || node.nodedef == range_color4fa_id ||
                        node.nodedef == range_vector4_id || node.nodedef == range_vector4fa_id;
  if (is_range) {
    const auto doclamp = node.int_inputs.find("doclamp");
    const float *gamma_scalar = ValidateContext::find(node.inputs, "gamma");
    const float4 *gamma_color4 = ValidateContext::find(node.float4_inputs, "gamma");
    const float4 *gamma_vector4 = ValidateContext::find(node.vector4_inputs, "gamma");
    const bool gamma_ok = scalar_bounds ?
                              (gamma_scalar == nullptr ||
                               (std::isfinite(*gamma_scalar) && *gamma_scalar != 0.0f)) :
                              (type == Type::Color4 ?
                                   gamma_color4 == nullptr ||
                                       (ctx.finite(*gamma_color4) && gamma_color4->x != 0.0f &&
                                        gamma_color4->y != 0.0f && gamma_color4->z != 0.0f &&
                                        gamma_color4->w != 0.0f) :
                                   gamma_vector4 == nullptr ||
                                       (ctx.finite(*gamma_vector4) && gamma_vector4->x != 0.0f &&
                                        gamma_vector4->y != 0.0f && gamma_vector4->z != 0.0f &&
                                        gamma_vector4->w != 0.0f));
    const float4 outlow = bound4("outlow");
    const float4 outhigh = bound4("outhigh");
    if (!gamma_ok || doclamp == node.int_inputs.end() ||
        (doclamp->second != 0 && doclamp->second != 1) || node.int_inputs.size() != 1 ||
        (doclamp->second && (outlow.x > outhigh.x || outlow.y > outhigh.y ||
                             outlow.z > outhigh.z || outlow.w > outhigh.w)))
    {
      return false;
    }
  }
  else if (!node.int_inputs.empty()) {
    return false;
  }
  const bool has_typed_gamma = type == Type::Color4 ? node.float4_inputs.contains("gamma") :
                                                      node.vector4_inputs.contains("gamma");
  const size_t expected_typed_literals = scalar_bounds ? size_t(has_literal) :
                                                         (has_literal ? 5 : 4) +
                                                             size_t(is_range && has_typed_gamma);
  return node.links.size() == size_t(has_link) &&
         node.inputs.size() ==
             (scalar_bounds ? 4 + size_t(is_range && node.inputs.contains("gamma")) : 0) &&
         node.float4_inputs.size() == (type == Type::Color4 ? expected_typed_literals : 0) &&
         node.vector4_inputs.size() == (type == Type::Vector4 ? expected_typed_literals : 0) &&
         node.color3_inputs.empty() && node.vector2_inputs.empty() && node.vector3_inputs.empty();
}

bool validate_math_range(const Node &node, const ValidateContext &ctx)
{
  if (is_linear_range_float(node.nodedef)) {
    const auto input = node.inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    const auto valid_finite_input = [&](const char *name) {
      const auto value = node.inputs.find(name);
      return value != node.inputs.end() && std::isfinite(value->second);
    };
    const auto valid_bound = [&](const char *name) {
      const auto value = node.inputs.find(name);
      const auto link = node.links.find(name);
      if (node.nodedef != remap_float_id) {
        return value != node.inputs.end() && std::isfinite(value->second) &&
               link == node.links.end();
      }
      return (value != node.inputs.end()) != (link != node.links.end()) &&
             (value != node.inputs.end() ? std::isfinite(value->second) :
                                           ctx.valid_link(link->second, Type::Float));
    };
    size_t linked_bounds = 0;
    for (const char *name : {"inlow", "inhigh", "outlow", "outhigh"}) {
      linked_bounds += size_t(node.links.contains(name));
    }
    /* Identical source sockets guarantee a zero input width. Distinct dynamic
     * bounds may still coincide at runtime; that cannot be proven here. */
    const Link *inlow_link = ValidateContext::find(node.links, "inlow");
    const Link *inhigh_link = ValidateContext::find(node.links, "inhigh");
    const bool identical_dynamic_edges = node.nodedef == remap_float_id &&
                                         inlow_link != nullptr && inhigh_link != nullptr &&
                                         inlow_link->source_node == inhigh_link->source_node &&
                                         inlow_link->source_output == inhigh_link->source_output;
    const float *inlow_literal = ValidateContext::find(node.inputs, "inlow");
    const float *inhigh_literal = ValidateContext::find(node.inputs, "inhigh");
    const float *gamma_literal = ValidateContext::find(node.inputs, "gamma");
    if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
        (input != node.inputs.end() && !std::isfinite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Float)) ||
        !valid_bound("inlow") || !valid_bound("inhigh") || !valid_bound("outlow") ||
        !valid_bound("outhigh") || identical_dynamic_edges ||
        (inlow_literal != nullptr && inhigh_literal != nullptr &&
         *inlow_literal == *inhigh_literal) ||
        /* range may carry a gamma literal; omitted gamma is the MaterialX
         * default 1.0, which lower() already installs. */
        (node.nodedef == range_float_id && gamma_literal != nullptr &&
         (!valid_finite_input("gamma") || *gamma_literal == 0.0f)) ||
        (node.nodedef != range_float_id && gamma_literal != nullptr) ||
        node.inputs.size() !=
            size_t(input == node.inputs.end() ? 4 : 5) +
                size_t(node.nodedef == range_float_id && node.inputs.contains("gamma")) -
                linked_bounds ||
        node.links.size() != size_t(input_link != node.links.end()) + linked_bounds ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Float || node.outputs.size() != 1)
    {
      return false;
    }
    if (node.nodedef == remap_float_id) {
      if (!node.int_inputs.empty())
        return false;
    }
    else {
      const auto doclamp = node.int_inputs.find("doclamp");
      const float *outlow = ValidateContext::find(node.inputs, "outlow");
      const float *outhigh = ValidateContext::find(node.inputs, "outhigh");
      if (doclamp == node.int_inputs.end() || (doclamp->second != 0 && doclamp->second != 1) ||
          node.int_inputs.size() != 1 ||
          (doclamp->second &&
           (outlow == nullptr || outhigh == nullptr || *outlow > *outhigh)))
      {
        return false;
      }
    }
    return true;
  }
  if (is_linear_range_color4(node.nodedef) || is_linear_range_vector4(node.nodedef)) {
    if (!validate_linear_range4(node,
                                is_linear_range_color4(node.nodedef) ? Type::Color4 :
                                                                       Type::Vector4,
                                is_linear_range_scalar_bounds(node.nodedef),
                                ctx))
    {
      return false;
    }
    return true;
  }
  if (is_linear_range_color3(node.nodedef)) {
    const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
    const bool is_range = node.nodedef == range_color3_id || node.nodedef == range_color3fa_id;
    const auto input = node.color3_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    const auto valid_finite_input = [&](const char *name) {
      if (scalar_bounds) {
        const auto value = node.inputs.find(name);
        return value != node.inputs.end() && std::isfinite(value->second);
      }
      const auto value = node.color3_inputs.find(name);
      return value != node.color3_inputs.end() && std::isfinite(value->second.x) &&
             std::isfinite(value->second.y) && std::isfinite(value->second.z);
    };
    /* Hoisted checked reads; each deref below sits behind the same
     * short-circuit guards as the original unchecked reads. */
    const float *inlow_s = ValidateContext::find(node.inputs, "inlow");
    const float *inhigh_s = ValidateContext::find(node.inputs, "inhigh");
    const float *outlow_s = ValidateContext::find(node.inputs, "outlow");
    const float *outhigh_s = ValidateContext::find(node.inputs, "outhigh");
    const float3 *inlow_c = ValidateContext::find(node.color3_inputs, "inlow");
    const float3 *inhigh_c = ValidateContext::find(node.color3_inputs, "inhigh");
    const float3 *outlow_c = ValidateContext::find(node.color3_inputs, "outlow");
    const float3 *outhigh_c = ValidateContext::find(node.color3_inputs, "outhigh");
    const float3 *gamma_c = ValidateContext::find(node.color3_inputs, "gamma");
    if ((input == node.color3_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.color3_inputs.end() &&
         (!std::isfinite(input->second.x) || !std::isfinite(input->second.y) ||
          !std::isfinite(input->second.z))) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Color3)) ||
        !valid_finite_input("inlow") || !valid_finite_input("inhigh") ||
        !valid_finite_input("outlow") || !valid_finite_input("outhigh") ||
        (scalar_bounds ? *inlow_s == *inhigh_s :
                         (inlow_c->x == inhigh_c->x || inlow_c->y == inhigh_c->y ||
                          inlow_c->z == inhigh_c->z)) ||
        /* range may carry per-channel gamma in color3_inputs; omitted gamma
         * is the MaterialX default 1.0, which lower() already installs. */
        (is_range && gamma_c != nullptr &&
         (!ctx.finite(*gamma_c) || gamma_c->x == 0.0f || gamma_c->y == 0.0f ||
          gamma_c->z == 0.0f)) ||
        (!is_range && gamma_c != nullptr) ||
        node.color3_inputs.size() != size_t(is_range && node.color3_inputs.contains("gamma")) +
                                         (scalar_bounds ?
                                              (input == node.color3_inputs.end() ? 0 : 1) :
                                              (input == node.color3_inputs.end() ? 4 : 5)) ||
        node.inputs.size() != (scalar_bounds ? 4 : 0) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        output == node.outputs.end() || output->second != Type::Color3 ||
        node.outputs.size() != 1)
    {
      return false;
    }
    if (node.nodedef == remap_color3_id || node.nodedef == remap_color3fa_id) {
      if (!node.int_inputs.empty())
        return false;
    }
    else {
      const auto doclamp = node.int_inputs.find("doclamp");
      const float3 outlow = scalar_bounds ? make_float3(*outlow_s) : *outlow_c;
      const float3 outhigh = scalar_bounds ? make_float3(*outhigh_s) : *outhigh_c;
      if (doclamp == node.int_inputs.end() || (doclamp->second != 0 && doclamp->second != 1) ||
          node.int_inputs.size() != 1 ||
          (doclamp->second &&
           (outlow.x > outhigh.x || outlow.y > outhigh.y || outlow.z > outhigh.z)))
      {
        return false;
      }
    }
    return true;
  }
  if (node.nodedef == remap_vector2_id || node.nodedef == remap_vector2fa_id ||
      node.nodedef == remap_vector3_id || node.nodedef == remap_vector3fa_id)
  {
    const bool vector2 = node.nodedef == remap_vector2_id || node.nodedef == remap_vector2fa_id;
    const bool scalar_bounds = node.nodedef == remap_vector2fa_id ||
                               node.nodedef == remap_vector3fa_id;
    const Type vector_type = vector2 ? Type::Vector2 : Type::Vector3;
    size_t scalar_literals = 0, vector_literals = 0, links = 0;
    for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
      const bool scalar = scalar_bounds && string(role) != "in";
      const bool literal = scalar  ? node.inputs.contains(role) :
                           vector2 ? node.vector2_inputs.contains(role) :
                                     node.vector3_inputs.contains(role);
      const bool linked = node.links.contains(role);
      if (literal == linked)
        return false;
      if (literal) {
        const float *scalar_value = ValidateContext::find(node.inputs, role);
        const float2 *vector2_value = ValidateContext::find(node.vector2_inputs, role);
        const float3 *vector3_value = ValidateContext::find(node.vector3_inputs, role);
        const bool finite = scalar  ? std::isfinite(*scalar_value) :
                            vector2 ? ctx.finite(*vector2_value) :
                                      ctx.finite(*vector3_value);
        if (!finite)
          return false;
        if (scalar)
          ++scalar_literals;
        else
          ++vector_literals;
      }
      else {
        const Link *role_link = ValidateContext::find(node.links, role);
        if (scalar ? !ctx.valid_finite_float_link(*role_link) :
                     !ctx.valid_link(*role_link, vector_type))
          return false;
        ++links;
      }
    }
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (node.inputs.size() != scalar_literals || node.links.size() != links ||
        node.vector2_inputs.size() != (vector2 ? vector_literals : 0) ||
        node.vector3_inputs.size() != (vector2 ? 0 : vector_literals) ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || !fallback_maps_are_empty(node) ||
        node.outputs.size() != 1 || !node.outputs.contains("out") || out == nullptr ||
        *out != vector_type)
      return false;
    if (!node.links.contains("inlow") && !node.links.contains("inhigh")) {
      const float *inlow_s = ValidateContext::find(node.inputs, "inlow");
      const float *inhigh_s = ValidateContext::find(node.inputs, "inhigh");
      const float2 *inlow_v2 = ValidateContext::find(node.vector2_inputs, "inlow");
      const float2 *inhigh_v2 = ValidateContext::find(node.vector2_inputs, "inhigh");
      const float3 *inlow_v3 = ValidateContext::find(node.vector3_inputs, "inlow");
      const float3 *inhigh_v3 = ValidateContext::find(node.vector3_inputs, "inhigh");
      const bool equal = scalar_bounds ? *inlow_s == *inhigh_s :
                         vector2       ? (inlow_v2->x == inhigh_v2->x ||
                                    inlow_v2->y == inhigh_v2->y) :
                                         (inlow_v3->x == inhigh_v3->x ||
                                    inlow_v3->y == inhigh_v3->y ||
                                    inlow_v3->z == inhigh_v3->z);
      if (equal)
        return false;
    }
    return true;
  }
  if (is_linear_range_vector2(node.nodedef)) {
    const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
    const bool is_range = node.nodedef == range_vector2_id || node.nodedef == range_vector2fa_id;
    const auto input = node.vector2_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    const auto valid_finite_input = [&](const char *name) {
      if (scalar_bounds) {
        const auto value = node.inputs.find(name);
        return value != node.inputs.end() && std::isfinite(value->second);
      }
      const auto value = node.vector2_inputs.find(name);
      return value != node.vector2_inputs.end() && std::isfinite(value->second.x) &&
             std::isfinite(value->second.y);
    };
    const float *inlow_s = ValidateContext::find(node.inputs, "inlow");
    const float *inhigh_s = ValidateContext::find(node.inputs, "inhigh");
    const float *outlow_s = ValidateContext::find(node.inputs, "outlow");
    const float *outhigh_s = ValidateContext::find(node.inputs, "outhigh");
    const float2 *inlow_v = ValidateContext::find(node.vector2_inputs, "inlow");
    const float2 *inhigh_v = ValidateContext::find(node.vector2_inputs, "inhigh");
    const float2 *outlow_v = ValidateContext::find(node.vector2_inputs, "outlow");
    const float2 *outhigh_v = ValidateContext::find(node.vector2_inputs, "outhigh");
    const float2 *gamma_v = ValidateContext::find(node.vector2_inputs, "gamma");
    if ((input == node.vector2_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.vector2_inputs.end() &&
         (!std::isfinite(input->second.x) || !std::isfinite(input->second.y))) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector2)) ||
        !valid_finite_input("inlow") || !valid_finite_input("inhigh") ||
        !valid_finite_input("outlow") || !valid_finite_input("outhigh") ||
        (!scalar_bounds &&
         (inlow_v->x == inhigh_v->x || inlow_v->y == inhigh_v->y)) ||
        (scalar_bounds && *inlow_s == *inhigh_s) ||
        /* range may carry per-component gamma; omitted gamma is the
         * MaterialX default 1.0, which lower() already installs. */
        (is_range && gamma_v != nullptr &&
         (!std::isfinite(gamma_v->x) || !std::isfinite(gamma_v->y) || gamma_v->x == 0.0f ||
          gamma_v->y == 0.0f)) ||
        (!is_range && gamma_v != nullptr) ||
        node.vector2_inputs.size() != size_t(is_range && node.vector2_inputs.contains("gamma")) +
                                          (scalar_bounds ?
                                               (input == node.vector2_inputs.end() ? 0 : 1) :
                                               (input == node.vector2_inputs.end() ? 4 : 5)) ||
        node.inputs.size() != (scalar_bounds ? 4 : 0) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        (!scalar_bounds && !node.inputs.empty()) || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Vector2 || node.outputs.size() != 1)
    {
      return false;
    }
    if (node.nodedef == range_vector2_id || node.nodedef == range_vector2fa_id) {
      const auto doclamp = node.int_inputs.find("doclamp");
      const float2 outlow = scalar_bounds ? make_float2(*outlow_s) : *outlow_v;
      const float2 outhigh = scalar_bounds ? make_float2(*outhigh_s) : *outhigh_v;
      if (doclamp == node.int_inputs.end() || (doclamp->second != 0 && doclamp->second != 1) ||
          node.int_inputs.size() != 1 ||
          (doclamp->second && (outlow.x > outhigh.x || outlow.y > outhigh.y)))
      {
        return false;
      }
    }
    else if (!node.int_inputs.empty()) {
      return false;
    }
    return true;
  }
  /* is_linear_range_vector3. */
  const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
  const bool is_range = node.nodedef == range_vector3_id || node.nodedef == range_vector3fa_id;
  const auto input = node.vector3_inputs.find("in");
  const auto input_link = node.links.find("in");
  const auto output = node.outputs.find("out");
  const auto finite_bound = [&](const char *name) {
    if (scalar_bounds) {
      const auto value = node.inputs.find(name);
      return value != node.inputs.end() && std::isfinite(value->second);
    }
    const auto value = node.vector3_inputs.find(name);
    return value != node.vector3_inputs.end() && std::isfinite(value->second.x) &&
           std::isfinite(value->second.y) && std::isfinite(value->second.z);
  };
  const float *inlow_s = ValidateContext::find(node.inputs, "inlow");
  const float *inhigh_s = ValidateContext::find(node.inputs, "inhigh");
  const float *outlow_s = ValidateContext::find(node.inputs, "outlow");
  const float *outhigh_s = ValidateContext::find(node.inputs, "outhigh");
  const float3 *inlow_v = ValidateContext::find(node.vector3_inputs, "inlow");
  const float3 *inhigh_v = ValidateContext::find(node.vector3_inputs, "inhigh");
  const float3 *outlow_v = ValidateContext::find(node.vector3_inputs, "outlow");
  const float3 *outhigh_v = ValidateContext::find(node.vector3_inputs, "outhigh");
  const float3 *gamma_v = ValidateContext::find(node.vector3_inputs, "gamma");
  if ((input == node.vector3_inputs.end()) == (input_link == node.links.end()) ||
      (input != node.vector3_inputs.end() &&
       (!std::isfinite(input->second.x) || !std::isfinite(input->second.y) ||
        !std::isfinite(input->second.z))) ||
      (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector3)) ||
      !finite_bound("inlow") || !finite_bound("inhigh") || !finite_bound("outlow") ||
      !finite_bound("outhigh") ||
      (scalar_bounds ? *inlow_s == *inhigh_s :
                       (inlow_v->x == inhigh_v->x || inlow_v->y == inhigh_v->y ||
                        inlow_v->z == inhigh_v->z)) ||
      /* range may carry per-component gamma; omitted gamma is the
       * MaterialX default 1.0, which lower() already installs. */
      (is_range && gamma_v != nullptr &&
       (!ctx.finite(*gamma_v) || gamma_v->x == 0.0f || gamma_v->y == 0.0f ||
        gamma_v->z == 0.0f)) ||
      (!is_range && gamma_v != nullptr) ||
      node.vector3_inputs.size() != size_t(is_range && node.vector3_inputs.contains("gamma")) +
                                        (scalar_bounds ?
                                             (input == node.vector3_inputs.end() ? 0 : 1) :
                                             (input == node.vector3_inputs.end() ? 4 : 5)) ||
      node.inputs.size() != (scalar_bounds ? 4 : 0) ||
      node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      output == node.outputs.end() || output->second != Type::Vector3 ||
      node.outputs.size() != 1)
  {
    return false;
  }
  if (node.nodedef == range_vector3_id || node.nodedef == range_vector3fa_id) {
    const auto doclamp = node.int_inputs.find("doclamp");
    const float3 outlow = scalar_bounds ? make_float3(*outlow_s) : *outlow_v;
    const float3 outhigh = scalar_bounds ? make_float3(*outhigh_s) : *outhigh_v;
    if (doclamp == node.int_inputs.end() || (doclamp->second != 0 && doclamp->second != 1) ||
        node.int_inputs.size() != 1 ||
        (doclamp->second &&
         (outlow.x > outhigh.x || outlow.y > outhigh.y || outlow.z > outhigh.z)))
    {
      return false;
    }
  }
  else if (!node.int_inputs.empty()) {
    return false;
  }
  return true;
}

bool lower_create_math_range(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (is_linear_range_float(node.nodedef)) {
    const auto gamma_input = node.inputs.find("gamma");
    const float gamma = gamma_input == node.inputs.end() ? 1.0f : gamma_input->second;
    const int *doclamp = ctx.find(node.int_inputs, "doclamp");
    if (gamma == 1.0f) {
      /* Unchanged single-node lowering. sign(t) * pow(|t|, 1) == t, so the
       * gamma stage is exactly the identity here and building it would only
       * add nodes and risk to the cases that already pass. */
      MapRangeNode *range = graph->create_node<MapRangeNode>();
      range->set_range_type(NODE_MAP_RANGE_LINEAR);
      range->set_clamp(node.nodedef == range_float_id && doclamp != nullptr && *doclamp != 0);
      if (const auto value = node.inputs.find("inlow"); value != node.inputs.end()) {
        range->set_from_min(value->second);
      }
      if (const auto value = node.inputs.find("inhigh"); value != node.inputs.end()) {
        range->set_from_max(value->second);
      }
      if (const auto value = node.inputs.find("outlow"); value != node.inputs.end()) {
        range->set_to_min(value->second);
      }
      if (const auto value = node.inputs.find("outhigh"); value != node.inputs.end()) {
        range->set_to_max(value->second);
      }
      if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
        range->set_value(input->second);
      }
      lowered = range;
    }
    else {
      /* MaterialX NG_range_float, verbatim:
       *   t   = remap(in, inlow, inhigh, 0, 1)
       *   g   = sign(t) * pow(abs(t), 1/gamma)
       *   out = remap(g, 0, 1, outlow, outhigh), clamped when doclamp
       * The abs/sign pair is not decoration -- pow() of a negative base is
       * undefined, and normalised values leave 0..1 whenever `in` is outside
       * inlow..inhigh, which is exactly when doclamp matters. */
      const float *inlow = ctx.require(node.inputs, "inlow", node, "input");
      const float *inhigh = ctx.require(node.inputs, "inhigh", node, "input");
      const float *outlow = ctx.require(node.inputs, "outlow", node, "input");
      const float *outhigh = ctx.require(node.inputs, "outhigh", node, "input");
      if (inlow == nullptr || inhigh == nullptr || outlow == nullptr || outhigh == nullptr) {
        return false;
      }
      MapRangeNode *normalize = graph->create_node<MapRangeNode>();
      normalize->name = node.name + ".normalize";
      normalize->set_range_type(NODE_MAP_RANGE_LINEAR);
      normalize->set_clamp(false);
      normalize->set_from_min(*inlow);
      normalize->set_from_max(*inhigh);
      normalize->set_to_min(0.0f);
      normalize->set_to_max(1.0f);
      if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
        normalize->set_value(input->second);
      }
      MathNode *absolute = graph->create_node<MathNode>();
      absolute->name = node.name + ".abs";
      absolute->set_math_type(NODE_MATH_ABSOLUTE);
      MathNode *power = graph->create_node<MathNode>();
      power->name = node.name + ".power";
      power->set_math_type(NODE_MATH_POWER);
      power->set_value2(1.0f / gamma);
      MathNode *sign = graph->create_node<MathNode>();
      sign->name = node.name + ".sign";
      sign->set_math_type(NODE_MATH_SIGN);
      MathNode *signed_power = graph->create_node<MathNode>();
      signed_power->name = node.name + ".gamma";
      signed_power->set_math_type(NODE_MATH_MULTIPLY);
      MapRangeNode *denormalize = graph->create_node<MapRangeNode>();
      denormalize->set_range_type(NODE_MAP_RANGE_LINEAR);
      denormalize->set_clamp(node.nodedef == range_float_id && doclamp != nullptr &&
                             *doclamp != 0);
      denormalize->set_from_min(0.0f);
      denormalize->set_from_max(1.0f);
      denormalize->set_to_min(*outlow);
      denormalize->set_to_max(*outhigh);
      for (ShaderNode *stage : {(ShaderNode *)normalize,
                                (ShaderNode *)absolute,
                                (ShaderNode *)power,
                                (ShaderNode *)sign,
                                (ShaderNode *)signed_power})
      {
        lowered_nodes.emplace(stage->name, stage);
      }
      graph->connect(normalize->output("Result"), absolute->input("Value1"));
      graph->connect(normalize->output("Result"), sign->input("Value1"));
      graph->connect(absolute->output("Value"), power->input("Value1"));
      graph->connect(power->output("Value"), signed_power->input("Value1"));
      graph->connect(sign->output("Value"), signed_power->input("Value2"));
      graph->connect(signed_power->output("Value"), denormalize->input("Value"));
      lowered = denormalize;
    }
  }
  else if (is_linear_range_color3(node.nodedef)) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(separate->name, separate);
    const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
    const float3 *gamma_literal = ctx.find(node.color3_inputs, "gamma");
    const float3 gamma = gamma_literal != nullptr ? *gamma_literal : make_float3(1.0f);
    const auto bound3 = [&](const char *role) -> const void * {
      return scalar_bounds ? (const void *)ctx.require(node.inputs, role, node, "input") :
                             (const void *)ctx.require(node.color3_inputs, role, node, "input");
    };
    const void *inlow_p = bound3("inlow");
    const void *inhigh_p = bound3("inhigh");
    const void *outlow_p = bound3("outlow");
    const void *outhigh_p = bound3("outhigh");
    if (inlow_p == nullptr || inhigh_p == nullptr || outlow_p == nullptr ||
        outhigh_p == nullptr) {
      return false;
    }
    const auto as3 = [&](const void *p) {
      return scalar_bounds ? make_float3(*(const float *)p) : *(const float3 *)p;
    };
    const float3 inlow = as3(inlow_p);
    const float3 inhigh = as3(inhigh_p);
    const float3 outlow = as3(outlow_p);
    const float3 outhigh = as3(outhigh_p);
    const float3 *input_literal = ctx.find(node.color3_inputs, "in");
    const float3 input = input_literal != nullptr ? *input_literal : zero_float3();
    const int *doclamp = ctx.find(node.int_inputs, "doclamp");
    const bool clamp_result = (node.nodedef == range_color3_id ||
                               node.nodedef == range_color3fa_id) &&
                              doclamp != nullptr && *doclamp != 0;
    for (const auto &[channel, from_min, from_max, to_min, to_max, value, channel_gamma] :
         {std::tuple{"Red", inlow.x, inhigh.x, outlow.x, outhigh.x, input.x, gamma.x},
          std::tuple{"Green", inlow.y, inhigh.y, outlow.y, outhigh.y, input.y, gamma.y},
          std::tuple{"Blue", inlow.z, inhigh.z, outlow.z, outhigh.z, input.z, gamma.z}})
    {
      add_range_channel_lowering_nodes(graph,
                                       lowered_nodes,
                                       node.name + "." + channel,
                                       from_min,
                                       from_max,
                                       to_min,
                                       to_max,
                                       value,
                                       channel_gamma,
                                       clamp_result);
    }
    lowered = combine;
  }
  else if (is_linear_range_color4(node.nodedef) || is_linear_range_vector4(node.nodedef)) {
    const bool color4 = is_linear_range_color4(node.nodedef);
    const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
    ShaderNode *separate = color4 ?
                               static_cast<ShaderNode *>(
                                   graph->create_node<SeparateColorNode>()) :
                               static_cast<ShaderNode *>(graph->create_node<SeparateXYZNode>());
    separate->name = node.name + ".separate";
    if (color4) {
      static_cast<SeparateColorNode *>(separate)->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    ShaderNode *combine = color4 ?
                              static_cast<ShaderNode *>(graph->create_node<CombineColorNode>()) :
                              static_cast<ShaderNode *>(graph->create_node<CombineXYZNode>());
    if (color4) {
      static_cast<CombineColorNode *>(combine)->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    lowered_nodes.emplace(separate->name, separate);
    const auto bound4 = [&](const char *role, float4 *out) {
      if (scalar_bounds) {
        const float *value = ctx.require(node.inputs, role, node, "input");
        if (value == nullptr) {
          return false;
        }
        *out = make_float4(*value);
        return true;
      }
      const float4 *value = color4 ? ctx.require(node.float4_inputs, role, node, "input") :
                                     ctx.require(node.vector4_inputs, role, node, "input");
      if (value == nullptr) {
        return false;
      }
      *out = *value;
      return true;
    };
    float4 inlow, inhigh, outlow, outhigh;
    if (!bound4("inlow", &inlow) || !bound4("inhigh", &inhigh) || !bound4("outlow", &outlow) ||
        !bound4("outhigh", &outhigh))
    {
      return false;
    }
    const float *gamma_scalar = ctx.find(node.inputs, "gamma");
    const float4 *gamma_color4 = ctx.find(node.float4_inputs, "gamma");
    const float4 *gamma_vector4 = ctx.find(node.vector4_inputs, "gamma");
    const float4 gamma =
        scalar_bounds ? make_float4(gamma_scalar != nullptr ? *gamma_scalar : 1.0f) :
        color4        ? (gamma_color4 != nullptr ? *gamma_color4 : make_float4(1.0f)) :
                        (gamma_vector4 != nullptr ? *gamma_vector4 : make_float4(1.0f));
    const float4 *input_color4 = ctx.find(node.float4_inputs, "in");
    const float4 *input_vector4 = ctx.find(node.vector4_inputs, "in");
    const float4 input = color4 ? (input_color4 != nullptr ? *input_color4 : zero_float4()) :
                                  (input_vector4 != nullptr ? *input_vector4 : zero_float4());
    const int *doclamp = ctx.find(node.int_inputs, "doclamp");
    const char *channels[] = {color4 ? "Red" : "X",
                              color4 ? "Green" : "Y",
                              color4 ? "Blue" : "Z",
                              color4 ? "Alpha" : "W"};
    for (const char *channel : channels) {
      add_range_channel_lowering_nodes(
          graph,
          lowered_nodes,
          node.name + "." + channel,
          color4 ? color4_channel_value(inlow, channel) : vector4_channel_value(inlow, channel),
          color4 ? color4_channel_value(inhigh, channel) :
                   vector4_channel_value(inhigh, channel),
          color4 ? color4_channel_value(outlow, channel) :
                   vector4_channel_value(outlow, channel),
          color4 ? color4_channel_value(outhigh, channel) :
                   vector4_channel_value(outhigh, channel),
          color4 ? color4_channel_value(input, channel) : vector4_channel_value(input, channel),
          color4 ? color4_channel_value(gamma, channel) : vector4_channel_value(gamma, channel),
          (node.nodedef == range_color4_id || node.nodedef == range_color4fa_id ||
           node.nodedef == range_vector4_id || node.nodedef == range_vector4fa_id) &&
              doclamp != nullptr && *doclamp != 0);
    }
    lowered = combine;
    ShaderNode *fourth = ctx.require_lowered(node.name + "." + channels[3], node);
    if (fourth == nullptr) {
      return false;
    }
    lowered_nodes.emplace(node.name + (color4 ? ".Alpha" : ".W"), fourth);
  }
  else if (is_linear_range_vector2(node.nodedef)) {
    const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
    const bool linked_remap_bounds = node.nodedef == remap_vector2_id ||
                                     node.nodedef == remap_vector2fa_id;
    bool missing_bound = false;
    const auto bound_value = [&](const char *role) {
      if (linked_remap_bounds && node.links.contains(role))
        return make_float2(string(role).find("high") != string::npos ? 1.0f : 0.0f);
      if (scalar_bounds) {
        const float *value = ctx.require(node.inputs, role, node, "input");
        if (value == nullptr) {
          missing_bound = true;
          return make_float2(0.0f);
        }
        return make_float2(*value);
      }
      const float2 *value = ctx.require(node.vector2_inputs, role, node, "input");
      if (value == nullptr) {
        missing_bound = true;
        return make_float2(0.0f);
      }
      return *value;
    };
    const float2 inlow = bound_value("inlow"), inhigh = bound_value("inhigh"),
                 outlow = bound_value("outlow"), outhigh = bound_value("outhigh");
    if (missing_bound) {
      return false;
    }
    /* The padded z carries gamma 1 so the unused third component cannot
     * perturb x/y through the shared vector math. */
    const float2 *gamma_literal = ctx.find(node.vector2_inputs, "gamma");
    const float2 gamma2 = gamma_literal != nullptr ? *gamma_literal : make_float2(1.0f, 1.0f);
    const auto value2 = node.vector2_inputs.find("in");
    const int *doclamp = ctx.find(node.int_inputs, "doclamp");
    add_vector_range_lowering_nodes(
        graph,
        lowered_nodes,
        node.name,
        make_float3(inlow.x, inlow.y, 0.0f),
        make_float3(inhigh.x, inhigh.y, 1.0f),
        make_float3(outlow.x, outlow.y, 0.0f),
        make_float3(outhigh.x, outhigh.y, 1.0f),
        value2 == node.vector2_inputs.end() ?
            zero_float3() :
            make_float3(value2->second.x, value2->second.y, 0.0f),
        make_float3(gamma2.x, gamma2.y, 1.0f),
        value2 != node.vector2_inputs.end(),
        (node.nodedef == range_vector2_id || node.nodedef == range_vector2fa_id) &&
            doclamp != nullptr && *doclamp != 0);
    lowered = ctx.require_lowered(node.name, node);
    if (lowered == nullptr) {
      return false;
    }
  }
  else if (is_linear_range_vector3(node.nodedef)) {
    const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
    const bool linked_remap_bounds = node.nodedef == remap_vector3_id ||
                                     node.nodedef == remap_vector3fa_id;
    bool missing_bound = false;
    const auto bound_value = [&](const char *role) {
      if (linked_remap_bounds && node.links.contains(role))
        return make_float3(string(role).find("high") != string::npos ? 1.0f : 0.0f);
      if (scalar_bounds) {
        const float *value = ctx.require(node.inputs, role, node, "input");
        if (value == nullptr) {
          missing_bound = true;
          return make_float3(0.0f);
        }
        return make_float3(*value);
      }
      const float3 *value = ctx.require(node.vector3_inputs, role, node, "input");
      if (value == nullptr) {
        missing_bound = true;
        return make_float3(0.0f);
      }
      return *value;
    };
    const float3 inlow = bound_value("inlow"), inhigh = bound_value("inhigh"),
                 outlow = bound_value("outlow"), outhigh = bound_value("outhigh");
    if (missing_bound) {
      return false;
    }
    const float3 *gamma_literal = ctx.find(node.vector3_inputs, "gamma");
    const float3 gamma3 = gamma_literal != nullptr ? *gamma_literal : make_float3(1.0f);
    const auto value3 = node.vector3_inputs.find("in");
    const int *doclamp = ctx.find(node.int_inputs, "doclamp");
    add_vector_range_lowering_nodes(
        graph,
        lowered_nodes,
        node.name,
        inlow,
        inhigh,
        outlow,
        outhigh,
        value3 == node.vector3_inputs.end() ? zero_float3() : value3->second,
        gamma3,
        value3 != node.vector3_inputs.end(),
        (node.nodedef == range_vector3_id || node.nodedef == range_vector3fa_id) &&
            doclamp != nullptr && *doclamp != 0);
    lowered = ctx.require_lowered(node.name, node);
    if (lowered == nullptr) {
      return false;
    }
  }
  /* The creation chain's shared finish for the arms above. */
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_math_range(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  if (is_linear_range_float(node.nodedef)) {
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      /* With a gamma stage the entry point is the normalize node, not the
       * lowered output (which is now the FINAL remap). */
      const auto entry = lowered_nodes.find(node.name + ".normalize");
      ShaderNode *target = entry == lowered_nodes.end() ? ctx.require_lowered(node.name, node) :
                                                          entry->second;
      if (target == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(input->second), target->input("Value"));
    }
    if (node.nodedef == remap_float_id) {
      ShaderNode *range = ctx.require_lowered(node.name, node);
      if (range == nullptr) {
        return false;
      }
      for (const auto &[input_name, socket_name] : {std::pair{"inlow", "From Min"},
                                                    std::pair{"inhigh", "From Max"},
                                                    std::pair{"outlow", "To Min"},
                                                    std::pair{"outhigh", "To Max"}})
      {
        if (const auto bound = node.links.find(input_name); bound != node.links.end()) {
          graph->connect(ctx.resolve_output(bound->second), range->input(socket_name));
        }
      }
    }
    return true;
  }
  if (is_linear_range_color3(node.nodedef)) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate->input("Color"));
      for (const char *channel : {"Red", "Green", "Blue"}) {
        ShaderNode *entry = range_channel_entry(lowered_nodes, node.name + "." + channel);
        if (entry == nullptr) {
          return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                          "): missing lowered range channel '" + channel + "'");
        }
        graph->connect(separate->output(channel), entry->input("Value"));
      }
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderNode *stage = ctx.require_lowered(node.name + "." + channel, node);
      if (stage == nullptr) {
        return false;
      }
      graph->connect(stage->output("Result"), combine->input(channel));
    }
    return true;
  }
  if (is_linear_range_color4(node.nodedef) || is_linear_range_vector4(node.nodedef)) {
    const bool color4 = is_linear_range_color4(node.nodedef);
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    const Link *in_link = ctx.find(node.links, "in");
    if (in_link != nullptr) {
      graph->connect(ctx.resolve_output(*in_link), separate->input(color4 ? "Color" : "Vector"));
    }
    const char *channels[] = {color4 ? "Red" : "X",
                              color4 ? "Green" : "Y",
                              color4 ? "Blue" : "Z",
                              color4 ? "Alpha" : "W"};
    for (const char *channel : channels) {
      ShaderNode *range = range_channel_entry(lowered_nodes, node.name + "." + channel);
      if (range == nullptr) {
        return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                        "): missing lowered range channel '" + channel + "'");
      }
      if (in_link != nullptr) {
        ShaderOutput *source = channel[0] == 'A' ? ctx.resolve_color4_alpha(*in_link) :
                               channel[0] == 'W' ? ctx.resolve_vector4_w(*in_link) :
                                                   separate->output(channel);
        graph->connect(source, range->input("Value"));
      }
      if (channel[0] != 'A' && channel[0] != 'W') {
        ShaderNode *stage = ctx.require_lowered(node.name + "." + channel, node);
        if (stage == nullptr) {
          return false;
        }
        graph->connect(stage->output("Result"), combine->input(channel));
      }
    }
    return true;
  }
  /* is_linear_range_vector2 / is_linear_range_vector3. */
  if (const auto input = node.links.find("in"); input != node.links.end()) {
    ShaderNode *entry = range_channel_entry(lowered_nodes, node.name);
    if (entry == nullptr) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing lowered range entry node");
    }
    graph->connect(ctx.resolve_output(input->second), entry->input("Vector"));
  }
  if (node.nodedef == remap_vector2_id || node.nodedef == remap_vector2fa_id ||
      node.nodedef == remap_vector3_id || node.nodedef == remap_vector3fa_id)
  {
    for (const auto &[role, socket] : {std::pair{"inlow", "From_Min_FLOAT3"},
                                       std::pair{"inhigh", "From_Max_FLOAT3"},
                                       std::pair{"outlow", "To_Min_FLOAT3"},
                                       std::pair{"outhigh", "To_Max_FLOAT3"}})
    {
      if (const auto bound = node.links.find(role); bound != node.links.end()) {
        ShaderNode *range = ctx.require_lowered(node.name, node);
        if (range == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_output(bound->second), range->input(socket));
      }
    }
  }
  return true;
}

ShaderOutput *resolve_math_range_output(const Link &link,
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

/* F5 sidecar hook: a vector4 range's W is the fourth channel's final remap
 * stage (the chain resolved it as `<name>.W -> "Result"`). */
ShaderOutput *lowered_math_range_vector4_w(const Link &link,
                                           const Node & /*source*/,
                                           const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Result");
}

}  // namespace

void register_math_range_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_math_range,
                           lower_create_math_range,
                           lower_connect_math_range,
                           resolve_math_range_output};
  /* Only the vector4 variants own a W sidecar. */
  handlers.lowered_vector4_w = lowered_math_range_vector4_w;
  for (const char *id :
       {remap_vector4_id, remap_vector4fa_id, range_vector4_id, range_vector4fa_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after the id group: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_vector4_w = nullptr;
  for (const char *id : {remap_float_id,
                         range_float_id,
                         remap_color3_id,
                         remap_color3fa_id,
                         range_color3_id,
                         range_color3fa_id,
                         remap_vector2_id,
                         remap_vector2fa_id,
                         range_vector2_id,
                         range_vector2fa_id,
                         remap_vector3_id,
                         remap_vector3fa_id,
                         range_vector3_id,
                         range_vector3fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
