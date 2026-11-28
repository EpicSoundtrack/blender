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

/* MaterialX color4-sidecar per-channel math and adjustment operations (see
 * lower_color4_composite.cpp / lower_color4_mix.cpp for the compositing
 * siblings and lower_color4_adapters.cpp for the Color4 boundary converts):
 * the unary/binary color4 math family, invert/safepower/clamp, contrast, and
 * the smoothstep and remap/range adjustments. Color4 values are represented
 * internally as RGB plus a parallel alpha scalar; every operation here lowers
 * per channel and keeps the ".Alpha" sidecar a real scalar chain. */
constexpr const char *absval_color4_id = "ND_absval_color4";
constexpr const char *ceil_color4_id = "ND_ceil_color4";
constexpr const char *floor_color4_id = "ND_floor_color4";
constexpr const char *fract_color4_id = "ND_fract_color4";
constexpr const char *round_color4_id = "ND_round_color4";
constexpr const char *sign_color4_id = "ND_sign_color4";
constexpr const char *invert_color4_id = "ND_invert_color4";
constexpr const char *invert_color4fa_id = "ND_invert_color4FA";
constexpr const char *safepower_color4_id = "ND_safepower_color4";
constexpr const char *safepower_color4fa_id = "ND_safepower_color4FA";
constexpr const char *clamp_color4_id = "ND_clamp_color4";
constexpr const char *clamp_color4fa_id = "ND_clamp_color4FA";
constexpr const char *add_color4_id = "ND_add_color4";
constexpr const char *add_color4fa_id = "ND_add_color4FA";
constexpr const char *subtract_color4_id = "ND_subtract_color4";
constexpr const char *subtract_color4fa_id = "ND_subtract_color4FA";
constexpr const char *multiply_color4_id = "ND_multiply_color4";
constexpr const char *multiply_color4fa_id = "ND_multiply_color4FA";
constexpr const char *divide_color4_id = "ND_divide_color4";
constexpr const char *divide_color4fa_id = "ND_divide_color4FA";
constexpr const char *min_color4_id = "ND_min_color4";
constexpr const char *min_color4fa_id = "ND_min_color4FA";
constexpr const char *max_color4_id = "ND_max_color4";
constexpr const char *max_color4fa_id = "ND_max_color4FA";
constexpr const char *modulo_color4_id = "ND_modulo_color4";
constexpr const char *modulo_color4fa_id = "ND_modulo_color4FA";
constexpr const char *power_color4_id = "ND_power_color4";
constexpr const char *power_color4fa_id = "ND_power_color4FA";
constexpr const char *contrast_color4_id = "ND_contrast_color4";
constexpr const char *contrast_color4fa_id = "ND_contrast_color4FA";
constexpr const char *smoothstep_color4_id = "ND_smoothstep_color4";
constexpr const char *smoothstep_color4fa_id = "ND_smoothstep_color4FA";
constexpr const char *remap_color4_id = "ND_remap_color4";
constexpr const char *remap_color4fa_id = "ND_remap_color4FA";
constexpr const char *range_color4_id = "ND_range_color4";
constexpr const char *range_color4fa_id = "ND_range_color4FA";

/* Non-family ids named by the verbatim copies below (the fused smoothstep
 * and linear-range bodies admit the color3/vector4 siblings too; those ids
 * never reach this file's handlers — only the registered color4 ids dispatch
 * here). */
constexpr const char *smoothstep_color3_id = "ND_smoothstep_color3";
constexpr const char *smoothstep_color3fa_id = "ND_smoothstep_color3FA";
constexpr const char *smoothstep_vector2_fa_id = "ND_smoothstep_vector2FA";
constexpr const char *smoothstep_vector3_fa_id = "ND_smoothstep_vector3FA";
constexpr const char *smoothstep_vector4_id = "ND_smoothstep_vector4";
constexpr const char *smoothstep_vector4_fa_id = "ND_smoothstep_vector4FA";
constexpr const char *remap_vector4_id = "ND_remap_vector4";
constexpr const char *remap_vector4fa_id = "ND_remap_vector4FA";
constexpr const char *range_vector4_id = "ND_range_vector4";
constexpr const char *range_vector4fa_id = "ND_range_vector4FA";
constexpr const char *remap_vector2fa_id = "ND_remap_vector2FA";
constexpr const char *range_vector2fa_id = "ND_range_vector2FA";
constexpr const char *remap_vector3fa_id = "ND_remap_vector3FA";
constexpr const char *range_vector3fa_id = "ND_range_vector3FA";
constexpr const char *remap_color3fa_id = "ND_remap_color3FA";
constexpr const char *range_color3fa_id = "ND_range_color3FA";

/* Family-local copies: graph.cpp keeps its own originals because the shared
 * float4 literal-payload admission allow-list, the staying fused
 * smoothstep/linear-range branches (color3/vector4 members) and the staying
 * lowered_output sections inspect nodes of any nodedef through them. */
bool color4_unary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == absval_color4_id) {
    result = NODE_MATH_ABSOLUTE;
  }
  else if (nodedef == ceil_color4_id) {
    result = NODE_MATH_CEIL;
  }
  else if (nodedef == floor_color4_id) {
    result = NODE_MATH_FLOOR;
  }
  else if (nodedef == fract_color4_id) {
    result = NODE_MATH_FRACTION;
  }
  else if (nodedef == round_color4_id) {
    result = NODE_MATH_ROUND;
  }
  else if (nodedef == sign_color4_id) {
    result = NODE_MATH_SIGN;
  }
  else {
    return false;
  }
  if (math_type) {
    *math_type = result;
  }
  return true;
}

bool is_color4_invert(const string &nodedef)
{
  return nodedef == invert_color4_id || nodedef == invert_color4fa_id;
}

bool is_safepower_color4(const string &nodedef)
{
  return nodedef == safepower_color4_id || nodedef == safepower_color4fa_id;
}

bool color4_binary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == add_color4_id || nodedef == add_color4fa_id) {
    result = NODE_MATH_ADD;
  }
  else if (nodedef == subtract_color4_id || nodedef == subtract_color4fa_id) {
    result = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == multiply_color4_id || nodedef == multiply_color4fa_id) {
    result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else if (nodedef == divide_color4_id || nodedef == divide_color4fa_id) {
    result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == min_color4_id || nodedef == min_color4fa_id) {
    result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == max_color4_id || nodedef == max_color4fa_id) {
    result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == modulo_color4_id || nodedef == modulo_color4fa_id) {
    result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == power_color4_id || nodedef == power_color4fa_id) {
    result = NODE_MATH_POWER;
  }
  else {
    return false;
  }
  if (math_type) {
    *math_type = result;
  }
  return true;
}

bool color4_binary_uses_scalar_second(const string &nodedef)
{
  return nodedef == add_color4fa_id || nodedef == subtract_color4fa_id ||
         nodedef == multiply_color4fa_id || nodedef == divide_color4fa_id ||
         nodedef == min_color4fa_id || nodedef == max_color4fa_id ||
         nodedef == modulo_color4fa_id || nodedef == power_color4fa_id ||
         nodedef == safepower_color4fa_id || nodedef == invert_color4fa_id;
}

bool color4_binary_uses_identity_second(const string &nodedef)
{
  return nodedef == multiply_color4_id || nodedef == divide_color4_id ||
         nodedef == modulo_color4_id || nodedef == power_color4_id ||
         nodedef == multiply_color4fa_id || nodedef == divide_color4fa_id ||
         nodedef == modulo_color4fa_id || nodedef == power_color4fa_id;
}

bool is_color4_operation(const string &nodedef)
{
  return color4_unary_math_type(nodedef, nullptr) || is_color4_invert(nodedef) ||
         is_safepower_color4(nodedef) || nodedef == clamp_color4_id ||
         nodedef == clamp_color4fa_id || color4_binary_math_type(nodedef, nullptr);
}

bool color4_has_finite_components(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

bool is_contrast_color4(const string &nodedef)
{
  return nodedef == contrast_color4_id || nodedef == contrast_color4fa_id;
}

bool contrast_uses_scalar_parameters(const string &nodedef)
{
  return nodedef == contrast_color4fa_id;
}

bool is_smoothstep_color4(const string &nodedef)
{
  return nodedef == smoothstep_color4_id || nodedef == smoothstep_color4fa_id;
}

bool is_smoothstep_color3(const string &nodedef)
{
  return nodedef == smoothstep_color3_id || nodedef == smoothstep_color3fa_id;
}

bool smoothstep_uses_scalar_edges(const string &nodedef)
{
  return nodedef == smoothstep_color3fa_id || nodedef == smoothstep_color4fa_id ||
         nodedef == smoothstep_vector2_fa_id || nodedef == smoothstep_vector3_fa_id ||
         nodedef == smoothstep_vector4_fa_id;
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

bool is_linear_range_color4(const string &nodedef)
{
  return nodedef == remap_color4_id || nodedef == range_color4_id ||
         nodedef == remap_color4fa_id || nodedef == range_color4fa_id;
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

/* ND_range/remap_color4(FA) with connected bounds, gamma or doclamp lower
 * per channel at shader evaluation. MOVED from graph.cpp (this family owns
 * every caller). */
bool linear_range4_has_runtime_operands(const Node &node)
{
  for (const auto &[name, link] : node.links) {
    if (name != "in") {
      return true;
    }
  }
  return false;
}

/* --- Validation (verbatim from validate()'s chain branches) --- */

bool validate_color4_operation(const Node &node, const ValidateContext &ctx)
{
  const bool unary = color4_unary_math_type(node.nodedef, nullptr);
  const bool scalar_invert = node.nodedef == invert_color4fa_id;
  const bool invert = is_color4_invert(node.nodedef);
  const bool safepower = is_safepower_color4(node.nodedef);
  const bool scalar_second = color4_binary_uses_scalar_second(node.nodedef);
  const bool full_clamp = node.nodedef == clamp_color4_id;
  const bool scalar_clamp = node.nodedef == clamp_color4fa_id;
  const bool clamp = full_clamp || scalar_clamp;
  const char *first_name = (unary || scalar_invert || clamp) ? "in" :
                                                               (invert ? "amount" : "in1");
  const char *second_name = scalar_invert ? "amount" : (invert ? "in" : "in2");
  const auto output = node.outputs.find("out");
  const auto valid_color4_operand = [&](const char *name, const float4 &default_value) {
    const auto literal = node.float4_inputs.find(name);
    const auto link = node.links.find(name);
    if (literal == node.float4_inputs.end() && link == node.links.end()) {
      return color4_has_finite_components(default_value);
    }
    return (literal != node.float4_inputs.end()) != (link != node.links.end()) &&
           (literal != node.float4_inputs.end() ?
                color4_has_finite_components(literal->second) :
                ctx.valid_link(link->second, Type::Color4));
  };
  const auto valid_float_operand = [&](const char *name, const float default_value) {
    const auto literal = node.inputs.find(name);
    const auto link = node.links.find(name);
    if (literal == node.inputs.end() && link == node.links.end()) {
      return std::isfinite(default_value);
    }
    return (literal != node.inputs.end()) != (link != node.links.end()) &&
           (literal != node.inputs.end() ? std::isfinite(literal->second) :
                                           ctx.valid_link(link->second, Type::Float));
  };
  const float4 first_default = (invert && !scalar_invert) ?
                                   make_float4(1.0f, 1.0f, 1.0f, 1.0f) :
                                   make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 second_default = (safepower ||
                                 color4_binary_uses_identity_second(node.nodedef)) ?
                                    make_float4(1.0f, 1.0f, 1.0f, 1.0f) :
                                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float *scalar_low = ValidateContext::find(node.inputs, "low");
  const float *scalar_high = ValidateContext::find(node.inputs, "high");
  const float4 *color4_low = ValidateContext::find(node.float4_inputs, "low");
  const float4 *color4_high = ValidateContext::find(node.float4_inputs, "high");
  const bool valid_scalar_clamp =
      scalar_clamp && valid_color4_operand("in", first_default) &&
      valid_float_operand("low", 0.0f) && valid_float_operand("high", 1.0f) &&
      node.float4_inputs.size() + node.inputs.size() + node.links.size() <= 3 &&
      (scalar_low == nullptr || scalar_high == nullptr || *scalar_low <= *scalar_high);
  const bool valid_full_clamp =
      full_clamp && valid_color4_operand("in", first_default) &&
      valid_color4_operand("low", make_float4(0.0f, 0.0f, 0.0f, 0.0f)) &&
      valid_color4_operand("high", make_float4(1.0f, 1.0f, 1.0f, 1.0f)) &&
      node.float4_inputs.size() + node.inputs.size() + node.links.size() <= 3 &&
      (color4_low == nullptr || color4_high == nullptr ||
       (color4_low->x <= color4_high->x && color4_low->y <= color4_high->y &&
        color4_low->z <= color4_high->z && color4_low->w <= color4_high->w));
  const bool valid_non_clamp =
      !clamp && valid_color4_operand(first_name, first_default) &&
      (unary || (scalar_second ? valid_float_operand(second_name, second_default.x) :
                                 valid_color4_operand(second_name, second_default))) &&
      node.float4_inputs.size() + node.inputs.size() + node.links.size() <= (unary ? 1 : 2);
  const float4 *second_color4 = ValidateContext::find(node.float4_inputs, second_name);
  const float *second_scalar = ValidateContext::find(node.inputs, second_name);
  if ((!valid_scalar_clamp && !valid_full_clamp && !valid_non_clamp) ||
      std::any_of(node.float4_inputs.begin(),
                  node.float4_inputs.end(),
                  [&](const auto &input) {
                    return full_clamp ?
                               input.first != "in" && input.first != "low" &&
                                   input.first != "high" :
                           scalar_clamp ?
                               input.first != "in" :
                               input.first != first_name &&
                                   (unary || scalar_second || input.first != second_name);
                  }) ||
      std::any_of(node.links.begin(),
                  node.links.end(),
                  [&](const auto &input) {
                    return clamp ? input.first != "in" && input.first != "low" &&
                                       input.first != "high" :
                                   input.first != first_name &&
                                       (unary || input.first != second_name);
                  }) ||
      std::any_of(node.inputs.begin(),
                  node.inputs.end(),
                  [&](const auto &input) {
                    return scalar_clamp ? input.first != "low" && input.first != "high" :
                           full_clamp   ? true :
                                          (!scalar_second || input.first != second_name);
                  }) ||
      ((node.nodedef == modulo_color4_id) && second_color4 != nullptr &&
       (second_color4->x == 0.0f || second_color4->y == 0.0f || second_color4->z == 0.0f ||
        second_color4->w == 0.0f)) ||
      ((node.nodedef == modulo_color4fa_id) && second_scalar != nullptr &&
       *second_scalar == 0.0f) ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      output == node.outputs.end() || output->second != Type::Color4 ||
      node.outputs.size() != 1)
  {
    return false;
  }
  return true;
}

bool validate_contrast_color4(const Node &node, const ValidateContext &ctx)
{
  const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
  const auto input = node.float4_inputs.find("in");
  const auto input_link = node.links.find("in");
  const auto output = node.outputs.find("out");
  const float *pivot_scalar = ValidateContext::find(node.inputs, "pivot");
  const float *amount_scalar = ValidateContext::find(node.inputs, "amount");
  const float4 *pivot_color = ValidateContext::find(node.float4_inputs, "pivot");
  const float4 *amount_color = ValidateContext::find(node.float4_inputs, "amount");
  const bool has_pivot = scalar_parameters ? pivot_scalar != nullptr : pivot_color != nullptr;
  const bool has_amount = scalar_parameters ? amount_scalar != nullptr : amount_color != nullptr;
  if ((input == node.float4_inputs.end()) == (input_link == node.links.end()) ||
      (input != node.float4_inputs.end() && !color4_has_finite_components(input->second)) ||
      (input_link != node.links.end() &&
       !ctx.valid_link(input_link->second, Type::Color4)) ||
      !has_pivot || !has_amount ||
      (scalar_parameters &&
       (!std::isfinite(*pivot_scalar) || !std::isfinite(*amount_scalar))) ||
      (!scalar_parameters &&
       (!color4_has_finite_components(*pivot_color) ||
        !color4_has_finite_components(*amount_color))) ||
      node.inputs.size() != (scalar_parameters ? 2 : 0) ||
      node.float4_inputs.size() != (scalar_parameters ?
                                        (input == node.float4_inputs.end() ? 0 : 1) :
                                        (input == node.float4_inputs.end() ? 2 : 3)) ||
      node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty() || output == node.outputs.end() ||
      output->second != Type::Color4 || node.outputs.size() != 1)
  {
    return false;
  }
  return true;
}

/* Copy of graph.cpp's validate_smoothstep() (the original stays for the fused
 * chain branch's color3/vector4 members), with the raw map reads behind the
 * presence checks converted to the checked find idiom. */
bool validate_smoothstep_copy(const Node &node,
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
      return value != node.float4_inputs.end() && color4_has_finite_components(value->second);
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
    return value != node.vector4_inputs.end() && color4_has_finite_components(value->second);
  };
  const auto finite_literal = [&]() {
    if (type == Type::Color3) {
      const float3 *value = ValidateContext::find(node.color3_inputs, "in");
      return value != nullptr && ctx.finite(*value);
    }
    if (type == Type::Color4) {
      const float4 *value = ValidateContext::find(node.float4_inputs, "in");
      return value != nullptr && color4_has_finite_components(*value);
    }
    if (type == Type::Vector2) {
      const float2 *value = ValidateContext::find(node.vector2_inputs, "in");
      return value != nullptr && ctx.finite(*value);
    }
    if (type == Type::Vector3) {
      const float3 *value = ValidateContext::find(node.vector3_inputs, "in");
      return value != nullptr && ctx.finite(*value);
    }
    const float4 *value = ValidateContext::find(node.vector4_inputs, "in");
    return value != nullptr && color4_has_finite_components(*value);
  };
  const bool has_literal = finite_literal();
  if (output == node.outputs.end() || output->second != type || node.outputs.size() != 1 ||
      has_link == has_literal ||
      (has_link && !ctx.valid_link(input_link->second, type)) ||
      !finite_edge("low") || !finite_edge("high") || !node.int_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty())
  {
    return false;
  }
  if (scalar_edges) {
    const float *low = ValidateContext::find(node.inputs, "low");
    const float *high = ValidateContext::find(node.inputs, "high");
    if (low == nullptr || high == nullptr || *low >= *high) {
      return false;
    }
  }
  else if (type == Type::Color3) {
    const float3 *low = ValidateContext::find(node.color3_inputs, "low");
    const float3 *high = ValidateContext::find(node.color3_inputs, "high");
    if (low == nullptr || high == nullptr || low->x >= high->x || low->y >= high->y ||
        low->z >= high->z)
    {
      return false;
    }
  }
  else if (type == Type::Color4) {
    const float4 *low = ValidateContext::find(node.float4_inputs, "low");
    const float4 *high = ValidateContext::find(node.float4_inputs, "high");
    if (low == nullptr || high == nullptr || low->x >= high->x || low->y >= high->y ||
        low->z >= high->z || low->w >= high->w)
    {
      return false;
    }
  }
  else if (type == Type::Vector2) {
    const float2 *low = ValidateContext::find(node.vector2_inputs, "low");
    const float2 *high = ValidateContext::find(node.vector2_inputs, "high");
    if (low == nullptr || high == nullptr || low->x >= high->x || low->y >= high->y) {
      return false;
    }
  }
  else if (type == Type::Vector3) {
    const float3 *low = ValidateContext::find(node.vector3_inputs, "low");
    const float3 *high = ValidateContext::find(node.vector3_inputs, "high");
    if (low == nullptr || high == nullptr || low->x >= high->x || low->y >= high->y ||
        low->z >= high->z)
    {
      return false;
    }
  }
  else {
    const float4 *low = ValidateContext::find(node.vector4_inputs, "low");
    const float4 *high = ValidateContext::find(node.vector4_inputs, "high");
    if (low == nullptr || high == nullptr || low->x >= high->x || low->y >= high->y ||
        low->z >= high->z || low->w >= high->w)
    {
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

bool validate_smoothstep_color4(const Node &node, const ValidateContext &ctx)
{
  const Type type = is_smoothstep_color3(node.nodedef) ? Type::Color3 :
                    is_smoothstep_color4(node.nodedef) ? Type::Color4 :
                                                         Type::Vector4;
  if (!validate_smoothstep_copy(node, type, smoothstep_uses_scalar_edges(node.nodedef), ctx)) {
    return false;
  }
  return true;
}

/* MOVED from graph.cpp (this family owned every caller): runtime-operand
 * ND_range/remap_color4(FA) validation. */
bool validate_runtime_linear_range_color4(const Node &node, const ValidateContext &ctx)
{
  const bool scalar_bounds = is_linear_range_scalar_bounds(node.nodedef);
  const bool is_range = node.nodedef == range_color4_id || node.nodedef == range_color4fa_id;
  const auto output = node.outputs.find("out");
  if (output == node.outputs.end() || output->second != Type::Color4 || node.outputs.size() != 1) {
    return false;
  }
  size_t links = 0, scalars = 0, colors = 0, ints = 0;
  const auto operand = [&](const char *name, const bool scalar, const bool nonzero) {
    const auto link = node.links.find(name);
    if (link != node.links.end()) {
      links++;
      return !(scalar ? node.inputs.contains(name) : node.float4_inputs.contains(name)) &&
             ctx.valid_link(link->second, scalar ? Type::Float : Type::Color4);
    }
    if (scalar) {
      const auto value = node.inputs.find(name);
      scalars++;
      return value != node.inputs.end() && std::isfinite(value->second) &&
             (!nonzero || value->second != 0.0f);
    }
    const auto value = node.float4_inputs.find(name);
    colors++;
    return value != node.float4_inputs.end() && ctx.finite(value->second) &&
           (!nonzero || (value->second.x != 0.0f && value->second.y != 0.0f &&
                         value->second.z != 0.0f && value->second.w != 0.0f));
  };
  if (!operand("in", false, false)) {
    return false;
  }
  for (const char *name : {"inlow", "inhigh", "outlow", "outhigh"}) {
    if (!operand(name, scalar_bounds, false)) {
      return false;
    }
  }
  if (is_range) {
    if (!operand("gamma", scalar_bounds, true)) {
      return false;
    }
    const auto link = node.links.find("doclamp");
    if (link != node.links.end()) {
      links++;
      if (node.int_inputs.contains("doclamp") ||
          !ctx.valid_link(link->second, Type::Boolean))
      {
        return false;
      }
    }
    else {
      const auto value = node.int_inputs.find("doclamp");
      ints++;
      if (value == node.int_inputs.end() || (value->second != 0 && value->second != 1)) {
        return false;
      }
    }
  }
  return node.links.size() == links && node.inputs.size() == scalars &&
         node.float4_inputs.size() == colors && node.int_inputs.size() == ints &&
         node.color3_inputs.empty() && node.vector2_inputs.empty() &&
         node.vector3_inputs.empty() && node.vector4_inputs.empty() &&
         node.matrix33_inputs.empty() && node.matrix44_inputs.empty() &&
         node.string_inputs.empty() && node.asset_inputs.empty();
}

/* Copy of graph.cpp's validate_linear_range4() (the original stays for the
 * fused chain branch's vector4 members), with the raw map reads behind the
 * presence checks converted to the checked find idiom. */
bool validate_linear_range4_copy(const Node &node,
                                 const Type type,
                                 const bool scalar_bounds,
                                 const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto input_link = node.links.find("in");
  const bool has_link = input_link != node.links.end();
  const float4 *literal_color4 = ValidateContext::find(node.float4_inputs, "in");
  const float4 *literal_vector4 = ValidateContext::find(node.vector4_inputs, "in");
  const bool has_literal = type == Type::Color4 ?
                               literal_color4 != nullptr && ctx.finite(*literal_color4) :
                               literal_vector4 != nullptr && ctx.finite(*literal_vector4);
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
      has_link == has_literal ||
      (has_link && !ctx.valid_link(input_link->second, type)) ||
      !finite_bound("inlow") || !finite_bound("inhigh") || !finite_bound("outlow") ||
      !finite_bound("outhigh") || !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty())
  {
    return false;
  }
  const auto bound = [&](const char *name) {
    if (scalar_bounds) {
      const float *value = ValidateContext::find(node.inputs, name);
      return value != nullptr ? make_float4(*value) : make_float4(0.0f);
    }
    const float4 *value = type == Type::Color4 ? ValidateContext::find(node.float4_inputs, name) :
                                                 ValidateContext::find(node.vector4_inputs, name);
    return value != nullptr ? *value : make_float4(0.0f);
  };
  const float4 inlow = bound("inlow");
  const float4 inhigh = bound("inhigh");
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
    const float4 outlow = bound("outlow");
    const float4 outhigh = bound("outhigh");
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

bool validate_linear_range_color4(const Node &node, const ValidateContext &ctx)
{
  if (is_linear_range_color4(node.nodedef) && linear_range4_has_runtime_operands(node)) {
    if (!validate_runtime_linear_range_color4(node, ctx)) {
      return false;
    }
    return true;
  }
  if (!validate_linear_range4_copy(node,
                                   is_linear_range_color4(node.nodedef) ? Type::Color4 :
                                                                          Type::Vector4,
                                   is_linear_range_scalar_bounds(node.nodedef),
                                   ctx))
  {
    return false;
  }
  return true;
}

/* --- Creation helpers --- */

/* Copy of graph.cpp's add_range_channel_lowering_nodes() (the original stays
 * for the fused linear-range branch's vector4 members and the color3/vector3
 * range lowerings). */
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

/* Runtime color4 range/remap: per channel P = "<name>.<Red|Green|Blue|Alpha>",
 *   P.normalize   MapRange(in, inlow..inhigh -> 0..1)   [remap: -> outlow..outhigh, named P]
 *   P.abs, P.sign, P.recip (1/gamma), P.power, P.gamma  sign(t) * |t|^(1/gamma)
 *   P.denormalize MapRange(0..1 -> outlow..outhigh)
 *   P.clamp_low, P.clamp_high  min(max(r, outlow), outhigh)  (MaterialX clamp)
 *   P             MixFloat(r, clamped, doclamp)
 * Literal operands are set here; links are connected by connect_runtime_range_color4().
 * The final node exposes "Result" like add_range_channel_lowering_nodes().
 * MOVED from graph.cpp (this family owns every caller). */
ShaderNode *add_runtime_range_color4_lowering_nodes(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool is_range = node.nodedef == range_color4_id || node.nodedef == range_color4fa_id;
  const bool scalar = is_linear_range_scalar_bounds(node.nodedef);
  const auto literal = [&](const char *name, const int channel, const float fallback) {
    if (node.links.contains(name)) {
      return fallback;
    }
    if (scalar && string(name) != "in") {
      const float *value = ctx.find(node.inputs, name);
      return value != nullptr ? *value : fallback;
    }
    const float4 *color = ctx.find(node.float4_inputs, name);
    const float4 value = color != nullptr ? *color : make_float4(fallback);
    return channel == 0 ? value.x : channel == 1 ? value.y : channel == 2 ? value.z : value.w;
  };
  const auto math = [&](const string &name, const NodeMathType type) {
    MathNode *result = graph->create_node<MathNode>();
    result->name = name;
    result->set_math_type(type);
    ctx.lowered_nodes.emplace(name, result);
    return result;
  };
  SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
  separate->name = node.name + ".separate";
  separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
  ctx.lowered_nodes.emplace(separate->name, separate);
  for (const char *bound : {"inlow", "inhigh", "outlow", "outhigh", "gamma"}) {
    if (!scalar && node.links.contains(bound)) {
      SeparateColorNode *components = graph->create_node<SeparateColorNode>();
      components->name = node.name + "." + bound + ".separate";
      components->set_color_type(NODE_COMBSEP_COLOR_RGB);
      ctx.lowered_nodes.emplace(components->name, components);
    }
  }
  CombineColorNode *combine = graph->create_node<CombineColorNode>();
  combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
  const char *channels[] = {"Red", "Green", "Blue", "Alpha"};
  for (int c = 0; c < 4; c++) {
    const string prefix = node.name + "." + channels[c];
    MapRangeNode *normalize = graph->create_node<MapRangeNode>();
    normalize->name = is_range ? prefix + ".normalize" : prefix;
    normalize->set_range_type(NODE_MAP_RANGE_LINEAR);
    normalize->set_clamp(false);
    normalize->set_from_min(literal("inlow", c, 0.0f));
    normalize->set_from_max(literal("inhigh", c, 1.0f));
    normalize->set_to_min(is_range ? 0.0f : literal("outlow", c, 0.0f));
    normalize->set_to_max(is_range ? 1.0f : literal("outhigh", c, 1.0f));
    if (!node.links.contains("in")) {
      normalize->set_value(literal("in", c, 0.0f));
    }
    ctx.lowered_nodes.emplace(normalize->name, normalize);
    if (!is_range) {
      continue;
    }
    MathNode *absolute = math(prefix + ".abs", NODE_MATH_ABSOLUTE);
    MathNode *sign = math(prefix + ".sign", NODE_MATH_SIGN);
    MathNode *recip = math(prefix + ".recip", NODE_MATH_DIVIDE);
    recip->set_value1(1.0f);
    recip->set_value2(literal("gamma", c, 1.0f));
    MathNode *power = math(prefix + ".power", NODE_MATH_POWER);
    MathNode *signed_power = math(prefix + ".gamma", NODE_MATH_MULTIPLY);
    MapRangeNode *denormalize = graph->create_node<MapRangeNode>();
    denormalize->name = prefix + ".denormalize";
    denormalize->set_range_type(NODE_MAP_RANGE_LINEAR);
    denormalize->set_clamp(false);
    denormalize->set_from_min(0.0f);
    denormalize->set_from_max(1.0f);
    denormalize->set_to_min(literal("outlow", c, 0.0f));
    denormalize->set_to_max(literal("outhigh", c, 1.0f));
    ctx.lowered_nodes.emplace(denormalize->name, denormalize);
    MathNode *clamp_low = math(prefix + ".clamp_low", NODE_MATH_MAXIMUM);
    clamp_low->set_value2(literal("outlow", c, 0.0f));
    MathNode *clamp_high = math(prefix + ".clamp_high", NODE_MATH_MINIMUM);
    clamp_high->set_value2(literal("outhigh", c, 1.0f));
    MixFloatNode *select = graph->create_node<MixFloatNode>();
    select->name = prefix;
    select->set_use_clamp(false);
    if (!node.links.contains("doclamp")) {
      const int *doclamp = ctx.find(node.int_inputs, "doclamp");
      select->set_fac(doclamp != nullptr && *doclamp != 0 ? 1.0f : 0.0f);
    }
    ctx.lowered_nodes.emplace(select->name, select);
    graph->connect(normalize->output("Result"), absolute->input("Value1"));
    graph->connect(normalize->output("Result"), sign->input("Value1"));
    graph->connect(absolute->output("Value"), power->input("Value1"));
    graph->connect(recip->output("Value"), power->input("Value2"));
    graph->connect(power->output("Value"), signed_power->input("Value1"));
    graph->connect(sign->output("Value"), signed_power->input("Value2"));
    graph->connect(signed_power->output("Value"), denormalize->input("Value"));
    graph->connect(denormalize->output("Result"), clamp_low->input("Value1"));
    graph->connect(clamp_low->output("Value"), clamp_high->input("Value1"));
    graph->connect(denormalize->output("Result"), select->input("A"));
    graph->connect(clamp_high->output("Value"), select->input("B"));
  }
  return combine;
}

/* --- Creation handlers (verbatim from lower_nodes()'s creation pass; the
 * non-family color3/vector4 arms of the fused bodies are retained verbatim
 * and are unreachable here because only the registered color4 ids dispatch
 * through this file). --- */

bool lower_create_color4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  if (is_contrast_color4(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    SeparateColorNode *input = graph->create_node<SeparateColorNode>();
    input->name = node.name + ".input";
    input->set_color_type(NODE_COMBSEP_COLOR_RGB);
    SeparateColorNode *pivot = scalar_parameters ? nullptr :
                                                   graph->create_node<SeparateColorNode>();
    if (pivot) {
      pivot->name = node.name + ".pivot";
      pivot->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    SeparateColorNode *amount = scalar_parameters ? nullptr :
                                                    graph->create_node<SeparateColorNode>();
    if (amount) {
      amount->name = node.name + ".amount";
      amount->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    ctx.lowered_nodes.emplace(input->name, input);
    if (pivot) {
      ctx.lowered_nodes.emplace(pivot->name, pivot);
    }
    if (amount) {
      ctx.lowered_nodes.emplace(amount->name, amount);
    }
    const float4 *in_literal = ctx.find(node.float4_inputs, "in");
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float4 *pivot_color = ctx.find(node.float4_inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float4 *amount_color = ctx.find(node.float4_inputs, "amount");
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      const bool alpha = channel[0] == 'A';
      const float literal_in = in_literal != nullptr ? color4_channel_value(*in_literal, channel) :
                                                       0.0f;
      const float literal_pivot = scalar_parameters ?
                                      (pivot_scalar != nullptr ? *pivot_scalar : 0.0f) :
                                      (pivot_color != nullptr ?
                                           color4_channel_value(*pivot_color, channel) :
                                           0.0f);
      const float literal_amount = scalar_parameters ?
                                       (amount_scalar != nullptr ? *amount_scalar : 0.0f) :
                                       (amount_color != nullptr ?
                                            color4_channel_value(*amount_color, channel) :
                                            0.0f);
      MathNode *subtract = graph->create_node<MathNode>();
      subtract->name = node.name + "." + channel + ".subtract";
      subtract->set_math_type(NODE_MATH_SUBTRACT);
      subtract->set_value1(literal_in);
      subtract->set_value2(literal_pivot);
      MathNode *multiply = graph->create_node<MathNode>();
      multiply->name = node.name + "." + channel + ".multiply";
      multiply->set_math_type(NODE_MATH_MULTIPLY);
      multiply->set_value2(literal_amount);
      MathNode *add = graph->create_node<MathNode>();
      add->name = node.name + (alpha ? ".Alpha" : "." + string(channel));
      add->set_math_type(NODE_MATH_ADD);
      add->set_value2(literal_pivot);
      ctx.lowered_nodes.emplace(subtract->name, subtract);
      ctx.lowered_nodes.emplace(multiply->name, multiply);
      ctx.lowered_nodes.emplace(add->name, add);
    }
    lowered = combine;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (is_color4_operation(node.nodedef)) {
    NodeMathType math_type = NODE_MATH_ADD;
    if (!color4_unary_math_type(node.nodedef, &math_type)) {
      color4_binary_math_type(node.nodedef, &math_type);
    }
    const bool scalar_invert = node.nodedef == invert_color4fa_id;
    const bool invert = is_color4_invert(node.nodedef);
    const bool safepower = is_safepower_color4(node.nodedef);
    const bool unary = color4_unary_math_type(node.nodedef, nullptr);
    const bool scalar_second = color4_binary_uses_scalar_second(node.nodedef);
    const bool clamp = node.nodedef == clamp_color4_id || node.nodedef == clamp_color4fa_id;
    SeparateColorNode *first = graph->create_node<SeparateColorNode>();
    first->name = node.name + ((unary || scalar_invert || clamp) ?
                                   ".input" :
                                   (invert ? ".amount" : ".first"));
    first->set_color_type(NODE_COMBSEP_COLOR_RGB);
    SeparateColorNode *second = nullptr;
    if (!unary && !scalar_second && !clamp) {
      second = graph->create_node<SeparateColorNode>();
      second->name = node.name + (invert ? ".input" : ".second");
      second->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    ctx.lowered_nodes.emplace(first->name, first);
    if (second) {
      ctx.lowered_nodes.emplace(second->name, second);
    }
    if (node.nodedef == clamp_color4_id) {
      for (const char *bound : {"low", "high"}) {
        if (node.links.contains(bound)) {
          SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
          separate->name = node.name + "." + bound;
          separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
          ctx.lowered_nodes.emplace(separate->name, separate);
        }
      }
    }
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      if (clamp) {
        MathNode *minimum = graph->create_node<MathNode>();
        minimum->name = node.name + "." + channel + ".minimum";
        minimum->set_math_type(NODE_MATH_MINIMUM);
        MathNode *maximum = graph->create_node<MathNode>();
        maximum->name = node.name + "." + channel + ".maximum";
        maximum->set_math_type(NODE_MATH_MAXIMUM);
        ctx.lowered_nodes.emplace(minimum->name, minimum);
        ctx.lowered_nodes.emplace(maximum->name, maximum);
      }
      else if (safepower) {
        const std::pair<const char *, NodeMathType> stages[] = {
            {"abs", NODE_MATH_ABSOLUTE},
            {"sign", NODE_MATH_SIGN},
            {"power", NODE_MATH_POWER},
            {"multiply", NODE_MATH_MULTIPLY}};
        for (const auto &[suffix, type] : stages) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + "." + channel + "." + suffix;
          math->set_math_type(type);
          ctx.lowered_nodes.emplace(math->name, math);
        }
      }
      else {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + channel;
        math->set_math_type(invert ? NODE_MATH_SUBTRACT : math_type);
        ctx.lowered_nodes.emplace(math->name, math);
      }
    }
    lowered = combine;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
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
    ctx.lowered_nodes.emplace(separate->name, separate);
    const auto component = [&](const char *name, const char *channel) {
      if (scalar_edges) {
        const float *value = ctx.find(node.inputs, name);
        return value != nullptr ? *value : 0.0f;
      }
      if (color3) {
        const float3 *value = ctx.find(node.color3_inputs, name);
        return value != nullptr ? color3_channel_value(*value, channel) : 0.0f;
      }
      if (color4) {
        const float4 *value = ctx.find(node.float4_inputs, name);
        return value != nullptr ? color4_channel_value(*value, channel) : 0.0f;
      }
      const float4 *value = ctx.find(node.vector4_inputs, name);
      return value != nullptr ? vector4_channel_value(*value, channel) : 0.0f;
    };
    const auto input_component = [&](const char *channel) {
      if (color3) {
        const float3 *value = ctx.find(node.color3_inputs, "in");
        if (value != nullptr) {
          return color3_channel_value(*value, channel);
        }
      }
      if (color4) {
        const float4 *value = ctx.find(node.float4_inputs, "in");
        if (value != nullptr) {
          return color4_channel_value(*value, channel);
        }
      }
      if (!color3 && !color4) {
        const float4 *value = ctx.find(node.vector4_inputs, "in");
        if (value != nullptr) {
          return vector4_channel_value(*value, channel);
        }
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
      ctx.lowered_nodes.emplace(range->name, range);
    }
    lowered = combine;
    if (color4 || type == Type::Vector4) {
      ShaderNode *fourth = ctx.require_lowered(node.name + "." + channels[3], node);
      if (fourth == nullptr) {
        return false;
      }
      ctx.lowered_nodes.emplace(node.name + (color4 ? ".Alpha" : ".W"), fourth);
    }
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (is_linear_range_color4(node.nodedef) && linear_range4_has_runtime_operands(node)) {
    lowered = add_runtime_range_color4_lowering_nodes(node, ctx);
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (is_linear_range_color4(node.nodedef) || is_linear_range_vector4(node.nodedef)) {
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
    ctx.lowered_nodes.emplace(separate->name, separate);
    const auto bound = [&](const char *name, const float fallback) {
      if (scalar_bounds && string(name) != "in" && string(name) != "gamma") {
        const float *value = ctx.find(node.inputs, name);
        return make_float4(value != nullptr ? *value : fallback);
      }
      if (scalar_bounds && string(name) == "gamma") {
        const float *value = ctx.find(node.inputs, name);
        return make_float4(value != nullptr ? *value : fallback);
      }
      const float4 *value = color4 ? ctx.find(node.float4_inputs, name) :
                                     ctx.find(node.vector4_inputs, name);
      return value != nullptr ? *value : make_float4(fallback);
    };
    const float4 inlow = bound("inlow", 0.0f);
    const float4 inhigh = bound("inhigh", 0.0f);
    const float4 outlow = bound("outlow", 0.0f);
    const float4 outhigh = bound("outhigh", 0.0f);
    const float4 gamma = bound("gamma", 1.0f);
    const float4 *input_literal = color4 ? ctx.find(node.float4_inputs, "in") :
                                           ctx.find(node.vector4_inputs, "in");
    const float4 input = input_literal != nullptr ? *input_literal : zero_float4();
    const int *doclamp = ctx.find(node.int_inputs, "doclamp");
    const char *channels[] = {color4 ? "Red" : "X",
                              color4 ? "Green" : "Y",
                              color4 ? "Blue" : "Z",
                              color4 ? "Alpha" : "W"};
    for (const char *channel : channels) {
      add_range_channel_lowering_nodes(
          graph,
          ctx.lowered_nodes,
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
    ctx.lowered_nodes.emplace(node.name + (color4 ? ".Alpha" : ".W"), fourth);
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") reached the color4 operation family with no creation handler");
}

/* --- Connection helpers --- */

/* Copy of graph.cpp's range_channel_entry() (the original stays for the
 * fused linear-range branch's vector4 members), with the raw lookup behind
 * the fallback converted to the checked require idiom. */
ShaderNode *range_channel_entry_copy(const LowerContext &ctx,
                                     const Node &node,
                                     const string &prefix)
{
  ShaderNode *const *normalize = ctx.find(ctx.lowered_nodes, prefix + ".normalize");
  return normalize != nullptr ? *normalize : ctx.require_lowered(prefix, node);
}

/* Second pass of add_runtime_range_color4_lowering_nodes(). MOVED from
 * graph.cpp (this family owns every caller). */
bool connect_runtime_range_color4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool is_range = node.nodedef == range_color4_id || node.nodedef == range_color4fa_id;
  const bool scalar = is_linear_range_scalar_bounds(node.nodedef);
  const char *channels[] = {"Red", "Green", "Blue", "Alpha"};
  bool stage_missing = false;
  const auto lookup = [&](const string &key) -> ShaderNode * {
    ShaderNode *found = ctx.require_lowered(key, node);
    if (found == nullptr) {
      stage_missing = true;
    }
    return found;
  };
  const auto component = [&](const char *name, const int c) -> ShaderOutput * {
    const Link *link = ctx.find(node.links, name);
    if (link == nullptr) {
      stage_missing = true;
      return nullptr;
    }
    const bool in = string(name) == "in";
    if (in || !scalar) {
      if (c == 3) {
        return ctx.resolve_color4_alpha(*link);
      }
      ShaderNode *component_separate = lookup(node.name + (in ? string("") : "." + string(name)) +
                                              ".separate");
      return component_separate == nullptr ? nullptr : component_separate->output(channels[c]);
    }
    return ctx.resolve_output(*link);
  };
  if (const auto input = node.links.find("in"); input != node.links.end()) {
    ShaderNode *separate = lookup(node.name + ".separate");
    if (separate == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(input->second), separate->input("Color"));
  }
  for (const char *bound : {"inlow", "inhigh", "outlow", "outhigh", "gamma"}) {
    if (!scalar && node.links.contains(bound)) {
      const Link *bound_link = ctx.find(node.links, bound);
      ShaderNode *bound_separate = lookup(node.name + "." + bound + ".separate");
      if (bound_link == nullptr || bound_separate == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(*bound_link), bound_separate->input("Color"));
    }
  }
  ShaderNode *combine = lookup(node.name);
  if (combine == nullptr) {
    return false;
  }
  for (int c = 0; c < 4; c++) {
    const string prefix = node.name + "." + channels[c];
    ShaderNode *normalize = lookup(is_range ? prefix + ".normalize" : prefix);
    if (normalize == nullptr) {
      return false;
    }
    const auto link = [&](const char *name, ShaderNode *target, const char *socket) {
      if (node.links.contains(name)) {
        graph->connect(component(name, c), target->input(socket));
      }
    };
    link("in", normalize, "Value");
    link("inlow", normalize, "From Min");
    link("inhigh", normalize, "From Max");
    if (is_range) {
      ShaderNode *denormalize = lookup(prefix + ".denormalize");
      ShaderNode *recip = lookup(prefix + ".recip");
      ShaderNode *clamp_low = lookup(prefix + ".clamp_low");
      ShaderNode *clamp_high = lookup(prefix + ".clamp_high");
      ShaderNode *select = lookup(prefix);
      if (denormalize == nullptr || recip == nullptr || clamp_low == nullptr ||
          clamp_high == nullptr || select == nullptr)
      {
        return false;
      }
      link("gamma", recip, "Value2");
      link("outlow", denormalize, "To Min");
      link("outhigh", denormalize, "To Max");
      link("outlow", clamp_low, "Value2");
      link("outhigh", clamp_high, "Value2");
      if (node.links.contains("doclamp")) {
        const Link *doclamp_link = ctx.find(node.links, "doclamp");
        if (doclamp_link == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_output(*doclamp_link), select->input("Factor"));
      }
    }
    else {
      link("outlow", normalize, "To Min");
      link("outhigh", normalize, "To Max");
    }
    if (stage_missing) {
      return false;
    }
    if (c < 3) {
      ShaderNode *channel_result = lookup(prefix);
      if (channel_result == nullptr) {
        return false;
      }
      graph->connect(channel_result->output("Result"), combine->input(channels[c]));
    }
  }
  return true;
}

/* --- Connection handlers (verbatim from lower_nodes()'s connection pass) --- */

bool lower_connect_color4(const Node &node, const LowerContext &ctx)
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
  if (is_smoothstep_color3(node.nodedef) || is_smoothstep_color4(node.nodedef) ||
      vector4_smoothstep_type(node.nodedef, nullptr))
  {
    const bool color3 = is_smoothstep_color3(node.nodedef);
    const bool color4 = is_smoothstep_color4(node.nodedef);
    ShaderNode *separate = lookup(node.name + ".separate");
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second),
                     separate->input(color3 || color4 ? "Color" : "Vector"));
    }
    const char *channels[] = {color3 || color4 ? "Red" : "X",
                              color3 || color4 ? "Green" : "Y",
                              color3 || color4 ? "Blue" : "Z",
                              color3 || color4 ? "Alpha" : "W"};
    const Link *in_link = ctx.find(node.links, "in");
    for (const char *channel : channels) {
      if (color3 && channel[0] == 'A') {
        continue;
      }
      ShaderNode *range = lookup(node.name + "." + channel);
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
  if (is_linear_range_color4(node.nodedef) && linear_range4_has_runtime_operands(node)) {
    return connect_runtime_range_color4(node, ctx);
  }
  if (is_linear_range_color4(node.nodedef) || is_linear_range_vector4(node.nodedef)) {
    const bool color4 = is_linear_range_color4(node.nodedef);
    ShaderNode *separate = lookup(node.name + ".separate");
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second),
                     separate->input(color4 ? "Color" : "Vector"));
    }
    const char *channels[] = {color4 ? "Red" : "X",
                              color4 ? "Green" : "Y",
                              color4 ? "Blue" : "Z",
                              color4 ? "Alpha" : "W"};
    const Link *in_link = ctx.find(node.links, "in");
    for (const char *channel : channels) {
      ShaderNode *range = range_channel_entry_copy(ctx, node, node.name + "." + channel);
      if (range == nullptr) {
        return false;
      }
      if (in_link != nullptr) {
        ShaderOutput *source = channel[0] == 'A' ? ctx.resolve_color4_alpha(*in_link) :
                               channel[0] == 'W' ? ctx.resolve_vector4_w(*in_link) :
                                                   separate->output(channel);
        graph->connect(source, range->input("Value"));
      }
      if (channel[0] != 'A' && channel[0] != 'W') {
        ShaderNode *channel_result = lookup(node.name + "." + channel);
        if (channel_result == nullptr) {
          return false;
        }
        graph->connect(channel_result->output("Result"), combine->input(channel));
      }
    }
    return true;
  }
  if (is_color4_operation(node.nodedef)) {
    const bool unary = color4_unary_math_type(node.nodedef, nullptr);
    const bool scalar_invert = node.nodedef == invert_color4fa_id;
    const bool invert = is_color4_invert(node.nodedef);
    const bool safepower = is_safepower_color4(node.nodedef);
    const bool scalar_second = color4_binary_uses_scalar_second(node.nodedef);
    const bool full_clamp = node.nodedef == clamp_color4_id;
    const bool scalar_clamp = node.nodedef == clamp_color4fa_id;
    const bool clamp = full_clamp || scalar_clamp;
    const char *first_name = (unary || scalar_invert || clamp) ? "in" :
                                                                 (invert ? "amount" : "in1");
    const char *second_name = scalar_invert ? "amount" : (invert ? "in" : "in2");
    ShaderNode *first = lookup(node.name + ((unary || scalar_invert || clamp) ?
                                                ".input" :
                                                (invert ? ".amount" : ".first")));
    ShaderNode *second = (unary || scalar_second || clamp) ?
                             nullptr :
                             lookup(node.name + (invert ? ".input" : ".second"));
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    if (const auto link = node.links.find(first_name); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), first->input("Color"));
    }
    if (node.nodedef == clamp_color4_id) {
      for (const char *bound : {"low", "high"}) {
        if (const auto link = node.links.find(bound); link != node.links.end()) {
          ShaderNode *bound_separate = lookup(node.name + "." + bound);
          if (bound_separate == nullptr) {
            return false;
          }
          graph->connect(ctx.resolve_output(link->second), bound_separate->input("Color"));
        }
      }
    }
    if (!unary && !clamp) {
      if (const auto link = node.links.find(second_name); link != node.links.end() && second) {
        graph->connect(ctx.resolve_output(link->second), second->input("Color"));
      }
    }
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      const bool alpha = channel[0] == 'A';
      ShaderOutput *first_output = nullptr;
      ShaderOutput *second_output = nullptr;
      if (const auto value = node.float4_inputs.find(first_name);
          value != node.float4_inputs.end())
      {
        if (clamp) {
          ShaderNode *minimum = lookup(node.name + "." + channel + ".minimum");
          if (minimum == nullptr) {
            return false;
          }
          static_cast<MathNode *>(minimum)->set_value1(
              color4_channel_value(value->second, channel));
        }
        else if (scalar_invert) {
          ShaderNode *math = lookup(node.name + "." + channel);
          if (math == nullptr) {
            return false;
          }
          static_cast<MathNode *>(math)->set_value2(color4_channel_value(value->second, channel));
        }
        else if (!safepower) {
          ShaderNode *math = lookup(node.name + "." + channel);
          if (math == nullptr) {
            return false;
          }
          static_cast<MathNode *>(math)->set_value1(color4_channel_value(value->second, channel));
        }
        else {
          ShaderNode *abs = lookup(node.name + "." + channel + ".abs");
          ShaderNode *sign = lookup(node.name + "." + channel + ".sign");
          if (abs == nullptr || sign == nullptr) {
            return false;
          }
          static_cast<MathNode *>(abs)->set_value1(color4_channel_value(value->second, channel));
          static_cast<MathNode *>(sign)->set_value1(color4_channel_value(value->second, channel));
        }
      }
      else if (const auto link = node.links.find(first_name); link != node.links.end()) {
        first_output = alpha ? ctx.resolve_color4_alpha(link->second) : first->output(channel);
      }
      else if (clamp) {
        ShaderNode *minimum = lookup(node.name + "." + channel + ".minimum");
        if (minimum == nullptr) {
          return false;
        }
        static_cast<MathNode *>(minimum)->set_value1(0.0f);
      }
      else if (scalar_invert) {
        ShaderNode *math = lookup(node.name + "." + channel);
        if (math == nullptr) {
          return false;
        }
        static_cast<MathNode *>(math)->set_value2(0.0f);
      }
      else if (!safepower) {
        ShaderNode *math = lookup(node.name + "." + channel);
        if (math == nullptr) {
          return false;
        }
        static_cast<MathNode *>(math)->set_value1(invert ? 1.0f : 0.0f);
      }
      else {
        ShaderNode *abs = lookup(node.name + "." + channel + ".abs");
        ShaderNode *sign = lookup(node.name + "." + channel + ".sign");
        if (abs == nullptr || sign == nullptr) {
          return false;
        }
        static_cast<MathNode *>(abs)->set_value1(0.0f);
        static_cast<MathNode *>(sign)->set_value1(0.0f);
      }
      if (!unary && !clamp) {
        if (const auto scalar = node.inputs.find(second_name); scalar != node.inputs.end()) {
          if (scalar_invert) {
            ShaderNode *math = lookup(node.name + "." + channel);
            if (math == nullptr) {
              return false;
            }
            static_cast<MathNode *>(math)->set_value1(scalar->second);
          }
          else if (safepower) {
            ShaderNode *power = lookup(node.name + "." + channel + ".power");
            if (power == nullptr) {
              return false;
            }
            static_cast<MathNode *>(power)->set_value2(scalar->second);
          }
          else {
            ShaderNode *math = lookup(node.name + "." + channel);
            if (math == nullptr) {
              return false;
            }
            static_cast<MathNode *>(math)->set_value2(scalar->second);
          }
        }
        else if (const auto value = node.float4_inputs.find(second_name);
                 value != node.float4_inputs.end())
        {
          if (!safepower) {
            ShaderNode *math = lookup(node.name + "." + channel);
            if (math == nullptr) {
              return false;
            }
            static_cast<MathNode *>(math)->set_value2(
                color4_channel_value(value->second, channel));
          }
          else {
            ShaderNode *power = lookup(node.name + "." + channel + ".power");
            if (power == nullptr) {
              return false;
            }
            static_cast<MathNode *>(power)->set_value2(
                color4_channel_value(value->second, channel));
          }
        }
        else if (const auto link = node.links.find(second_name); link != node.links.end()) {
          second_output = scalar_second ?
                              ctx.resolve_output(link->second) :
                              (alpha ? ctx.resolve_color4_alpha(link->second) :
                                       second->output(channel));
        }
        else if (safepower) {
          ShaderNode *power = lookup(node.name + "." + channel + ".power");
          if (power == nullptr) {
            return false;
          }
          static_cast<MathNode *>(power)->set_value2(1.0f);
        }
        else if (scalar_invert) {
          ShaderNode *math = lookup(node.name + "." + channel);
          if (math == nullptr) {
            return false;
          }
          static_cast<MathNode *>(math)->set_value1(1.0f);
        }
        else {
          ShaderNode *math = lookup(node.name + "." + channel);
          if (math == nullptr) {
            return false;
          }
          static_cast<MathNode *>(math)->set_value2(
              color4_binary_uses_identity_second(node.nodedef) ? 1.0f : 0.0f);
        }
      }
      if (clamp) {
        ShaderNode *minimum = lookup(node.name + "." + channel + ".minimum");
        ShaderNode *maximum = lookup(node.name + "." + channel + ".maximum");
        if (minimum == nullptr || maximum == nullptr) {
          return false;
        }
        if (first_output) {
          graph->connect(first_output, minimum->input("Value1"));
        }
        if (const auto high = node.inputs.find("high"); high != node.inputs.end()) {
          static_cast<MathNode *>(minimum)->set_value2(high->second);
        }
        else if (const auto high_color = node.float4_inputs.find("high");
                 high_color != node.float4_inputs.end())
        {
          static_cast<MathNode *>(minimum)->set_value2(
              color4_channel_value(high_color->second, channel));
        }
        else if (const auto high_link = node.links.find("high"); high_link != node.links.end()) {
          /* The checked ".high" read runs for the alpha channel too (the
           * original evaluated its raw lookup only on the non-alpha arm);
           * on the unreachable missing path it routes a message instead of
           * dereferencing. */
          ShaderNode *high_separate = ctx.require_lowered(node.name + ".high", node);
          if (!alpha && high_separate == nullptr) {
            return false;
          }
          graph->connect(alpha ? ctx.resolve_color4_alpha(high_link->second) :
                                 high_separate->output(channel),
                         minimum->input("Value2"));
        }
        else {
          static_cast<MathNode *>(minimum)->set_value2(1.0f);
        }
        graph->connect(minimum->output("Value"), maximum->input("Value1"));
        if (const auto low = node.inputs.find("low"); low != node.inputs.end()) {
          static_cast<MathNode *>(maximum)->set_value2(low->second);
        }
        else if (const auto low_color = node.float4_inputs.find("low");
                 low_color != node.float4_inputs.end())
        {
          static_cast<MathNode *>(maximum)->set_value2(
              color4_channel_value(low_color->second, channel));
        }
        else if (const auto low_link = node.links.find("low"); low_link != node.links.end()) {
          /* Same checked-hoist note as the ".high" read above. */
          ShaderNode *low_separate = ctx.require_lowered(node.name + ".low", node);
          if (!alpha && low_separate == nullptr) {
            return false;
          }
          graph->connect(alpha ? ctx.resolve_color4_alpha(low_link->second) :
                                 low_separate->output(channel),
                         maximum->input("Value2"));
        }
        else {
          static_cast<MathNode *>(maximum)->set_value2(0.0f);
        }
        if (alpha) {
          continue;
        }
        graph->connect(maximum->output("Value"), combine->input(channel));
      }
      else if (safepower) {
        ShaderNode *abs = lookup(node.name + "." + channel + ".abs");
        ShaderNode *sign = lookup(node.name + "." + channel + ".sign");
        ShaderNode *power = lookup(node.name + "." + channel + ".power");
        ShaderNode *multiply = lookup(node.name + "." + channel + ".multiply");
        if (abs == nullptr || sign == nullptr || power == nullptr || multiply == nullptr) {
          return false;
        }
        if (first_output) {
          graph->connect(first_output, abs->input("Value1"));
          graph->connect(first_output, sign->input("Value1"));
        }
        if (second_output) {
          graph->connect(second_output, power->input("Value2"));
        }
        graph->connect(abs->output("Value"), power->input("Value1"));
        graph->connect(sign->output("Value"), multiply->input("Value1"));
        graph->connect(power->output("Value"), multiply->input("Value2"));
        if (alpha) {
          continue;
        }
        graph->connect(multiply->output("Value"), combine->input(channel));
      }
      else {
        ShaderNode *math = lookup(node.name + "." + channel);
        if (math == nullptr) {
          return false;
        }
        if (first_output) {
          graph->connect(first_output, math->input(scalar_invert ? "Value2" : "Value1"));
        }
        if (second_output) {
          graph->connect(second_output, math->input(scalar_invert ? "Value1" : "Value2"));
        }
        if (alpha) {
          continue;
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  if (is_contrast_color4(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    ShaderNode *input = lookup(node.name + ".input");
    ShaderNode *combine = lookup(node.name);
    if (stage_missing) {
      return false;
    }
    if (const auto source = node.links.find("in"); source != node.links.end()) {
      graph->connect(ctx.resolve_output(source->second), input->input("Color"));
    }
    if (!scalar_parameters) {
      if (const auto source = node.links.find("pivot"); source != node.links.end()) {
        ShaderNode *pivot = lookup(node.name + ".pivot");
        if (pivot == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_output(source->second), pivot->input("Color"));
      }
      if (const auto source = node.links.find("amount"); source != node.links.end()) {
        ShaderNode *amount = lookup(node.name + ".amount");
        if (amount == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_output(source->second), amount->input("Color"));
      }
    }
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      const bool alpha = channel[0] == 'A';
      ShaderNode *subtract = lookup(node.name + "." + channel + ".subtract");
      ShaderNode *multiply = lookup(node.name + "." + channel + ".multiply");
      ShaderNode *add = lookup(node.name + (alpha ? ".Alpha" : "." + string(channel)));
      if (subtract == nullptr || multiply == nullptr || add == nullptr) {
        return false;
      }
      ShaderOutput *in_output = nullptr;
      if (const auto source = node.links.find("in"); source != node.links.end()) {
        in_output = alpha ? ctx.resolve_color4_alpha(source->second) : input->output(channel);
      }
      if (in_output) {
        graph->connect(in_output, subtract->input("Value1"));
      }
      if (!scalar_parameters) {
        if (const auto source = node.links.find("pivot"); source != node.links.end()) {
          ShaderNode *pivot = lookup(node.name + ".pivot");
          if (pivot == nullptr) {
            return false;
          }
          graph->connect(alpha ? ctx.resolve_color4_alpha(source->second) :
                                 pivot->output(channel),
                         subtract->input("Value2"));
          graph->connect(alpha ? ctx.resolve_color4_alpha(source->second) :
                                 pivot->output(channel),
                         add->input("Value2"));
        }
        if (const auto source = node.links.find("amount"); source != node.links.end()) {
          ShaderNode *amount = lookup(node.name + ".amount");
          if (amount == nullptr) {
            return false;
          }
          graph->connect(alpha ? ctx.resolve_color4_alpha(source->second) :
                                 amount->output(channel),
                         multiply->input("Value2"));
        }
      }
      graph->connect(subtract->output("Value"), multiply->input("Value1"));
      graph->connect(multiply->output("Value"), add->input("Value1"));
      if (!alpha) {
        graph->connect(add->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") reached the color4 operation family with no connection handler");
}

/* --- Output resolution (verbatim from lowered_output()'s Color4 section
 * membership: every id in this file resolves the lowered node's "Color"
 * socket). --- */

ShaderOutput *resolve_color4_output(const Link &link,
                                    const Node & /*source*/,
                                    const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (link.type == Type::Color4) {
    return lowered->output("Color");
  }
  return nullptr;
}

/* Replaces this family's terms in graph.cpp's lowered_color4_alpha_output()
 * chain: clamp resolves its ".Alpha.maximum" stage, safepower its
 * ".Alpha.multiply" stage, smoothstep and remap/range their MapRange
 * ".Alpha" channel's "Result", and everything else its scalar ".Alpha"
 * MathNode's "Value". */
ShaderOutput *lowered_color4_operation_alpha(const Link &link,
                                             const Node &source,
                                             const ResolveContext &ctx)
{
  if (is_smoothstep_color4(source.nodedef) || is_linear_range_color4(source.nodedef)) {
    ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
    return alpha == nullptr ? nullptr : (*alpha)->output("Result");
  }
  ShaderNode *const *alpha = ctx.find(
      ctx.lowered_nodes,
      link.source_node +
          (source.nodedef == clamp_color4_id || source.nodedef == clamp_color4fa_id ?
               ".Alpha.maximum" :
               (is_safepower_color4(source.nodedef) ? ".Alpha.multiply" : ".Alpha")));
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

}  // namespace

void register_color4_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_color4_operation,
                           lower_create_color4,
                           lower_connect_color4,
                           resolve_color4_output};
  /* Every id in this file owns its alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_color4_operation_alpha;
  for (const char *id : {absval_color4_id,   ceil_color4_id,        floor_color4_id,
                         fract_color4_id,    round_color4_id,       sign_color4_id,
                         invert_color4_id,   invert_color4fa_id,    safepower_color4_id,
                         safepower_color4fa_id,                     clamp_color4_id,
                         clamp_color4fa_id,  add_color4_id,         add_color4fa_id,
                         subtract_color4_id, subtract_color4fa_id,  multiply_color4_id,
                         multiply_color4fa_id,                      divide_color4_id,
                         divide_color4fa_id, min_color4_id,         min_color4fa_id,
                         max_color4_id,      max_color4fa_id,       modulo_color4_id,
                         modulo_color4fa_id, power_color4_id,       power_color4fa_id})
  {
    registry.add(id, handlers);
  }
  handlers.validate = validate_contrast_color4;
  for (const char *id : {contrast_color4_id, contrast_color4fa_id}) {
    registry.add(id, handlers);
  }
  handlers.validate = validate_smoothstep_color4;
  for (const char *id : {smoothstep_color4_id, smoothstep_color4fa_id}) {
    registry.add(id, handlers);
  }
  handlers.validate = validate_linear_range_color4;
  for (const char *id : {remap_color4_id, remap_color4fa_id, range_color4_id, range_color4fa_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after the id groups: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_color4_alpha = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
