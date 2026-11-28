/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX vector4 component math and clamp. Vector4 values are
 * represented internally as XYZ plus a parallel ".W" scalar, so every
 * operator here computes its fourth channel on the W companion (resolved
 * through the vector4-W sidecar chain for linked operands). The
 * norm/metric quartet moved with the vector family; these are the
 * component-wise operators. */
constexpr const char *fract_vector4_id = "ND_fract_vector4";
constexpr const char *absval_vector4_id = "ND_absval_vector4";
constexpr const char *floor_vector4_id = "ND_floor_vector4";
constexpr const char *ceil_vector4_id = "ND_ceil_vector4";
constexpr const char *round_vector4_id = "ND_round_vector4";
constexpr const char *sign_vector4_id = "ND_sign_vector4";
constexpr const char *sin_vector4_id = "ND_sin_vector4";
constexpr const char *cos_vector4_id = "ND_cos_vector4";
constexpr const char *tan_vector4_id = "ND_tan_vector4";
constexpr const char *asin_vector4_id = "ND_asin_vector4";
constexpr const char *acos_vector4_id = "ND_acos_vector4";
constexpr const char *sqrt_vector4_id = "ND_sqrt_vector4";
constexpr const char *ln_vector4_id = "ND_ln_vector4";
constexpr const char *exp_vector4_id = "ND_exp_vector4";
constexpr const char *add_vector4_id = "ND_add_vector4";
constexpr const char *add_vector4fa_id = "ND_add_vector4FA";
constexpr const char *subtract_vector4_id = "ND_subtract_vector4";
constexpr const char *subtract_vector4fa_id = "ND_subtract_vector4FA";
constexpr const char *multiply_vector4_id = "ND_multiply_vector4";
constexpr const char *multiply_vector4fa_id = "ND_multiply_vector4FA";
constexpr const char *divide_vector4_id = "ND_divide_vector4";
constexpr const char *divide_vector4fa_id = "ND_divide_vector4FA";
constexpr const char *min_vector4_id = "ND_min_vector4";
constexpr const char *min_vector4fa_id = "ND_min_vector4FA";
constexpr const char *max_vector4_id = "ND_max_vector4";
constexpr const char *max_vector4fa_id = "ND_max_vector4FA";
constexpr const char *modulo_vector4_id = "ND_modulo_vector4";
constexpr const char *modulo_vector4fa_id = "ND_modulo_vector4FA";
constexpr const char *power_vector4_id = "ND_power_vector4";
constexpr const char *power_vector4fa_id = "ND_power_vector4FA";
constexpr const char *atan2_vector4_id = "ND_atan2_vector4";
constexpr const char *invert_vector4_id = "ND_invert_vector4";
constexpr const char *invert_vector4fa_id = "ND_invert_vector4FA";
constexpr const char *safepower_vector4_id = "ND_safepower_vector4";
constexpr const char *safepower_vector4fa_id = "ND_safepower_vector4FA";
constexpr const char *clamp_vector4_id = "ND_clamp_vector4";
constexpr const char *clamp_vector4fa_id = "ND_clamp_vector4FA";

/* Family-domain predicate copies. The graph.cpp originals STAY: the shared
 * Vector4 literal-payload admission allow-list and the staying
 * has_native_w neighbor checks inspect nodes of any nodedef through
 * is_vector4_math_or_clamp, which calls them. */
bool vector4_unary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == fract_vector4_id) {
    result = NODE_MATH_FRACTION;
  }
  else if (nodedef == absval_vector4_id) {
    result = NODE_MATH_ABSOLUTE;
  }
  else if (nodedef == floor_vector4_id) {
    result = NODE_MATH_FLOOR;
  }
  else if (nodedef == ceil_vector4_id) {
    result = NODE_MATH_CEIL;
  }
  else if (nodedef == round_vector4_id) {
    result = NODE_MATH_ROUND;
  }
  else if (nodedef == sign_vector4_id) {
    result = NODE_MATH_SIGN;
  }
  else if (nodedef == sin_vector4_id) {
    result = NODE_MATH_MATERIALX_SINE;
  }
  else if (nodedef == cos_vector4_id) {
    result = NODE_MATH_MATERIALX_COSINE;
  }
  else if (nodedef == tan_vector4_id) {
    result = NODE_MATH_TANGENT;
  }
  else if (nodedef == asin_vector4_id) {
    result = NODE_MATH_ARCSINE;
  }
  else if (nodedef == acos_vector4_id) {
    result = NODE_MATH_ARCCOSINE;
  }
  else if (nodedef == sqrt_vector4_id) {
    result = NODE_MATH_MATERIALX_SQRT;
  }
  else if (nodedef == ln_vector4_id) {
    result = NODE_MATH_LOGARITHM;
  }
  else if (nodedef == exp_vector4_id) {
    result = NODE_MATH_EXPONENT;
  }
  else {
    return false;
  }
  if (math_type) {
    *math_type = result;
  }
  return true;
}

bool vector4_math_type(const string &nodedef,
                       NodeVectorMathType *vector_type,
                       NodeMathType *w_type)
{
  NodeVectorMathType vector_result;
  NodeMathType w_result;
  if (nodedef == add_vector4_id || nodedef == add_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_ADD;
    w_result = NODE_MATH_ADD;
  }
  else if (nodedef == subtract_vector4_id || nodedef == subtract_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_SUBTRACT;
    w_result = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == multiply_vector4_id || nodedef == multiply_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MATERIALX_MULTIPLY;
    w_result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else if (nodedef == divide_vector4_id || nodedef == divide_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MATERIALX_DIVIDE;
    w_result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == min_vector4_id || nodedef == min_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MINIMUM;
    w_result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == max_vector4_id || nodedef == max_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MAXIMUM;
    w_result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == modulo_vector4_id || nodedef == modulo_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MODULO;
    w_result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == power_vector4_id || nodedef == power_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_POWER;
    w_result = NODE_MATH_POWER;
  }
  else {
    return false;
  }
  if (vector_type) {
    *vector_type = vector_result;
  }
  if (w_type) {
    *w_type = w_result;
  }
  return true;
}

bool vector4_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == add_vector4fa_id || nodedef == subtract_vector4fa_id ||
         nodedef == multiply_vector4fa_id || nodedef == divide_vector4fa_id ||
         nodedef == min_vector4fa_id || nodedef == max_vector4fa_id ||
         nodedef == modulo_vector4fa_id || nodedef == power_vector4fa_id;
}

bool vector4_atan2_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef != atan2_vector4_id) {
    return false;
  }
  if (math_type) {
    *math_type = NODE_MATH_ARCTAN2;
  }
  return true;
}

bool vector4_invert_type(const string &nodedef, bool *scalar_amount)
{
  if (nodedef == invert_vector4_id) {
    if (scalar_amount) {
      *scalar_amount = false;
    }
    return true;
  }
  if (nodedef == invert_vector4fa_id) {
    if (scalar_amount) {
      *scalar_amount = true;
    }
    return true;
  }
  return false;
}

bool is_safepower_vector4(const string &nodedef)
{
  return nodedef == safepower_vector4_id || nodedef == safepower_vector4fa_id;
}

bool safepower_vector4_uses_scalar_second(const string &nodedef)
{
  return nodedef == safepower_vector4fa_id;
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

bool validate_math_vector4(const Node &node, const ValidateContext &ctx)
{
  if (vector4_unary_math_type(node.nodedef, nullptr)) {
    const auto literal = node.vector4_inputs.find("in");
    const auto link = node.links.find("in");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if ((literal == node.vector4_inputs.end()) == (link == node.links.end()) ||
        (literal != node.vector4_inputs.end() && !ctx.finite(literal->second)) ||
        (link != node.links.end() && !ctx.valid_link(link->second, Type::Vector4)) ||
        node.vector4_inputs.size() != size_t(literal != node.vector4_inputs.end()) ||
        node.links.size() != size_t(link != node.links.end()) || node.outputs.size() != 1 ||
        node.outputs.find("out") == node.outputs.end() || out == nullptr ||
        *out != Type::Vector4 || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }

  const bool atan2_math = vector4_atan2_type(node.nodedef, nullptr);
  bool scalar_amount = false;
  const bool invert_math = vector4_invert_type(node.nodedef, &scalar_amount);
  const bool safepower_math = is_safepower_vector4(node.nodedef);
  const bool scalar_second = vector4_math_uses_scalar_second(node.nodedef) ||
                             safepower_vector4_uses_scalar_second(node.nodedef);
  const bool full_clamp = node.nodedef == clamp_vector4_id;
  const bool scalar_clamp = node.nodedef == clamp_vector4fa_id;
  const bool clamp = full_clamp || scalar_clamp;
  const auto valid_vector4_operand = [&](const char *name, const float4 default_value) {
    const auto literal = node.vector4_inputs.find(name);
    const auto link = node.links.find(name);
    if (literal == node.vector4_inputs.end() && link == node.links.end()) {
      return ctx.finite(default_value);
    }
    return (literal != node.vector4_inputs.end()) != (link != node.links.end()) &&
           (literal != node.vector4_inputs.end() ? ctx.finite(literal->second) :
                                                   ctx.valid_link(link->second, Type::Vector4));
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
  const float4 zero = zero_float4();
  const float4 one = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  /* Hoisted checked reads; each deref sits behind the same short-circuit
   * guards as the original raw reads. */
  const float4 *low_v4 = ValidateContext::find(node.vector4_inputs, "low");
  const float4 *high_v4 = ValidateContext::find(node.vector4_inputs, "high");
  const float *low_s = ValidateContext::find(node.inputs, "low");
  const float *high_s = ValidateContext::find(node.inputs, "high");
  const float4 *mod_divisor_v4 = ValidateContext::find(node.vector4_inputs, "in2");
  const float *mod_divisor_s = ValidateContext::find(node.inputs, "in2");
  const bool valid_full_clamp =
      full_clamp && valid_vector4_operand("in", zero) && valid_vector4_operand("low", zero) &&
      valid_vector4_operand("high", one) &&
      node.vector4_inputs.size() + node.inputs.size() + node.links.size() <= 3 &&
      (!node.vector4_inputs.contains("low") || !node.vector4_inputs.contains("high") ||
       (low_v4->x <= high_v4->x && low_v4->y <= high_v4->y && low_v4->z <= high_v4->z &&
        low_v4->w <= high_v4->w));
  const bool valid_scalar_clamp =
      scalar_clamp && valid_vector4_operand("in", zero) && valid_float_operand("low", 0.0f) &&
      valid_float_operand("high", 1.0f) &&
      node.vector4_inputs.size() + node.inputs.size() + node.links.size() <= 3 &&
      (!node.inputs.contains("low") || !node.inputs.contains("high") || *low_s <= *high_s);
  const bool valid_math =
      !clamp && !atan2_math && !invert_math && !safepower_math &&
      valid_vector4_operand("in1", zero) &&
      (scalar_second ? valid_float_operand("in2",
                                           (node.nodedef == add_vector4fa_id ||
                                            node.nodedef == subtract_vector4fa_id) ?
                                               0.0f :
                                               1.0f) :
                       valid_vector4_operand("in2",
                                             (node.nodedef == add_vector4_id ||
                                              node.nodedef == subtract_vector4_id) ?
                                                 zero :
                                                 one)) &&
      node.vector4_inputs.size() + node.inputs.size() + node.links.size() <= 2;
  const bool valid_atan2_math = !clamp && atan2_math && valid_vector4_operand("iny", one) &&
                                valid_vector4_operand("inx", zero) &&
                                node.vector4_inputs.size() + node.links.size() == 2 &&
                                node.inputs.empty();
  const bool valid_invert_math = !clamp && invert_math && valid_vector4_operand("in", zero) &&
                                 (scalar_amount ? valid_float_operand("amount", 1.0f) :
                                                  valid_vector4_operand("amount", one)) &&
                                 node.vector4_inputs.size() + node.inputs.size() +
                                         node.links.size() ==
                                     2;
  const bool valid_safepower_math =
      !clamp && safepower_math && valid_vector4_operand("in1", zero) &&
      (scalar_second ? valid_float_operand("in2", 1.0f) : valid_vector4_operand("in2", one)) &&
      node.vector4_inputs.size() + node.inputs.size() + node.links.size() == 2;
  const Type *out = ValidateContext::find(node.outputs, "out");
  if ((!valid_math && !valid_full_clamp && !valid_scalar_clamp && !valid_atan2_math &&
       !valid_invert_math && !valid_safepower_math) ||
      std::any_of(node.vector4_inputs.begin(),
                  node.vector4_inputs.end(),
                  [&](const auto &input) {
                    return clamp ? input.first != "in" && input.first != "low" &&
                                       input.first != "high" :
                           atan2_math  ? input.first != "iny" && input.first != "inx" :
                           invert_math ? input.first != "in" &&
                                             (scalar_amount || input.first != "amount") :
                                         input.first != "in1" &&
                                             (scalar_second || input.first != "in2");
                  }) ||
      std::any_of(node.inputs.begin(),
                  node.inputs.end(),
                  [&](const auto &input) {
                    return scalar_clamp ? input.first != "low" && input.first != "high" :
                           (scalar_second && !atan2_math) ? input.first != "in2" :
                           (invert_math && scalar_amount) ? input.first != "amount" :
                                                            true;
                  }) ||
      std::any_of(node.links.begin(),
                  node.links.end(),
                  [&](const auto &input) {
                    return clamp ? input.first != "in" && input.first != "low" &&
                                       input.first != "high" :
                           atan2_math  ? input.first != "iny" && input.first != "inx" :
                           invert_math ? input.first != "in" && input.first != "amount" :
                                         input.first != "in1" && input.first != "in2";
                  }) ||
      ((node.nodedef == modulo_vector4_id) && node.vector4_inputs.contains("in2") &&
       (mod_divisor_v4->x == 0.0f || mod_divisor_v4->y == 0.0f || mod_divisor_v4->z == 0.0f ||
        mod_divisor_v4->w == 0.0f)) ||
      ((node.nodedef == modulo_vector4fa_id) && node.inputs.contains("in2") &&
       *mod_divisor_s == 0.0f) ||
      node.outputs.size() != 1 || node.outputs.find("out") == node.outputs.end() ||
      out == nullptr || *out != Type::Vector4 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool lower_create_math_vector4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (NodeMathType unary_type; vector4_unary_math_type(node.nodedef, &unary_type)) {
    SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
    input->name = node.name + ".input";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
      math->set_math_type(unary_type);
      if (node.nodedef == ln_vector4_id) {
        math->set_value2(M_E);
      }
      if (const auto value = node.vector4_inputs.find("in"); value != node.vector4_inputs.end()) {
        math->set_value1(vector4_channel_value(value->second, channel));
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered_nodes.emplace(input->name, input);
    lowered = combine;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  const bool clamp = node.nodedef == clamp_vector4_id || node.nodedef == clamp_vector4fa_id;
  const bool atan2_math = vector4_atan2_type(node.nodedef, nullptr);
  bool scalar_amount = false;
  const bool invert_math = vector4_invert_type(node.nodedef, &scalar_amount);
  const bool safepower_math = is_safepower_vector4(node.nodedef);
  const bool scalar_second = vector4_math_uses_scalar_second(node.nodedef) ||
                             safepower_vector4_uses_scalar_second(node.nodedef) ||
                             node.nodedef == clamp_vector4fa_id;
  auto vector3_from_vector4 = [](const float4 value) {
    return make_float3(value.x, value.y, value.z);
  };
  if (clamp) {
    const bool scalar_bounds = node.nodedef == clamp_vector4fa_id;
    const float *low_s = ctx.find(node.inputs, "low");
    const float *high_s = ctx.find(node.inputs, "high");
    const float4 *low_v4 = ctx.find(node.vector4_inputs, "low");
    const float4 *high_v4 = ctx.find(node.vector4_inputs, "high");
    const float4 low = scalar_bounds ? make_float4(low_s != nullptr ? *low_s : 0.0f) :
                                       (low_v4 != nullptr ? *low_v4 : zero_float4());
    const float4 high = scalar_bounds ?
                            make_float4(high_s != nullptr ? *high_s : 1.0f) :
                            (high_v4 != nullptr ? *high_v4 : make_float4(1.0f, 1.0f, 1.0f, 1.0f));
    VectorMathNode *minimum = graph->create_node<VectorMathNode>();
    minimum->name = node.name + ".minimum";
    minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
    minimum->set_vector2(vector3_from_vector4(high));
    if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
      minimum->set_vector1(vector3_from_vector4(input->second));
    }
    VectorMathNode *maximum = graph->create_node<VectorMathNode>();
    maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
    maximum->set_vector2(vector3_from_vector4(low));
    MathNode *w_minimum = graph->create_node<MathNode>();
    w_minimum->name = node.name + ".W.minimum";
    w_minimum->set_math_type(NODE_MATH_MINIMUM);
    if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
      w_minimum->set_value1(input->second.w);
    }
    w_minimum->set_value2(high.w);
    MathNode *w_maximum = graph->create_node<MathNode>();
    w_maximum->name = node.name + ".W";
    w_maximum->set_math_type(NODE_MATH_MAXIMUM);
    w_maximum->set_value2(low.w);
    if (scalar_bounds) {
      for (const char *bound : {"low", "high"}) {
        if (node.links.contains(bound)) {
          CombineXYZNode *broadcast = graph->create_node<CombineXYZNode>();
          broadcast->name = node.name + "." + bound + ".broadcast";
          lowered_nodes.emplace(broadcast->name, broadcast);
        }
      }
    }
    lowered_nodes.emplace(minimum->name, minimum);
    lowered_nodes.emplace(w_minimum->name, w_minimum);
    lowered_nodes.emplace(w_maximum->name, w_maximum);
    lowered = maximum;
  }
  else if (atan2_math) {
    SeparateXYZNode *separate_y = graph->create_node<SeparateXYZNode>();
    separate_y->name = node.name + ".iny.separate";
    SeparateXYZNode *separate_x = graph->create_node<SeparateXYZNode>();
    separate_x->name = node.name + ".inx.separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(separate_y->name, separate_y);
    lowered_nodes.emplace(separate_x->name, separate_x);
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
      math->set_math_type(NODE_MATH_ARCTAN2);
      if (const auto input = node.vector4_inputs.find("iny"); input != node.vector4_inputs.end())
      {
        math->set_value1(vector4_channel_value(input->second, channel));
      }
      if (const auto input = node.vector4_inputs.find("inx"); input != node.vector4_inputs.end())
      {
        math->set_value2(vector4_channel_value(input->second, channel));
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (invert_math) {
    SeparateXYZNode *separate_input = graph->create_node<SeparateXYZNode>();
    separate_input->name = node.name + ".input";
    SeparateXYZNode *separate_amount = scalar_amount ? nullptr :
                                                       graph->create_node<SeparateXYZNode>();
    if (separate_amount) {
      separate_amount->name = node.name + ".amount";
      lowered_nodes.emplace(separate_amount->name, separate_amount);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(separate_input->name, separate_input);
    const float *amount_s = ctx.find(node.inputs, "amount");
    const float4 *amount_v4 = ctx.find(node.vector4_inputs, "amount");
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
      math->set_math_type(NODE_MATH_SUBTRACT);
      const float amount = scalar_amount ?
                               (amount_s != nullptr ? *amount_s : 1.0f) :
                               (amount_v4 != nullptr ?
                                    vector4_channel_value(*amount_v4, channel) :
                                    1.0f);
      math->set_value1(amount);
      if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
        math->set_value2(vector4_channel_value(input->second, channel));
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (safepower_math) {
    SeparateXYZNode *separate_input = graph->create_node<SeparateXYZNode>();
    separate_input->name = node.name + ".input";
    SeparateXYZNode *separate_exponent = scalar_second ? nullptr :
                                                         graph->create_node<SeparateXYZNode>();
    if (separate_exponent) {
      separate_exponent->name = node.name + ".exponent";
      lowered_nodes.emplace(separate_exponent->name, separate_exponent);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(separate_input->name, separate_input);
    const float *exponent_s = ctx.find(node.inputs, "in2");
    const float4 *exponent_v4 = ctx.find(node.vector4_inputs, "in2");
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      const string output_suffix = channel[0] == 'W' ? ".W" : "." + string(channel);
      MathNode *absolute = graph->create_node<MathNode>();
      absolute->name = node.name + output_suffix + ".absolute";
      absolute->set_math_type(NODE_MATH_ABSOLUTE);
      MathNode *power = graph->create_node<MathNode>();
      power->name = node.name + output_suffix + ".power";
      power->set_math_type(NODE_MATH_POWER);
      const float exponent = scalar_second ?
                                 (exponent_s != nullptr ? *exponent_s : 1.0f) :
                                 (exponent_v4 != nullptr ?
                                      vector4_channel_value(*exponent_v4, channel) :
                                      1.0f);
      power->set_value2(exponent);
      MathNode *sign = graph->create_node<MathNode>();
      sign->name = node.name + output_suffix + ".sign";
      sign->set_math_type(NODE_MATH_SIGN);
      MathNode *result = graph->create_node<MathNode>();
      result->name = node.name + output_suffix;
      result->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end())
      {
        const float value = vector4_channel_value(input->second, channel);
        absolute->set_value1(value);
        sign->set_value1(value);
      }
      lowered_nodes.emplace(absolute->name, absolute);
      lowered_nodes.emplace(power->name, power);
      lowered_nodes.emplace(sign->name, sign);
      lowered_nodes.emplace(result->name, result);
    }
    lowered = combine;
  }
  else if (node.nodedef == modulo_vector4_id || node.nodedef == modulo_vector4fa_id) {
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + ".first";
    SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
    if (second) {
      second->name = node.name + ".second";
      lowered_nodes.emplace(second->name, second);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(first->name, first);
    const float *second_s = ctx.find(node.inputs, "in2");
    const float4 *second_v4 = ctx.find(node.vector4_inputs, "in2");
    const float4 second_value = scalar_second ?
                                    make_float4(second_s != nullptr ? *second_s : 1.0f) :
                                    (second_v4 != nullptr ?
                                         *second_v4 :
                                         make_float4(1.0f, 1.0f, 1.0f, 1.0f));
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
      math->set_math_type(NODE_MATH_FLOORED_MODULO);
      if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end())
      {
        math->set_value1(vector4_channel_value(input->second, channel));
      }
      math->set_value2(vector4_channel_value(second_value, channel));
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else {
    NodeVectorMathType vector_type;
    NodeMathType w_type;
    vector4_math_type(node.nodedef, &vector_type, &w_type);
    VectorMathNode *math = graph->create_node<VectorMathNode>();
    math->set_math_type(vector_type);
    if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end()) {
      math->set_vector1(vector3_from_vector4(input->second));
    }
    const float *second_s = ctx.find(node.inputs, "in2");
    const float4 *second_v4 = ctx.find(node.vector4_inputs, "in2");
    const float4 second = scalar_second ?
                              make_float4(second_s != nullptr ?
                                              *second_s :
                                              ((node.nodedef == add_vector4fa_id ||
                                                node.nodedef == subtract_vector4fa_id) ?
                                                   0.0f :
                                                   1.0f)) :
                              (second_v4 != nullptr ?
                                   *second_v4 :
                                   ((node.nodedef == add_vector4_id ||
                                     node.nodedef == subtract_vector4_id) ?
                                        zero_float4() :
                                        make_float4(1.0f, 1.0f, 1.0f, 1.0f)));
    math->set_vector2(vector3_from_vector4(second));
    MathNode *w = graph->create_node<MathNode>();
    w->name = node.name + ".W";
    w->set_math_type(w_type);
    if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end()) {
      w->set_value1(input->second.w);
    }
    w->set_value2(second.w);
    lowered_nodes.emplace(w->name, w);
    lowered = math;
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_math_vector4(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  if (vector4_unary_math_type(node.nodedef, nullptr)) {
    ShaderNode *input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr) {
      return false;
    }
    ShaderOutput *linked_w = nullptr;
    if (const auto source = node.links.find("in"); source != node.links.end()) {
      graph->connect(ctx.resolve_output(source->second), input->input("Vector"));
      linked_w = ctx.resolve_vector4_w(source->second);
    }
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      ShaderNode *math = ctx.require_lowered(
          node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)), node);
      if (math == nullptr) {
        return false;
      }
      if (channel[0] == 'W') {
        if (linked_w) {
          graph->connect(linked_w, math->input("Value1"));
        }
        continue;
      }
      if (node.links.find("in") != node.links.end()) {
        graph->connect(input->output(channel), math->input("Value1"));
      }
      graph->connect(math->output("Value"), combine->input(channel));
    }
    return true;
  }

  const bool clamp = node.nodedef == clamp_vector4_id || node.nodedef == clamp_vector4fa_id;
  const bool atan2_math = vector4_atan2_type(node.nodedef, nullptr);
  bool scalar_amount = false;
  const bool invert_math = vector4_invert_type(node.nodedef, &scalar_amount);
  const bool safepower_math = is_safepower_vector4(node.nodedef);
  const bool scalar_second = vector4_math_uses_scalar_second(node.nodedef) ||
                             safepower_vector4_uses_scalar_second(node.nodedef);
  if (clamp) {
    const bool scalar_clamp = node.nodedef == clamp_vector4fa_id;
    ShaderNode *minimum = ctx.require_lowered(node.name + ".minimum", node);
    ShaderNode *maximum = ctx.require_lowered(node.name, node);
    ShaderNode *w_minimum = ctx.require_lowered(node.name + ".W.minimum", node);
    ShaderNode *w_maximum = ctx.require_lowered(node.name + ".W", node);
    if (minimum == nullptr || maximum == nullptr || w_minimum == nullptr ||
        w_maximum == nullptr) {
      return false;
    }
    if (const auto low = node.links.find("low"); low != node.links.end()) {
      if (scalar_clamp) {
        ShaderOutput *value = ctx.resolve_output(low->second);
        ShaderNode *broadcast = ctx.require_lowered(node.name + ".low.broadcast", node);
        if (broadcast == nullptr) {
          return false;
        }
        graph->connect(value, broadcast->input("X"));
        graph->connect(value, broadcast->input("Y"));
        graph->connect(value, broadcast->input("Z"));
        graph->connect(broadcast->output("Vector"), maximum->input("Vector2"));
        graph->connect(value, w_maximum->input("Value2"));
      }
      else {
        graph->connect(ctx.resolve_output(low->second), maximum->input("Vector2"));
        graph->connect(ctx.resolve_vector4_w(low->second), w_maximum->input("Value2"));
      }
    }
    if (const auto high = node.links.find("high"); high != node.links.end()) {
      if (scalar_clamp) {
        ShaderOutput *value = ctx.resolve_output(high->second);
        ShaderNode *broadcast = ctx.require_lowered(node.name + ".high.broadcast", node);
        if (broadcast == nullptr) {
          return false;
        }
        graph->connect(value, broadcast->input("X"));
        graph->connect(value, broadcast->input("Y"));
        graph->connect(value, broadcast->input("Z"));
        graph->connect(broadcast->output("Vector"), minimum->input("Vector2"));
        graph->connect(value, w_minimum->input("Value2"));
      }
      else {
        graph->connect(ctx.resolve_output(high->second), minimum->input("Vector2"));
        graph->connect(ctx.resolve_vector4_w(high->second), w_minimum->input("Value2"));
      }
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), minimum->input("Vector1"));
      graph->connect(ctx.resolve_vector4_w(input->second), w_minimum->input("Value1"));
    }
    graph->connect(minimum->output("Vector"), maximum->input("Vector1"));
    graph->connect(w_minimum->output("Value"), w_maximum->input("Value1"));
    return true;
  }
  if (atan2_math) {
    ShaderNode *separate_y = ctx.require_lowered(node.name + ".iny.separate", node);
    ShaderNode *separate_x = ctx.require_lowered(node.name + ".inx.separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate_y == nullptr || separate_x == nullptr || combine == nullptr) {
      return false;
    }
    ShaderOutput *linked_y_w = nullptr;
    ShaderOutput *linked_x_w = nullptr;
    if (const auto input = node.links.find("iny"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate_y->input("Vector"));
      linked_y_w = ctx.resolve_vector4_w(input->second);
    }
    if (const auto input = node.links.find("inx"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate_x->input("Vector"));
      linked_x_w = ctx.resolve_vector4_w(input->second);
    }
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      ShaderNode *math = ctx.require_lowered(
          node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)), node);
      if (math == nullptr) {
        return false;
      }
      if (channel[0] == 'W') {
        if (linked_y_w) {
          graph->connect(linked_y_w, math->input("Value1"));
        }
        if (linked_x_w) {
          graph->connect(linked_x_w, math->input("Value2"));
        }
      }
      else {
        if (node.links.contains("iny")) {
          graph->connect(separate_y->output(channel), math->input("Value1"));
        }
        if (node.links.contains("inx")) {
          graph->connect(separate_x->output(channel), math->input("Value2"));
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  if (invert_math) {
    ShaderNode *separate_input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    ShaderNode *separate_amount = scalar_amount ? nullptr :
                                                  ctx.require_lowered(node.name + ".amount",
                                                                      node);
    if (separate_input == nullptr || combine == nullptr ||
        (!scalar_amount && separate_amount == nullptr))
    {
      return false;
    }
    ShaderOutput *linked_w = nullptr;
    ShaderOutput *linked_amount_w = nullptr;
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate_input->input("Vector"));
      linked_w = ctx.resolve_vector4_w(input->second);
    }
    if (const auto amount = node.links.find("amount"); amount != node.links.end()) {
      if (scalar_amount) {
        ShaderOutput *value = ctx.resolve_output(amount->second);
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          ShaderNode *math = ctx.require_lowered(
              node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)), node);
          if (math == nullptr) {
            return false;
          }
          graph->connect(value, math->input("Value1"));
        }
      }
      else {
        graph->connect(ctx.resolve_output(amount->second), separate_amount->input("Vector"));
        linked_amount_w = ctx.resolve_vector4_w(amount->second);
      }
    }
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      ShaderNode *math = ctx.require_lowered(
          node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)), node);
      if (math == nullptr) {
        return false;
      }
      if (channel[0] == 'W') {
        if (linked_amount_w) {
          graph->connect(linked_amount_w, math->input("Value1"));
        }
        if (linked_w) {
          graph->connect(linked_w, math->input("Value2"));
        }
      }
      else {
        if (separate_amount && node.links.contains("amount")) {
          graph->connect(separate_amount->output(channel), math->input("Value1"));
        }
        if (node.links.contains("in")) {
          graph->connect(separate_input->output(channel), math->input("Value2"));
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  if (safepower_math) {
    ShaderNode *separate_input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    ShaderNode *separate_exponent = scalar_second ? nullptr :
                                                    ctx.require_lowered(node.name + ".exponent",
                                                                        node);
    if (separate_input == nullptr || combine == nullptr ||
        (!scalar_second && separate_exponent == nullptr))
    {
      return false;
    }
    ShaderOutput *linked_w = nullptr;
    ShaderOutput *linked_exponent_w = nullptr;
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate_input->input("Vector"));
      linked_w = ctx.resolve_vector4_w(input->second);
    }
    if (const auto exponent = node.links.find("in2"); exponent != node.links.end()) {
      if (scalar_second) {
        ShaderOutput *value = ctx.resolve_output(exponent->second);
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          ShaderNode *power = ctx.require_lowered(
              node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)) + ".power", node);
          if (power == nullptr) {
            return false;
          }
          graph->connect(value, power->input("Value2"));
        }
      }
      else {
        graph->connect(ctx.resolve_output(exponent->second), separate_exponent->input("Vector"));
        linked_exponent_w = ctx.resolve_vector4_w(exponent->second);
      }
    }
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      const string output_suffix = channel[0] == 'W' ? ".W" : "." + string(channel);
      ShaderNode *absolute = ctx.require_lowered(node.name + output_suffix + ".absolute", node);
      ShaderNode *power = ctx.require_lowered(node.name + output_suffix + ".power", node);
      ShaderNode *sign = ctx.require_lowered(node.name + output_suffix + ".sign", node);
      ShaderNode *result = ctx.require_lowered(node.name + output_suffix, node);
      if (absolute == nullptr || power == nullptr || sign == nullptr || result == nullptr) {
        return false;
      }
      if (channel[0] == 'W') {
        if (linked_w) {
          graph->connect(linked_w, absolute->input("Value1"));
          graph->connect(linked_w, sign->input("Value1"));
        }
        if (linked_exponent_w) {
          graph->connect(linked_exponent_w, power->input("Value2"));
        }
      }
      else {
        if (node.links.contains("in1")) {
          graph->connect(separate_input->output(channel), absolute->input("Value1"));
          graph->connect(separate_input->output(channel), sign->input("Value1"));
        }
        if (separate_exponent && node.links.contains("in2")) {
          graph->connect(separate_exponent->output(channel), power->input("Value2"));
        }
        graph->connect(result->output("Value"), combine->input(channel));
      }
      graph->connect(absolute->output("Value"), power->input("Value1"));
      graph->connect(power->output("Value"), result->input("Value1"));
      graph->connect(sign->output("Value"), result->input("Value2"));
    }
    return true;
  }
  if (node.nodedef == modulo_vector4_id || node.nodedef == modulo_vector4fa_id) {
    ShaderNode *first = ctx.require_lowered(node.name + ".first", node);
    ShaderNode *second = scalar_second ? nullptr :
                                         ctx.require_lowered(node.name + ".second", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (first == nullptr || combine == nullptr || (!scalar_second && second == nullptr)) {
      return false;
    }
    ShaderOutput *first_w = nullptr;
    ShaderOutput *second_w = nullptr;
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), first->input("Vector"));
      first_w = ctx.resolve_vector4_w(input->second);
    }
    if (const auto input = node.links.find("in2"); input != node.links.end()) {
      if (scalar_second) {
        ShaderOutput *value = ctx.resolve_output(input->second);
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          ShaderNode *math = ctx.require_lowered(
              node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)), node);
          if (math == nullptr) {
            return false;
          }
          graph->connect(value, math->input("Value2"));
        }
      }
      else {
        graph->connect(ctx.resolve_output(input->second), second->input("Vector"));
        second_w = ctx.resolve_vector4_w(input->second);
      }
    }
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      ShaderNode *math = ctx.require_lowered(
          node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)), node);
      if (math == nullptr) {
        return false;
      }
      if (channel[0] == 'W') {
        if (first_w) {
          graph->connect(first_w, math->input("Value1"));
        }
        if (second_w) {
          graph->connect(second_w, math->input("Value2"));
        }
      }
      else {
        if (node.links.contains("in1")) {
          graph->connect(first->output(channel), math->input("Value1"));
        }
        if (second && node.links.contains("in2")) {
          graph->connect(second->output(channel), math->input("Value2"));
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  /* The fused binary vector4 math. */
  ShaderNode *math = ctx.require_lowered(node.name, node);
  ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
  if (math == nullptr || w == nullptr) {
    return false;
  }
  if (const auto input = node.links.find("in1"); input != node.links.end()) {
    graph->connect(ctx.resolve_output(input->second), math->input("Vector1"));
    graph->connect(ctx.resolve_vector4_w(input->second), w->input("Value1"));
  }
  if (const auto input = node.links.find("in2"); input != node.links.end()) {
    if (scalar_second) {
      ShaderOutput *value = ctx.resolve_output(input->second);
      graph->connect(value, math->input("Vector2"));
      graph->connect(value, w->input("Value2"));
    }
    else {
      graph->connect(ctx.resolve_output(input->second), math->input("Vector2"));
      graph->connect(ctx.resolve_vector4_w(input->second), w->input("Value2"));
    }
  }
  return true;
}

ShaderOutput *resolve_math_vector4_output(const Link &link,
                                          const Node &source,
                                          const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  /* The Vector4 membership of graph.cpp's output resolution, restricted to
   * this family's producers. */
  if (link.type == Type::Vector4) {
    return lowered->output("Vector");
  }
  (void)source;
  return nullptr;
}

/* F5 sidecar hook: every vector4 math/clamp producer keeps its W in the
 * `<name>.W` companion MathNode (the chain's membership term resolved it as
 * `.W -> "Value"`). */
ShaderOutput *lowered_math_vector4_w(const Link &link,
                                     const Node & /*source*/,
                                     const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_math_vector4_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_math_vector4,
                           lower_create_math_vector4,
                           lower_connect_math_vector4,
                           resolve_math_vector4_output};
  /* Every id in this file owns its W sidecar. */
  handlers.lowered_vector4_w = lowered_math_vector4_w;
  for (const char *id :
       {fract_vector4_id,     absval_vector4_id,    floor_vector4_id,   ceil_vector4_id,
        round_vector4_id,     sign_vector4_id,      sin_vector4_id,     cos_vector4_id,
        tan_vector4_id,       asin_vector4_id,      acos_vector4_id,    sqrt_vector4_id,
        ln_vector4_id,        exp_vector4_id,       add_vector4_id,     add_vector4fa_id,
        subtract_vector4_id,  subtract_vector4fa_id, multiply_vector4_id,
        multiply_vector4fa_id, divide_vector4_id,   divide_vector4fa_id, min_vector4_id,
        min_vector4fa_id,     max_vector4_id,       max_vector4fa_id,   modulo_vector4_id,
        modulo_vector4fa_id,  power_vector4_id,     power_vector4fa_id, atan2_vector4_id,
        invert_vector4_id,    invert_vector4fa_id,  safepower_vector4_id,
        safepower_vector4fa_id, clamp_vector4_id,   clamp_vector4fa_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after the id group: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_vector4_w = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
