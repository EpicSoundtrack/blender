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

/* MaterialX vector2/vector3 math: the fused vector-math branches (one Cycles
 * VectorMathNode -- these carry the lowering for the vec2/vec3
 * norm/metric/cross/reflect/refract members whose readers registered with
 * the vector family in read_vector.cpp), the per-channel binary component
 * math, domain math, atan2, invert, safepower, and clamp. */
constexpr const char *invert_vector2_id = "ND_invert_vector2";
constexpr const char *invert_vector2_fa_id = "ND_invert_vector2FA";
constexpr const char *invert_vector3_id = "ND_invert_vector3";
constexpr const char *invert_vector3_fa_id = "ND_invert_vector3FA";
constexpr const char *safepower_vector2_id = "ND_safepower_vector2";
constexpr const char *safepower_vector2_fa_id = "ND_safepower_vector2FA";
constexpr const char *safepower_vector3_id = "ND_safepower_vector3";
constexpr const char *safepower_vector3_fa_id = "ND_safepower_vector3FA";
constexpr const char *clamp_vector2_id = "ND_clamp_vector2";
constexpr const char *clamp_vector2fa_id = "ND_clamp_vector2FA";
constexpr const char *clamp_vector3_id = "ND_clamp_vector3";
constexpr const char *clamp_vector3fa_id = "ND_clamp_vector3FA";

/* MOVED whole with the family (graph.cpp's remaining callers all moved; the
 * reader keeps its own copies in read_vector.cpp and usdshade_reader.cpp). */
bool vector_math_type(const string &nodedef, NodeVectorMathType *math_type)
{
  NodeVectorMathType result;
  if (nodedef == "ND_add_vector3" || nodedef == "ND_add_vector3FA")
    result = NODE_VECTOR_MATH_ADD;
  else if (nodedef == "ND_subtract_vector3" || nodedef == "ND_subtract_vector3FA")
    result = NODE_VECTOR_MATH_SUBTRACT;
  else if (nodedef == "ND_multiply_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_MULTIPLY;
  else if (nodedef == "ND_divide_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_DIVIDE;
  else if (nodedef == "ND_crossproduct_vector3")
    result = NODE_VECTOR_MATH_CROSS_PRODUCT;
  else if (nodedef == "ND_reflect_vector3")
    result = NODE_VECTOR_MATH_REFLECT;
  else if (nodedef == "ND_refract_vector3")
    result = NODE_VECTOR_MATH_REFRACT;
  else if (nodedef == "ND_dotproduct_vector3")
    result = NODE_VECTOR_MATH_DOT_PRODUCT;
  else if (nodedef == "ND_distance_vector3")
    result = NODE_VECTOR_MATH_DISTANCE;
  else if (nodedef == "ND_magnitude_vector3")
    result = NODE_VECTOR_MATH_LENGTH;
  else if (nodedef == "ND_normalize_vector3")
    result = NODE_VECTOR_MATH_NORMALIZE;
  else if (nodedef == "ND_absval_vector3")
    result = NODE_VECTOR_MATH_ABSOLUTE;
  else if (nodedef == "ND_floor_vector3")
    result = NODE_VECTOR_MATH_FLOOR;
  else if (nodedef == "ND_ceil_vector3")
    result = NODE_VECTOR_MATH_CEIL;
  else if (nodedef == "ND_fract_vector3")
    result = NODE_VECTOR_MATH_FRACTION;
  else if (nodedef == "ND_sin_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_SINE;
  else if (nodedef == "ND_cos_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_COSINE;
  else if (nodedef == "ND_tan_vector3")
    result = NODE_VECTOR_MATH_TANGENT;
  else if (nodedef == "ND_min_vector3")
    result = NODE_VECTOR_MATH_MINIMUM;
  else if (nodedef == "ND_max_vector3")
    result = NODE_VECTOR_MATH_MAXIMUM;
  else if (nodedef == "ND_sign_vector3")
    result = NODE_VECTOR_MATH_SIGN;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool vector2_math_type(const string &nodedef, NodeVectorMathType *math_type)
{
  if (nodedef == "ND_add_vector2" || nodedef == "ND_add_vector2FA")
    *math_type = NODE_VECTOR_MATH_ADD;
  else if (nodedef == "ND_subtract_vector2" || nodedef == "ND_subtract_vector2FA")
    *math_type = NODE_VECTOR_MATH_SUBTRACT;
  else if (nodedef == "ND_multiply_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_MULTIPLY;
  else if (nodedef == "ND_min_vector2")
    *math_type = NODE_VECTOR_MATH_MINIMUM;
  else if (nodedef == "ND_max_vector2")
    *math_type = NODE_VECTOR_MATH_MAXIMUM;
  else if (nodedef == "ND_divide_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_DIVIDE;
  else if (nodedef == "ND_magnitude_vector2")
    *math_type = NODE_VECTOR_MATH_LENGTH;
  else if (nodedef == "ND_dotproduct_vector2")
    *math_type = NODE_VECTOR_MATH_DOT_PRODUCT;
  else if (nodedef == "ND_distance_vector2")
    *math_type = NODE_VECTOR_MATH_DISTANCE;
  else if (nodedef == "ND_normalize_vector2")
    *math_type = NODE_VECTOR_MATH_NORMALIZE;
  else if (nodedef == "ND_absval_vector2")
    *math_type = NODE_VECTOR_MATH_ABSOLUTE;
  else if (nodedef == "ND_floor_vector2")
    *math_type = NODE_VECTOR_MATH_FLOOR;
  else if (nodedef == "ND_ceil_vector2")
    *math_type = NODE_VECTOR_MATH_CEIL;
  else if (nodedef == "ND_fract_vector2")
    *math_type = NODE_VECTOR_MATH_FRACTION;
  else if (nodedef == "ND_sin_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_SINE;
  else if (nodedef == "ND_cos_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_COSINE;
  else if (nodedef == "ND_tan_vector2")
    *math_type = NODE_VECTOR_MATH_TANGENT;
  else if (nodedef == "ND_sign_vector2")
    *math_type = NODE_VECTOR_MATH_SIGN;
  else
    return false;
  return true;
}

bool vector2_domain_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_acos_vector2")
    result = NODE_MATH_ARCCOSINE;
  else if (nodedef == "ND_asin_vector2")
    result = NODE_MATH_ARCSINE;
  else if (nodedef == "ND_exp_vector2")
    result = NODE_MATH_EXPONENT;
  else if (nodedef == "ND_ln_vector2")
    result = NODE_MATH_LOGARITHM;
  else if (nodedef == "ND_sqrt_vector2")
    result = NODE_MATH_MATERIALX_SQRT;
  else if (nodedef == "ND_round_vector2")
    result = NODE_MATH_ROUND;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool vector3_domain_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_acos_vector3")
    result = NODE_MATH_ARCCOSINE;
  else if (nodedef == "ND_asin_vector3")
    result = NODE_MATH_ARCSINE;
  else if (nodedef == "ND_exp_vector3")
    result = NODE_MATH_EXPONENT;
  else if (nodedef == "ND_ln_vector3")
    result = NODE_MATH_LOGARITHM;
  else if (nodedef == "ND_sqrt_vector3")
    result = NODE_MATH_MATERIALX_SQRT;
  else if (nodedef == "ND_round_vector3")
    result = NODE_MATH_ROUND;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool vector2_binary_component_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_modulo_vector2" || nodedef == "ND_modulo_vector2FA") {
    result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == "ND_power_vector2" || nodedef == "ND_power_vector2FA") {
    result = NODE_MATH_POWER;
  }
  else if (nodedef == "ND_min_vector2FA") {
    result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == "ND_max_vector2FA") {
    result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == "ND_divide_vector2FA") {
    result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == "ND_multiply_vector2FA") {
    result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else {
    return false;
  }
  if (math_type)
    *math_type = result;
  return true;
}

bool vector3_binary_component_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_modulo_vector3" || nodedef == "ND_modulo_vector3FA") {
    result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == "ND_power_vector3" || nodedef == "ND_power_vector3FA") {
    result = NODE_MATH_POWER;
  }
  else if (nodedef == "ND_min_vector3FA") {
    result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == "ND_max_vector3FA") {
    result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == "ND_divide_vector3FA") {
    result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == "ND_multiply_vector3FA") {
    result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else {
    return false;
  }
  if (math_type)
    *math_type = result;
  return true;
}

bool vector2_binary_component_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_modulo_vector2FA" || nodedef == "ND_power_vector2FA" ||
         nodedef == "ND_min_vector2FA" || nodedef == "ND_max_vector2FA" ||
         nodedef == "ND_divide_vector2FA" || nodedef == "ND_multiply_vector2FA";
}

bool is_safepower_vector2(const string &nodedef)
{
  return nodedef == safepower_vector2_id || nodedef == safepower_vector2_fa_id;
}

bool safepower_vector2_uses_scalar_second(const string &nodedef)
{
  return nodedef == safepower_vector2_fa_id;
}

bool vector3_binary_component_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_modulo_vector3FA" || nodedef == "ND_power_vector3FA" ||
         nodedef == "ND_min_vector3FA" || nodedef == "ND_max_vector3FA" ||
         nodedef == "ND_divide_vector3FA" || nodedef == "ND_multiply_vector3FA";
}

bool is_safepower_vector3(const string &nodedef)
{
  return nodedef == safepower_vector3_id || nodedef == safepower_vector3_fa_id;
}

bool safepower_vector3_uses_scalar_second(const string &nodedef)
{
  return nodedef == safepower_vector3_fa_id;
}

bool vector2_atan2_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef != "ND_atan2_vector2")
    return false;
  if (math_type)
    *math_type = NODE_MATH_ARCTAN2;
  return true;
}

bool vector3_atan2_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef != "ND_atan2_vector3")
    return false;
  if (math_type)
    *math_type = NODE_MATH_ARCTAN2;
  return true;
}

bool vector2_invert_type(const string &nodedef, bool *scalar_amount)
{
  if (nodedef == invert_vector2_id) {
    if (scalar_amount)
      *scalar_amount = false;
    return true;
  }
  if (nodedef == invert_vector2_fa_id) {
    if (scalar_amount)
      *scalar_amount = true;
    return true;
  }
  return false;
}

bool vector3_invert_type(const string &nodedef, bool *scalar_amount)
{
  if (nodedef == invert_vector3_id) {
    if (scalar_amount)
      *scalar_amount = false;
    return true;
  }
  if (nodedef == invert_vector3_fa_id) {
    if (scalar_amount)
      *scalar_amount = true;
    return true;
  }
  return false;
}

bool vector2_math_is_unary(const string &nodedef)
{
  return nodedef == "ND_magnitude_vector2" || nodedef == "ND_normalize_vector2" ||
         nodedef == "ND_absval_vector2" || nodedef == "ND_floor_vector2" ||
         nodedef == "ND_ceil_vector2" || nodedef == "ND_fract_vector2" ||
         nodedef == "ND_sin_vector2" || nodedef == "ND_cos_vector2" ||
         nodedef == "ND_tan_vector2" || nodedef == "ND_sign_vector2";
}

bool vector2_math_returns_float(const string &nodedef)
{
  return nodedef == "ND_magnitude_vector2" || nodedef == "ND_dotproduct_vector2" ||
         nodedef == "ND_distance_vector2";
}

bool vector2_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_multiply_vector2FA" || nodedef == "ND_add_vector2FA" ||
         nodedef == "ND_subtract_vector2FA";
}

bool vector2_math_uses_scalar_broadcast_second(const string &nodedef)
{
  return nodedef == "ND_add_vector2FA" || nodedef == "ND_subtract_vector2FA";
}

bool vector_math_returns_float(const string &nodedef)
{
  return nodedef == "ND_dotproduct_vector3" || nodedef == "ND_distance_vector3" ||
         nodedef == "ND_magnitude_vector3";
}

bool vector_math_is_unary(const string &nodedef)
{
  return nodedef == "ND_magnitude_vector3" || nodedef == "ND_normalize_vector3" ||
         nodedef == "ND_absval_vector3" || nodedef == "ND_floor_vector3" ||
         nodedef == "ND_ceil_vector3" || nodedef == "ND_fract_vector3" ||
         nodedef == "ND_sin_vector3" || nodedef == "ND_cos_vector3" ||
         nodedef == "ND_tan_vector3" || nodedef == "ND_sign_vector3";
}

bool vector_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_multiply_vector3FA" || nodedef == "ND_add_vector3FA" ||
         nodedef == "ND_subtract_vector3FA";
}

bool vector_math_uses_scalar_broadcast_second(const string &nodedef)
{
  return nodedef == "ND_add_vector3FA" || nodedef == "ND_subtract_vector3FA";
}

bool validate_math_vector(const Node &node, const ValidateContext &ctx)
{
  if (node.nodedef == clamp_vector2_id || node.nodedef == clamp_vector2fa_id ||
      node.nodedef == clamp_vector3_id || node.nodedef == clamp_vector3fa_id)
  {
    const bool vector2 = node.nodedef == clamp_vector2_id || node.nodedef == clamp_vector2fa_id;
    const bool scalar_bounds = node.nodedef == clamp_vector2fa_id ||
                               node.nodedef == clamp_vector3fa_id;
    const Type vector_type = vector2 ? Type::Vector2 : Type::Vector3;
    const auto finite2 = [](const float2 &v) { return std::isfinite(v.x) && std::isfinite(v.y); };
    const auto finite3 = [](const float3 &v) {
      return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    for (const char *name : {"in", "low", "high"}) {
      const bool scalar = scalar_bounds && string(name) != "in";
      const bool literal = scalar ? node.inputs.contains(name) :
                                    (vector2 ? node.vector2_inputs.contains(name) :
                                               node.vector3_inputs.contains(name));
      const bool linked = node.links.contains(name);
      const float *scalar_value = ValidateContext::find(node.inputs, name);
      const float2 *vector2_value = ValidateContext::find(node.vector2_inputs, name);
      const float3 *vector3_value = ValidateContext::find(node.vector3_inputs, name);
      const Link *link_value = ValidateContext::find(node.links, name);
      const bool finite_literal = !literal ||
                                  (scalar ? std::isfinite(*scalar_value) :
                                            (vector2 ? finite2(*vector2_value) :
                                                       finite3(*vector3_value)));
      const bool valid_link = !linked ||
                              (scalar ? ctx.valid_finite_float_link(*link_value) :
                                        ctx.valid_link(*link_value, vector_type));
      if (literal == linked || !finite_literal || !valid_link)
        return false;
    }
    const size_t vector_count = node.vector2_inputs.size() + node.vector3_inputs.size();
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (node.inputs.size() + vector_count + node.links.size() != 3 || node.outputs.size() != 1 ||
        !node.outputs.contains("out") || out == nullptr || *out != vector_type ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || (vector2 && !node.vector3_inputs.empty()) ||
        (!vector2 && !node.vector2_inputs.empty()))
      return false;
    if (!node.links.contains("low") && !node.links.contains("high")) {
      if (scalar_bounds) {
        const float *lo = ValidateContext::find(node.inputs, "low");
        const float *hi = ValidateContext::find(node.inputs, "high");
        if (*lo > *hi)
          return false;
      }
      else if (vector2) {
        const float2 *lo = ValidateContext::find(node.vector2_inputs, "low");
        const float2 *hi = ValidateContext::find(node.vector2_inputs, "high");
        if (lo->x > hi->x || lo->y > hi->y)
          return false;
      }
      else {
        const float3 *lo = ValidateContext::find(node.vector3_inputs, "low");
        const float3 *hi = ValidateContext::find(node.vector3_inputs, "high");
        if (lo->x > hi->x || lo->y > hi->y || lo->z > hi->z)
          return false;
      }
    }
    return true;
  }
  if (NodeMathType unused; vector2_binary_component_math_type(node.nodedef, &unused) ||
                           is_safepower_vector2(node.nodedef))
  {
    const bool scalar_second = vector2_binary_component_math_uses_scalar_second(node.nodedef) ||
                               safepower_vector2_uses_scalar_second(node.nodedef);
    const bool first_value = node.vector2_inputs.find("in1") != node.vector2_inputs.end();
    const bool first_link = node.links.find("in1") != node.links.end();
    const bool second_value = scalar_second ?
                                  node.inputs.find("in2") != node.inputs.end() :
                                  node.vector2_inputs.find("in2") != node.vector2_inputs.end();
    const bool second_link = node.links.find("in2") != node.links.end();
    const auto finite_vector2 = [&](const char *name) {
      const auto value = node.vector2_inputs.find(name);
      return value == node.vector2_inputs.end() ||
             (std::isfinite(value->second.x) && std::isfinite(value->second.y));
    };
    const float *second_scalar = ValidateContext::find(node.inputs, "in2");
    const Link *first_link_value = ValidateContext::find(node.links, "in1");
    const Link *second_link_value = ValidateContext::find(node.links, "in2");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (first_value == first_link || second_value == second_link || !finite_vector2("in1") ||
        (!scalar_second && !finite_vector2("in2")) ||
        (scalar_second && second_value && !std::isfinite(*second_scalar)) ||
        (first_link && !ctx.valid_link(*first_link_value, Type::Vector2)) ||
        (second_link && !ctx.valid_link(*second_link_value,
                                        scalar_second ? Type::Float : Type::Vector2)) ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
        node.links.size() + node.vector2_inputs.size() + node.inputs.size() != 2 ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (NodeMathType unused; vector3_binary_component_math_type(node.nodedef, &unused) ||
                           is_safepower_vector3(node.nodedef))
  {
    const bool scalar_second = vector3_binary_component_math_uses_scalar_second(node.nodedef) ||
                               safepower_vector3_uses_scalar_second(node.nodedef);
    const bool first_value = node.vector3_inputs.find("in1") != node.vector3_inputs.end();
    const bool first_link = node.links.find("in1") != node.links.end();
    const bool second_value = scalar_second ?
                                  node.inputs.find("in2") != node.inputs.end() :
                                  node.vector3_inputs.find("in2") != node.vector3_inputs.end();
    const bool second_link = node.links.find("in2") != node.links.end();
    const auto finite_vector3 = [&](const char *name) {
      const auto value = node.vector3_inputs.find(name);
      return value == node.vector3_inputs.end() ||
             (std::isfinite(value->second.x) && std::isfinite(value->second.y) &&
              std::isfinite(value->second.z));
    };
    const float *second_scalar = ValidateContext::find(node.inputs, "in2");
    const Link *first_link_value = ValidateContext::find(node.links, "in1");
    const Link *second_link_value = ValidateContext::find(node.links, "in2");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (first_value == first_link || second_value == second_link || !finite_vector3("in1") ||
        (!scalar_second && !finite_vector3("in2")) ||
        (scalar_second && second_value && !std::isfinite(*second_scalar)) ||
        (first_link && !ctx.valid_link(*first_link_value, Type::Vector3)) ||
        (second_link && !ctx.valid_link(*second_link_value,
                                        scalar_second ? Type::Float : Type::Vector3)) ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector3 ||
        node.links.size() + node.vector3_inputs.size() + node.inputs.size() != 2 ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (bool scalar_amount; vector2_invert_type(node.nodedef, &scalar_amount)) {
    const bool input_value = node.vector2_inputs.find("in") != node.vector2_inputs.end();
    const bool input_link = node.links.find("in") != node.links.end();
    const bool amount_value = scalar_amount ? node.inputs.find("amount") != node.inputs.end() :
                                              node.vector2_inputs.find("amount") !=
                                                  node.vector2_inputs.end();
    const bool amount_link = node.links.find("amount") != node.links.end();
    const Link *in_link_value = ValidateContext::find(node.links, "in");
    const Link *amount_link_value = ValidateContext::find(node.links, "amount");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (input_value == input_link || amount_value == amount_link ||
        (input_link && !ctx.valid_link(*in_link_value, Type::Vector2)) ||
        (amount_link && !ctx.valid_link(*amount_link_value,
                                        scalar_amount ? Type::Float : Type::Vector2)) ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
        node.links.size() + node.vector2_inputs.size() + node.inputs.size() != 2 ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (bool scalar_amount; vector3_invert_type(node.nodedef, &scalar_amount)) {
    const bool input_value = node.vector3_inputs.find("in") != node.vector3_inputs.end();
    const bool input_link = node.links.find("in") != node.links.end();
    const bool amount_value = scalar_amount ? node.inputs.find("amount") != node.inputs.end() :
                                              node.vector3_inputs.find("amount") !=
                                                  node.vector3_inputs.end();
    const bool amount_link = node.links.find("amount") != node.links.end();
    const Link *in_link_value = ValidateContext::find(node.links, "in");
    const Link *amount_link_value = ValidateContext::find(node.links, "amount");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (input_value == input_link || amount_value == amount_link ||
        (input_link && !ctx.valid_link(*in_link_value, Type::Vector3)) ||
        (amount_link && !ctx.valid_link(*amount_link_value,
                                        scalar_amount ? Type::Float : Type::Vector3)) ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector3 ||
        node.links.size() + node.vector3_inputs.size() + node.inputs.size() != 2 ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (NodeMathType unused; vector2_domain_math_type(node.nodedef, &unused)) {
    const bool has_value = node.vector2_inputs.find("in") != node.vector2_inputs.end();
    const bool has_link = node.links.find("in") != node.links.end();
    const Link *in_link_value = ValidateContext::find(node.links, "in");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (has_value == has_link || (has_link && !ctx.valid_link(*in_link_value, Type::Vector2)) ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
        node.links.size() + node.vector2_inputs.size() != 1 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (NodeMathType unused; vector3_domain_math_type(node.nodedef, &unused)) {
    const bool has_value = node.vector3_inputs.find("in") != node.vector3_inputs.end();
    const bool has_link = node.links.find("in") != node.links.end();
    const Link *in_link_value = ValidateContext::find(node.links, "in");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (has_value == has_link || (has_link && !ctx.valid_link(*in_link_value, Type::Vector3)) ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector3 ||
        node.links.size() + node.vector3_inputs.size() != 1 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (NodeMathType unused; vector2_atan2_type(node.nodedef, &unused)) {
    for (const char *name : {"iny", "inx"}) {
      const bool has_value = node.vector2_inputs.find(name) != node.vector2_inputs.end();
      const bool has_link = node.links.find(name) != node.links.end();
      const Link *link_value = ValidateContext::find(node.links, name);
      if (has_value == has_link || (has_link && !ctx.valid_link(*link_value, Type::Vector2)))
        return false;
    }
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
        node.links.size() + node.vector2_inputs.size() != 2 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (NodeMathType unused; vector3_atan2_type(node.nodedef, &unused)) {
    for (const char *name : {"iny", "inx"}) {
      const bool has_value = node.vector3_inputs.find(name) != node.vector3_inputs.end();
      const bool has_link = node.links.find(name) != node.links.end();
      const Link *link_value = ValidateContext::find(node.links, name);
      if (has_value == has_link || (has_link && !ctx.valid_link(*link_value, Type::Vector3)))
        return false;
    }
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (node.outputs.size() != 1 || out == nullptr || *out != Type::Vector3 ||
        node.links.size() + node.vector3_inputs.size() != 2 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  NodeVectorMathType vector2_type;
  if (vector2_math_type(node.nodedef, &vector2_type)) {
    const bool unary = vector2_math_is_unary(node.nodedef);
    const bool scalar_second = vector2_math_uses_scalar_second(node.nodedef);
    const char *first_name = unary ? "in" : "in1";
    for (const char *input_name : {first_name, unary ? nullptr : "in2"}) {
      if (input_name == nullptr) {
        continue;
      }
      const bool has_value = scalar_second && string(input_name) == "in2" ?
                                 node.inputs.find(input_name) != node.inputs.end() :
                                 node.vector2_inputs.find(input_name) !=
                                     node.vector2_inputs.end();
      const bool has_link = node.links.find(input_name) != node.links.end();
      const Link *link_value = ValidateContext::find(node.links, input_name);
      if (has_value == has_link ||
          (has_link &&
           !ctx.valid_link(*link_value,
                           scalar_second && string(input_name) == "in2" ? Type::Float :
                                                                          Type::Vector2)))
        return false;
    }
    const size_t input_count = unary ? 1 : 2;
    const Type output_type = vector2_math_returns_float(node.nodedef) ? Type::Float :
                                                                        Type::Vector2;
    const Type *out = ValidateContext::find(node.outputs, "out");
    const float2 *divisor = ValidateContext::find(node.vector2_inputs, "in2");
    if (node.outputs.size() != 1 || out == nullptr || *out != output_type ||
        node.links.size() + node.vector2_inputs.size() + node.inputs.size() != input_count ||
        (!scalar_second && !node.inputs.empty()) || (scalar_second && node.inputs.size() > 1) ||
        (node.nodedef == "ND_divide_vector2" && divisor != nullptr &&
         (!std::isfinite(divisor->x) || !std::isfinite(divisor->y))) ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  /* vector_math_type (the fused vector3 branch). */
  NodeVectorMathType vector_type;
  vector_math_type(node.nodedef, &vector_type);
  if (node.nodedef == "ND_refract_vector3") {
    const auto valid_vector = [&](const char *name) {
      const bool has_link = node.links.find(name) != node.links.end();
      const bool has_value = node.vector3_inputs.find(name) != node.vector3_inputs.end();
      const Link *link_value = ValidateContext::find(node.links, name);
      return has_link != has_value &&
             (!has_link || ctx.valid_link(*link_value, Type::Vector3));
    };
    const bool has_scale_link = node.links.find("scale") != node.links.end();
    const auto scale = node.inputs.find("scale");
    const bool has_scale_value = scale != node.inputs.end();
    const Link *scale_link_value = ValidateContext::find(node.links, "scale");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (!valid_vector("in1") || !valid_vector("in2") || has_scale_link == has_scale_value ||
        (has_scale_link && !ctx.valid_link(*scale_link_value, Type::Float)) ||
        (has_scale_value && !std::isfinite(scale->second)) ||
        node.links.size() != size_t(node.links.contains("in1")) +
                                 size_t(node.links.contains("in2")) + size_t(has_scale_link) ||
        node.vector3_inputs.size() != size_t(node.vector3_inputs.contains("in1")) +
                                          size_t(node.vector3_inputs.contains("in2")) ||
        node.inputs.size() != size_t(has_scale_value) || node.outputs.size() != 1 ||
        out == nullptr || *out != Type::Vector3 || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  const bool unary = vector_math_is_unary(node.nodedef);
  const bool scalar_second = vector_math_uses_scalar_second(node.nodedef);
  const char *first = unary ? "in" : "in1";
  const Type output_type = vector_math_returns_float(node.nodedef) ? Type::Float : Type::Vector3;
  const bool has_first_link = node.links.find(first) != node.links.end();
  const bool has_first_value = node.vector3_inputs.find(first) != node.vector3_inputs.end();
  const bool needs_second = !unary;
  const bool has_second_link = node.links.find("in2") != node.links.end();
  const bool has_second_value = scalar_second ? node.inputs.find("in2") != node.inputs.end() :
                                                node.vector3_inputs.find("in2") !=
                                                    node.vector3_inputs.end();
  const Link *first_link_value = ValidateContext::find(node.links, first);
  const Link *second_link_value = ValidateContext::find(node.links, "in2");
  const Type *out = ValidateContext::find(node.outputs, "out");
  const float3 *divisor = ValidateContext::find(node.vector3_inputs, "in2");
  if (node.outputs.size() != 1 || out == nullptr || *out != output_type ||
      has_first_link == has_first_value ||
      (needs_second && has_second_link == has_second_value) ||
      (!needs_second && (has_second_link || has_second_value)) ||
      (has_first_link && !ctx.valid_link(*first_link_value, Type::Vector3)) ||
      (has_second_link && !ctx.valid_link(*second_link_value,
                                          scalar_second ? Type::Float : Type::Vector3)) ||
      node.links.size() != size_t(has_first_link) + size_t(has_second_link) ||
      node.vector3_inputs.size() !=
          size_t(has_first_value) + size_t(!scalar_second && has_second_value) ||
      node.inputs.size() != size_t(scalar_second && has_second_value) ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      (node.nodedef == "ND_divide_vector3" && has_second_value && divisor != nullptr &&
       (!std::isfinite(divisor->x) || !std::isfinite(divisor->y) ||
        !std::isfinite(divisor->z))) ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
    return false;
  return true;
}

bool lower_create_math_vector(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  bool preserve_lowered_name = false;
  NodeVectorMathType vector_type;
  if (node.nodedef == clamp_vector2_id) {
    VectorMathNode *maximum = graph->create_node<VectorMathNode>();
    maximum->name = node.name + ".maximum";
    maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
    if (const auto low = node.vector2_inputs.find("low"); low != node.vector2_inputs.end()) {
      maximum->set_vector2(make_float3(low->second.x, low->second.y, 0.0f));
    }
    if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
      maximum->set_vector1(make_float3(input->second.x, input->second.y, 0.0f));
    }
    VectorMathNode *minimum = graph->create_node<VectorMathNode>();
    minimum->name = node.name + ".minimum";
    minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
    if (const auto high = node.vector2_inputs.find("high"); high != node.vector2_inputs.end()) {
      minimum->set_vector2(make_float3(high->second.x, high->second.y, 0.0f));
    }
    lowered_nodes.emplace(maximum->name, maximum);
    lowered = minimum;
  }
  else if (node.nodedef == clamp_vector2fa_id) {
    VectorMathNode *maximum = graph->create_node<VectorMathNode>();
    maximum->name = node.name + ".maximum";
    maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
    if (const auto low = node.inputs.find("low"); low != node.inputs.end()) {
      maximum->set_vector2(make_float3(low->second));
    }
    if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
      maximum->set_vector1(make_float3(input->second.x, input->second.y, 0.0f));
    }
    VectorMathNode *minimum = graph->create_node<VectorMathNode>();
    minimum->name = node.name + ".minimum";
    minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
    if (const auto high = node.inputs.find("high"); high != node.inputs.end()) {
      minimum->set_vector2(make_float3(high->second));
    }
    lowered_nodes.emplace(maximum->name, maximum);
    lowered = minimum;
  }
  else if (node.nodedef == clamp_vector3_id || node.nodedef == clamp_vector3fa_id) {
    const bool scalar_bounds = node.nodedef == clamp_vector3fa_id;
    VectorMathNode *maximum = graph->create_node<VectorMathNode>();
    maximum->name = node.name + ".maximum";
    maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
    if (scalar_bounds) {
      if (const auto low = node.inputs.find("low"); low != node.inputs.end()) {
        maximum->set_vector2(make_float3(low->second));
      }
    }
    else if (const auto low = node.vector3_inputs.find("low"); low != node.vector3_inputs.end()) {
      maximum->set_vector2(low->second);
    }
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      maximum->set_vector1(input->second);
    }
    VectorMathNode *minimum = graph->create_node<VectorMathNode>();
    minimum->name = node.name + ".minimum";
    minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
    if (scalar_bounds) {
      if (const auto high = node.inputs.find("high"); high != node.inputs.end()) {
        minimum->set_vector2(make_float3(high->second));
      }
    }
    else if (const auto high = node.vector3_inputs.find("high");
             high != node.vector3_inputs.end())
    {
      minimum->set_vector2(high->second);
    }
    lowered_nodes.emplace(maximum->name, maximum);
    lowered = minimum;
  }
  else if (is_safepower_vector2(node.nodedef)) {
    const bool scalar_second = safepower_vector2_uses_scalar_second(node.nodedef);
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + ".first";
    SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
    if (second)
      second->name = node.name + ".second";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_z(0.0f);
    lowered_nodes.emplace(first->name, first);
    if (second)
      lowered_nodes.emplace(second->name, second);
    for (const char *channel : {"X", "Y"}) {
      for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                         std::pair{"sign", NODE_MATH_SIGN},
                                         std::pair{"power", NODE_MATH_POWER},
                                         std::pair{"multiply", NODE_MATH_MULTIPLY}})
      {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + channel + "." + suffix;
        math->set_math_type(type);
        lowered_nodes.emplace(math->name, math);
      }
      const auto component = [channel](const float2 &value) {
        return channel[0] == 'X' ? value.x : value.y;
      };
      ShaderNode *abs_stage = ctx.require_lowered(node.name + "." + channel + ".abs", node);
      ShaderNode *sign_stage = ctx.require_lowered(node.name + "." + channel + ".sign", node);
      ShaderNode *power_stage = ctx.require_lowered(node.name + "." + channel + ".power", node);
      if (abs_stage == nullptr || sign_stage == nullptr || power_stage == nullptr) {
        return false;
      }
      if (const auto input = node.vector2_inputs.find("in1"); input != node.vector2_inputs.end())
      {
        static_cast<MathNode *>(abs_stage)->set_value1(component(input->second));
        static_cast<MathNode *>(sign_stage)->set_value1(component(input->second));
      }
      if (scalar_second) {
        if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
          static_cast<MathNode *>(power_stage)->set_value2(input->second);
        }
      }
      else if (const auto input = node.vector2_inputs.find("in2");
               input != node.vector2_inputs.end())
      {
        static_cast<MathNode *>(power_stage)->set_value2(component(input->second));
      }
    }
    lowered = combine;
  }
  else if (NodeMathType math_type; vector2_binary_component_math_type(node.nodedef, &math_type)) {
    const bool scalar_second = vector2_binary_component_math_uses_scalar_second(node.nodedef);
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + ".first";
    SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
    if (second)
      second->name = node.name + ".second";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_z(0.0f);
    lowered_nodes.emplace(first->name, first);
    if (second)
      lowered_nodes.emplace(second->name, second);
    for (const char *channel : {"X", "Y"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      if (const auto input = node.vector2_inputs.find("in1"); input != node.vector2_inputs.end())
      {
        math->set_value1(channel[0] == 'X' ? input->second.x : input->second.y);
      }
      if (scalar_second) {
        if (const auto input = node.inputs.find("in2"); input != node.inputs.end())
          math->set_value2(input->second);
      }
      else if (const auto input = node.vector2_inputs.find("in2");
               input != node.vector2_inputs.end())
      {
        math->set_value2(channel[0] == 'X' ? input->second.x : input->second.y);
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (is_safepower_vector3(node.nodedef)) {
    const bool scalar_second = safepower_vector3_uses_scalar_second(node.nodedef);
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + ".first";
    SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
    if (second)
      second->name = node.name + ".second";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(first->name, first);
    if (second)
      lowered_nodes.emplace(second->name, second);
    for (const char *channel : {"X", "Y", "Z"}) {
      for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                         std::pair{"sign", NODE_MATH_SIGN},
                                         std::pair{"power", NODE_MATH_POWER},
                                         std::pair{"multiply", NODE_MATH_MULTIPLY}})
      {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + channel + "." + suffix;
        math->set_math_type(type);
        lowered_nodes.emplace(math->name, math);
      }
      const auto component = [channel](const float3 &value) {
        return channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z;
      };
      ShaderNode *abs_stage = ctx.require_lowered(node.name + "." + channel + ".abs", node);
      ShaderNode *sign_stage = ctx.require_lowered(node.name + "." + channel + ".sign", node);
      ShaderNode *power_stage = ctx.require_lowered(node.name + "." + channel + ".power", node);
      if (abs_stage == nullptr || sign_stage == nullptr || power_stage == nullptr) {
        return false;
      }
      if (const auto input = node.vector3_inputs.find("in1"); input != node.vector3_inputs.end())
      {
        static_cast<MathNode *>(abs_stage)->set_value1(component(input->second));
        static_cast<MathNode *>(sign_stage)->set_value1(component(input->second));
      }
      if (scalar_second) {
        if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
          static_cast<MathNode *>(power_stage)->set_value2(input->second);
        }
      }
      else if (const auto input = node.vector3_inputs.find("in2");
               input != node.vector3_inputs.end())
      {
        static_cast<MathNode *>(power_stage)->set_value2(component(input->second));
      }
    }
    lowered = combine;
  }
  else if (NodeMathType math_type; vector3_binary_component_math_type(node.nodedef, &math_type)) {
    const bool scalar_second = vector3_binary_component_math_uses_scalar_second(node.nodedef);
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + ".first";
    SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
    if (second)
      second->name = node.name + ".second";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(first->name, first);
    if (second)
      lowered_nodes.emplace(second->name, second);
    for (const char *channel : {"X", "Y", "Z"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      const auto component = [channel](const float3 &value) {
        return channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z;
      };
      if (const auto input = node.vector3_inputs.find("in1"); input != node.vector3_inputs.end())
        math->set_value1(component(input->second));
      if (scalar_second) {
        if (const auto input = node.inputs.find("in2"); input != node.inputs.end())
          math->set_value2(input->second);
      }
      else if (const auto input = node.vector3_inputs.find("in2");
               input != node.vector3_inputs.end())
        math->set_value2(component(input->second));
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (bool scalar_amount; vector2_invert_type(node.nodedef, &scalar_amount)) {
    SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
    input->name = node.name + ".in.separate";
    SeparateXYZNode *amount = scalar_amount ? nullptr : graph->create_node<SeparateXYZNode>();
    if (amount)
      amount->name = node.name + ".amount.separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_z(0.0f);
    lowered_nodes.emplace(input->name, input);
    if (amount)
      lowered_nodes.emplace(amount->name, amount);
    for (const char *channel : {"X", "Y"}) {
      MathNode *subtract = graph->create_node<MathNode>();
      subtract->name = node.name + "." + channel;
      subtract->set_math_type(NODE_MATH_SUBTRACT);
      if (scalar_amount) {
        if (const auto value = node.inputs.find("amount"); value != node.inputs.end())
          subtract->set_value1(value->second);
      }
      else if (const auto value = node.vector2_inputs.find("amount");
               value != node.vector2_inputs.end())
      {
        subtract->set_value1(channel[0] == 'X' ? value->second.x : value->second.y);
      }
      if (const auto value = node.vector2_inputs.find("in"); value != node.vector2_inputs.end()) {
        subtract->set_value2(channel[0] == 'X' ? value->second.x : value->second.y);
      }
      lowered_nodes.emplace(subtract->name, subtract);
    }
    lowered = combine;
  }
  else if (bool scalar_amount; vector3_invert_type(node.nodedef, &scalar_amount)) {
    SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
    input->name = node.name + ".in.separate";
    SeparateXYZNode *amount = scalar_amount ? nullptr : graph->create_node<SeparateXYZNode>();
    if (amount)
      amount->name = node.name + ".amount.separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(input->name, input);
    if (amount)
      lowered_nodes.emplace(amount->name, amount);
    for (const char *channel : {"X", "Y", "Z"}) {
      MathNode *subtract = graph->create_node<MathNode>();
      subtract->name = node.name + "." + channel;
      subtract->set_math_type(NODE_MATH_SUBTRACT);
      if (scalar_amount) {
        if (const auto value = node.inputs.find("amount"); value != node.inputs.end())
          subtract->set_value1(value->second);
      }
      else if (const auto value = node.vector3_inputs.find("amount");
               value != node.vector3_inputs.end())
      {
        subtract->set_value1(channel[0] == 'X' ? value->second.x :
                             channel[0] == 'Y' ? value->second.y :
                                                 value->second.z);
      }
      if (const auto value = node.vector3_inputs.find("in"); value != node.vector3_inputs.end()) {
        subtract->set_value2(channel[0] == 'X' ? value->second.x :
                             channel[0] == 'Y' ? value->second.y :
                                                 value->second.z);
      }
      lowered_nodes.emplace(subtract->name, subtract);
    }
    lowered = combine;
  }
  else if (NodeMathType math_type; vector2_domain_math_type(node.nodedef, &math_type)) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_z(0.0f);
    lowered_nodes.emplace(separate->name, separate);
    for (const char *channel : {"X", "Y"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      if (node.nodedef == "ND_ln_vector2")
        math->set_value2(M_E);
      if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
        math->set_value1(channel[0] == 'X' ? input->second.x : input->second.y);
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (NodeMathType math_type; vector3_domain_math_type(node.nodedef, &math_type)) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(separate->name, separate);
    for (const char *channel : {"X", "Y", "Z"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      if (node.nodedef == "ND_ln_vector3")
        math->set_value2(M_E);
      if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
        const float3 value = input->second;
        math->set_value1(channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z);
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (NodeMathType math_type; vector2_atan2_type(node.nodedef, &math_type)) {
    SeparateXYZNode *separate_y = graph->create_node<SeparateXYZNode>();
    separate_y->name = node.name + ".iny.separate";
    SeparateXYZNode *separate_x = graph->create_node<SeparateXYZNode>();
    separate_x->name = node.name + ".inx.separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_z(0.0f);
    lowered_nodes.emplace(separate_y->name, separate_y);
    lowered_nodes.emplace(separate_x->name, separate_x);
    for (const char *channel : {"X", "Y"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      if (const auto iny = node.vector2_inputs.find("iny"); iny != node.vector2_inputs.end()) {
        math->set_value1(channel[0] == 'X' ? iny->second.x : iny->second.y);
      }
      if (const auto inx = node.vector2_inputs.find("inx"); inx != node.vector2_inputs.end()) {
        math->set_value2(channel[0] == 'X' ? inx->second.x : inx->second.y);
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (NodeMathType math_type; vector3_atan2_type(node.nodedef, &math_type)) {
    SeparateXYZNode *separate_y = graph->create_node<SeparateXYZNode>();
    separate_y->name = node.name + ".iny.separate";
    SeparateXYZNode *separate_x = graph->create_node<SeparateXYZNode>();
    separate_x->name = node.name + ".inx.separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(separate_y->name, separate_y);
    lowered_nodes.emplace(separate_x->name, separate_x);
    for (const char *channel : {"X", "Y", "Z"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      if (const auto iny = node.vector3_inputs.find("iny"); iny != node.vector3_inputs.end()) {
        const float3 value = iny->second;
        math->set_value1(channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z);
      }
      if (const auto inx = node.vector3_inputs.find("inx"); inx != node.vector3_inputs.end()) {
        const float3 value = inx->second;
        math->set_value2(channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z);
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (vector_math_type(node.nodedef, &vector_type)) {
    VectorMathNode *math = graph->create_node<VectorMathNode>();
    math->set_math_type(vector_type);
    if (const auto input = node.vector3_inputs.find(
            vector_math_is_unary(node.nodedef) ? "in" : "in1");
        input != node.vector3_inputs.end())
    {
      math->set_vector1(input->second);
    }
    if (const auto input = node.vector3_inputs.find("in2"); input != node.vector3_inputs.end()) {
      math->set_vector2(input->second);
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      if (vector_math_uses_scalar_broadcast_second(node.nodedef)) {
        math->set_vector2(make_float3(input->second, input->second, input->second));
      }
      else {
        math->set_scale(input->second);
      }
    }
    if (node.nodedef == "ND_refract_vector3") {
      if (const auto scale = node.inputs.find("scale"); scale != node.inputs.end()) {
        math->set_scale(scale->second);
      }
    }
    if (vector_math_uses_scalar_broadcast_second(node.nodedef) &&
        node.links.find("in2") != node.links.end())
    {
      CombineXYZNode *broadcast = graph->create_node<CombineXYZNode>();
      broadcast->name = node.name + ".broadcast";
      lowered_nodes.emplace(broadcast->name, broadcast);
    }
    lowered = math;
  }
  else {
    /* vector2_math_type. */
    vector2_math_type(node.nodedef, &vector_type);
    VectorMathNode *math = graph->create_node<VectorMathNode>();
    math->set_math_type(vector_type);
    const char *first_name = vector2_math_is_unary(node.nodedef) ? "in" : "in1";
    if (node.nodedef == "ND_normalize_vector2") {
      /* Pre-scale by max(|x|, |y|) (floored at FLT_MIN) so x*x + y*y in the
       * Cycles normalize cannot overflow to inf or flush to zero. Zero input
       * stays zero and finite nonzero directions are unchanged. */
      SeparateXYZNode *source = graph->create_node<SeparateXYZNode>();
      source->name = node.name + ".normalize.source";
      if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
        source->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
      }
      auto make_math = [&](const string &suffix, NodeMathType type) {
        MathNode *item = graph->create_node<MathNode>();
        item->name = node.name + ".normalize." + suffix;
        item->set_math_type(type);
        lowered_nodes.emplace(item->name, item);
        return item;
      };
      MathNode *abs_x = make_math("abs_x", NODE_MATH_ABSOLUTE);
      MathNode *abs_y = make_math("abs_y", NODE_MATH_ABSOLUTE);
      MathNode *maximum = make_math("maximum", NODE_MATH_MAXIMUM);
      MathNode *normal_floor = make_math("normal_floor", NODE_MATH_MAXIMUM);
      normal_floor->set_value2(1.17549435e-38f);
      MathNode *divide_x = make_math("divide_x", NODE_MATH_DIVIDE);
      MathNode *divide_y = make_math("divide_y", NODE_MATH_DIVIDE);
      CombineXYZNode *scaled = graph->create_node<CombineXYZNode>();
      scaled->name = node.name + ".normalize.scaled";
      scaled->set_z(0.0f);
      lowered_nodes.emplace(source->name, source);
      lowered_nodes.emplace(scaled->name, scaled);
      graph->connect(source->output("X"), abs_x->input("Value1"));
      graph->connect(source->output("Y"), abs_y->input("Value1"));
      graph->connect(abs_x->output("Value"), maximum->input("Value1"));
      graph->connect(abs_y->output("Value"), maximum->input("Value2"));
      graph->connect(maximum->output("Value"), normal_floor->input("Value1"));
      graph->connect(source->output("X"), divide_x->input("Value1"));
      graph->connect(source->output("Y"), divide_y->input("Value1"));
      graph->connect(normal_floor->output("Value"), divide_x->input("Value2"));
      graph->connect(normal_floor->output("Value"), divide_y->input("Value2"));
      graph->connect(divide_x->output("Value"), scaled->input("X"));
      graph->connect(divide_y->output("Value"), scaled->input("Y"));
      graph->connect(scaled->output("Vector"), math->input("Vector1"));
    }
    else if (const auto input = node.vector2_inputs.find(first_name);
             input != node.vector2_inputs.end())
    {
      math->set_vector1(make_float3(input->second.x, input->second.y, 0.0f));
    }
    if (const auto input = node.vector2_inputs.find("in2"); input != node.vector2_inputs.end()) {
      math->set_vector2(make_float3(input->second.x, input->second.y, 0.0f));
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      if (vector2_math_uses_scalar_broadcast_second(node.nodedef)) {
        math->set_vector2(make_float3(input->second, input->second, 0.0f));
      }
      else {
        math->set_scale(input->second);
      }
    }
    if (vector2_math_uses_scalar_broadcast_second(node.nodedef) &&
        node.links.find("in2") != node.links.end())
    {
      CombineXYZNode *broadcast = graph->create_node<CombineXYZNode>();
      broadcast->name = node.name + ".broadcast";
      broadcast->set_z(0.0f);
      lowered_nodes.emplace(broadcast->name, broadcast);
    }
    if (vector2_math_returns_float(node.nodedef)) {
      lowered = math;
    }
    else {
      math->name = node.name;
      SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
      separate->name = node.name + ".vector2.separate";
      CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
      combine->name = node.name + ".vector2";
      combine->set_z(0.0f);
      lowered_nodes.emplace(node.name + ".vector2.math", math);
      lowered_nodes.emplace(separate->name, separate);
      lowered = combine;
      preserve_lowered_name = true;
    }
  }
  /* The creation chain's shared finish for the arms above. */
  if (!preserve_lowered_name) {
    lowered->name = node.name;
  }
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_math_vector(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  NodeVectorMathType vector_type;
  if (vector_math_type(node.nodedef, &vector_type)) {
    ShaderNode *math = ctx.require_lowered(node.name, node);
    if (math == nullptr) {
      return false;
    }
    const char *first = vector_math_is_unary(node.nodedef) ? "in" : "in1";
    if (const auto input = node.links.find(first); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), math->input("Vector1"));
    }
    if (const auto input = node.links.find("in2"); input != node.links.end()) {
      ShaderOutput *output = ctx.resolve_output(input->second);
      if (vector_math_uses_scalar_broadcast_second(node.nodedef)) {
        ShaderNode *broadcast = ctx.require_lowered(node.name + ".broadcast", node);
        if (broadcast == nullptr) {
          return false;
        }
        graph->connect(output, broadcast->input("X"));
        graph->connect(output, broadcast->input("Y"));
        graph->connect(output, broadcast->input("Z"));
        graph->connect(broadcast->output("Vector"), math->input("Vector2"));
      }
      else {
        graph->connect(
            output,
            math->input(vector_math_uses_scalar_second(node.nodedef) ? "Scale" : "Vector2"));
      }
    }
    if (node.nodedef == "ND_refract_vector3") {
      if (const auto input = node.links.find("scale"); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), math->input("Scale"));
      }
    }
    return true;
  }
  if (vector2_math_type(node.nodedef, &vector_type)) {
    const bool returns_float = vector2_math_returns_float(node.nodedef);
    ShaderNode *math = returns_float ?
                           ctx.require_lowered(node.name, node) :
                           ctx.require_lowered(node.name + ".vector2.math", node);
    if (math == nullptr) {
      return false;
    }
    const char *first_name = vector2_math_is_unary(node.nodedef) ? "in" : "in1";
    if (const auto input = node.links.find(first_name); input != node.links.end()) {
      ShaderOutput *output = ctx.resolve_output(input->second);
      if (node.nodedef == "ND_normalize_vector2") {
        ShaderNode *source = ctx.require_lowered(node.name + ".normalize.source", node);
        if (source == nullptr) {
          return false;
        }
        graph->connect(output, source->input("Vector"));
      }
      else {
        graph->connect(output, math->input("Vector1"));
      }
    }
    if (const auto input = node.links.find("in2"); input != node.links.end()) {
      ShaderOutput *output = ctx.resolve_output(input->second);
      if (vector2_math_uses_scalar_broadcast_second(node.nodedef)) {
        ShaderNode *broadcast = ctx.require_lowered(node.name + ".broadcast", node);
        if (broadcast == nullptr) {
          return false;
        }
        graph->connect(output, broadcast->input("X"));
        graph->connect(output, broadcast->input("Y"));
        graph->connect(broadcast->output("Vector"), math->input("Vector2"));
      }
      else {
        graph->connect(
            output,
            math->input(vector2_math_uses_scalar_second(node.nodedef) ? "Scale" : "Vector2"));
      }
    }
    if (!returns_float) {
      ShaderNode *separate = ctx.require_lowered(node.name + ".vector2.separate", node);
      ShaderNode *combine = ctx.require_lowered(node.name, node);
      if (separate == nullptr || combine == nullptr) {
        return false;
      }
      graph->connect(math->output("Vector"), separate->input("Vector"));
      graph->connect(separate->output("X"), combine->input("X"));
      graph->connect(separate->output("Y"), combine->input("Y"));
    }
    return true;
  }
  if (is_safepower_vector2(node.nodedef)) {
    const bool scalar_second = safepower_vector2_uses_scalar_second(node.nodedef);
    ShaderNode *first = ctx.require_lowered(node.name + ".first", node);
    ShaderNode *second = scalar_second ? nullptr :
                                         ctx.require_lowered(node.name + ".second", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (first == nullptr || combine == nullptr || (!scalar_second && second == nullptr)) {
      return false;
    }
    const auto first_link = node.links.find("in1");
    const auto second_link = node.links.find("in2");
    if (first_link != node.links.end()) {
      graph->connect(ctx.resolve_output(first_link->second), first->input("Vector"));
    }
    if (second && second_link != node.links.end()) {
      graph->connect(ctx.resolve_output(second_link->second), second->input("Vector"));
    }
    for (const char *channel : {"X", "Y"}) {
      ShaderNode *absolute = ctx.require_lowered(node.name + "." + channel + ".abs", node);
      ShaderNode *sign = ctx.require_lowered(node.name + "." + channel + ".sign", node);
      ShaderNode *power = ctx.require_lowered(node.name + "." + channel + ".power", node);
      ShaderNode *multiply = ctx.require_lowered(node.name + "." + channel + ".multiply", node);
      if (absolute == nullptr || sign == nullptr || power == nullptr || multiply == nullptr) {
        return false;
      }
      if (first_link != node.links.end()) {
        graph->connect(first->output(channel), absolute->input("Value1"));
        graph->connect(first->output(channel), sign->input("Value1"));
      }
      graph->connect(absolute->output("Value"), power->input("Value1"));
      if (second && second_link != node.links.end()) {
        graph->connect(second->output(channel), power->input("Value2"));
      }
      else if (!second && second_link != node.links.end()) {
        graph->connect(ctx.resolve_output(second_link->second), power->input("Value2"));
      }
      graph->connect(sign->output("Value"), multiply->input("Value1"));
      graph->connect(power->output("Value"), multiply->input("Value2"));
      graph->connect(multiply->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (vector2_binary_component_math_type(node.nodedef, nullptr)) {
    const bool scalar_second = vector2_binary_component_math_uses_scalar_second(node.nodedef);
    ShaderNode *first = ctx.require_lowered(node.name + ".first", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (first == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), first->input("Vector"));
    }
    ShaderNode *second = scalar_second ? nullptr :
                                         ctx.require_lowered(node.name + ".second", node);
    if (!scalar_second && second == nullptr) {
      return false;
    }
    if (second) {
      if (const auto input = node.links.find("in2"); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), second->input("Vector"));
      }
    }
    /* Only wire a Separate output into the math node when that operand was
     * actually a LINK. A connected Cycles input ignores its default value, so
     * connecting unconditionally silently discarded the literal that lower()
     * had just seeded via set_value1/set_value2 -- and `first` has nothing
     * feeding it in the literal case, so it emitted 0.
     *
     * Measured on ND_max_vector2FA: max([2.4, -0.3], 1.1) returned
     * [1.1, 1.1] -- i.e. max(0, 1.1) per component. One sample passed only by
     * coincidence, because its expected answer happened to be uniform, which
     * is why this read as "computes a wrong value" rather than "ignores an
     * operand". */
    const Link *second_link_value = ctx.find(node.links, "in2");
    const bool first_linked = node.links.find("in1") != node.links.end();
    const bool second_linked = second_link_value != nullptr;
    for (const char *channel : {"X", "Y"}) {
      ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
      if (math == nullptr) {
        return false;
      }
      if (first_linked)
        graph->connect(first->output(channel), math->input("Value1"));
      if (second && second_linked)
        graph->connect(second->output(channel), math->input("Value2"));
      else if (!second && second_linked) {
        graph->connect(ctx.resolve_output(*second_link_value), math->input("Value2"));
      }
      graph->connect(math->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (is_safepower_vector3(node.nodedef)) {
    const bool scalar_second = safepower_vector3_uses_scalar_second(node.nodedef);
    ShaderNode *first = ctx.require_lowered(node.name + ".first", node);
    ShaderNode *second = scalar_second ? nullptr :
                                         ctx.require_lowered(node.name + ".second", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (first == nullptr || combine == nullptr || (!scalar_second && second == nullptr)) {
      return false;
    }
    const auto first_link = node.links.find("in1");
    const auto second_link = node.links.find("in2");
    if (first_link != node.links.end()) {
      graph->connect(ctx.resolve_output(first_link->second), first->input("Vector"));
    }
    if (second && second_link != node.links.end()) {
      graph->connect(ctx.resolve_output(second_link->second), second->input("Vector"));
    }
    for (const char *channel : {"X", "Y", "Z"}) {
      ShaderNode *absolute = ctx.require_lowered(node.name + "." + channel + ".abs", node);
      ShaderNode *sign = ctx.require_lowered(node.name + "." + channel + ".sign", node);
      ShaderNode *power = ctx.require_lowered(node.name + "." + channel + ".power", node);
      ShaderNode *multiply = ctx.require_lowered(node.name + "." + channel + ".multiply", node);
      if (absolute == nullptr || sign == nullptr || power == nullptr || multiply == nullptr) {
        return false;
      }
      if (first_link != node.links.end()) {
        graph->connect(first->output(channel), absolute->input("Value1"));
        graph->connect(first->output(channel), sign->input("Value1"));
      }
      graph->connect(absolute->output("Value"), power->input("Value1"));
      if (second && second_link != node.links.end()) {
        graph->connect(second->output(channel), power->input("Value2"));
      }
      else if (!second && second_link != node.links.end()) {
        graph->connect(ctx.resolve_output(second_link->second), power->input("Value2"));
      }
      graph->connect(sign->output("Value"), multiply->input("Value1"));
      graph->connect(power->output("Value"), multiply->input("Value2"));
      graph->connect(multiply->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (vector3_binary_component_math_type(node.nodedef, nullptr)) {
    const bool scalar_second = vector3_binary_component_math_uses_scalar_second(node.nodedef);
    ShaderNode *first = ctx.require_lowered(node.name + ".first", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (first == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), first->input("Vector"));
    }
    ShaderNode *second = scalar_second ? nullptr :
                                         ctx.require_lowered(node.name + ".second", node);
    if (!scalar_second && second == nullptr) {
      return false;
    }
    if (second) {
      if (const auto input = node.links.find("in2"); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), second->input("Vector"));
      }
    }
    /* Same defect as the vector2 family: wire a Separate output into the math
     * node ONLY when that operand was a link. A connected Cycles input ignores
     * its default, so connecting unconditionally discarded the literal lower()
     * seeded with set_value1/set_value2, and nothing feeds `first` in the
     * literal case, so it emitted 0. */
    const Link *second_link_value = ctx.find(node.links, "in2");
    const bool first_linked = node.links.find("in1") != node.links.end();
    const bool second_linked = second_link_value != nullptr;
    for (const char *channel : {"X", "Y", "Z"}) {
      ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
      if (math == nullptr) {
        return false;
      }
      if (first_linked)
        graph->connect(first->output(channel), math->input("Value1"));
      if (second && second_linked)
        graph->connect(second->output(channel), math->input("Value2"));
      else if (!second && second_linked) {
        graph->connect(ctx.resolve_output(*second_link_value), math->input("Value2"));
      }
      graph->connect(math->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (bool scalar_amount; vector2_invert_type(node.nodedef, &scalar_amount)) {
    ShaderNode *input = ctx.require_lowered(node.name + ".in.separate", node);
    ShaderNode *amount = scalar_amount ? nullptr :
                                         ctx.require_lowered(node.name + ".amount.separate",
                                                             node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr || (!scalar_amount && amount == nullptr)) {
      return false;
    }
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), input->input("Vector"));
    }
    if (amount) {
      if (const auto link = node.links.find("amount"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), amount->input("Vector"));
      }
    }
    const Link *amount_link_value = ctx.find(node.links, "amount");
    const bool input_linked = node.links.find("in") != node.links.end();
    const bool amount_linked = amount_link_value != nullptr;
    for (const char *channel : {"X", "Y"}) {
      ShaderNode *subtract = ctx.require_lowered(node.name + "." + channel, node);
      if (subtract == nullptr) {
        return false;
      }
      if (amount && amount_linked)
        graph->connect(amount->output(channel), subtract->input("Value1"));
      else if (!amount && amount_linked)
        graph->connect(ctx.resolve_output(*amount_link_value), subtract->input("Value1"));
      if (input_linked)
        graph->connect(input->output(channel), subtract->input("Value2"));
      graph->connect(subtract->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (bool scalar_amount; vector3_invert_type(node.nodedef, &scalar_amount)) {
    ShaderNode *input = ctx.require_lowered(node.name + ".in.separate", node);
    ShaderNode *amount = scalar_amount ? nullptr :
                                         ctx.require_lowered(node.name + ".amount.separate",
                                                             node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr || (!scalar_amount && amount == nullptr)) {
      return false;
    }
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), input->input("Vector"));
    }
    if (amount) {
      if (const auto link = node.links.find("amount"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), amount->input("Vector"));
      }
    }
    const Link *amount_link_value = ctx.find(node.links, "amount");
    const bool input_linked = node.links.find("in") != node.links.end();
    const bool amount_linked = amount_link_value != nullptr;
    for (const char *channel : {"X", "Y", "Z"}) {
      ShaderNode *subtract = ctx.require_lowered(node.name + "." + channel, node);
      if (subtract == nullptr) {
        return false;
      }
      if (amount && amount_linked)
        graph->connect(amount->output(channel), subtract->input("Value1"));
      else if (!amount && amount_linked)
        graph->connect(ctx.resolve_output(*amount_link_value), subtract->input("Value1"));
      if (input_linked)
        graph->connect(input->output(channel), subtract->input("Value2"));
      graph->connect(subtract->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (vector2_domain_math_type(node.nodedef, nullptr)) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate->input("Vector"));
      for (const char *channel : {"X", "Y"}) {
        ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
        if (math == nullptr) {
          return false;
        }
        graph->connect(separate->output(channel), math->input("Value1"));
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    else {
      for (const char *channel : {"X", "Y"}) {
        ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
        if (math == nullptr) {
          return false;
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  if (vector3_domain_math_type(node.nodedef, nullptr)) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate->input("Vector"));
      for (const char *channel : {"X", "Y", "Z"}) {
        ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
        if (math == nullptr) {
          return false;
        }
        graph->connect(separate->output(channel), math->input("Value1"));
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    else {
      for (const char *channel : {"X", "Y", "Z"}) {
        ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
        if (math == nullptr) {
          return false;
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  if (vector2_atan2_type(node.nodedef, nullptr)) {
    ShaderNode *separate_y = ctx.require_lowered(node.name + ".iny.separate", node);
    ShaderNode *separate_x = ctx.require_lowered(node.name + ".inx.separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate_y == nullptr || separate_x == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto iny = node.links.find("iny"); iny != node.links.end()) {
      graph->connect(ctx.resolve_output(iny->second), separate_y->input("Vector"));
    }
    if (const auto inx = node.links.find("inx"); inx != node.links.end()) {
      graph->connect(ctx.resolve_output(inx->second), separate_x->input("Vector"));
    }
    for (const char *channel : {"X", "Y"}) {
      ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
      if (math == nullptr) {
        return false;
      }
      if (node.links.find("iny") != node.links.end()) {
        graph->connect(separate_y->output(channel), math->input("Value1"));
      }
      if (node.links.find("inx") != node.links.end()) {
        graph->connect(separate_x->output(channel), math->input("Value2"));
      }
      graph->connect(math->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (vector3_atan2_type(node.nodedef, nullptr)) {
    ShaderNode *separate_y = ctx.require_lowered(node.name + ".iny.separate", node);
    ShaderNode *separate_x = ctx.require_lowered(node.name + ".inx.separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate_y == nullptr || separate_x == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto iny = node.links.find("iny"); iny != node.links.end()) {
      graph->connect(ctx.resolve_output(iny->second), separate_y->input("Vector"));
    }
    if (const auto inx = node.links.find("inx"); inx != node.links.end()) {
      graph->connect(ctx.resolve_output(inx->second), separate_x->input("Vector"));
    }
    for (const char *channel : {"X", "Y", "Z"}) {
      ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
      if (math == nullptr) {
        return false;
      }
      if (node.links.find("iny") != node.links.end()) {
        graph->connect(separate_y->output(channel), math->input("Value1"));
      }
      if (node.links.find("inx") != node.links.end()) {
        graph->connect(separate_x->output(channel), math->input("Value2"));
      }
      graph->connect(math->output("Value"), combine->input(channel));
    }
    return true;
  }
  /* clamp_vector2 / clamp_vector2FA / clamp_vector3 / clamp_vector3FA. */
  ShaderNode *maximum = ctx.require_lowered(node.name + ".maximum", node);
  ShaderNode *minimum = ctx.require_lowered(node.name, node);
  if (maximum == nullptr || minimum == nullptr) {
    return false;
  }
  if (const auto input = node.links.find("in"); input != node.links.end()) {
    graph->connect(ctx.resolve_output(input->second), maximum->input("Vector1"));
  }
  if (const auto low = node.links.find("low"); low != node.links.end()) {
    graph->connect(ctx.resolve_output(low->second), maximum->input("Vector2"));
  }
  if (const auto high = node.links.find("high"); high != node.links.end()) {
    graph->connect(ctx.resolve_output(high->second), minimum->input("Vector2"));
  }
  graph->connect(maximum->output("Vector"), minimum->input("Vector1"));
  return true;
}

ShaderOutput *resolve_math_vector_output(const Link &link,
                                         const Node &source,
                                         const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  /* The typed sections of graph.cpp's output resolution, restricted to this
   * family's producers: the scalar-returning norm/metric results take the
   * Float section's generic MathNode "Value" tail; everything else the
   * Vector2/Vector3 "Vector" resolution. */
  if (link.type == Type::Float) {
    return lowered->output("Value");
  }
  if (link.type == Type::Vector2 || link.type == Type::Vector3) {
    return lowered->output("Vector");
  }
  (void)source;
  return nullptr;
}

}  // namespace

void register_math_vector_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_math_vector,
                           lower_create_math_vector,
                           lower_connect_math_vector,
                           resolve_math_vector_output};
  for (const char *id : {/* fused vector3 math */
                         "ND_add_vector3",        "ND_add_vector3FA",
                         "ND_subtract_vector3",   "ND_subtract_vector3FA",
                         "ND_multiply_vector3",   "ND_divide_vector3",
                         "ND_crossproduct_vector3", "ND_reflect_vector3",
                         "ND_refract_vector3",    "ND_dotproduct_vector3",
                         "ND_distance_vector3",   "ND_magnitude_vector3",
                         "ND_normalize_vector3",  "ND_absval_vector3",
                         "ND_floor_vector3",      "ND_ceil_vector3",
                         "ND_fract_vector3",      "ND_sin_vector3",
                         "ND_cos_vector3",        "ND_tan_vector3",
                         "ND_min_vector3",        "ND_max_vector3",
                         "ND_sign_vector3",
                         /* fused vector2 math */
                         "ND_add_vector2",        "ND_add_vector2FA",
                         "ND_subtract_vector2",   "ND_subtract_vector2FA",
                         "ND_multiply_vector2",   "ND_min_vector2",
                         "ND_max_vector2",        "ND_divide_vector2",
                         "ND_magnitude_vector2",  "ND_dotproduct_vector2",
                         "ND_distance_vector2",   "ND_normalize_vector2",
                         "ND_absval_vector2",     "ND_floor_vector2",
                         "ND_ceil_vector2",       "ND_fract_vector2",
                         "ND_sin_vector2",        "ND_cos_vector2",
                         "ND_tan_vector2",        "ND_sign_vector2",
                         /* per-channel binary component math */
                         "ND_modulo_vector2",     "ND_modulo_vector2FA",
                         "ND_power_vector2",      "ND_power_vector2FA",
                         "ND_min_vector2FA",      "ND_max_vector2FA",
                         "ND_divide_vector2FA",   "ND_multiply_vector2FA",
                         "ND_modulo_vector3",     "ND_modulo_vector3FA",
                         "ND_power_vector3",      "ND_power_vector3FA",
                         "ND_min_vector3FA",      "ND_max_vector3FA",
                         "ND_divide_vector3FA",   "ND_multiply_vector3FA",
                         /* domain math */
                         "ND_acos_vector2",       "ND_asin_vector2",
                         "ND_exp_vector2",        "ND_ln_vector2",
                         "ND_sqrt_vector2",       "ND_round_vector2",
                         "ND_acos_vector3",       "ND_asin_vector3",
                         "ND_exp_vector3",        "ND_ln_vector3",
                         "ND_sqrt_vector3",       "ND_round_vector3",
                         /* atan2 */
                         "ND_atan2_vector2",      "ND_atan2_vector3"})
  {
    registry.add(id, handlers);
  }
  for (const char *id : {invert_vector2_id,
                         invert_vector2_fa_id,
                         invert_vector3_id,
                         invert_vector3_fa_id,
                         safepower_vector2_id,
                         safepower_vector2_fa_id,
                         safepower_vector3_id,
                         safepower_vector3_fa_id,
                         clamp_vector2_id,
                         clamp_vector2fa_id,
                         clamp_vector3_id,
                         clamp_vector3fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
