/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX value/dot/constant/convert surface: the typed <constant> and
 * <dot> identity nodes (every type including the matrices), the application
 * frame/time nodes, and the still-chain-dispatched typed <convert> adapters.
 * The boolean/integer logic and exact-int32 word machinery live in
 * lower_math_integer.cpp; the color4-adapter converts were registered by the
 * color4 family and are NOT retaken (their ids in copied fused conditions
 * below are dead terms kept for byte parity). */
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_color3_id = "ND_constant_color3";
constexpr const char *constant_color4_id = "ND_constant_color4";
constexpr const char *constant_vector2_id = "ND_constant_vector2";
constexpr const char *constant_vector4_id = "ND_constant_vector4";
constexpr const char *constant_matrix33_id = "ND_constant_matrix33";
constexpr const char *constant_matrix44_id = "ND_constant_matrix44";
constexpr const char *frame_float_id = "ND_frame_float";
constexpr const char *time_float_id = "ND_time_float";
constexpr const char *dot_float_id = "ND_dot_float";
constexpr const char *dot_color3_id = "ND_dot_color3";
constexpr const char *dot_color4_id = "ND_dot_color4";
constexpr const char *dot_vector2_id = "ND_dot_vector2";
constexpr const char *dot_vector3_id = "ND_dot_vector3";
constexpr const char *dot_vector4_id = "ND_dot_vector4";
constexpr const char *dot_boolean_id = "ND_dot_boolean";
constexpr const char *dot_integer_id = "ND_dot_integer";
constexpr const char *dot_matrix33_id = "ND_dot_matrix33";
constexpr const char *dot_matrix44_id = "ND_dot_matrix44";
constexpr const char *convert_float_color3_id = "ND_convert_float_color3";
constexpr const char *convert_boolean_color3_id = "ND_convert_boolean_color3";
constexpr const char *convert_integer_color3_id = "ND_convert_integer_color3";
constexpr const char *convert_boolean_float_id = "ND_convert_boolean_float";
constexpr const char *convert_integer_float_id = "ND_convert_integer_float";
constexpr const char *convert_color3_vector3_id = "ND_convert_color3_vector3";
constexpr const char *convert_color3_vector2_id = "ND_convert_color3_vector2";
constexpr const char *convert_vector3_color3_id = "ND_convert_vector3_color3";
constexpr const char *convert_vector2_color3_id = "ND_convert_vector2_color3";
constexpr const char *convert_vector4_color3_id = "ND_convert_vector4_color3";
constexpr const char *convert_float_vector3_id = "ND_convert_float_vector3";
constexpr const char *convert_float_vector2_id = "ND_convert_float_vector2";
constexpr const char *convert_boolean_vector2_id = "ND_convert_boolean_vector2";
constexpr const char *convert_boolean_vector3_id = "ND_convert_boolean_vector3";
constexpr const char *convert_integer_vector2_id = "ND_convert_integer_vector2";
constexpr const char *convert_integer_vector3_id = "ND_convert_integer_vector3";
constexpr const char *convert_vector2_vector3_id = "ND_convert_vector2_vector3";
constexpr const char *convert_vector3_vector2_id = "ND_convert_vector3_vector2";
constexpr const char *convert_vector3_vector4_id = "ND_convert_vector3_vector4";
constexpr const char *convert_color3_vector4_id = "ND_convert_color3_vector4";
constexpr const char *convert_vector2_vector4_id = "ND_convert_vector2_vector4";
constexpr const char *convert_float_vector4_id = "ND_convert_float_vector4";
constexpr const char *convert_boolean_vector4_id = "ND_convert_boolean_vector4";
constexpr const char *convert_integer_vector4_id = "ND_convert_integer_vector4";
constexpr const char *convert_vector4_vector3_id = "ND_convert_vector4_vector3";
constexpr const char *convert_vector4_vector2_id = "ND_convert_vector4_vector2";
/* Dead terms in copied fused conditions (registered color4-adapter ids). */
constexpr const char *convert_float_color4_id = "ND_convert_float_color4";
constexpr const char *convert_boolean_color4_id = "ND_convert_boolean_color4";
constexpr const char *convert_integer_color4_id = "ND_convert_integer_color4";
constexpr const char *convert_color4_vector2_id = "ND_convert_color4_vector2";
constexpr const char *convert_color4_vector3_id = "ND_convert_color4_vector3";
constexpr const char *convert_color4_vector4_id = "ND_convert_color4_vector4";
constexpr const char *convert_vector4_color4_id = "ND_convert_vector4_color4";

/* Family-domain copies. The graph.cpp originals of all four STAY: the shared
 * vector4 has_native_w surface reads value_dot_type for literal dots, the
 * matrix fold/runtime surface reads matrix44_is_affine and
 * transform_from_matrix44, and shared validate helpers read
 * color4_has_finite_components. */
bool value_dot_type(const string &nodedef, Type *type = nullptr)
{
  Type result;
  if (nodedef == dot_float_id) {
    result = Type::Float;
  }
  else if (nodedef == dot_color3_id) {
    result = Type::Color3;
  }
  else if (nodedef == dot_color4_id) {
    result = Type::Color4;
  }
  else if (nodedef == dot_vector2_id) {
    result = Type::Vector2;
  }
  else if (nodedef == dot_vector3_id) {
    result = Type::Vector3;
  }
  else if (nodedef == dot_vector4_id) {
    result = Type::Vector4;
  }
  else if (nodedef == dot_boolean_id) {
    result = Type::Boolean;
  }
  else if (nodedef == dot_integer_id) {
    result = Type::Integer;
  }
  else if (nodedef == dot_matrix33_id) {
    result = Type::Matrix33;
  }
  else if (nodedef == dot_matrix44_id) {
    result = Type::Matrix44;
  }
  else {
    return false;
  }
  if (type) {
    *type = result;
  }
  return true;
}

bool color4_has_finite_components(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

bool matrix44_is_affine(const std::array<float, 16> &m)
{
  return m[3] == 0.0f && m[7] == 0.0f && m[11] == 0.0f && m[15] == 1.0f;
}

Transform transform_from_matrix44(const std::array<float, 16> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[4], value[8], value[12]);
  transform.y = make_float4(value[1], value[5], value[9], value[13]);
  transform.z = make_float4(value[2], value[6], value[10], value[14]);
  return transform;
}

/* MOVED whole with the value/dot validate branch (its only caller). The
 * reads are checked: every map entry was guarded by contains() already. */
bool value_dot_literal_is_finite(const Node &node, const Type type)
{
  switch (type) {
    case Type::Float: {
      const float *value = ValidateContext::find(node.inputs, "in");
      return value != nullptr && std::isfinite(*value);
    }
    case Type::Color3: {
      const float3 *value = ValidateContext::find(node.color3_inputs, "in");
      return value != nullptr && std::isfinite(value->x) && std::isfinite(value->y) &&
             std::isfinite(value->z);
    }
    case Type::Color4: {
      const float4 *value = ValidateContext::find(node.float4_inputs, "in");
      return value != nullptr && std::isfinite(value->x) && std::isfinite(value->y) &&
             std::isfinite(value->z) && std::isfinite(value->w);
    }
    case Type::Vector2: {
      const float2 *value = ValidateContext::find(node.vector2_inputs, "in");
      return value != nullptr && std::isfinite(value->x) && std::isfinite(value->y);
    }
    case Type::Vector3: {
      const float3 *value = ValidateContext::find(node.vector3_inputs, "in");
      return value != nullptr && std::isfinite(value->x) && std::isfinite(value->y) &&
             std::isfinite(value->z);
    }
    case Type::Vector4: {
      const float4 *value = ValidateContext::find(node.vector4_inputs, "in");
      return value != nullptr && std::isfinite(value->x) && std::isfinite(value->y) &&
             std::isfinite(value->z) && std::isfinite(value->w);
    }
    case Type::Boolean: {
      const int *value = ValidateContext::find(node.int_inputs, "in");
      return value != nullptr && (*value == 0 || *value == 1);
    }
    case Type::Integer:
      return node.int_inputs.contains("in");
    case Type::Matrix33: {
      const std::array<float, 9> *value = ValidateContext::find(node.matrix33_inputs, "in");
      return value != nullptr && std::all_of(value->begin(), value->end(), [](const float c) {
               return std::isfinite(c);
             });
    }
    case Type::Matrix44: {
      const std::array<float, 16> *value = ValidateContext::find(node.matrix44_inputs, "in");
      return value != nullptr && std::all_of(value->begin(), value->end(), [](const float c) {
               return std::isfinite(c);
             }) &&
             matrix44_is_affine(*value);
    }
    default:
      return false;
  }
}

/* MOVED whole with the value/dot validate branch (its only caller). */
bool validate_value_dot(const Node &node, const Type type, const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto link = node.links.find("in");
  const bool has_link = link != node.links.end();
  const bool has_literal = value_dot_literal_is_finite(node, type);
  if (output == node.outputs.end() || output->second != type || node.outputs.size() != 1 ||
      has_link == has_literal || (has_link && !ctx.valid_link(link->second, type)) ||
      (node.string_inputs.size() > 1) ||
      (node.string_inputs.size() == 1 && !node.string_inputs.contains("note")) ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  const size_t expected_float = size_t(type == Type::Float && has_literal);
  const size_t expected_int = size_t((type == Type::Boolean || type == Type::Integer) &&
                                     has_literal);
  const size_t expected_color3 = size_t(type == Type::Color3 && has_literal);
  const size_t expected_color4 = size_t(type == Type::Color4 && has_literal);
  const size_t expected_vector2 = size_t(type == Type::Vector2 && has_literal);
  const size_t expected_vector3 = size_t(type == Type::Vector3 && has_literal);
  const size_t expected_vector4 = size_t(type == Type::Vector4 && has_literal);
  const size_t expected_matrix33 = size_t(type == Type::Matrix33 && has_literal);
  const size_t expected_matrix44 = size_t(type == Type::Matrix44 && has_literal);
  return node.links.size() == size_t(has_link) && node.inputs.size() == expected_float &&
         node.int_inputs.size() == expected_int && node.color3_inputs.size() == expected_color3 &&
         node.float4_inputs.size() == expected_color4 &&
         node.vector2_inputs.size() == expected_vector2 &&
         node.vector3_inputs.size() == expected_vector3 &&
         node.vector4_inputs.size() == expected_vector4 &&
         node.matrix33_inputs.size() == expected_matrix33 &&
         node.matrix44_inputs.size() == expected_matrix44;
}

bool validate_logic(const Node &node, const ValidateContext &ctx)
{
  if (node.nodedef == convert_float_color3_id || node.nodedef == convert_boolean_color3_id ||
      node.nodedef == convert_integer_color3_id)
  {
    const Type input_type = node.nodedef == convert_float_color3_id   ? Type::Float :
                            node.nodedef == convert_boolean_color3_id ? Type::Boolean :
                                                                        Type::Integer;
    const auto input = node.links.find("in");
    const auto output = node.outputs.find("out");
    const bool has_link = input != node.links.end();
    const bool has_float_literal = node.inputs.contains("in");
    const bool has_int_literal = node.int_inputs.contains("in");
    const bool has_literal = input_type == Type::Float ? has_float_literal : has_int_literal;
    const float *float_literal = ValidateContext::find(node.inputs, "in");
    const int *int_literal = ValidateContext::find(node.int_inputs, "in");
    if (has_link == has_literal || (has_link && !ctx.valid_link(input->second, input_type)) ||
        (float_literal != nullptr && !std::isfinite(*float_literal)) ||
        (input_type == Type::Boolean && int_literal != nullptr && *int_literal != 0 &&
         *int_literal != 1) ||
        node.links.size() != size_t(has_link) ||
        node.inputs.size() != size_t(has_float_literal) ||
        node.int_inputs.size() != size_t(has_int_literal) || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        output == node.outputs.end() || output->second != Type::Color3 ||
        node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_float_id) {
    const auto value = node.inputs.find("value");
    const auto value_link = node.links.find("value");
    const auto output = node.outputs.find("out");
    if ((value != node.inputs.end()) == (value_link != node.links.end()) ||
        (value != node.inputs.end() && !std::isfinite(value->second)) ||
        (value_link != node.links.end() && !ctx.valid_link(value_link->second, Type::Float)) ||
        node.inputs.size() != size_t(value != node.inputs.end()) ||
        node.links.size() != size_t(value_link != node.links.end()) ||
        output == node.outputs.end() || output->second != Type::Float ||
        node.outputs.size() != 1 || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.int_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == frame_float_id || node.nodedef == time_float_id) {
    const auto output = node.outputs.find("out");
    /* ND_time_float 'fps' is a finite literal XOR a connected float. */
    const auto fps_link = node.links.find("fps");
    const bool linked_fps = node.nodedef == time_float_id && fps_link != node.links.end() &&
                            node.links.size() == 1 && !node.inputs.contains("fps") &&
                            ctx.valid_link(fps_link->second, Type::Float);
    if (linked_fps) {
      if (output == node.outputs.end() || output->second != Type::Float ||
          node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      return true;
    }
    const float *fps = ValidateContext::find(node.inputs, "fps");
    if (output == node.outputs.end() || output->second != Type::Float ||
        node.outputs.size() != 1 || !node.links.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        (node.nodedef == frame_float_id && (!node.inputs.empty() || !node.int_inputs.empty())) ||
        (node.nodedef == time_float_id &&
         (node.inputs.size() != 1 || fps == nullptr || !std::isfinite(*fps) ||
          !node.int_inputs.empty())))
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_color3_id) {
    const auto value = node.color3_inputs.find("value");
    const auto value_link = node.links.find("value");
    const auto output = node.outputs.find("out");
    if ((value != node.color3_inputs.end()) == (value_link != node.links.end()) ||
        (value != node.color3_inputs.end() && !ctx.finite(value->second)) ||
        (value_link != node.links.end() && !ctx.valid_link(value_link->second, Type::Color3)) ||
        node.color3_inputs.size() != size_t(value != node.color3_inputs.end()) ||
        node.links.size() != size_t(value_link != node.links.end()) ||
        output == node.outputs.end() || output->second != Type::Color3 ||
        node.outputs.size() != 1 || !node.inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.int_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_color4_id) {
    const auto value = node.float4_inputs.find("value");
    const auto value_link = node.links.find("value");
    const auto output = node.outputs.find("out");
    if (output == node.outputs.end() || output->second != Type::Color4 ||
        (value != node.float4_inputs.end() && !color4_has_finite_components(value->second)) ||
        (value != node.float4_inputs.end() && value_link != node.links.end()) ||
        (value_link != node.links.end() && !ctx.valid_link(value_link->second, Type::Color4)) ||
        node.float4_inputs.size() > 1 || node.outputs.size() != 1 ||
        node.links.size() != size_t(value_link != node.links.end()) || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_vector4_id) {
    const auto value = node.vector4_inputs.find("value");
    const auto output = node.outputs.find("out");
    if (output == node.outputs.end() || output->second != Type::Vector4 ||
        (value != node.vector4_inputs.end() && !color4_has_finite_components(value->second)) ||
        node.vector4_inputs.size() > 1 || node.outputs.size() != 1 || !node.links.empty() ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == convert_vector3_vector4_id || node.nodedef == convert_color3_vector4_id ||
      node.nodedef == convert_vector2_vector4_id)
  {
    const auto input = node.links.find("in");
    const auto output = node.outputs.find("out");
    const Type input_type = node.nodedef == convert_color3_vector4_id  ? Type::Color3 :
                            node.nodedef == convert_vector2_vector4_id ? Type::Vector2 :
                                                                         Type::Vector3;
    const bool has_link = input != node.links.end();
    const bool has_literal = input_type == Type::Color3  ? node.color3_inputs.contains("in") :
                             input_type == Type::Vector2 ? node.vector2_inputs.contains("in") :
                                                           node.vector3_inputs.contains("in");
    const float3 *color3_literal = ValidateContext::find(node.color3_inputs, "in");
    const float2 *vector2_literal = ValidateContext::find(node.vector2_inputs, "in");
    const float3 *vector3_literal = ValidateContext::find(node.vector3_inputs, "in");
    const bool literal_is_finite = !has_literal ? true :
                                   input_type == Type::Color3 ?
                                                  (color3_literal != nullptr &&
                                                   ctx.finite(*color3_literal)) :
                                   input_type == Type::Vector2 ?
                                                  (vector2_literal != nullptr &&
                                                   ctx.finite(*vector2_literal)) :
                                                  (vector3_literal != nullptr &&
                                                   ctx.finite(*vector3_literal));
    if (has_link == has_literal || (has_link && !ctx.valid_link(input->second, input_type)) ||
        !literal_is_finite || output == node.outputs.end() || output->second != Type::Vector4 ||
        node.links.size() != size_t(has_link) || node.outputs.size() != 1 ||
        !node.inputs.empty() || !node.int_inputs.empty() ||
        node.color3_inputs.size() != size_t(input_type == Type::Color3 && has_literal) ||
        !node.float4_inputs.empty() ||
        node.vector2_inputs.size() != size_t(input_type == Type::Vector2 && has_literal) ||
        node.vector3_inputs.size() != size_t(input_type == Type::Vector3 && has_literal) ||
        !node.vector4_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == convert_vector4_vector3_id || node.nodedef == convert_vector4_vector2_id) {
    const auto input = node.links.find("in");
    const auto literal = node.vector4_inputs.find("in");
    const auto output = node.outputs.find("out");
    const bool has_link = input != node.links.end();
    const bool has_literal = literal != node.vector4_inputs.end();
    if (has_link == has_literal || (has_link && !ctx.valid_link(input->second, Type::Vector4)) ||
        (has_literal && !ctx.finite(literal->second)) || output == node.outputs.end() ||
        output->second !=
            (node.nodedef == convert_vector4_vector3_id ? Type::Vector3 : Type::Vector2) ||
        node.links.size() != size_t(has_link) || node.outputs.size() != 1 ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || node.vector4_inputs.size() != size_t(has_literal) ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_vector2_id) {
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (node.vector2_inputs.size() != 1 ||
        node.vector2_inputs.find("value") == node.vector2_inputs.end() ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
        !node.links.empty() || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == convert_vector3_vector2_id) {
    const auto input = node.links.find("in");
    const auto literal = node.vector3_inputs.find("in");
    const bool has_link = input != node.links.end();
    const bool has_literal = literal != node.vector3_inputs.end();
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (has_link == has_literal || (has_link && !ctx.valid_link(input->second, Type::Vector3)) ||
        (has_literal && !ctx.finite(literal->second)) ||
        node.links.size() != size_t(has_link) || node.outputs.size() != 1 || out == nullptr ||
        *out != Type::Vector2 || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        node.vector3_inputs.size() != size_t(has_literal) || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == convert_float_vector4_id || node.nodedef == convert_boolean_vector4_id ||
      node.nodedef == convert_integer_vector4_id || node.nodedef == convert_float_color4_id ||
      node.nodedef == convert_boolean_color4_id || node.nodedef == convert_integer_color4_id)
  {
    const bool vector4 = node.nodedef == convert_float_vector4_id ||
                         node.nodedef == convert_boolean_vector4_id ||
                         node.nodedef == convert_integer_vector4_id;
    const Type input_type = (node.nodedef == convert_float_vector4_id ||
                             node.nodedef == convert_float_color4_id) ?
                                Type::Float :
                            (node.nodedef == convert_boolean_vector4_id ||
                             node.nodedef == convert_boolean_color4_id) ?
                                Type::Boolean :
                                Type::Integer;
    /* Literal-or-connected, same XOR shape as the other convert families.
     * The scalar arrives in `inputs` for float and `int_inputs` for boolean
     * and integer; every other literal map must still be empty so a mistyped
     * literal is rejected rather than silently ignored. */
    const auto input = node.links.find("in");
    const auto output = node.outputs.find("out");
    const bool has_link = input != node.links.end();
    const bool has_literal = input_type == Type::Float ? node.inputs.contains("in") :
                                                         node.int_inputs.contains("in");
    const size_t literal_count = node.inputs.size() + node.int_inputs.size();
    if (has_link == has_literal || literal_count != size_t(has_literal) ||
        (has_link && !ctx.valid_link(input->second, input_type)) ||
        output == node.outputs.end() ||
        output->second != (vector4 ? Type::Vector4 : Type::Color4) ||
        node.links.size() != size_t(has_link) || node.outputs.size() != 1 ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == "ND_constant_vector3") {
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (node.vector3_inputs.size() != 1 ||
        node.vector3_inputs.find("value") == node.vector3_inputs.end() ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Vector3 ||
        !node.links.empty() || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == convert_color3_vector3_id || node.nodedef == convert_vector3_color3_id ||
      node.nodedef == convert_float_vector3_id || node.nodedef == convert_float_vector2_id ||
      node.nodedef == convert_color3_vector2_id || node.nodedef == convert_vector2_color3_id ||
      node.nodedef == convert_vector2_vector3_id || node.nodedef == convert_boolean_color3_id ||
      node.nodedef == convert_integer_color3_id || node.nodedef == convert_boolean_float_id ||
      node.nodedef == convert_integer_float_id || node.nodedef == convert_boolean_vector2_id ||
      node.nodedef == convert_integer_vector2_id || node.nodedef == convert_boolean_vector3_id ||
      node.nodedef == convert_integer_vector3_id || node.nodedef == convert_boolean_vector4_id ||
      node.nodedef == convert_integer_vector4_id || node.nodedef == convert_vector4_color3_id ||
      node.nodedef == convert_color4_vector2_id || node.nodedef == convert_color4_vector3_id ||
      node.nodedef == convert_color4_vector4_id || node.nodedef == convert_vector4_color4_id)
  {
    const Type input_type =
        node.nodedef == convert_boolean_color3_id || node.nodedef == convert_boolean_float_id ||
                node.nodedef == convert_boolean_vector2_id ||
                node.nodedef == convert_boolean_vector3_id ||
                node.nodedef == convert_boolean_vector4_id ?
            Type::Boolean :
        node.nodedef == convert_integer_color3_id || node.nodedef == convert_integer_float_id ||
                node.nodedef == convert_integer_vector2_id ||
                node.nodedef == convert_integer_vector3_id ||
                node.nodedef == convert_integer_vector4_id ?
            Type::Integer :
        node.nodedef == convert_vector4_color3_id || node.nodedef == convert_vector4_color4_id ?
            Type::Vector4 :
        node.nodedef == convert_color4_vector2_id || node.nodedef == convert_color4_vector3_id ||
                node.nodedef == convert_color4_vector4_id ?
            Type::Color4 :
        node.nodedef == convert_color3_vector3_id || node.nodedef == convert_color3_vector2_id ?
            Type::Color3 :
        node.nodedef == convert_vector3_color3_id ? Type::Vector3 :
        node.nodedef == convert_vector2_color3_id || node.nodedef == convert_vector2_vector3_id ?
                                                    Type::Vector2 :
                                                    Type::Float;
    const Type output_type = node.nodedef == convert_vector3_color3_id ||
                                     node.nodedef == convert_vector2_color3_id ||
                                     node.nodedef == convert_boolean_color3_id ||
                                     node.nodedef == convert_integer_color3_id ||
                                     node.nodedef == convert_vector4_color3_id ?
                                 Type::Color3 :
                             node.nodedef == convert_boolean_float_id ||
                                     node.nodedef == convert_integer_float_id ?
                                 Type::Float :
                             node.nodedef == convert_float_vector2_id ||
                                     node.nodedef == convert_color3_vector2_id ||
                                     node.nodedef == convert_color4_vector2_id ||
                                     node.nodedef == convert_boolean_vector2_id ||
                                     node.nodedef == convert_integer_vector2_id ?
                                 Type::Vector2 :
                             node.nodedef == convert_boolean_vector4_id ||
                                     node.nodedef == convert_integer_vector4_id ||
                                     node.nodedef == convert_color4_vector4_id ?
                                 Type::Vector4 :
                             node.nodedef == convert_vector4_color4_id ? Type::Color4 :
                                                                         Type::Vector3;
    /* A convert operand may be authored as a LITERAL or as a connection; both
     * are legal MaterialX. Accept exactly one of link-or-literal. Only the
     * literal map matching input_type may be populated; the others must still
     * be empty, so a mistyped literal is still rejected rather than silently
     * ignored. */
    const auto input = node.links.find("in");
    const bool has_link = input != node.links.end();
    const bool literal_float = node.inputs.contains("in");
    const bool literal_int = node.int_inputs.contains("in");
    const bool literal_color3 = node.color3_inputs.contains("in");
    const bool literal_vector2 = node.vector2_inputs.contains("in");
    const bool literal_vector3 = node.vector3_inputs.contains("in");
    const bool literal_color4 = node.float4_inputs.contains("in");
    const bool literal_vector4 = node.vector4_inputs.contains("in");
    const bool has_literal = input_type == Type::Float   ? literal_float :
                             input_type == Type::Integer ? literal_int :
                             input_type == Type::Boolean ? literal_int :
                             input_type == Type::Color3  ? literal_color3 :
                             input_type == Type::Vector2 ? literal_vector2 :
                             input_type == Type::Vector3 ? literal_vector3 :
                             input_type == Type::Color4  ? literal_color4 :
                             input_type == Type::Vector4 ? literal_vector4 :
                                                           false;
    const size_t literal_count = size_t(literal_float) + size_t(literal_int) +
                                 size_t(literal_color3) + size_t(literal_vector2) +
                                 size_t(literal_vector3) + size_t(literal_color4) +
                                 size_t(literal_vector4);
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (has_link == has_literal || literal_count != size_t(has_literal) ||
        (has_link && !ctx.valid_link(input->second, input_type)) ||
        node.links.size() != size_t(has_link) || node.outputs.size() != 1 || out == nullptr ||
        *out != output_type || !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_matrix33_id) {
    const auto value = node.matrix33_inputs.find("value");
    const auto output = node.outputs.find("out");
    const bool finite = value == node.matrix33_inputs.end() ||
                        std::all_of(
                            value->second.begin(),
                            value->second.end(),
                            [](const float component) { return std::isfinite(component); });
    if (output == node.outputs.end() || output->second != Type::Matrix33 || !finite ||
        node.matrix33_inputs.size() > 1 || node.outputs.size() != 1 || !node.links.empty() ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_matrix44_id) {
    const auto value = node.matrix44_inputs.find("value");
    const auto output = node.outputs.find("out");
    const bool finite = value == node.matrix44_inputs.end() ||
                        std::all_of(
                            value->second.begin(),
                            value->second.end(),
                            [](const float component) { return std::isfinite(component); });
    const bool affine = value == node.matrix44_inputs.end() || matrix44_is_affine(value->second);
    if (output == node.outputs.end() || output->second != Type::Matrix44 || !finite || !affine ||
        node.matrix44_inputs.size() > 1 || node.outputs.size() != 1 || !node.links.empty() ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (Type dot_type; value_dot_type(node.nodedef, &dot_type)) {
    if (!validate_value_dot(node, dot_type, ctx)) {
      return false;
    }
    return true;
  }
  return false;
}

bool lower_create_logic(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  bool preserve_lowered_name = false;
  if (node.nodedef == convert_vector3_vector4_id) {
    /* stdlib_ng.mtlx NG_convert_vector3_vector4 copies XYZ and fixes W to 1.0. */
    ValueNode *w = graph->create_node<ValueNode>();
    w->name = node.name + ".W";
    w->set_value(1.0f);
    lowered_nodes.emplace(w->name, w);
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->set_x(input->second.x);
      vector->set_y(input->second.y);
      vector->set_z(input->second.z);
      vector->name = node.name;
      lowered = vector;
    }
    else {
      const Link *in_link = ctx.require(node.links, "in", node, "link");
      if (in_link == nullptr) {
        return false;
      }
      lowered = ctx.require_lowered(in_link->source_node, node);
      if (lowered == nullptr) {
        return false;
      }
      preserve_lowered_name = true;
    }
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_color3_vector4_id || node.nodedef == convert_vector2_vector4_id) {
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    if (node.nodedef == convert_color3_vector4_id) {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + ".separate";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end()) {
        separate->set_color(input->second);
        vector->set_x(input->second.x);
        vector->set_y(input->second.y);
        vector->set_z(input->second.z);
      }
      lowered_nodes.emplace(separate->name, separate);
    }
    else {
      SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
      separate->name = node.name + ".separate";
      if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
        separate->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
        vector->set_x(input->second.x);
        vector->set_y(input->second.y);
      }
      lowered_nodes.emplace(separate->name, separate);
      vector->set_z(0.0f);
    }
    ValueNode *w = graph->create_node<ValueNode>();
    w->name = node.name + ".W";
    w->set_value(1.0f);
    lowered_nodes.emplace(w->name, w);
    lowered = vector;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_float_vector4_id || node.nodedef == convert_boolean_vector4_id ||
      node.nodedef == convert_integer_vector4_id)
  {
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    ShaderNode *w;
    if (node.links.contains("in")) {
      /* W must track the same live scalar as XYZ, including geomprop values.
       * Reading a producer node's stored setting cannot represent a varying
       * attribute and is invalid for AttributeNode producers. */
      MathNode *linked_w = graph->create_node<MathNode>();
      linked_w->set_math_type(NODE_MATH_ADD);
      linked_w->set_value2(0.0f);
      w = linked_w;
    }
    else {
      ValueNode *literal_w = graph->create_node<ValueNode>();
      literal_w->set_value(0.0f);
      /* Preserve the literal ValueNode sidecar and four-component broadcast. */
      const float *float_literal = ctx.find(node.inputs, "in");
      const int *int_literal = ctx.find(node.int_inputs, "in");
      const float scalar = float_literal != nullptr ? *float_literal :
                           int_literal != nullptr   ? float(*int_literal) :
                                                      0.0f;
      vector->set_x(scalar);
      vector->set_y(scalar);
      vector->set_z(scalar);
      literal_w->set_value(scalar);
      w = literal_w;
    }
    w->name = node.name + ".W";
    lowered_nodes.emplace(w->name, w);
    lowered = vector;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_vector4_vector3_id || node.nodedef == convert_vector4_vector2_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    /* `lowered` MUST be the combine for both variants. It used to be the
     * SeparateXYZNode for the vector3 case, whose outputs are X/Y/Z -- so
     * the output resolution's `lowered->output("Vector")` returned nullptr
     * and ShaderGraph::connect() took the renderer down. SIGSEGV measured
     * 2026-09-15 on ND_convert_vector4_vector3; the vector2 sibling survived
     * only because it already used a CombineXYZNode. Mirrors the
     * convert_color4_vector3/vector2 lowering. */
    if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
      separate->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
      combine->set_x(input->second.x);
      combine->set_y(input->second.y);
      combine->set_z(input->second.z);
    }
    lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
    if (node.nodedef == convert_vector4_vector2_id) {
      combine->set_z(0.0f);
    }
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_boolean_float_id || node.nodedef == convert_integer_float_id) {
    /* MaterialX stdlib's boolean/integer-to-float converts are exact
     * numeric adapters (false/true -> 0/1, integer -> same numeric value).
     * The boolean/integer source lowerers already expose that authenticated
     * numeric value through their sidecar float output; this MathNode adds
     * zero so the conversion has a real float-typed Cycles node without
     * changing the value. */
    MathNode *math = graph->create_node<MathNode>();
    math->set_math_type(NODE_MATH_ADD);
    if (const auto input = node.int_inputs.find("in"); input != node.int_inputs.end()) {
      math->set_value1(float(input->second));
    }
    math->set_value2(0.0f);
    lowered = math;
  }
  else if (node.nodedef == convert_float_color3_id ||
           node.nodedef == convert_boolean_color3_id ||
           node.nodedef == convert_integer_color3_id)
  {
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    /* Literal operand: MaterialX broadcasts the scalar across RGB. The
     * convert-family validate admits a literal here, so lower() must seed
     * the sockets the connect pass would otherwise have wired. */
    if (node.inputs.contains("in") || node.int_inputs.contains("in")) {
      const float *float_literal = ctx.find(node.inputs, "in");
      const int *int_literal = ctx.find(node.int_inputs, "in");
      const float scalar = float_literal != nullptr ? *float_literal :
                           int_literal != nullptr   ? float(*int_literal) :
                                                      0.0f;
      combine->set_r(scalar);
      combine->set_g(scalar);
      combine->set_b(scalar);
    }
    lowered = combine;
  }
  else if (node.nodedef == convert_color3_vector3_id || node.nodedef == convert_color3_vector2_id)
  {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    /* Literal operand: there is no upstream node for the connect pass to wire
     * into Color, so seed the socket here. validate guarantees exactly one
     * of link-or-literal, and the connect pass skips the wire when the link
     * is absent. */
    if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
      separate->set_color(value->second);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    if (node.nodedef == convert_color3_vector2_id)
      combine->set_z(0.0f);
    lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
  }
  else if (node.nodedef == convert_vector3_color3_id ||
           node.nodedef == convert_vector2_color3_id ||
           node.nodedef == convert_vector4_color3_id)
  {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    /* Seed the literal. The connect pass has been guarded for this case for a
     * while -- its comment even claims "lower() seeds the literal" -- but the
     * seed was never written, so a literal operand separated (0,0,0) and the
     * node rendered black while lowering and validating cleanly. A guard
     * without its matching seed converts a crash into a silently wrong value,
     * which is worse to find. */
    if (const auto v3 = node.vector3_inputs.find("in"); v3 != node.vector3_inputs.end()) {
      separate->set_vector(v3->second);
    }
    else if (const auto v2 = node.vector2_inputs.find("in"); v2 != node.vector2_inputs.end()) {
      separate->set_vector(make_float3(v2->second.x, v2->second.y, 0.0f));
    }
    else if (const auto v4 = node.vector4_inputs.find("in"); v4 != node.vector4_inputs.end()) {
      separate->set_vector(make_float3(v4->second.x, v4->second.y, v4->second.z));
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (node.nodedef == convert_vector2_color3_id)
      combine->set_b(0.0f);
    lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
  }
  else if (node.nodedef == convert_float_vector3_id || node.nodedef == convert_float_vector2_id ||
           node.nodedef == convert_boolean_vector3_id ||
           node.nodedef == convert_boolean_vector2_id ||
           node.nodedef == convert_integer_vector3_id ||
           node.nodedef == convert_integer_vector2_id)
  {
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    /* Literal operand: MaterialX broadcasts the scalar across the components,
     * which the connect pass normally does by wiring one output into X/Y/Z.
     * With no upstream node it must be set here instead. Booleans and
     * integers arrive in int_inputs, floats in inputs. */
    const float *float_literal = ctx.find(node.inputs, "in");
    const int *int_literal = ctx.find(node.int_inputs, "in");
    const float scalar = float_literal != nullptr ? *float_literal :
                         int_literal != nullptr   ? float(*int_literal) :
                                                    0.0f;
    const bool has_literal = node.inputs.contains("in") || node.int_inputs.contains("in");
    if (has_literal) {
      combine->set_x(scalar);
      combine->set_y(scalar);
      combine->set_z(scalar);
    }
    if (node.nodedef == convert_float_vector2_id || node.nodedef == convert_boolean_vector2_id ||
        node.nodedef == convert_integer_vector2_id)
    {
      combine->set_z(0.0f);
    }
    lowered = combine;
  }
  else if (node.nodedef == convert_vector2_vector3_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    /* Literal operand: no upstream node for the connect pass to wire into
     * Vector, so seed it here. vector2 is carried in a float3 with z unused. */
    if (const auto value = node.vector2_inputs.find("in"); value != node.vector2_inputs.end()) {
      separate->set_vector(make_float3(value->second.x, value->second.y, 0.0f));
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_z(0.0f);
    lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
  }
  else if (node.nodedef == convert_vector3_vector2_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      separate->set_vector(input->second);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      combine->set_x(input->second.x);
      combine->set_y(input->second.y);
    }
    combine->set_z(0.0f);
    lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
  }
  else if (Type dot_type; value_dot_type(node.nodedef, &dot_type)) {
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      lowered = ctx.require_lowered(input->second.source_node, node);
      if (lowered == nullptr) {
        return false;
      }
      preserve_lowered_name = true;
    }
    else if (dot_type == Type::Float) {
      const float *value = ctx.require(node.inputs, "in", node, "input");
      if (value == nullptr) {
        return false;
      }
      ValueNode *value_node = graph->create_node<ValueNode>();
      value_node->set_value(*value);
      lowered = value_node;
    }
    else if (dot_type == Type::Color3) {
      const float3 *value = ctx.require(node.color3_inputs, "in", node, "input");
      if (value == nullptr) {
        return false;
      }
      ColorNode *color = graph->create_node<ColorNode>();
      color->set_value(*value);
      lowered = color;
    }
    else if (dot_type == Type::Color4) {
      const float4 *literal = ctx.require(node.float4_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const float4 value = *literal;
      CombineColorNode *color = graph->create_node<CombineColorNode>();
      color->set_color_type(NODE_COMBSEP_COLOR_RGB);
      color->set_r(value.x);
      color->set_g(value.y);
      color->set_b(value.z);
      ValueNode *alpha = graph->create_node<ValueNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_value(value.w);
      lowered_nodes.emplace(alpha->name, alpha);
      lowered = color;
    }
    else if (dot_type == Type::Vector2) {
      const float2 *literal = ctx.require(node.vector2_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const float2 value = *literal;
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->set_x(value.x);
      vector->set_y(value.y);
      vector->set_z(0.0f);
      lowered = vector;
    }
    else if (dot_type == Type::Vector3) {
      const float3 *literal = ctx.require(node.vector3_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const float3 value = *literal;
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->set_x(value.x);
      vector->set_y(value.y);
      vector->set_z(value.z);
      lowered = vector;
    }
    else if (dot_type == Type::Vector4) {
      const float4 *literal = ctx.require(node.vector4_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const float4 value = *literal;
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->set_x(value.x);
      vector->set_y(value.y);
      vector->set_z(value.z);
      ValueNode *w = graph->create_node<ValueNode>();
      w->name = node.name + ".W";
      w->set_value(value.w);
      lowered_nodes.emplace(w->name, w);
      lowered = vector;
    }
    else if (dot_type == Type::Boolean) {
      const int *literal = ctx.require(node.int_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const int value = *literal;
      MixNode *boolean = graph->create_node<MixNode>();
      boolean->set_use_clamp(value != 0);
      ValueNode *as_float = graph->create_node<ValueNode>();
      as_float->name = node.name + ".float";
      as_float->set_value(value != 0 ? 1.0f : 0.0f);
      lowered_nodes.emplace(as_float->name, as_float);
      lowered = boolean;
    }
    else if (dot_type == Type::Integer) {
      const int *literal = ctx.require(node.int_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const int value = *literal;
      MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
      integer->set_depth(value);
      ValueNode *as_float = graph->create_node<ValueNode>();
      as_float->name = node.name + ".float";
      as_float->set_value(float(value));
      lowered_nodes.emplace(as_float->name, as_float);
      lowered = integer;
    }
    else if (dot_type == Type::Matrix33) {
      const std::array<float, 9> *literal = ctx.require(node.matrix33_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const std::array<float, 9> value = *literal;
      Transform transform;
      transform.x = make_float4(value[0], value[1], value[2], 0.0f);
      transform.y = make_float4(value[3], value[4], value[5], 0.0f);
      transform.z = make_float4(value[6], value[7], value[8], 0.0f);
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      matrix->set_ob_tfm(transform);
      lowered = matrix;
    }
    else if (dot_type == Type::Matrix44) {
      const std::array<float, 16> *literal = ctx.require(
          node.matrix44_inputs, "in", node, "input");
      if (literal == nullptr) {
        return false;
      }
      const std::array<float, 16> value = *literal;
      Transform transform;
      transform.x = make_float4(value[0], value[1], value[2], value[3]);
      transform.y = make_float4(value[4], value[5], value[6], value[7]);
      transform.z = make_float4(value[8], value[9], value[10], value[11]);
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      matrix->set_ob_tfm(transform);
      lowered = matrix;
    }
  }
  else if (node.nodedef == constant_float_id) {
    ValueNode *value = graph->create_node<ValueNode>();
    const float *literal = ctx.find(node.inputs, "value");
    value->set_value(literal != nullptr ? *literal : 0.0f);
    lowered = value;
  }
  else if (node.nodedef == frame_float_id) {
    lowered = graph->create_node<SceneTimeNode>();
  }
  else if (node.nodedef == time_float_id) {
    SceneTimeNode *time = graph->create_node<SceneTimeNode>();
    time->name = node.name + ".frame";
    MathNode *seconds = graph->create_node<MathNode>();
    seconds->set_math_type(NODE_MATH_DIVIDE);
    /* Seed a literal fps; a connected one is wired by the connect pass. */
    if (const auto fps = node.inputs.find("fps"); fps != node.inputs.end()) {
      seconds->set_value2(fps->second);
    }
    lowered_nodes.emplace(time->name, time);
    lowered = seconds;
  }
  else if (node.nodedef == constant_color4_id) {
    const float4 *literal = ctx.find(node.float4_inputs, "value");
    const float4 value = literal != nullptr ? *literal : zero_float4();
    CombineColorNode *color = graph->create_node<CombineColorNode>();
    color->set_color_type(NODE_COMBSEP_COLOR_RGB);
    color->set_r(value.x);
    color->set_g(value.y);
    color->set_b(value.z);
    ValueNode *alpha = graph->create_node<ValueNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_value(value.w);
    lowered_nodes.emplace(alpha->name, alpha);
    lowered = color;
  }
  else if (node.nodedef == constant_vector4_id) {
    /* Vector4 values are represented internally as Vector3 (via a native
     * CombineXYZNode) plus a parallel W scalar ValueNode -- the same
     * "N components + parallel scalar" device ABI already used for Color4's
     * alpha, so the fourth component is a genuine, distinct, preserved
     * native payload rather than dropped or folded into the
     * three-component node. */
    const float4 *literal = ctx.find(node.vector4_inputs, "value");
    const float4 value = literal != nullptr ? *literal : zero_float4();
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    vector->set_x(value.x);
    vector->set_y(value.y);
    vector->set_z(value.z);
    ValueNode *w = graph->create_node<ValueNode>();
    w->name = node.name + ".W";
    w->set_value(value.w);
    lowered_nodes.emplace(w->name, w);
    lowered = vector;
  }
  else if (node.nodedef == constant_matrix33_id) {
    /* `TextureCoordinateNode::ob_tfm` is a genuine native
     * `SocketType::TRANSFORM` field (Cycles' real affine 4x3 matrix
     * representation) -- reused here purely as a value vehicle, exactly like
     * the boolean/integer MixNode/MagicTextureNode reuse. Matrix33's 9
     * linear components map directly into Transform's upper-left 3x3 block;
     * translation (the 4th column) is forced to zero, which is exact (not
     * lossy) because Matrix33 has no translation component to begin with. */
    const std::array<float, 9> *literal = ctx.find(node.matrix33_inputs, "value");
    const std::array<float, 9> value = literal != nullptr ? *literal : std::array<float, 9>{};
    Transform transform;
    transform.x = make_float4(value[0], value[1], value[2], 0.0f);
    transform.y = make_float4(value[3], value[4], value[5], 0.0f);
    transform.z = make_float4(value[6], value[7], value[8], 0.0f);
    TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
    matrix->set_ob_tfm(transform);
    lowered = matrix;
  }
  else if (node.nodedef == constant_matrix44_id) {
    /* Matrix44 side of the matrix boundary. Only genuinely affine 4x4
     * matrices reach `lower()` at all -- validate rejects any Matrix44 whose
     * last column is not exactly {0, 0, 0, 1} before this point is ever
     * reached, so the 12 components mapped here are a complete, zero-loss
     * encoding of the authenticated value, not a truncation of a general
     * projective matrix. */
    const std::array<float, 16> *literal = ctx.find(node.matrix44_inputs, "value");
    const std::array<float, 16> value =
        literal != nullptr ? *literal :
                             std::array<float, 16>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
    matrix->set_ob_tfm(transform_from_matrix44(value));
    lowered = matrix;
  }
  else if (node.nodedef == constant_color3_id) {
    ColorNode *color = graph->create_node<ColorNode>();
    const float3 *literal = ctx.find(node.color3_inputs, "value");
    color->set_value(literal != nullptr ? *literal : zero_float3());
    lowered = color;
  }
  else if (node.nodedef == "ND_constant_vector3") {
    const float3 *value = ctx.require(node.vector3_inputs, "value", node, "input");
    if (value == nullptr) {
      return false;
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_x(value->x);
    combine->set_y(value->y);
    combine->set_z(value->z);
    lowered = combine;
  }
  else if (node.nodedef == constant_vector2_id) {
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    const float2 *literal = ctx.require(node.vector2_inputs, "value", node, "input");
    if (literal == nullptr) {
      return false;
    }
    const float2 value = *literal;
    combine->set_x(value.x);
    combine->set_y(value.y);
    combine->set_z(0.0f);
    lowered = combine;
  }
  /* The creation chain's shared finish for the else-if arms above. */
  if (!preserve_lowered_name) {
    lowered->name = node.name;
  }
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_logic(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  if (node.nodedef == convert_float_color3_id) {
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (combine == nullptr) {
      return false;
    }
    /* Literal operand: lower() already broadcast the scalar into RGB, so
     * there is nothing to wire. This crashed the renderer rather than
     * failing cleanly -- a raw links lookup on a literal, reached because the
     * convert validate was relaxed to admit literals without this pass
     * being updated to match. It took 11 color4 nodes down with it, none of
     * which are converts: their fixture graphs merely CONTAIN one. */
    const auto link = node.links.find("in");
    if (link == node.links.end()) {
      return true;
    }
    ShaderOutput *input = ctx.resolve_output(link->second);
    /* A null socket here means the lowered node is not the node type this
     * branch assumes, and passing it to connect() dereferences null inside
     * ShaderGraph::connect -- a renderer crash instead of a rejected graph.
     * Refuse the graph cleanly and name the socket. */
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderInput *socket = combine->input(channel);
      if (input == nullptr || socket == nullptr) {
        return ctx.fail("MaterialX node '" + node.name + "' could not be wired: " +
                        (input == nullptr ? string("its lowered source output is null") :
                                            string("the combine node has no '") + channel +
                                                "' input"));
      }
      graph->connect(input, socket);
    }
    return true;
  }
  if (node.nodedef == convert_boolean_float_id || node.nodedef == convert_integer_float_id) {
    ShaderNode *convert = ctx.require_lowered(node.name, node);
    if (convert == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range
     * mid-render as soon as validate admits a literal for this input -- a
     * renderer abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), convert->input("Value1"));
    }
    return true;
  }
  if (value_dot_type(node.nodedef, nullptr)) {
    return true;
  }
  if (node.nodedef == convert_color3_vector3_id || node.nodedef == convert_color3_vector2_id) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* THE LANDMINE: an unconditional raw links lookup throws
     * std::out_of_range the moment the operand is a literal, which surfaces
     * as an uncaught C++ exception mid-render -- strictly worse than the
     * clean rejection it replaces. lower() has already seeded separate's
     * Color socket in that case, so there is simply nothing to wire. */
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), separate->input("Color"));
    }
    graph->connect(separate->output("Red"), combine->input("X"));
    graph->connect(separate->output("Green"), combine->input("Y"));
    if (node.nodedef == convert_color3_vector3_id)
      graph->connect(separate->output("Blue"), combine->input("Z"));
    return true;
  }
  if (node.nodedef == convert_vector3_color3_id || node.nodedef == convert_vector2_color3_id ||
      node.nodedef == convert_vector4_color3_id)
  {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range
     * mid-render as soon as validate admits a literal for this input -- a
     * renderer abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    graph->connect(separate->output("X"), combine->input("Red"));
    graph->connect(separate->output("Y"), combine->input("Green"));
    if (node.nodedef == convert_vector3_color3_id || node.nodedef == convert_vector4_color3_id)
      graph->connect(separate->output("Z"), combine->input("Blue"));
    return true;
  }
  if (node.nodedef == convert_boolean_color3_id || node.nodedef == convert_integer_color3_id) {
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (combine == nullptr) {
      return false;
    }
    /* Literal operand: lower() already broadcast the scalar into RGB, so
     * there is no link to wire. Guard this or a literal bool/int color3
     * convert throws std::out_of_range in the connect pass. */
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      ShaderOutput *input = ctx.resolve_output(link->second);
      graph->connect(input, combine->input("Red"));
      graph->connect(input, combine->input("Green"));
      graph->connect(input, combine->input("Blue"));
    }
    return true;
  }
  if (node.nodedef == convert_float_color4_id || node.nodedef == convert_boolean_color4_id ||
      node.nodedef == convert_integer_color4_id || node.nodedef == convert_float_vector4_id ||
      node.nodedef == convert_boolean_vector4_id || node.nodedef == convert_integer_vector4_id)
  {
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (combine == nullptr) {
      return false;
    }
    /* Literal operands were already broadcast into every component. Linked
     * vector4 W sidecars instead receive the same live scalar as XYZ. */
    const auto scalar_link = node.links.find("in");
    if (scalar_link == node.links.end()) {
      return true;
    }
    ShaderOutput *input = ctx.resolve_output(scalar_link->second);
    const bool vector4 = node.nodedef == convert_float_vector4_id ||
                         node.nodedef == convert_boolean_vector4_id ||
                         node.nodedef == convert_integer_vector4_id;
    graph->connect(input, combine->input(vector4 ? "X" : "Red"));
    graph->connect(input, combine->input(vector4 ? "Y" : "Green"));
    graph->connect(input, combine->input(vector4 ? "Z" : "Blue"));
    if (vector4) {
      ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
      if (w == nullptr) {
        return false;
      }
      graph->connect(input, w->input("Value1"));
    }
    else {
      /* Color4 scalar adapters preserve their existing sidecar-alpha lowering. */
    }
    return true;
  }
  if (node.nodedef == time_float_id) {
    ShaderNode *frame = ctx.require_lowered(node.name + ".frame", node);
    ShaderNode *seconds = ctx.require_lowered(node.name, node);
    if (frame == nullptr || seconds == nullptr) {
      return false;
    }
    graph->connect(frame->output("Frame"), seconds->input("Value1"));
    if (const auto fps = node.links.find("fps"); fps != node.links.end()) {
      graph->connect(ctx.resolve_output(fps->second), seconds->input("Value2"));
    }
    return true;
  }
  if (node.nodedef == convert_float_vector3_id || node.nodedef == convert_float_vector2_id ||
      node.nodedef == convert_boolean_vector3_id || node.nodedef == convert_boolean_vector2_id ||
      node.nodedef == convert_integer_vector3_id || node.nodedef == convert_integer_vector2_id)
  {
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (combine == nullptr) {
      return false;
    }
    /* Literal operand: lower() has already broadcast the scalar into the
     * combine's X/Y/Z sockets, so there is nothing to wire. An unconditional
     * raw links lookup would throw std::out_of_range mid-render instead. */
    const auto link = node.links.find("in");
    if (link == node.links.end()) {
      return true;
    }
    ShaderOutput *input = ctx.resolve_output(link->second);
    graph->connect(input, combine->input("X"));
    graph->connect(input, combine->input("Y"));
    if (node.nodedef == convert_float_vector3_id || node.nodedef == convert_boolean_vector3_id ||
        node.nodedef == convert_integer_vector3_id)
    {
      graph->connect(input, combine->input("Z"));
    }
    return true;
  }
  if (node.nodedef == convert_vector2_vector3_id || node.nodedef == convert_vector4_vector2_id) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* Guarded: lower() seeds separate's Vector socket for a literal operand,
     * and an unconditional raw links lookup would throw mid-render instead. */
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), separate->input("Vector"));
    }
    graph->connect(separate->output("X"), combine->input("X"));
    graph->connect(separate->output("Y"), combine->input("Y"));
    return true;
  }
  if (node.nodedef == convert_color3_vector4_id || node.nodedef == convert_vector2_vector4_id) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    const bool color3_source = node.nodedef == convert_color3_vector4_id;
    /* Guarded: an unguarded raw links lookup throws std::out_of_range
     * mid-render as soon as validate admits a literal for this input -- a
     * renderer abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second),
                     separate->input(color3_source ? "Color" : "Vector"));
    }
    graph->connect(separate->output(color3_source ? "Red" : "X"), combine->input("X"));
    graph->connect(separate->output(color3_source ? "Green" : "Y"), combine->input("Y"));
    if (color3_source) {
      graph->connect(separate->output("Blue"), combine->input("Z"));
    }
    return true;
  }
  if (node.nodedef == convert_vector4_vector3_id || node.nodedef == convert_vector4_vector2_id) {
    /* Mirrors the convert_color4_vector* lowering. lower() makes the node
     * named `node.name` the CombineXYZNode, because that is what carries a
     * "Vector" OUTPUT; it used to be the SeparateXYZNode, whose outputs are
     * X/Y/Z, so the output resolution's `output("Vector")` returned nullptr
     * and ShaderGraph::connect() segfaulted the renderer. With the combine
     * in that slot the internal separate -> combine wiring has to be made
     * here.
     *
     * Only the INPUT wire is conditional: lower() seeded the separate's
     * Vector from the literal, so it has real values to split either way. */
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto v4_link = node.links.find("in"); v4_link != node.links.end()) {
      graph->connect(ctx.resolve_output(v4_link->second), separate->input("Vector"));
    }
    graph->connect(separate->output("X"), combine->input("X"));
    graph->connect(separate->output("Y"), combine->input("Y"));
    if (node.nodedef != convert_vector4_vector2_id) {
      graph->connect(separate->output("Z"), combine->input("Z"));
    }
    return true;
  }
  if (node.nodedef == convert_vector3_vector2_id) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range
     * mid-render as soon as validate admits a literal for this input -- a
     * renderer abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    graph->connect(separate->output("X"), combine->input("X"));
    graph->connect(separate->output("Y"), combine->input("Y"));
    return true;
  }
  /* Constants and frame need no wiring beyond the value-link constants'
   * output resolution, exactly as the chain's fall-through did. */
  return true;
}

ShaderOutput *resolve_logic_output(const Link &link, const Node &source, const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if ((source.nodedef == constant_float_id || source.nodedef == constant_color3_id ||
       source.nodedef == constant_color4_id) &&
      source.links.contains("value"))
  {
    const Link *value = ctx.find(source.links, "value");
    return value == nullptr ? nullptr : ctx.resolve(*value);
  }
  if (value_dot_type(source.nodedef, nullptr) && source.links.contains("in")) {
    const Link *in_link = ctx.find(source.links, "in");
    return in_link == nullptr ? nullptr : ctx.resolve(*in_link);
  }
  if (source.nodedef == dot_boolean_id || source.nodedef == dot_integer_id) {
    ShaderNode *const *as_float = ctx.find(ctx.lowered_nodes, link.source_node + ".float");
    return as_float == nullptr ? nullptr : (*as_float)->output("Value");
  }
  /* The typed sections of graph.cpp's output resolution, restricted to this
   * family's producers (each reproduces the section tail its ids relied
   * on). */
  if (link.type == Type::Color3) {
    return lowered->output("Color");
  }
  if (link.type == Type::Float) {
    if (source.nodedef == convert_float_color3_id) {
      return lowered->output("Color");
    }
    if (source.nodedef == frame_float_id) {
      return lowered->output("Frame");
    }
    if (source.nodedef == time_float_id) {
      return lowered->output("Value");
    }
    return lowered->output("Value");
  }
  if (link.type == Type::Vector2) {
    return lowered->output("Vector");
  }
  if (link.type == Type::Vector3) {
    if (source.nodedef == "ND_constant_vector3" ||
        source.nodedef == convert_color3_vector3_id ||
        source.nodedef == convert_float_vector3_id ||
        source.nodedef == convert_boolean_vector3_id ||
        source.nodedef == convert_integer_vector3_id ||
        source.nodedef == convert_vector2_vector3_id ||
        source.nodedef == convert_vector4_vector3_id ||
        source.nodedef == convert_vector4_vector2_id ||
        (value_dot_type(source.nodedef, nullptr) && source.links.empty()))
    {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  if (link.type == Type::Color4) {
    if (source.nodedef == constant_color4_id ||
        (value_dot_type(source.nodedef, nullptr) && source.links.empty()))
    {
      return lowered->output("Color");
    }
    return nullptr;
  }
  if (link.type == Type::Vector4) {
    if (source.nodedef == constant_vector4_id ||
        source.nodedef == convert_vector3_vector4_id ||
        source.nodedef == convert_color3_vector4_id ||
        source.nodedef == convert_vector2_vector4_id ||
        source.nodedef == convert_float_vector4_id ||
        source.nodedef == convert_boolean_vector4_id ||
        source.nodedef == convert_integer_vector4_id ||
        (value_dot_type(source.nodedef, nullptr) && source.links.empty()))
    {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  if (link.type == Type::Matrix33 || link.type == Type::Matrix44) {
    return lowered->output("Object");
  }
  return nullptr;
}

/* F5 sidecar hooks: the family's branches and membership-list terms in the
 * color4-alpha / vector4-W resolution chains move onto these. */
ShaderOutput *lowered_dot_color4_alpha(const Link &link,
                                       const Node &source,
                                       const ResolveContext &ctx)
{
  if (source.links.contains("in")) {
    const Link *in_link = ctx.find(source.links, "in");
    return in_link == nullptr ? nullptr : ctx.resolve_color4_alpha(*in_link);
  }
  /* Literal dot. lower() emits the ".Alpha" companion ValueNode beside the
   * CombineColorNode, the same shape blur_color4 and separate4_color4 use.
   * Without this arm the literal case reached the trailing `return nullptr`
   * and the caller dereferenced it -- SIGSEGV on ND_dot_color4, measured
   * 2026-09-15. */
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

ShaderOutput *lowered_constant_color4_alpha(const Link &link,
                                            const Node &source,
                                            const ResolveContext &ctx)
{
  if (const auto value = source.links.find("value"); value != source.links.end()) {
    return ctx.resolve_color4_alpha(value->second);
  }
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

ShaderOutput *lowered_dot_vector4_w(const Link &link,
                                    const Node &source,
                                    const ResolveContext &ctx)
{
  if (source.links.contains("in")) {
    const Link *in_link = ctx.find(source.links, "in");
    return in_link == nullptr ? nullptr : ctx.resolve_vector4_w(*in_link);
  }
  /* Literal dot: lower() emplaced the ".W" companion ValueNode (the chain
   * resolved this case through its generic vector4-named catch-all term). */
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

ShaderOutput *lowered_logic_vector4_w(const Link &link,
                                      const Node & /*source*/,
                                      const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_logic_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_logic,
                           lower_create_logic,
                           lower_connect_logic,
                           resolve_logic_output};
  /* Color4 producers own an alpha sidecar; Vector4 producers a W sidecar. */
  handlers.lowered_color4_alpha = lowered_constant_color4_alpha;
  registry.add(constant_color4_id, handlers);
  handlers.lowered_color4_alpha = lowered_dot_color4_alpha;
  registry.add(dot_color4_id, handlers);
  handlers.lowered_color4_alpha = nullptr;

  handlers.lowered_vector4_w = lowered_dot_vector4_w;
  registry.add(dot_vector4_id, handlers);
  handlers.lowered_vector4_w = lowered_logic_vector4_w;
  for (const char *id : {constant_vector4_id,
                         convert_vector3_vector4_id,
                         convert_color3_vector4_id,
                         convert_vector2_vector4_id,
                         convert_float_vector4_id,
                         convert_boolean_vector4_id,
                         convert_integer_vector4_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after the id groups: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_vector4_w = nullptr;

  for (const char *id : {constant_float_id,
                         constant_color3_id,
                         constant_vector2_id,
                         "ND_constant_vector3",
                         constant_matrix33_id,
                         constant_matrix44_id,
                         frame_float_id,
                         time_float_id,
                         dot_float_id,
                         dot_color3_id,
                         dot_vector2_id,
                         dot_vector3_id,
                         dot_boolean_id,
                         dot_integer_id,
                         dot_matrix33_id,
                         dot_matrix44_id,
                         convert_float_color3_id,
                         convert_boolean_color3_id,
                         convert_integer_color3_id,
                         convert_boolean_float_id,
                         convert_integer_float_id,
                         convert_color3_vector3_id,
                         convert_color3_vector2_id,
                         convert_vector3_color3_id,
                         convert_vector2_color3_id,
                         convert_vector4_color3_id,
                         convert_float_vector3_id,
                         convert_float_vector2_id,
                         convert_boolean_vector2_id,
                         convert_boolean_vector3_id,
                         convert_integer_vector2_id,
                         convert_integer_vector3_id,
                         convert_vector2_vector3_id,
                         convert_vector3_vector2_id,
                         convert_vector4_vector3_id,
                         convert_vector4_vector2_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
