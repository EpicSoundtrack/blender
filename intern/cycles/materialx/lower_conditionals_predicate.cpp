/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX integer-predicate (...I) and boolean-predicate (...B)
 * conditionals (see lower_conditionals.cpp for the float-predicate siblings
 * and lower_switch.cpp for switch): value1/value2 are Int32 or Boolean
 * predicates, in1/in2 the typed arms. This file also hosts the family's
 * fused validate body, which graph.cpp's chain applied to every conditional
 * except the boolean-result trio (see validate_predicate_conditional). */
constexpr const char *ifgreater_float_i_id = "ND_ifgreater_floatI";
constexpr const char *ifgreatereq_float_i_id = "ND_ifgreatereq_floatI";
constexpr const char *ifequal_float_i_id = "ND_ifequal_floatI";
constexpr const char *ifgreater_integer_i_id = "ND_ifgreater_integerI";
constexpr const char *ifgreatereq_integer_i_id = "ND_ifgreatereq_integerI";
constexpr const char *ifequal_integer_i_id = "ND_ifequal_integerI";
constexpr const char *ifgreater_color3_i_id = "ND_ifgreater_color3I";
constexpr const char *ifgreatereq_color3_i_id = "ND_ifgreatereq_color3I";
constexpr const char *ifequal_color3_i_id = "ND_ifequal_color3I";
constexpr const char *ifgreater_color4_i_id = "ND_ifgreater_color4I";
constexpr const char *ifgreatereq_color4_i_id = "ND_ifgreatereq_color4I";
constexpr const char *ifequal_color4_i_id = "ND_ifequal_color4I";
constexpr const char *ifgreater_vector2_i_id = "ND_ifgreater_vector2I";
constexpr const char *ifgreatereq_vector2_i_id = "ND_ifgreatereq_vector2I";
constexpr const char *ifequal_vector2_i_id = "ND_ifequal_vector2I";
constexpr const char *ifgreater_vector3_i_id = "ND_ifgreater_vector3I";
constexpr const char *ifgreatereq_vector3_i_id = "ND_ifgreatereq_vector3I";
constexpr const char *ifequal_vector3_i_id = "ND_ifequal_vector3I";
constexpr const char *ifgreater_vector4_i_id = "ND_ifgreater_vector4I";
constexpr const char *ifgreatereq_vector4_i_id = "ND_ifgreatereq_vector4I";
constexpr const char *ifequal_vector4_i_id = "ND_ifequal_vector4I";
constexpr const char *ifgreater_boolean_i_id = "ND_ifgreater_booleanI";
constexpr const char *ifgreatereq_boolean_i_id = "ND_ifgreatereq_booleanI";
constexpr const char *ifequal_boolean_i_id = "ND_ifequal_booleanI";
constexpr const char *ifgreater_matrix33_i_id = "ND_ifgreater_matrix33I";
constexpr const char *ifgreatereq_matrix33_i_id = "ND_ifgreatereq_matrix33I";
constexpr const char *ifequal_matrix33_i_id = "ND_ifequal_matrix33I";
constexpr const char *ifgreater_matrix44_i_id = "ND_ifgreater_matrix44I";
constexpr const char *ifgreatereq_matrix44_i_id = "ND_ifgreatereq_matrix44I";
constexpr const char *ifequal_matrix44_i_id = "ND_ifequal_matrix44I";
constexpr const char *ifequal_float_b_id = "ND_ifequal_floatB";
constexpr const char *ifequal_integer_b_id = "ND_ifequal_integerB";
constexpr const char *ifequal_color3_b_id = "ND_ifequal_color3B";
constexpr const char *ifequal_color4_b_id = "ND_ifequal_color4B";
constexpr const char *ifequal_vector2_b_id = "ND_ifequal_vector2B";
constexpr const char *ifequal_vector3_b_id = "ND_ifequal_vector3B";
constexpr const char *ifequal_vector4_b_id = "ND_ifequal_vector4B";
constexpr const char *ifequal_boolean_b_id = "ND_ifequal_booleanB";
constexpr const char *ifequal_matrix33_b_id = "ND_ifequal_matrix33B";
constexpr const char *ifequal_matrix44_b_id = "ND_ifequal_matrix44B";

/* Plain float-predicate conditional ids: the fused validate body below also
 * admits them (lower_conditionals.cpp registers it for those ids). */
constexpr const char *ifgreater_float_id = "ND_ifgreater_float";
constexpr const char *ifgreatereq_float_id = "ND_ifgreatereq_float";
constexpr const char *ifequal_float_id = "ND_ifequal_float";
constexpr const char *ifgreater_integer_id = "ND_ifgreater_integer";
constexpr const char *ifgreatereq_integer_id = "ND_ifgreatereq_integer";
constexpr const char *ifequal_integer_id = "ND_ifequal_integer";
constexpr const char *ifgreater_color3_id = "ND_ifgreater_color3";
constexpr const char *ifgreatereq_color3_id = "ND_ifgreatereq_color3";
constexpr const char *ifequal_color3_id = "ND_ifequal_color3";
constexpr const char *ifgreater_boolean_id = "ND_ifgreater_boolean";
constexpr const char *ifgreatereq_boolean_id = "ND_ifgreatereq_boolean";
constexpr const char *ifequal_boolean_id = "ND_ifequal_boolean";
constexpr const char *ifgreater_vector2_id = "ND_ifgreater_vector2";
constexpr const char *ifgreatereq_vector2_id = "ND_ifgreatereq_vector2";
constexpr const char *ifequal_vector2_id = "ND_ifequal_vector2";
constexpr const char *ifgreater_vector3_id = "ND_ifgreater_vector3";
constexpr const char *ifgreatereq_vector3_id = "ND_ifgreatereq_vector3";
constexpr const char *ifequal_vector3_id = "ND_ifequal_vector3";
constexpr const char *ifgreater_color4_id = "ND_ifgreater_color4";
constexpr const char *ifgreatereq_color4_id = "ND_ifgreatereq_color4";
constexpr const char *ifequal_color4_id = "ND_ifequal_color4";
constexpr const char *ifgreater_vector4_id = "ND_ifgreater_vector4";
constexpr const char *ifgreatereq_vector4_id = "ND_ifgreatereq_vector4";
constexpr const char *ifequal_vector4_id = "ND_ifequal_vector4";
constexpr const char *ifgreater_matrix33_id = "ND_ifgreater_matrix33";
constexpr const char *ifgreatereq_matrix33_id = "ND_ifgreatereq_matrix33";
constexpr const char *ifequal_matrix33_id = "ND_ifequal_matrix33";
constexpr const char *ifgreater_matrix44_id = "ND_ifgreater_matrix44";
constexpr const char *ifgreatereq_matrix44_id = "ND_ifgreatereq_matrix44";
constexpr const char *ifequal_matrix44_id = "ND_ifequal_matrix44";

/* Non-family ids the integer-predicate word machinery reads on PRODUCER
 * nodes (their own lowering stays with the math/geometric families). */
constexpr const char *add_integer_id = "ND_add_integer";
constexpr const char *subtract_integer_id = "ND_subtract_integer";
constexpr const char *floor_integer_id = "ND_floor_integer";
constexpr const char *ceil_integer_id = "ND_ceil_integer";
constexpr const char *constant_integer_id = "ND_constant_integer";
constexpr const char *dot_integer_id = "ND_dot_integer";
constexpr const char *geompropvalue_integer_id = "ND_geompropvalue_integer";
constexpr const char *usd_primvar_reader_integer_id = "ND_UsdPrimvarReader_integer";

/* Family-local copies: graph.cpp keeps its own predicate originals for
 * matrix44_node_value() (which folds family producers while evaluating
 * matrix consumers of any nodedef) and the shared literal-payload admission
 * allow-lists. */
bool is_float_conditional(const string &nodedef)
{
  return nodedef == ifgreater_float_id || nodedef == ifgreatereq_float_id ||
         nodedef == ifequal_float_id;
}

bool is_integer_result_conditional(const string &nodedef)
{
  return nodedef == ifgreater_integer_id || nodedef == ifgreatereq_integer_id ||
         nodedef == ifequal_integer_id;
}

bool is_boolean_result_conditional(const string &nodedef)
{
  return nodedef == ifgreater_boolean_id || nodedef == ifgreatereq_boolean_id ||
         nodedef == ifequal_boolean_id;
}

bool is_color_conditional(const string &nodedef)
{
  return nodedef == ifgreater_color3_id || nodedef == ifgreatereq_color3_id ||
         nodedef == ifequal_color3_id;
}

bool is_vector2_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector2_id || nodedef == ifgreatereq_vector2_id ||
         nodedef == ifequal_vector2_id;
}

bool is_vector_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector3_id || nodedef == ifgreatereq_vector3_id ||
         nodedef == ifequal_vector3_id;
}

bool is_color4_conditional(const string &nodedef)
{
  return nodedef == ifgreater_color4_id || nodedef == ifgreatereq_color4_id ||
         nodedef == ifequal_color4_id;
}

bool is_vector4_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector4_id || nodedef == ifgreatereq_vector4_id ||
         nodedef == ifequal_vector4_id;
}

bool is_matrix33_conditional(const string &nodedef)
{
  return nodedef == ifgreater_matrix33_id || nodedef == ifgreatereq_matrix33_id ||
         nodedef == ifequal_matrix33_id;
}

bool is_matrix44_conditional(const string &nodedef)
{
  return nodedef == ifgreater_matrix44_id || nodedef == ifgreatereq_matrix44_id ||
         nodedef == ifequal_matrix44_id;
}

bool is_float_predicate_conditional(const string &nodedef)
{
  return is_float_conditional(nodedef) || is_color_conditional(nodedef) ||
         is_integer_result_conditional(nodedef) || is_vector2_conditional(nodedef) ||
         is_vector_conditional(nodedef) || is_color4_conditional(nodedef) ||
         is_vector4_conditional(nodedef) || is_matrix33_conditional(nodedef) ||
         is_matrix44_conditional(nodedef);
}

bool is_integer_predicate_conditional(const string &nodedef)
{
  return nodedef == ifgreater_float_i_id || nodedef == ifgreatereq_float_i_id ||
         nodedef == ifequal_float_i_id || nodedef == ifgreater_integer_i_id ||
         nodedef == ifgreatereq_integer_i_id || nodedef == ifequal_integer_i_id ||
         nodedef == ifgreater_color3_i_id || nodedef == ifgreatereq_color3_i_id ||
         nodedef == ifequal_color3_i_id || nodedef == ifgreater_color4_i_id ||
         nodedef == ifgreatereq_color4_i_id || nodedef == ifequal_color4_i_id ||
         nodedef == ifgreater_vector2_i_id || nodedef == ifgreatereq_vector2_i_id ||
         nodedef == ifequal_vector2_i_id || nodedef == ifgreater_vector3_i_id ||
         nodedef == ifgreatereq_vector3_i_id || nodedef == ifequal_vector3_i_id ||
         nodedef == ifgreater_vector4_i_id || nodedef == ifgreatereq_vector4_i_id ||
         nodedef == ifequal_vector4_i_id || nodedef == ifgreater_matrix33_i_id ||
         nodedef == ifgreatereq_matrix33_i_id || nodedef == ifequal_matrix33_i_id ||
         nodedef == ifgreater_matrix44_i_id || nodedef == ifgreatereq_matrix44_i_id ||
         nodedef == ifequal_matrix44_i_id || nodedef == ifgreater_boolean_i_id ||
         nodedef == ifgreatereq_boolean_i_id || nodedef == ifequal_boolean_i_id;
}

bool is_boolean_predicate_conditional(const string &nodedef)
{
  return nodedef == ifequal_float_b_id || nodedef == ifequal_integer_b_id ||
         nodedef == ifequal_color3_b_id || nodedef == ifequal_color4_b_id ||
         nodedef == ifequal_vector2_b_id || nodedef == ifequal_vector3_b_id ||
         nodedef == ifequal_vector4_b_id || nodedef == ifequal_matrix33_b_id ||
         nodedef == ifequal_matrix44_b_id || nodedef == ifequal_boolean_b_id;
}

bool is_conditional_with_integer_predicate(const string &nodedef)
{
  return nodedef == ifgreater_float_i_id || nodedef == ifgreater_integer_i_id ||
         nodedef == ifgreater_color3_i_id || nodedef == ifgreater_color4_i_id ||
         nodedef == ifgreater_vector2_i_id || nodedef == ifgreater_vector3_i_id ||
         nodedef == ifgreater_vector4_i_id || nodedef == ifgreater_matrix33_i_id ||
         nodedef == ifgreater_matrix44_i_id || nodedef == ifgreater_boolean_i_id;
}

bool is_conditional_with_integer_predicate_eq(const string &nodedef)
{
  return nodedef == ifgreatereq_float_i_id || nodedef == ifgreatereq_integer_i_id ||
         nodedef == ifgreatereq_color3_i_id || nodedef == ifgreatereq_color4_i_id ||
         nodedef == ifgreatereq_vector2_i_id || nodedef == ifgreatereq_vector3_i_id ||
         nodedef == ifgreatereq_vector4_i_id || nodedef == ifgreatereq_matrix33_i_id ||
         nodedef == ifgreatereq_matrix44_i_id || nodedef == ifgreatereq_boolean_i_id;
}

/* Integer-predicate conditionals whose result mixes its arms by the condition
 * scalar, so the condition may be a runtime comparison of connected operands. */
bool integer_predicate_accepts_runtime_condition(const Type output_type)
{
  return output_type == Type::Float || output_type == Type::Color3 ||
         output_type == Type::Color4 || output_type == Type::Vector2 ||
         output_type == Type::Vector3 || output_type == Type::Vector4;
}

/* An Integer-output integer predicate (ND_if*_integerI etc.) with a connected
 * or private-word predicate operand: its literal Integer arms are selected at
 * shader evaluation on the ".float" route (in2 + condition * (in1 - in2),
 * exact for |arm| < 2^24 since condition is exactly 0 or 1). */
bool integer_predicate_accepts_runtime_integer_result(const Type output_type)
{
  return output_type == Type::Integer;
}

/* A Boolean-output integer predicate (ND_if*_booleanI) with a connected or
 * private-word predicate operand: its result is the runtime condition itself
 * (exactly 0 or 1) on the ".float" route consumed by Boolean links. */
bool integer_predicate_accepts_runtime_boolean_result(const Type output_type)
{
  return output_type == Type::Boolean;
}

/* Number of integer predicate operands carried as the add-on's private exact
 * Int32 word attribute ("mx_private_words_value1/2"). */
size_t integer_predicate_private_words(const Node &node)
{
  return size_t(node.string_inputs.contains("mx_private_words_value1")) +
         size_t(node.string_inputs.contains("mx_private_words_value2"));
}

/* Exact decimal Int32 ("-2147483648" .. "2147483647", no padding or sign on 0). */
bool integer_private_fallback_value(const string &text, int *value)
{
  if (text.empty() || text.size() > 11) {
    return false;
  }
  size_t index = text[0] == '-' ? 1 : 0;
  if (index == text.size() || (text[index] == '0' && text.size() != 1)) {
    return false;
  }
  int64_t result = 0;
  for (; index < text.size(); index++) {
    if (text[index] < '0' || text[index] > '9') {
      return false;
    }
    result = result * 10 + (text[index] - '0');
  }
  result = text[0] == '-' ? -result : result;
  if (result < INT32_MIN || result > INT32_MAX) {
    return false;
  }
  *value = int(result);
  return true;
}

bool integer_predicate_private_words_descriptor_valid(const Node &node)
{
  const size_t words = integer_predicate_private_words(node);
  const auto exact_sha = [&](const char *key) {
    const auto value = node.string_inputs.find(key);
    return value != node.string_inputs.end() && value->second.size() == 64 &&
           std::all_of(value->second.begin(), value->second.end(), [](const char c) {
             return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
  };
  /* At most one absent-attribute fallback per word operand, an exact Int32
   * decimal or a nested reader's private word alias. */
  size_t fallbacks = 0;
  for (const char *operand : {"value1", "value2"}) {
    const auto value = node.string_inputs.find(string("mx_private_fallback_value_") + operand);
    const auto alias = node.string_inputs.find(string("mx_private_fallback_words_") + operand);
    if (value == node.string_inputs.end() && alias == node.string_inputs.end()) {
      continue;
    }
    if ((value != node.string_inputs.end() && alias != node.string_inputs.end()) ||
        !node.string_inputs.contains(string("mx_private_words_") + operand))
    {
      return false;
    }
    if (value != node.string_inputs.end()) {
      int parsed = 0;
      if (!integer_private_fallback_value(value->second, &parsed)) {
        return false;
      }
    }
    else if (alias->second.rfind("__mx_private_i32_words_", 0) != 0) {
      return false;
    }
    fallbacks++;
  }
  return words >= 1 && words <= 2 && node.string_inputs.size() == 2 + 2 * words + fallbacks &&
         exact_sha("mx_public_graph_sha256") && exact_sha("mx_projection_descriptor_sha256");
}

/* Exact Int32 -> (high, low) 16-bit words; high = floor(v / 65536), low in
 * [0, 65535]; both are exact in Float32. */
std::pair<float, float> integer_words(const int value)
{
  const int64_t integer = value;
  const int64_t high = integer >= 0 ? integer / 65536 : -((-integer + 65535) / 65536);
  return {float(high), float(integer - high * 65536)};
}

/* An Integer reader the add-on's private Int32 projection attests as an
 * ND_add_integer leaf ("mx_private_words_out" + provenance): it reads its
 * exact (high, low) word attribute, never the one-Float32 attribute. */
bool is_integer_word_leaf(const Node &node)
{
  return (node.nodedef == geompropvalue_integer_id ||
          node.nodedef == usd_primvar_reader_integer_id) &&
         node.string_inputs.contains("mx_private_words_out");
}

/* An ND_add_integer with a runtime operand (a word leaf or another varying
 * add), lowered by the math family to exact 16-bit word arithmetic. */
bool is_varying_add_integer(const Node &node)
{
  return node.nodedef == add_integer_id && !node.links.empty();
}

/* Family-local copy of the math family's literal integer fold (the original
 * stays in graph.cpp); its two guarded map reads are checked here so the
 * family file carries no unguarded lookups (fail-closed on the inputs the
 * admission checks already authenticated). */
bool integer_math_literal_result(const Node &node, int *result)
{
  if (node.nodedef == add_integer_id || node.nodedef == subtract_integer_id) {
    const int *in1 = ResolveContext::find(node.int_inputs, "in1");
    const int *in2 = ResolveContext::find(node.int_inputs, "in2");
    if (in1 == nullptr || in2 == nullptr) {
      return false;
    }
    const long long a = static_cast<long long>(*in1);
    const long long b = static_cast<long long>(*in2);
    const long long value = node.nodedef == add_integer_id ? a + b : a - b;
    if (node.nodedef == add_integer_id) {
      /* MaterialX Int32 add wraps (two's complement; measured behavior). */
      *result = int32_t(uint32_t(*in1) + uint32_t(*in2));
      return true;
    }
    if (value < INT_MIN || value > INT_MAX) {
      return false;
    }
    *result = int(value);
    return true;
  }
  const float *in = ResolveContext::find(node.inputs, "in");
  if (in == nullptr) {
    return false;
  }
  const double rounded = node.nodedef == floor_integer_id ? std::floor(double(*in)) :
                         node.nodedef == ceil_integer_id  ? std::ceil(double(*in)) :
                                                            std::round(double(*in));
  if (rounded < INT_MIN || rounded > INT_MAX) {
    return false;
  }
  *result = int(rounded);
  return true;
}

float integer_predicate_condition_value(const string &nodedef, const int value1, const int value2)
{
  if (is_conditional_with_integer_predicate(nodedef)) {
    return value1 > value2 ? 1.0f : 0.0f;
  }
  if (is_conditional_with_integer_predicate_eq(nodedef)) {
    return value1 >= value2 ? 1.0f : 0.0f;
  }
  return value1 == value2 ? 1.0f : 0.0f;
}

Type integer_predicate_conditional_output_type(const string &nodedef)
{
  if (nodedef == ifgreater_integer_i_id || nodedef == ifgreatereq_integer_i_id ||
      nodedef == ifequal_integer_i_id)
  {
    return Type::Integer;
  }
  if (nodedef == ifgreater_boolean_i_id || nodedef == ifgreatereq_boolean_i_id ||
      nodedef == ifequal_boolean_i_id)
  {
    return Type::Boolean;
  }
  if (nodedef == ifgreater_color3_i_id || nodedef == ifgreatereq_color3_i_id ||
      nodedef == ifequal_color3_i_id)
  {
    return Type::Color3;
  }
  if (nodedef == ifgreater_color4_i_id || nodedef == ifgreatereq_color4_i_id ||
      nodedef == ifequal_color4_i_id)
  {
    return Type::Color4;
  }
  if (nodedef == ifgreater_vector2_i_id || nodedef == ifgreatereq_vector2_i_id ||
      nodedef == ifequal_vector2_i_id)
  {
    return Type::Vector2;
  }
  if (nodedef == ifgreater_vector3_i_id || nodedef == ifgreatereq_vector3_i_id ||
      nodedef == ifequal_vector3_i_id)
  {
    return Type::Vector3;
  }
  if (nodedef == ifgreater_vector4_i_id || nodedef == ifgreatereq_vector4_i_id ||
      nodedef == ifequal_vector4_i_id)
  {
    return Type::Vector4;
  }
  if (nodedef == ifgreater_matrix33_i_id || nodedef == ifgreatereq_matrix33_i_id ||
      nodedef == ifequal_matrix33_i_id)
  {
    return Type::Matrix33;
  }
  if (nodedef == ifgreater_matrix44_i_id || nodedef == ifgreatereq_matrix44_i_id ||
      nodedef == ifequal_matrix44_i_id)
  {
    return Type::Matrix44;
  }
  return Type::Float;
}

Type boolean_predicate_conditional_output_type(const string &nodedef)
{
  if (nodedef == ifequal_integer_b_id) {
    return Type::Integer;
  }
  if (nodedef == ifequal_boolean_b_id) {
    return Type::Boolean;
  }
  if (nodedef == ifequal_color3_b_id) {
    return Type::Color3;
  }
  if (nodedef == ifequal_color4_b_id) {
    return Type::Color4;
  }
  if (nodedef == ifequal_vector2_b_id) {
    return Type::Vector2;
  }
  if (nodedef == ifequal_vector3_b_id) {
    return Type::Vector3;
  }
  if (nodedef == ifequal_vector4_b_id) {
    return Type::Vector4;
  }
  if (nodedef == ifequal_matrix33_b_id) {
    return Type::Matrix33;
  }
  if (nodedef == ifequal_matrix44_b_id) {
    return Type::Matrix44;
  }
  return Type::Float;
}

Type float_predicate_conditional_output_type(const string &nodedef)
{
  if (is_integer_result_conditional(nodedef)) {
    return Type::Integer;
  }
  if (is_boolean_result_conditional(nodedef)) {
    return Type::Boolean;
  }
  if (is_color_conditional(nodedef)) {
    return Type::Color3;
  }
  if (is_vector2_conditional(nodedef)) {
    return Type::Vector2;
  }
  if (is_vector_conditional(nodedef)) {
    return Type::Vector3;
  }
  if (is_color4_conditional(nodedef)) {
    return Type::Color4;
  }
  if (is_vector4_conditional(nodedef)) {
    return Type::Vector4;
  }
  if (is_matrix33_conditional(nodedef)) {
    return Type::Matrix33;
  }
  if (is_matrix44_conditional(nodedef)) {
    return Type::Matrix44;
  }
  return Type::Float;
}

bool finite_matrix44_value(const std::array<float, 16> &m)
{
  return std::all_of(
      m.begin(), m.end(), [](const float component) { return std::isfinite(component); });
}

/* Family-local copies of graph.cpp's matrix literal encoders (the originals
 * stay for the matrix-family arithmetic fold). */
Transform transform_from_matrix33(const std::array<float, 9> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[3], value[6], 0.0f);
  transform.y = make_float4(value[1], value[4], value[7], 0.0f);
  transform.z = make_float4(value[2], value[5], value[8], 0.0f);
  return transform;
}

Transform transform_from_matrix44(const std::array<float, 16> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[4], value[8], value[12]);
  transform.y = make_float4(value[1], value[5], value[9], value[13]);
  transform.z = make_float4(value[2], value[6], value[10], value[14]);
  return transform;
}

}  // namespace

/* The family's fused validate body, moved whole from graph.cpp's chain: one
 * branch admitted every float-predicate conditional (except the
 * boolean-result trio, which is absent from is_float_predicate_conditional
 * and keeps its own branch in lower_conditionals.cpp) plus all integer- and
 * boolean-predicate conditionals. lower_conditionals.cpp declares and
 * registers this same function for the plain ids it owns, so the body exists
 * once (the alternative was a 200-line verbatim duplicate). */
bool validate_predicate_conditional(const Node &node, const ValidateContext &ctx)
{
  const bool integer_predicate = is_integer_predicate_conditional(node.nodedef);
  const bool boolean_predicate = is_boolean_predicate_conditional(node.nodedef);
  const Type output_type = integer_predicate ?
                               integer_predicate_conditional_output_type(node.nodedef) :
                           boolean_predicate ?
                               boolean_predicate_conditional_output_type(node.nodedef) :
                               float_predicate_conditional_output_type(node.nodedef);
  const auto output = node.outputs.find("out");
  const auto valid_predicate_operand = [&](const char *name) {
    if (integer_predicate) {
      const auto literal = node.int_inputs.find(name);
      const auto link = node.links.find(name);
      if (const auto words = node.string_inputs.find(string("mx_private_words_") + name);
          words != node.string_inputs.end())
      {
        /* Exact private Int32 word attribute (see the reader). */
        const auto original = node.string_inputs.find(string("mx_public_geomprop_") + name);
        return literal == node.int_inputs.end() && link == node.links.end() &&
               (integer_predicate_accepts_runtime_condition(output_type) ||
                integer_predicate_accepts_runtime_integer_result(output_type) ||
                integer_predicate_accepts_runtime_boolean_result(output_type)) &&
               words->second.rfind("__mx_private_i32_words_", 0) == 0 &&
               original != node.string_inputs.end() && !original->second.empty();
      }
      if (link != node.links.end() && integer_predicate_private_words(node) != 0) {
        /* Beside a word operand any Integer producer is admitted: a literal
         * ND_constant_integer / ND_dot_integer folds to exact words, other
         * producers are split from their Float route in the shader. */
        return literal == node.int_inputs.end() && ctx.valid_link(link->second, Type::Integer);
      }
      if (link != node.links.end()) {
        /* A connected integer predicate operand (e.g. a geompropvalue_integer
         * bound against ND_constant_integer; measured support) compares at
         * shader evaluation; only value-arm outputs mixed by the condition
         * accept it. */
        return literal == node.int_inputs.end() &&
               (integer_predicate_accepts_runtime_condition(output_type) ||
                integer_predicate_accepts_runtime_integer_result(output_type) ||
                integer_predicate_accepts_runtime_boolean_result(output_type)) &&
               ctx.valid_link(link->second, Type::Integer);
      }
      return literal != node.int_inputs.end();
    }
    if (output_type == Type::Matrix33 || output_type == Type::Matrix44) {
      if (boolean_predicate) {
        const auto literal = node.int_inputs.find(name);
        return literal != node.int_inputs.end() && !node.links.contains(name) &&
               (literal->second == 0 || literal->second == 1);
      }
      const auto literal = node.inputs.find(name);
      return literal != node.inputs.end() && !node.links.contains(name) &&
             std::isfinite(literal->second);
    }
    if (output_type == Type::Boolean && !boolean_predicate) {
      const auto literal = node.inputs.find(name);
      const auto link = node.links.find(name);
      return (literal != node.inputs.end()) != (link != node.links.end()) &&
             (literal == node.inputs.end() ? ctx.valid_link(link->second, Type::Float) :
                                             std::isfinite(literal->second));
    }
    if (boolean_predicate) {
      const auto literal = node.int_inputs.find(name);
      const auto link = node.links.find(name);
      return (literal != node.int_inputs.end()) != (link != node.links.end()) &&
             (literal == node.int_inputs.end() ?
                  ctx.valid_link(link->second, Type::Boolean) :
                  (literal->second == 0 || literal->second == 1));
    }
    const auto literal = node.inputs.find(name);
    const auto link = node.links.find(name);
    return (literal != node.inputs.end()) != (link != node.links.end()) &&
           (literal == node.inputs.end() ? ctx.valid_link(link->second, Type::Float) :
                                           std::isfinite(literal->second));
  };
  const auto valid_value_operand = [&](const char *name) {
    const auto link = node.links.find(name);
    if (output_type == Type::Boolean) {
      return !node.int_inputs.contains(name) && link == node.links.end();
    }
    if (output_type == Type::Integer) {
      const auto literal = node.int_inputs.find(name);
      return literal != node.int_inputs.end() && link == node.links.end();
    }
    if (output_type == Type::Float) {
      const auto literal = node.inputs.find(name);
      return (literal != node.inputs.end()) != (link != node.links.end()) &&
             (literal == node.inputs.end() ? ctx.valid_link(link->second, output_type) :
                                             std::isfinite(literal->second));
    }
    if (output_type == Type::Color3) {
      const auto literal = node.color3_inputs.find(name);
      return (literal != node.color3_inputs.end()) != (link != node.links.end()) &&
             (literal == node.color3_inputs.end() ? ctx.valid_link(link->second, output_type) :
                                                    ctx.finite(literal->second));
    }
    if (output_type == Type::Vector2) {
      const auto literal = node.vector2_inputs.find(name);
      return (literal != node.vector2_inputs.end()) != (link != node.links.end()) &&
             (literal == node.vector2_inputs.end() ? ctx.valid_link(link->second, output_type) :
                                                     ctx.finite(literal->second));
    }
    if (output_type == Type::Vector3) {
      const auto literal = node.vector3_inputs.find(name);
      return (literal != node.vector3_inputs.end()) != (link != node.links.end()) &&
             (literal == node.vector3_inputs.end() ? ctx.valid_link(link->second, output_type) :
                                                     ctx.finite(literal->second));
    }
    if (output_type == Type::Vector4) {
      const auto literal = node.vector4_inputs.find(name);
      return (literal != node.vector4_inputs.end()) != (link != node.links.end()) &&
             (literal == node.vector4_inputs.end() ? ctx.valid_link(link->second, output_type) :
                                                     ctx.finite(literal->second));
    }
    if (output_type == Type::Matrix33) {
      const auto literal = node.matrix33_inputs.find(name);
      return literal != node.matrix33_inputs.end() && link == node.links.end() &&
             std::all_of(literal->second.begin(),
                         literal->second.end(),
                         [](const float component) { return std::isfinite(component); });
    }
    if (output_type == Type::Matrix44) {
      const auto literal = node.matrix44_inputs.find(name);
      return literal != node.matrix44_inputs.end() && link == node.links.end() &&
             finite_matrix44_value(literal->second);
    }
    const auto literal = node.float4_inputs.find(name);
    return (literal != node.float4_inputs.end()) != (link != node.links.end()) &&
           (literal == node.float4_inputs.end() ? ctx.valid_link(link->second, output_type) :
                                                  ctx.finite(literal->second));
  };
  const size_t expected_float_literals =
      size_t(!integer_predicate && !boolean_predicate && node.inputs.contains("value1")) +
      size_t(!integer_predicate && !boolean_predicate && node.inputs.contains("value2")) +
      size_t(output_type == Type::Float && node.inputs.contains("in1")) +
      size_t(output_type == Type::Float && node.inputs.contains("in2"));
  const size_t expected_integer_literals =
      size_t(integer_predicate && node.int_inputs.contains("value1")) +
      size_t(integer_predicate && node.int_inputs.contains("value2")) +
      size_t(boolean_predicate && node.int_inputs.contains("value1")) +
      size_t(boolean_predicate && node.int_inputs.contains("value2")) +
      size_t(output_type == Type::Integer && node.int_inputs.contains("in1")) +
      size_t(output_type == Type::Integer && node.int_inputs.contains("in2"));
  const size_t expected_color3_literals = size_t(output_type == Type::Color3 &&
                                                 node.color3_inputs.contains("in1")) +
                                          size_t(output_type == Type::Color3 &&
                                                 node.color3_inputs.contains("in2"));
  const size_t expected_vector2_literals = size_t(output_type == Type::Vector2 &&
                                                  node.vector2_inputs.contains("in1")) +
                                           size_t(output_type == Type::Vector2 &&
                                                  node.vector2_inputs.contains("in2"));
  const size_t expected_vector3_literals = size_t(output_type == Type::Vector3 &&
                                                  node.vector3_inputs.contains("in1")) +
                                           size_t(output_type == Type::Vector3 &&
                                                  node.vector3_inputs.contains("in2"));
  const size_t expected_color4_literals = size_t(output_type == Type::Color4 &&
                                                 node.float4_inputs.contains("in1")) +
                                          size_t(output_type == Type::Color4 &&
                                                 node.float4_inputs.contains("in2"));
  const size_t expected_vector4_literals = size_t(output_type == Type::Vector4 &&
                                                  node.vector4_inputs.contains("in1")) +
                                           size_t(output_type == Type::Vector4 &&
                                                  node.vector4_inputs.contains("in2"));
  const size_t expected_matrix33_literals = size_t(output_type == Type::Matrix33 &&
                                                   node.matrix33_inputs.contains("in1")) +
                                            size_t(output_type == Type::Matrix33 &&
                                                   node.matrix33_inputs.contains("in2"));
  const size_t expected_matrix44_literals = size_t(output_type == Type::Matrix44 &&
                                                   node.matrix44_inputs.contains("in1")) +
                                            size_t(output_type == Type::Matrix44 &&
                                                   node.matrix44_inputs.contains("in2"));
  const size_t expected_total_operands = output_type == Type::Boolean ? 2 : 4;
  if (!valid_predicate_operand("value1") || !valid_predicate_operand("value2") ||
      !valid_value_operand("in1") || !valid_value_operand("in2") ||
      node.inputs.size() != expected_float_literals ||
      node.color3_inputs.size() != expected_color3_literals ||
      node.vector2_inputs.size() != expected_vector2_literals ||
      node.vector3_inputs.size() != expected_vector3_literals ||
      node.float4_inputs.size() != expected_color4_literals ||
      node.vector4_inputs.size() != expected_vector4_literals ||
      node.matrix33_inputs.size() != expected_matrix33_literals ||
      node.matrix44_inputs.size() != expected_matrix44_literals ||
      node.links.size() !=
          expected_total_operands - expected_float_literals - expected_color3_literals -
              expected_vector2_literals - expected_vector3_literals - expected_color4_literals -
              expected_vector4_literals - expected_matrix33_literals -
              expected_matrix44_literals - expected_integer_literals -
              (integer_predicate ? integer_predicate_private_words(node) : 0) ||
      node.int_inputs.size() != expected_integer_literals ||
      !(node.string_inputs.empty() ||
        (integer_predicate && integer_predicate_private_words_descriptor_valid(node))) ||
      !node.asset_inputs.empty() || output == node.outputs.end() ||
      output->second != output_type || node.outputs.size() != 1)
  {
    return false;
  }
  return true;
}

namespace {

/* The integer-predicate condition network: the exact word comparison for
 * attested private-word operands, the runtime float comparison for connected
 * operands, and the literal fold otherwise. Moved from the creation pass's
 * hoisted C1061 adapter region. */
bool lower_create_integer_predicate_condition(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (integer_predicate_private_words(node) != 0) {
    /* Exact Int32 comparison on 16-bit words (the attested private-
     * projection route). A word operand reads its private float3 attribute
     * (x = high, y = low); a literal or ND_constant_integer operand is split
     * exactly. No Int32 is ever rounded to one Float32. */
    bool failed = false;
    const auto make_math = [&](const string &suffix, const NodeMathType type) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + ".i32." + suffix;
      math->set_math_type(type);
      math->set_use_clamp(false);
      ctx.lowered_nodes.emplace(math->name, math);
      return math;
    };
    const auto words = [&](const char *operand) -> std::pair<ShaderOutput *, ShaderOutput *> {
      if (const auto alias = node.string_inputs.find(string("mx_private_words_") + operand);
          alias != node.string_inputs.end())
      {
        AttributeNode *attribute = graph->create_node<AttributeNode>();
        attribute->set_use_materialx_exact(true);
        attribute->name = node.name + ".i32." + operand + ".attribute";
        attribute->set_attribute(ustring(alias->second));
        ctx.lowered_nodes.emplace(attribute->name, attribute);
        SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
        separate->name = node.name + ".i32." + operand + ".separate";
        ctx.lowered_nodes.emplace(separate->name, separate);
        graph->connect(attribute->output("Vector"), separate->input("Vector"));
        const auto fallback_value = node.string_inputs.find(
            string("mx_private_fallback_value_") + operand);
        const auto fallback_alias = node.string_inputs.find(
            string("mx_private_fallback_words_") + operand);
        if (fallback_value == node.string_inputs.end() &&
            fallback_alias == node.string_inputs.end())
        {
          return {separate->output("X"), separate->output("Y")};
        }
        /* The projection creates no word attribute where the reader's
         * attribute is absent; select the reader's fallback words there, as
         * the two-reader form: a second reader of the alias with fallback 1
         * agrees in Alpha wherever the words exist and exceeds the first
         * (fallback 0, words (0, 0)) by exactly 1 where they do not, so
         * word = W0 + absent * fallback_word (exact). */
        attribute->set_use_fallback(true);
        attribute->set_fallback_color(zero_float3());
        attribute->set_fallback_alpha(0.0f);
        AttributeNode *one = graph->create_node<AttributeNode>();
        one->set_use_materialx_exact(true);
        one->name = node.name + ".i32." + operand + ".attribute_one";
        one->set_attribute(ustring(alias->second));
        one->set_use_fallback(true);
        one->set_fallback_color(one_float3());
        one->set_fallback_alpha(1.0f);
        ctx.lowered_nodes.emplace(one->name, one);
        MathNode *absent = make_math(string(operand) + ".absent", NODE_MATH_SUBTRACT);
        graph->connect(one->output("Alpha"), absent->input("Value1"));
        graph->connect(attribute->output("Alpha"), absent->input("Value2"));
        std::pair<ShaderOutput *, ShaderOutput *> fallback_words;
        if (fallback_value != node.string_inputs.end()) {
          int integer = 0;
          integer_private_fallback_value(fallback_value->second, &integer);
          const std::pair<float, float> split = integer_words(integer);
          ValueNode *high = graph->create_node<ValueNode>();
          high->name = node.name + ".i32." + operand + ".fallback_high";
          high->set_value(split.first);
          ctx.lowered_nodes.emplace(high->name, high);
          ValueNode *low = graph->create_node<ValueNode>();
          low->name = node.name + ".i32." + operand + ".fallback_low";
          low->set_value(split.second);
          ctx.lowered_nodes.emplace(low->name, low);
          fallback_words = {high->output("Value"), low->output("Value")};
        }
        else {
          /* Nested reader (literal default 0): its own absent words are (0, 0). */
          AttributeNode *nested = graph->create_node<AttributeNode>();
          nested->set_use_materialx_exact(true);
          nested->name = node.name + ".i32." + operand + ".fallback_attribute";
          nested->set_attribute(ustring(fallback_alias->second));
          ctx.lowered_nodes.emplace(nested->name, nested);
          SeparateXYZNode *nested_words = graph->create_node<SeparateXYZNode>();
          nested_words->name = node.name + ".i32." + operand + ".fallback_separate";
          ctx.lowered_nodes.emplace(nested_words->name, nested_words);
          graph->connect(nested->output("Vector"), nested_words->input("Vector"));
          fallback_words = {nested_words->output("X"), nested_words->output("Y")};
        }
        ShaderOutput *selected[2];
        const char *parts[2] = {"high", "low"};
        ShaderOutput *read[2] = {separate->output("X"), separate->output("Y")};
        ShaderOutput *fallback[2] = {fallback_words.first, fallback_words.second};
        for (int i = 0; i < 2; i++) {
          MathNode *scaled = make_math(string(operand) + ".fallback_" + parts[i] + "_absent",
                                       NODE_MATH_MULTIPLY);
          graph->connect(absent->output("Value"), scaled->input("Value1"));
          graph->connect(fallback[i], scaled->input("Value2"));
          MathNode *word = make_math(string(operand) + ".selected_" + parts[i], NODE_MATH_ADD);
          graph->connect(read[i], word->input("Value1"));
          graph->connect(scaled->output("Value"), word->input("Value2"));
          selected[i] = word->output("Value");
        }
        return {selected[0], selected[1]};
      }
      int integer = 0;
      if (const auto link = node.links.find(operand); link != node.links.end()) {
        const Node *const *source_entry = ctx.require(
            ctx.nodes_by_name, link->second.source_node, node, "link source");
        if (source_entry == nullptr) {
          failed = true;
          return {nullptr, nullptr};
        }
        const Node &source_node = **source_entry;
        /* A word leaf or varying ND_add_integer producer exposes its exact
         * words; a literal ND_add_integer folds (wrapped) to words. */
        const auto high = ctx.lowered_nodes.find(link->second.source_node + ".i32.high");
        const auto low = ctx.lowered_nodes.find(link->second.source_node + ".i32.low");
        if ((is_integer_word_leaf(source_node) || is_varying_add_integer(source_node)) &&
            high != ctx.lowered_nodes.end() && low != ctx.lowered_nodes.end())
        {
          return {high->second->output("Value"), low->second->output("Value")};
        }
        if (source_node.nodedef == add_integer_id && source_node.links.empty() &&
            integer_math_literal_result(source_node, &integer))
        {
          const std::pair<float, float> split = integer_words(integer);
          ValueNode *high_value = graph->create_node<ValueNode>();
          high_value->name = node.name + ".i32." + operand + ".high";
          high_value->set_value(split.first);
          ctx.lowered_nodes.emplace(high_value->name, high_value);
          ValueNode *low_value = graph->create_node<ValueNode>();
          low_value->name = node.name + ".i32." + operand + ".low";
          low_value->set_value(split.second);
          ctx.lowered_nodes.emplace(low_value->name, low_value);
          return {high_value->output("Value"), low_value->output("Value")};
        }
        const char *literal_port = source_node.nodedef == constant_integer_id ? "value" :
                                   source_node.nodedef == dot_integer_id      ? "in" :
                                                                                nullptr;
        const int *literal_value = literal_port == nullptr ?
                                       nullptr :
                                       ResolveContext::find(source_node.int_inputs, literal_port);
        if (literal_port == nullptr || !source_node.links.empty() || literal_value == nullptr) {
          /* Runtime producer: split its Float route (exact while |v| < 2^24,
           * the same range the previous one-Float32 comparison had). The
           * connect pass wires the producer into the pass-through. */
          MathNode *pass = graph->create_node<MathNode>();
          pass->name = node.name +
                       (string(operand) == "value1" ? ".condition.a" : ".condition.b");
          pass->set_math_type(NODE_MATH_ADD);
          pass->set_value2(0.0f);
          ctx.lowered_nodes.emplace(pass->name, pass);
          MathNode *scaled = make_math(string(operand) + ".scaled", NODE_MATH_MULTIPLY);
          graph->connect(pass->output("Value"), scaled->input("Value1"));
          scaled->set_value2(1.0f / 65536.0f);
          MathNode *high = make_math(string(operand) + ".high", NODE_MATH_FLOOR);
          graph->connect(scaled->output("Value"), high->input("Value1"));
          MathNode *high_part = make_math(string(operand) + ".high_part", NODE_MATH_MULTIPLY);
          graph->connect(high->output("Value"), high_part->input("Value1"));
          high_part->set_value2(65536.0f);
          MathNode *low = make_math(string(operand) + ".low", NODE_MATH_SUBTRACT);
          graph->connect(pass->output("Value"), low->input("Value1"));
          graph->connect(high_part->output("Value"), low->input("Value2"));
          return {high->output("Value"), low->output("Value")};
        }
        integer = *literal_value;
      }
      else {
        const int *literal = ctx.require(node.int_inputs, operand, node, "input");
        if (literal == nullptr) {
          failed = true;
          return {nullptr, nullptr};
        }
        integer = *literal;
      }
      const std::pair<float, float> split = integer_words(integer);
      ValueNode *high = graph->create_node<ValueNode>();
      high->name = node.name + ".i32." + operand + ".high";
      high->set_value(split.first);
      ctx.lowered_nodes.emplace(high->name, high);
      ValueNode *low = graph->create_node<ValueNode>();
      low->name = node.name + ".i32." + operand + ".low";
      low->set_value(split.second);
      ctx.lowered_nodes.emplace(low->name, low);
      return {high->output("Value"), low->output("Value")};
    };
    const auto lhs = words("value1");
    const auto rhs = words("value2");
    if (failed) {
      return false;
    }
    const auto binary = [&](const string &suffix,
                            const NodeMathType type,
                            ShaderOutput *first,
                            ShaderOutput *second) {
      MathNode *math = make_math(suffix, type);
      graph->connect(first, math->input("Value1"));
      graph->connect(second, math->input("Value2"));
      return math->output("Value");
    };
    const auto one_minus = [&](const string &suffix, ShaderOutput *value) {
      MathNode *math = make_math(suffix, NODE_MATH_SUBTRACT);
      math->set_value1(1.0f);
      graph->connect(value, math->input("Value2"));
      return math->output("Value");
    };
    ShaderOutput *hi_greater = binary("hi_gt", NODE_MATH_GREATER_THAN, lhs.first, rhs.first);
    ShaderOutput *hi_less = binary("hi_lt", NODE_MATH_LESS_THAN, lhs.first, rhs.first);
    ShaderOutput *hi_equal = one_minus(
        "hi_eq", binary("hi_order", NODE_MATH_MAXIMUM, hi_greater, hi_less));
    ShaderOutput *lo_greater = binary("lo_gt", NODE_MATH_GREATER_THAN, lhs.second, rhs.second);
    ShaderOutput *lo_less = binary("lo_lt", NODE_MATH_LESS_THAN, lhs.second, rhs.second);
    ShaderOutput *lo_equal = one_minus(
        "lo_eq", binary("lo_order", NODE_MATH_MAXIMUM, lo_greater, lo_less));
    ShaderOutput *equal = binary("equal", NODE_MATH_MULTIPLY, hi_equal, lo_equal);
    ShaderOutput *greater = binary(
        "greater",
        NODE_MATH_MAXIMUM,
        hi_greater,
        binary("lo_gt_when_hi_eq", NODE_MATH_MULTIPLY, hi_equal, lo_greater));
    ShaderOutput *selected = is_conditional_with_integer_predicate(node.nodedef) ?
                                 greater :
                             is_conditional_with_integer_predicate_eq(node.nodedef) ?
                                 binary("greater_equal", NODE_MATH_MAXIMUM, greater, equal) :
                                 equal;
    MathNode *condition = graph->create_node<MathNode>();
    condition->name = node.name + ".condition";
    condition->set_math_type(NODE_MATH_MULTIPLY);
    condition->set_use_clamp(false);
    condition->set_value2(1.0f);
    graph->connect(selected, condition->input("Value1"));
    ctx.lowered_nodes.emplace(condition->name, condition);
  }
  else if (node.links.contains("value1") || node.links.contains("value2")) {
    /* Runtime comparison (validate() admits links only for arm-mixing
     * outputs). Integers reach Cycles as floats through their ".float"
     * route; the operands of one predicate share that encoding, so the
     * float comparison has MaterialX's integer outcome for every value the
     * route represents. The final node is "<name>.condition" (0 or 1); the
     * connect pass wires the linked operands into "<name>.condition.a/.b". */
    const auto operand = [&](const char *name, const char *suffix) {
      MathNode *passthrough = graph->create_node<MathNode>();
      passthrough->name = node.name + suffix;
      passthrough->set_math_type(NODE_MATH_ADD);
      passthrough->set_value2(0.0f);
      if (const auto literal = node.int_inputs.find(name); literal != node.int_inputs.end()) {
        passthrough->set_value1(float(literal->second));
      }
      ctx.lowered_nodes.emplace(passthrough->name, passthrough);
      return passthrough;
    };
    MathNode *a = operand("value1", ".condition.a");
    MathNode *b = operand("value2", ".condition.b");
    MathNode *condition = graph->create_node<MathNode>();
    condition->name = node.name + ".condition";
    if (is_conditional_with_integer_predicate(node.nodedef)) {
      /* ifgreater: value1 > value2 */
      condition->set_math_type(NODE_MATH_GREATER_THAN);
      graph->connect(a->output("Value"), condition->input("Value1"));
      graph->connect(b->output("Value"), condition->input("Value2"));
    }
    else if (is_conditional_with_integer_predicate_eq(node.nodedef)) {
      /* ifgreatereq: value1 >= value2 == !(value1 < value2) */
      MathNode *less = graph->create_node<MathNode>();
      less->name = node.name + ".condition.less";
      less->set_math_type(NODE_MATH_LESS_THAN);
      graph->connect(a->output("Value"), less->input("Value1"));
      graph->connect(b->output("Value"), less->input("Value2"));
      condition->set_math_type(NODE_MATH_SUBTRACT);
      condition->set_value1(1.0f);
      graph->connect(less->output("Value"), condition->input("Value2"));
      ctx.lowered_nodes.emplace(less->name, less);
    }
    else {
      /* ifequal: exact equality (COMPARE with zero epsilon). */
      condition->set_math_type(NODE_MATH_COMPARE);
      condition->set_value3(0.0f);
      graph->connect(a->output("Value"), condition->input("Value1"));
      graph->connect(b->output("Value"), condition->input("Value2"));
    }
    ctx.lowered_nodes.emplace(condition->name, condition);
  }
  else {
    const int *value1 = ctx.require(node.int_inputs, "value1", node, "input");
    const int *value2 = ctx.require(node.int_inputs, "value2", node, "input");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    ValueNode *condition = graph->create_node<ValueNode>();
    condition->name = node.name + ".condition";
    condition->set_value(integer_predicate_condition_value(node.nodedef, *value1, *value2));
    ctx.lowered_nodes.emplace(condition->name, condition);
  }
  return true;
}

/* The typed result nodes for an integer-predicate conditional, moved from
 * the second hoisted creation branch (it ran right after the condition
 * network above and `continue`d). */
bool lower_create_integer_predicate_result(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const Type output_type = integer_predicate_conditional_output_type(node.nodedef);
  const bool runtime_integer_result = integer_predicate_accepts_runtime_integer_result(
                                          output_type) &&
                                      (node.links.contains("value1") ||
                                       node.links.contains("value2") ||
                                       integer_predicate_private_words(node) != 0);
  if (integer_predicate_accepts_runtime_boolean_result(output_type) &&
      (node.links.contains("value1") || node.links.contains("value2") ||
       integer_predicate_private_words(node) != 0))
  {
    /* The Boolean result is the runtime condition; the connect pass wires
     * "<name>.condition" into Value1 (+ 0). */
    MathNode *as_float = graph->create_node<MathNode>();
    as_float->name = node.name + ".float";
    as_float->set_math_type(NODE_MATH_ADD);
    as_float->set_use_clamp(false);
    as_float->set_value2(0.0f);
    ctx.lowered_nodes.emplace(as_float->name, as_float);
    ctx.lowered_nodes.emplace(node.name, as_float);
    return true;
  }
  if (runtime_integer_result) {
    /* See integer_predicate_accepts_runtime_integer_result(). The connect
     * pass wires "<name>.condition" into Value1. */
    const int *in1 = ctx.require(node.int_inputs, "in1", node, "input");
    const int *in2 = ctx.require(node.int_inputs, "in2", node, "input");
    if (in1 == nullptr || in2 == nullptr) {
      return false;
    }
    MathNode *select = graph->create_node<MathNode>();
    select->name = node.name + ".float";
    select->set_math_type(NODE_MATH_MULTIPLY_ADD);
    select->set_use_clamp(false);
    select->set_value2(float(*in1) - float(*in2));
    select->set_value3(float(*in2));
    ctx.lowered_nodes.emplace(select->name, select);
    ctx.lowered_nodes.emplace(node.name, select);
    return true;
  }
  /* Boolean/Integer/Matrix outputs otherwise fold statically: validate()
   * admits only literal predicate operands for them. */
  float static_condition = 0.0f;
  if (!integer_predicate_accepts_runtime_condition(output_type)) {
    const int *value1 = ctx.require(node.int_inputs, "value1", node, "input");
    const int *value2 = ctx.require(node.int_inputs, "value2", node, "input");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    static_condition = integer_predicate_condition_value(node.nodedef, *value1, *value2);
  }
  if (output_type == Type::Boolean || output_type == Type::Integer) {
    if (output_type == Type::Boolean) {
      MixNode *boolean = graph->create_node<MixNode>();
      boolean->name = node.name;
      boolean->set_use_clamp(static_condition != 0.0f);
      ValueNode *as_float = graph->create_node<ValueNode>();
      as_float->name = node.name + ".float";
      as_float->set_value(static_condition != 0.0f ? 1.0f : 0.0f);
      ctx.lowered_nodes.emplace(as_float->name, as_float);
      ctx.lowered_nodes.emplace(node.name, boolean);
    }
    else {
      const int *in1 = ctx.require(node.int_inputs, "in1", node, "input");
      const int *in2 = ctx.require(node.int_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const int value = static_condition != 0.0f ? *in1 : *in2;
      MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
      integer->name = node.name;
      integer->set_depth(value);
      ValueNode *as_float = graph->create_node<ValueNode>();
      as_float->name = node.name + ".float";
      as_float->set_value(float(value));
      ctx.lowered_nodes.emplace(as_float->name, as_float);
      ctx.lowered_nodes.emplace(node.name, integer);
    }
    return true;
  }
  if (output_type == Type::Float) {
    MathNode *delta = graph->create_node<MathNode>();
    delta->name = node.name + ".delta";
    delta->set_math_type(NODE_MATH_SUBTRACT);
    if (const auto input = node.inputs.find("in1"); input != node.inputs.end()) {
      delta->set_value1(input->second);
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      delta->set_value2(input->second);
    }
    MathNode *product = graph->create_node<MathNode>();
    product->name = node.name + ".product";
    product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *sum = graph->create_node<MathNode>();
    sum->name = node.name;
    sum->set_math_type(NODE_MATH_ADD);
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      sum->set_value1(input->second);
    }
    ctx.lowered_nodes.emplace(delta->name, delta);
    ctx.lowered_nodes.emplace(product->name, product);
    ctx.lowered_nodes.emplace(node.name, sum);
    return true;
  }
  if (output_type == Type::Color3) {
    MixNode *mix = graph->create_node<MixNode>();
    mix->name = node.name;
    mix->set_mix_type(NODE_MIX_BLEND);
    if (const auto value = node.color3_inputs.find("in2"); value != node.color3_inputs.end()) {
      mix->set_color1(value->second);
    }
    if (const auto value = node.color3_inputs.find("in1"); value != node.color3_inputs.end()) {
      mix->set_color2(value->second);
    }
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  if (output_type == Type::Color4) {
    MixNode *mix = graph->create_node<MixNode>();
    mix->name = node.name;
    mix->set_mix_type(NODE_MIX_BLEND);
    const float4 *bg_literal = ResolveContext::find(node.float4_inputs, "in2");
    const float4 *fg_literal = ResolveContext::find(node.float4_inputs, "in1");
    const float4 bg = bg_literal != nullptr ? *bg_literal : zero_float4();
    const float4 fg = fg_literal != nullptr ? *fg_literal : zero_float4();
    mix->set_color1(make_float3(bg.x, bg.y, bg.z));
    mix->set_color2(make_float3(fg.x, fg.y, fg.z));
    MathNode *alpha_delta = graph->create_node<MathNode>();
    alpha_delta->name = node.name + ".Alpha.delta";
    alpha_delta->set_math_type(NODE_MATH_SUBTRACT);
    alpha_delta->set_value1(fg.w);
    alpha_delta->set_value2(bg.w);
    MathNode *alpha_product = graph->create_node<MathNode>();
    alpha_product->name = node.name + ".Alpha.product";
    alpha_product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *alpha_sum = graph->create_node<MathNode>();
    alpha_sum->name = node.name + ".Alpha";
    alpha_sum->set_math_type(NODE_MATH_ADD);
    alpha_sum->set_value1(bg.w);
    ctx.lowered_nodes.emplace(alpha_delta->name, alpha_delta);
    ctx.lowered_nodes.emplace(alpha_product->name, alpha_product);
    ctx.lowered_nodes.emplace(alpha_sum->name, alpha_sum);
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  if (output_type == Type::Matrix33 || output_type == Type::Matrix44) {
    TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
    if (output_type == Type::Matrix33) {
      const std::array<float, 9> *in1 = ctx.require(node.matrix33_inputs, "in1", node, "input");
      const std::array<float, 9> *in2 = ctx.require(node.matrix33_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const std::array<float, 9> value = static_condition != 0.0f ? *in1 : *in2;
      matrix->set_ob_tfm(transform_from_matrix33(value));
    }
    else {
      const std::array<float, 16> *in1 = ctx.require(node.matrix44_inputs, "in1", node, "input");
      const std::array<float, 16> *in2 = ctx.require(node.matrix44_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const std::array<float, 16> value = static_condition != 0.0f ? *in1 : *in2;
      matrix->set_ob_tfm(transform_from_matrix44(value));
    }
    matrix->name = node.name;
    ctx.lowered_nodes.emplace(node.name, matrix);
    return true;
  }
  if (output_type == Type::Vector2 || output_type == Type::Vector3) {
    const bool vector2 = output_type == Type::Vector2;
    MixVectorNode *mix = graph->create_node<MixVectorNode>();
    mix->name = node.name;
    if (vector2) {
      if (const auto value = node.vector2_inputs.find("in2"); value != node.vector2_inputs.end())
      {
        mix->set_a(make_float3(value->second.x, value->second.y, 0.0f));
      }
      if (const auto value = node.vector2_inputs.find("in1"); value != node.vector2_inputs.end())
      {
        mix->set_b(make_float3(value->second.x, value->second.y, 0.0f));
      }
    }
    else {
      if (const auto value = node.vector3_inputs.find("in2"); value != node.vector3_inputs.end())
      {
        mix->set_a(value->second);
      }
      if (const auto value = node.vector3_inputs.find("in1"); value != node.vector3_inputs.end())
      {
        mix->set_b(value->second);
      }
    }
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  MixVectorNode *mix = graph->create_node<MixVectorNode>();
  mix->name = node.name;
  if (const auto value = node.vector4_inputs.find("in2"); value != node.vector4_inputs.end()) {
    mix->set_a(make_float3(value->second.x, value->second.y, value->second.z));
  }
  if (const auto value = node.vector4_inputs.find("in1"); value != node.vector4_inputs.end()) {
    mix->set_b(make_float3(value->second.x, value->second.y, value->second.z));
  }
  const float4 *bg_literal = ResolveContext::find(node.vector4_inputs, "in2");
  const float4 *fg_literal = ResolveContext::find(node.vector4_inputs, "in1");
  const float4 bg = bg_literal != nullptr ? *bg_literal : zero_float4();
  const float4 fg = fg_literal != nullptr ? *fg_literal : zero_float4();
  MathNode *w_delta = graph->create_node<MathNode>();
  w_delta->name = node.name + ".W.delta";
  w_delta->set_math_type(NODE_MATH_SUBTRACT);
  w_delta->set_value1(fg.w);
  w_delta->set_value2(bg.w);
  MathNode *w_product = graph->create_node<MathNode>();
  w_product->name = node.name + ".W.product";
  w_product->set_math_type(NODE_MATH_MULTIPLY);
  MathNode *w_sum = graph->create_node<MathNode>();
  w_sum->name = node.name + ".W";
  w_sum->set_math_type(NODE_MATH_ADD);
  w_sum->set_value1(bg.w);
  ctx.lowered_nodes.emplace(w_delta->name, w_delta);
  ctx.lowered_nodes.emplace(w_product->name, w_product);
  ctx.lowered_nodes.emplace(w_sum->name, w_sum);
  ctx.lowered_nodes.emplace(node.name, mix);
  return true;
}

/* The boolean-predicate creation branch, moved whole. */
bool lower_create_boolean_predicate(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  MathNode *condition = graph->create_node<MathNode>();
  condition->name = node.name + ".condition";
  condition->set_math_type(NODE_MATH_COMPARE);
  condition->set_value3(0.0f);
  if (const auto value = node.int_inputs.find("value1"); value != node.int_inputs.end()) {
    condition->set_value1(float(value->second));
  }
  if (const auto value = node.int_inputs.find("value2"); value != node.int_inputs.end()) {
    condition->set_value2(float(value->second));
  }
  ctx.lowered_nodes.emplace(condition->name, condition);

  const Type output_type = boolean_predicate_conditional_output_type(node.nodedef);
  if (output_type == Type::Boolean || output_type == Type::Integer) {
    const int *value1 = ResolveContext::find(node.int_inputs, "value1");
    const int *value2 = ResolveContext::find(node.int_inputs, "value2");
    const bool literal_condition = value1 != nullptr && value2 != nullptr && *value1 == *value2;
    if (output_type == Type::Boolean) {
      MixNode *boolean = graph->create_node<MixNode>();
      boolean->name = node.name;
      boolean->set_use_clamp(literal_condition);
      ValueNode *as_float = graph->create_node<ValueNode>();
      as_float->name = node.name + ".float";
      as_float->set_value(literal_condition ? 1.0f : 0.0f);
      ctx.lowered_nodes.emplace(as_float->name, as_float);
      ctx.lowered_nodes.emplace(node.name, boolean);
    }
    else {
      const int *in1 = ctx.require(node.int_inputs, "in1", node, "input");
      const int *in2 = ctx.require(node.int_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const int value = literal_condition ? *in1 : *in2;
      MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
      integer->name = node.name;
      integer->set_depth(value);
      if (node.links.contains("value1") || node.links.contains("value2")) {
        /* Keep Integer consumers on their existing authenticated .float route.
         * Linked Boolean selectors must select the arm at shader evaluation. */
        MixFloatNode *selection = graph->create_node<MixFloatNode>();
        selection->name = node.name + ".integer_selection";
        /* The selector is a COMPARE result (exactly 0 or 1), so a clamped
         * linear mix returns exactly in2 or in1 for integers representable in
         * float. */
        selection->set_use_clamp(true);
        selection->set_a(float(*in2));
        selection->set_b(float(*in1));
        MathNode *as_float = graph->create_node<MathNode>();
        as_float->name = node.name + ".float";
        as_float->set_math_type(NODE_MATH_ADD);
        as_float->set_value2(0.0f);
        graph->connect(condition->output("Value"), selection->input("Factor"));
        graph->connect(selection->output("Result"), as_float->input("Value1"));
        ctx.lowered_nodes.emplace(selection->name, selection);
        ctx.lowered_nodes.emplace(as_float->name, as_float);
      }
      else {
        ValueNode *as_float = graph->create_node<ValueNode>();
        as_float->name = node.name + ".float";
        as_float->set_value(float(value));
        ctx.lowered_nodes.emplace(as_float->name, as_float);
      }
      ctx.lowered_nodes.emplace(node.name, integer);
    }
    return true;
  }
  if (output_type == Type::Float) {
    MathNode *delta = graph->create_node<MathNode>();
    delta->name = node.name + ".delta";
    delta->set_math_type(NODE_MATH_SUBTRACT);
    if (const auto input = node.inputs.find("in1"); input != node.inputs.end()) {
      delta->set_value1(input->second);
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      delta->set_value2(input->second);
    }
    MathNode *product = graph->create_node<MathNode>();
    product->name = node.name + ".product";
    product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *sum = graph->create_node<MathNode>();
    sum->name = node.name;
    sum->set_math_type(NODE_MATH_ADD);
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      sum->set_value1(input->second);
    }
    ctx.lowered_nodes.emplace(delta->name, delta);
    ctx.lowered_nodes.emplace(product->name, product);
    ctx.lowered_nodes.emplace(node.name, sum);
    return true;
  }
  if (output_type == Type::Color3) {
    MixNode *mix = graph->create_node<MixNode>();
    mix->name = node.name;
    mix->set_mix_type(NODE_MIX_BLEND);
    if (const auto value = node.color3_inputs.find("in2"); value != node.color3_inputs.end()) {
      mix->set_color1(value->second);
    }
    if (const auto value = node.color3_inputs.find("in1"); value != node.color3_inputs.end()) {
      mix->set_color2(value->second);
    }
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  if (output_type == Type::Color4) {
    MixNode *mix = graph->create_node<MixNode>();
    mix->name = node.name;
    mix->set_mix_type(NODE_MIX_BLEND);
    const float4 *bg_literal = ResolveContext::find(node.float4_inputs, "in2");
    const float4 *fg_literal = ResolveContext::find(node.float4_inputs, "in1");
    const float4 bg = bg_literal != nullptr ? *bg_literal : zero_float4();
    const float4 fg = fg_literal != nullptr ? *fg_literal : zero_float4();
    mix->set_color1(make_float3(bg.x, bg.y, bg.z));
    mix->set_color2(make_float3(fg.x, fg.y, fg.z));
    MathNode *alpha_delta = graph->create_node<MathNode>();
    alpha_delta->name = node.name + ".Alpha.delta";
    alpha_delta->set_math_type(NODE_MATH_SUBTRACT);
    alpha_delta->set_value1(fg.w);
    alpha_delta->set_value2(bg.w);
    MathNode *alpha_product = graph->create_node<MathNode>();
    alpha_product->name = node.name + ".Alpha.product";
    alpha_product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *alpha_sum = graph->create_node<MathNode>();
    alpha_sum->name = node.name + ".Alpha";
    alpha_sum->set_math_type(NODE_MATH_ADD);
    alpha_sum->set_value1(bg.w);
    ctx.lowered_nodes.emplace(alpha_delta->name, alpha_delta);
    ctx.lowered_nodes.emplace(alpha_product->name, alpha_product);
    ctx.lowered_nodes.emplace(alpha_sum->name, alpha_sum);
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  if (output_type == Type::Matrix33 || output_type == Type::Matrix44) {
    const int *value1 = ctx.require(node.int_inputs, "value1", node, "input");
    const int *value2 = ctx.require(node.int_inputs, "value2", node, "input");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const float literal_condition = *value1 == *value2 ? 1.0f : 0.0f;
    TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
    if (output_type == Type::Matrix33) {
      const std::array<float, 9> *in1 = ctx.require(node.matrix33_inputs, "in1", node, "input");
      const std::array<float, 9> *in2 = ctx.require(node.matrix33_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const std::array<float, 9> value = literal_condition != 0.0f ? *in1 : *in2;
      matrix->set_ob_tfm(transform_from_matrix33(value));
    }
    else {
      const std::array<float, 16> *in1 = ctx.require(node.matrix44_inputs, "in1", node, "input");
      const std::array<float, 16> *in2 = ctx.require(node.matrix44_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const std::array<float, 16> value = literal_condition != 0.0f ? *in1 : *in2;
      matrix->set_ob_tfm(transform_from_matrix44(value));
    }
    matrix->name = node.name;
    ctx.lowered_nodes.emplace(node.name, matrix);
    return true;
  }
  if (output_type == Type::Vector2 || output_type == Type::Vector3) {
    const bool vector2 = output_type == Type::Vector2;
    MixVectorNode *mix = graph->create_node<MixVectorNode>();
    mix->name = node.name;
    if (vector2) {
      if (const auto value = node.vector2_inputs.find("in2"); value != node.vector2_inputs.end())
      {
        mix->set_a(make_float3(value->second.x, value->second.y, 0.0f));
      }
      if (const auto value = node.vector2_inputs.find("in1"); value != node.vector2_inputs.end())
      {
        mix->set_b(make_float3(value->second.x, value->second.y, 0.0f));
      }
    }
    else {
      if (const auto value = node.vector3_inputs.find("in2"); value != node.vector3_inputs.end())
      {
        mix->set_a(value->second);
      }
      if (const auto value = node.vector3_inputs.find("in1"); value != node.vector3_inputs.end())
      {
        mix->set_b(value->second);
      }
    }
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  MixVectorNode *mix = graph->create_node<MixVectorNode>();
  mix->name = node.name;
  if (const auto value = node.vector4_inputs.find("in2"); value != node.vector4_inputs.end()) {
    mix->set_a(make_float3(value->second.x, value->second.y, value->second.z));
  }
  if (const auto value = node.vector4_inputs.find("in1"); value != node.vector4_inputs.end()) {
    mix->set_b(make_float3(value->second.x, value->second.y, value->second.z));
  }
  const float4 *bg_literal = ResolveContext::find(node.vector4_inputs, "in2");
  const float4 *fg_literal = ResolveContext::find(node.vector4_inputs, "in1");
  const float4 bg = bg_literal != nullptr ? *bg_literal : zero_float4();
  const float4 fg = fg_literal != nullptr ? *fg_literal : zero_float4();
  MathNode *w_delta = graph->create_node<MathNode>();
  w_delta->name = node.name + ".W.delta";
  w_delta->set_math_type(NODE_MATH_SUBTRACT);
  w_delta->set_value1(fg.w);
  w_delta->set_value2(bg.w);
  MathNode *w_product = graph->create_node<MathNode>();
  w_product->name = node.name + ".W.product";
  w_product->set_math_type(NODE_MATH_MULTIPLY);
  MathNode *w_sum = graph->create_node<MathNode>();
  w_sum->name = node.name + ".W";
  w_sum->set_math_type(NODE_MATH_ADD);
  w_sum->set_value1(bg.w);
  ctx.lowered_nodes.emplace(w_delta->name, w_delta);
  ctx.lowered_nodes.emplace(w_product->name, w_product);
  ctx.lowered_nodes.emplace(w_sum->name, w_sum);
  ctx.lowered_nodes.emplace(node.name, mix);
  return true;
}

bool lower_create_conditionals_predicate(const Node &node, const LowerContext &ctx)
{
  if (is_boolean_predicate_conditional(node.nodedef)) {
    return lower_create_boolean_predicate(node, ctx);
  }
  return lower_create_integer_predicate_condition(node, ctx) &&
         lower_create_integer_predicate_result(node, ctx);
}

/* The fused connection branch for every integer- and boolean-predicate
 * conditional, moved whole. */
bool lower_connect_conditionals_predicate(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *condition_node = ctx.require_lowered(node.name + ".condition", node);
  if (condition_node == nullptr) {
    return false;
  }
  ShaderOutput *condition = condition_node->output("Value");
  if (is_integer_predicate_conditional(node.nodedef)) {
    for (const char *input_name : {"value1", "value2"}) {
      if (const auto link = node.links.find(input_name); link != node.links.end()) {
        /* Word-compared predicates fold literal constant/dot operands in
         * lower() and have no pass-through for them. */
        const string pass_name = node.name +
                                 (string(input_name) == "value1" ? ".condition.a" :
                                                                   ".condition.b");
        const auto pass = ctx.lowered_nodes.find(pass_name);
        if (pass == ctx.lowered_nodes.end()) {
          if (integer_predicate_private_words(node) != 0) {
            continue;
          }
        }
        ShaderNode *operand = ctx.require_lowered(pass_name, node);
        if (operand == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_output(link->second), operand->input("Value1"));
      }
    }
  }
  if (is_boolean_predicate_conditional(node.nodedef)) {
    for (const char *input_name : {"value1", "value2"}) {
      if (const auto link = node.links.find(input_name); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second),
                       condition_node->input(string(input_name) == "value1" ? "Value1" :
                                                                              "Value2"));
      }
    }
  }
  const Type output_type = is_integer_predicate_conditional(node.nodedef) ?
                               integer_predicate_conditional_output_type(node.nodedef) :
                               boolean_predicate_conditional_output_type(node.nodedef);
  if ((output_type == Type::Integer || output_type == Type::Boolean) &&
      is_integer_predicate_conditional(node.nodedef) &&
      (node.links.contains("value1") || node.links.contains("value2") ||
       integer_predicate_private_words(node) != 0))
  {
    ShaderNode *as_float = ctx.require_lowered(node.name + ".float", node);
    if (as_float == nullptr) {
      return false;
    }
    graph->connect(condition, as_float->input("Value1"));
    return true;
  }
  if (output_type == Type::Boolean || output_type == Type::Integer) {
    return true;
  }
  if (output_type == Type::Matrix33 || output_type == Type::Matrix44) {
    return true;
  }
  if (output_type == Type::Float) {
    MathNode *delta = static_cast<MathNode *>(ctx.require_lowered(node.name + ".delta", node));
    MathNode *product = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".product", node));
    MathNode *sum = static_cast<MathNode *>(ctx.require_lowered(node.name, node));
    if (delta == nullptr || product == nullptr || sum == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), delta->input("Value1"));
    }
    if (const auto link = node.links.find("in2"); link != node.links.end()) {
      ShaderOutput *source = ctx.resolve_output(link->second);
      graph->connect(source, delta->input("Value2"));
      graph->connect(source, sum->input("Value1"));
    }
    graph->connect(delta->output("Value"), product->input("Value1"));
    graph->connect(condition, product->input("Value2"));
    graph->connect(product->output("Value"), sum->input("Value2"));
  }
  else if (output_type == Type::Color3 || output_type == Type::Color4) {
    MixNode *mix = static_cast<MixNode *>(ctx.require_lowered(node.name, node));
    if (mix == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("Color2"));
    }
    if (const auto link = node.links.find("in2"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("Color1"));
    }
    graph->connect(condition, mix->input("Fac"));
    if (output_type == Type::Color4) {
      MathNode *alpha_delta = static_cast<MathNode *>(
          ctx.require_lowered(node.name + ".Alpha.delta", node));
      MathNode *alpha_product = static_cast<MathNode *>(
          ctx.require_lowered(node.name + ".Alpha.product", node));
      MathNode *alpha_sum = static_cast<MathNode *>(
          ctx.require_lowered(node.name + ".Alpha", node));
      if (alpha_delta == nullptr || alpha_product == nullptr || alpha_sum == nullptr) {
        return false;
      }
      if (const auto link = node.links.find("in1"); link != node.links.end()) {
        graph->connect(ctx.resolve_color4_alpha(link->second), alpha_delta->input("Value1"));
      }
      if (const auto link = node.links.find("in2"); link != node.links.end()) {
        ShaderOutput *alpha = ctx.resolve_color4_alpha(link->second);
        graph->connect(alpha, alpha_delta->input("Value2"));
        graph->connect(alpha, alpha_sum->input("Value1"));
      }
      graph->connect(alpha_delta->output("Value"), alpha_product->input("Value1"));
      graph->connect(condition, alpha_product->input("Value2"));
      graph->connect(alpha_product->output("Value"), alpha_sum->input("Value2"));
    }
  }
  else {
    MixVectorNode *mix = static_cast<MixVectorNode *>(ctx.require_lowered(node.name, node));
    if (mix == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("B"));
    }
    if (const auto link = node.links.find("in2"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("A"));
    }
    graph->connect(condition, mix->input("Factor"));
    if (output_type == Type::Vector4) {
      MathNode *w_delta = static_cast<MathNode *>(
          ctx.require_lowered(node.name + ".W.delta", node));
      MathNode *w_product = static_cast<MathNode *>(
          ctx.require_lowered(node.name + ".W.product", node));
      MathNode *w_sum = static_cast<MathNode *>(ctx.require_lowered(node.name + ".W", node));
      if (w_delta == nullptr || w_product == nullptr || w_sum == nullptr) {
        return false;
      }
      if (const auto link = node.links.find("in1"); link != node.links.end()) {
        graph->connect(ctx.resolve_vector4_w(link->second), w_delta->input("Value1"));
      }
      if (const auto link = node.links.find("in2"); link != node.links.end()) {
        ShaderOutput *w = ctx.resolve_vector4_w(link->second);
        graph->connect(w, w_delta->input("Value2"));
        graph->connect(w, w_sum->input("Value1"));
      }
      graph->connect(w_delta->output("Value"), w_product->input("Value1"));
      graph->connect(condition, w_product->input("Value2"));
      graph->connect(w_product->output("Value"), w_sum->input("Value2"));
    }
  }
  return true;
}

/* Per (id, link.type) exactly what the old lowered_output() chain returned
 * for predicate-conditional producers: the typed membership terms returned
 * "Result" for Vector2/Vector3/Vector4 and "Color" for Color4; a Float
 * output resolved through the Float section tail "Value" and a Color3
 * output through the Color3 section tail "Color"; the Boolean section
 * returned the ".float" companion for integer predicates and the live
 * ".condition" comparison for ND_ifequal_booleanB; the Integer section the
 * ".float" companion; Matrix links the unconditional Matrix section's
 * "Object" (the folded TextureCoordinateNode carrier). */
ShaderOutput *resolve_conditionals_predicate_output(const Link &link,
                                                    const Node &source,
                                                    const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  switch (link.type) {
    case Type::Float:
      return lowered->output("Value");
    case Type::Color3:
    case Type::Color4:
      return lowered->output("Color");
    case Type::Vector2:
    case Type::Vector3:
    case Type::Vector4:
      return lowered->output("Result");
    case Type::Boolean: {
      if (source.nodedef == ifequal_boolean_b_id) {
        /* ND_ifequal_booleanB has only Boolean predicate inputs. Its output
         * is the live comparison, including connected constant and varying
         * operands; the '.float' value node only carries the literal-literal
         * result. */
        ShaderNode *const *condition = ctx.find(ctx.lowered_nodes,
                                                link.source_node + ".condition");
        return condition == nullptr ? nullptr : (*condition)->output("Value");
      }
      ShaderNode *const *as_float = ctx.find(ctx.lowered_nodes, link.source_node + ".float");
      return as_float == nullptr ? nullptr : (*as_float)->output("Value");
    }
    case Type::Integer: {
      ShaderNode *const *as_float = ctx.find(ctx.lowered_nodes, link.source_node + ".float");
      return as_float == nullptr ? nullptr : (*as_float)->output("Value");
    }
    case Type::Matrix33:
    case Type::Matrix44:
      return lowered->output("Object");
    default:
      return nullptr;
  }
}

/* Replaces this family's terms in graph.cpp's sidecar chains: the Color4 and
 * Vector4 predicate conditionals build ".Alpha" / ".W" companion networks in
 * their creation handlers. */
ShaderOutput *lowered_conditionals_predicate_color4_alpha(const Link &link,
                                                          const Node & /*source*/,
                                                          const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

ShaderOutput *lowered_conditionals_predicate_vector4_w(const Link &link,
                                                       const Node & /*source*/,
                                                       const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_conditionals_predicate_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_predicate_conditional,
                           lower_create_conditionals_predicate,
                           lower_connect_conditionals_predicate,
                           resolve_conditionals_predicate_output};
  for (const char *id : {ifgreater_float_i_id,
                         ifgreatereq_float_i_id,
                         ifequal_float_i_id,
                         ifgreater_integer_i_id,
                         ifgreatereq_integer_i_id,
                         ifequal_integer_i_id,
                         ifgreater_color3_i_id,
                         ifgreatereq_color3_i_id,
                         ifequal_color3_i_id,
                         ifgreater_vector2_i_id,
                         ifgreatereq_vector2_i_id,
                         ifequal_vector2_i_id,
                         ifgreater_vector3_i_id,
                         ifgreatereq_vector3_i_id,
                         ifequal_vector3_i_id,
                         ifgreater_boolean_i_id,
                         ifgreatereq_boolean_i_id,
                         ifequal_boolean_i_id,
                         ifgreater_matrix33_i_id,
                         ifgreatereq_matrix33_i_id,
                         ifequal_matrix33_i_id,
                         ifgreater_matrix44_i_id,
                         ifgreatereq_matrix44_i_id,
                         ifequal_matrix44_i_id,
                         ifequal_float_b_id,
                         ifequal_integer_b_id,
                         ifequal_color3_b_id,
                         ifequal_vector2_b_id,
                         ifequal_vector3_b_id,
                         ifequal_boolean_b_id,
                         ifequal_matrix33_b_id,
                         ifequal_matrix44_b_id})
  {
    registry.add(id, handlers);
  }
  /* The Color4 predicate conditionals own their alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_conditionals_predicate_color4_alpha;
  for (const char *id : {ifgreater_color4_i_id,
                         ifgreatereq_color4_i_id,
                         ifequal_color4_i_id,
                         ifequal_color4_b_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_color4_alpha = nullptr;
  /* The Vector4 predicate conditionals own their W sidecar. */
  handlers.lowered_vector4_w = lowered_conditionals_predicate_vector4_w;
  for (const char *id : {ifgreater_vector4_i_id,
                         ifgreatereq_vector4_i_id,
                         ifequal_vector4_i_id,
                         ifequal_vector4_b_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
