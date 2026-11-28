/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

/* The family's fused validate body, defined in
 * lower_conditionals_predicate.cpp (see the note there): graph.cpp's chain
 * validated every float-predicate conditional except the boolean-result trio
 * through the same branch that validated the integer/boolean-predicate ids,
 * so the body exists once and both family files register it. */
bool validate_predicate_conditional(const Node &node, const ValidateContext &ctx);

namespace {

/* MaterialX float-predicate conditionals (see
 * lower_conditionals_predicate.cpp for the ...I/...B predicate siblings and
 * lower_switch.cpp for switch): value1/value2 are float predicates compared
 * exactly, in1/in2 the typed arms. The exact-float-predicate builders below
 * are the named-function form of lower_nodes()' former prologue lambdas. */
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

/* Family-local copies: graph.cpp keeps its own predicate originals for
 * matrix44_node_value() (which folds family producers while evaluating
 * matrix consumers of any nodedef), the shared literal-payload admission
 * allow-lists, and the extract/convert/normalmap neighbor allow-lists. */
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

float float_predicate_condition_value(const string &nodedef,
                                      const float value1,
                                      const float value2)
{
  if (nodedef == ifgreater_float_id || nodedef == ifgreater_integer_id ||
      nodedef == ifgreater_boolean_id || nodedef == ifgreater_color3_id ||
      nodedef == ifgreater_color4_id || nodedef == ifgreater_vector2_id ||
      nodedef == ifgreater_vector3_id || nodedef == ifgreater_vector4_id ||
      nodedef == ifgreater_matrix33_id || nodedef == ifgreater_matrix44_id)
  {
    return value1 > value2 ? 1.0f : 0.0f;
  }
  if (nodedef == ifgreatereq_float_id || nodedef == ifgreatereq_integer_id ||
      nodedef == ifgreatereq_boolean_id || nodedef == ifgreatereq_color3_id ||
      nodedef == ifgreatereq_color4_id || nodedef == ifgreatereq_vector2_id ||
      nodedef == ifgreatereq_vector3_id || nodedef == ifgreatereq_vector4_id ||
      nodedef == ifgreatereq_matrix33_id || nodedef == ifgreatereq_matrix44_id)
  {
    return value1 >= value2 ? 1.0f : 0.0f;
  }
  return value1 == value2 ? 1.0f : 0.0f;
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

/* MaterialX finite float predicates are exact for every result carrier.
 * Reuse the scalar predicate chain: >= is 1-(a<b), == is 1-(a<b)-(a>b).
 * Generic Cycles COMPARE keeps its epsilon policy. These two are the named-
 * function form of lower_nodes()' former create_exact_float_predicate /
 * connect_exact_float_predicate prologue lambdas. */
MathNode *create_exact_float_predicate(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const auto create = [&](const char *suffix, const NodeMathType type) {
    MathNode *math = graph->create_node<MathNode>();
    math->name = node.name + suffix;
    math->set_math_type(type);
    ctx.lowered_nodes.emplace(math->name, math);
    return math;
  };
  const bool strict_greater = node.nodedef.find("ND_ifgreater_") == 0;
  const bool equality = node.nodedef.find("ND_ifequal_") == 0;
  MathNode *condition = create(".condition",
                               strict_greater ? NODE_MATH_GREATER_THAN : NODE_MATH_SUBTRACT);
  MathNode *less = strict_greater ? nullptr : create(".less", NODE_MATH_LESS_THAN);
  MathNode *greater = equality ? create(".greater", NODE_MATH_GREATER_THAN) : nullptr;
  if (!strict_greater) {
    condition->set_value1(1.0f);
    if (equality) {
      create(".not_less", NODE_MATH_SUBTRACT)->set_value1(1.0f);
    }
  }
  for (const char *input : {"value1", "value2"}) {
    if (const auto value = node.inputs.find(input); value != node.inputs.end()) {
      for (MathNode *predicate : {less ? less : condition, greater}) {
        if (predicate) {
          if (string(input) == "value1")
            predicate->set_value1(value->second);
          else
            predicate->set_value2(value->second);
        }
      }
    }
  }
  return condition;
}

bool connect_exact_float_predicate(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  MathNode *condition = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".condition", node));
  if (condition == nullptr) {
    return false;
  }
  const bool strict_greater = node.nodedef.find("ND_ifgreater_") == 0;
  const bool equality = node.nodedef.find("ND_ifequal_") == 0;
  MathNode *less = nullptr;
  if (!strict_greater) {
    less = static_cast<MathNode *>(ctx.require_lowered(node.name + ".less", node));
    if (less == nullptr) {
      return false;
    }
  }
  MathNode *greater = nullptr;
  if (equality) {
    greater = static_cast<MathNode *>(ctx.require_lowered(node.name + ".greater", node));
    if (greater == nullptr) {
      return false;
    }
  }
  for (const char *input : {"value1", "value2"}) {
    if (const auto link = node.links.find(input); link != node.links.end()) {
      for (MathNode *predicate : {less ? less : condition, greater}) {
        if (predicate) {
          graph->connect(ctx.resolve_output(link->second),
                         predicate->input(string(input) == "value1" ? "Value1" : "Value2"));
        }
      }
    }
  }
  if (equality) {
    MathNode *not_less = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".not_less", node));
    if (not_less == nullptr) {
      return false;
    }
    graph->connect(less->output("Value"), not_less->input("Value2"));
    graph->connect(not_less->output("Value"), condition->input("Value1"));
    graph->connect(greater->output("Value"), condition->input("Value2"));
  }
  else if (less) {
    graph->connect(less->output("Value"), condition->input("Value2"));
  }
  return true;
}

/* The boolean-result validate branch, moved whole (the only plain
 * conditional kind with its own reachable chain branch: the fused body never
 * matched it). */
bool validate_boolean_result_conditional(const Node &node, const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto valid_predicate = [&](const char *name) {
    const auto literal = node.inputs.find(name);
    const auto link = node.links.find(name);
    return (literal != node.inputs.end()) != (link != node.links.end()) &&
           (literal != node.inputs.end() ? std::isfinite(literal->second) :
                                           ctx.valid_link(link->second, Type::Float));
  };
  if (output == node.outputs.end() || output->second != Type::Boolean ||
      !valid_predicate("value1") || !valid_predicate("value2") ||
      node.inputs.size() + node.links.size() != 2 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty() || node.outputs.size() != 1)
  {
    return false;
  }
  return true;
}

bool lower_create_conditionals(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (is_matrix33_conditional(node.nodedef) || is_matrix44_conditional(node.nodedef)) {
    /* Literal predicates and arms (validate() admits nothing else for matrix
     * outputs): fold the selected matrix. */
    const Type output_type = float_predicate_conditional_output_type(node.nodedef);
    const float *value1 = ctx.require(node.inputs, "value1", node, "input");
    const float *value2 = ctx.require(node.inputs, "value2", node, "input");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const float condition = float_predicate_condition_value(node.nodedef, *value1, *value2);
    TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
    if (output_type == Type::Matrix33) {
      const std::array<float, 9> *in1 = ctx.require(node.matrix33_inputs, "in1", node, "input");
      const std::array<float, 9> *in2 = ctx.require(node.matrix33_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const std::array<float, 9> value = condition != 0.0f ? *in1 : *in2;
      matrix->set_ob_tfm(transform_from_matrix33(value));
    }
    else {
      const std::array<float, 16> *in1 = ctx.require(node.matrix44_inputs, "in1", node, "input");
      const std::array<float, 16> *in2 = ctx.require(node.matrix44_inputs, "in2", node, "input");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      const std::array<float, 16> value = condition != 0.0f ? *in1 : *in2;
      matrix->set_ob_tfm(transform_from_matrix44(value));
    }
    matrix->name = node.name;
    ctx.lowered_nodes.emplace(node.name, matrix);
    return true;
  }
  if (is_boolean_result_conditional(node.nodedef)) {
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MixNode *boolean = graph->create_node<MixNode>();
    boolean->name = node.name;
    boolean->set_use_clamp(false);
    ctx.lowered_nodes.emplace(condition->name, condition);
    ctx.lowered_nodes.emplace(node.name, boolean);
    return true;
  }
  if (is_integer_result_conditional(node.nodedef) && node.inputs.contains("value1") &&
      node.inputs.contains("value2"))
  {
    /* Literal predicate: fold the selected arm. */
    const float *value1 = ctx.require(node.inputs, "value1", node, "input");
    const float *value2 = ctx.require(node.inputs, "value2", node, "input");
    const int *in1 = ctx.require(node.int_inputs, "in1", node, "input");
    const int *in2 = ctx.require(node.int_inputs, "in2", node, "input");
    if (value1 == nullptr || value2 == nullptr || in1 == nullptr || in2 == nullptr) {
      return false;
    }
    const bool condition = node.nodedef == ifgreater_integer_id   ? *value1 > *value2 :
                           node.nodedef == ifgreatereq_integer_id ? *value1 >= *value2 :
                                                                    *value1 == *value2;
    const int value = condition ? *in1 : *in2;
    MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
    integer->name = node.name;
    integer->set_depth(value);
    ValueNode *as_float = graph->create_node<ValueNode>();
    as_float->name = node.name + ".float";
    as_float->set_value(float(value));
    ctx.lowered_nodes.emplace(as_float->name, as_float);
    ctx.lowered_nodes.emplace(node.name, integer);
    return true;
  }
  if (is_integer_result_conditional(node.nodedef)) {
    /* Varying predicate: select the arms at shader evaluation through the
     * exact float predicate. */
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
    integer->name = node.name;
    const int *in1 = ctx.require(node.int_inputs, "in1", node, "input");
    const int *in2 = ctx.require(node.int_inputs, "in2", node, "input");
    if (in1 == nullptr || in2 == nullptr) {
      return false;
    }
    int literal_result = 0;
    if (node.inputs.contains("value1") && node.inputs.contains("value2")) {
      const float *a = ResolveContext::find(node.inputs, "value1");
      const float *b = ResolveContext::find(node.inputs, "value2");
      const bool truth = node.nodedef == ifgreater_integer_id   ? *a > *b :
                         node.nodedef == ifgreatereq_integer_id ? *a >= *b :
                                                                  *a == *b;
      literal_result = truth ? *in1 : *in2;
    }
    integer->set_depth(literal_result);
    ctx.lowered_nodes.emplace(node.name, integer);
    /* Select exact signed-high/unsigned-low 16-bit words. Reconstruct only
     * for an explicit Integer->Float consumer, after the selection. */
    const auto words = [](const int value) {
      const int64_t wide = value;
      const int64_t high = wide >= 0 ? wide / 65536 : -((-wide + 65535) / 65536);
      return std::pair<float, float>(float(high), float(wide - high * 65536));
    };
    const auto a = words(*in1);
    const auto b = words(*in2);
    for (const auto &[suffix, fg, bg] :
         {std::tuple{"high", a.first, b.first}, std::tuple{"low", a.second, b.second}})
    {
      const string prefix = node.name + ".i32." + suffix;
      MathNode *delta = graph->create_node<MathNode>();
      delta->name = prefix + ".delta";
      delta->set_math_type(NODE_MATH_SUBTRACT);
      delta->set_value1(fg);
      delta->set_value2(bg);
      MathNode *product = graph->create_node<MathNode>();
      product->name = prefix + ".product";
      product->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *sum = graph->create_node<MathNode>();
      sum->name = prefix;
      sum->set_math_type(NODE_MATH_ADD);
      sum->set_value1(bg);
      graph->connect(delta->output("Value"), product->input("Value1"));
      graph->connect(condition->output("Value"), product->input("Value2"));
      graph->connect(product->output("Value"), sum->input("Value2"));
      for (MathNode *part : {delta, product, sum})
        ctx.lowered_nodes.emplace(part->name, part);
    }
    MathNode *scale = graph->create_node<MathNode>();
    scale->name = node.name + ".i32.float_high";
    scale->set_math_type(NODE_MATH_MULTIPLY);
    scale->set_value2(65536.0f);
    MathNode *as_float = graph->create_node<MathNode>();
    as_float->name = node.name + ".float";
    as_float->set_math_type(NODE_MATH_ADD);
    ShaderNode *high = ctx.require_lowered(node.name + ".i32.high", node);
    ShaderNode *low = ctx.require_lowered(node.name + ".i32.low", node);
    if (high == nullptr || low == nullptr) {
      return false;
    }
    graph->connect(high->output("Value"), scale->input("Value1"));
    graph->connect(scale->output("Value"), as_float->input("Value1"));
    graph->connect(low->output("Value"), as_float->input("Value2"));
    ctx.lowered_nodes.emplace(scale->name, scale);
    ctx.lowered_nodes.emplace(as_float->name, as_float);
    return true;
  }
  if (is_vector2_conditional(node.nodedef)) {
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MixVectorNode *mix = graph->create_node<MixVectorNode>();
    mix->set_fac(0.0f);
    if (const auto value = node.vector2_inputs.find("in2"); value != node.vector2_inputs.end()) {
      mix->set_a(make_float3(value->second.x, value->second.y, 0.0f));
    }
    if (const auto value = node.vector2_inputs.find("in1"); value != node.vector2_inputs.end()) {
      mix->set_b(make_float3(value->second.x, value->second.y, 0.0f));
    }
    mix->name = node.name;
    ctx.lowered_nodes.emplace(condition->name, condition);
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  if (is_vector4_conditional(node.nodedef)) {
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MixVectorNode *mix = graph->create_node<MixVectorNode>();
    mix->set_fac(0.0f);
    if (const auto value = node.vector4_inputs.find("in2"); value != node.vector4_inputs.end()) {
      mix->set_a(make_float3(value->second.x, value->second.y, value->second.z));
    }
    if (const auto value = node.vector4_inputs.find("in1"); value != node.vector4_inputs.end()) {
      mix->set_b(make_float3(value->second.x, value->second.y, value->second.z));
    }
    const float4 *in1 = ResolveContext::find(node.vector4_inputs, "in1");
    const float4 *in2 = ResolveContext::find(node.vector4_inputs, "in2");
    MathNode *w_delta = graph->create_node<MathNode>();
    w_delta->name = node.name + ".W.delta";
    w_delta->set_math_type(NODE_MATH_SUBTRACT);
    w_delta->set_value1(in1 != nullptr ? in1->w : 0.0f);
    w_delta->set_value2(in2 != nullptr ? in2->w : 0.0f);
    MathNode *w_product = graph->create_node<MathNode>();
    w_product->name = node.name + ".W.product";
    w_product->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *w_sum = graph->create_node<MathNode>();
    w_sum->name = node.name + ".W";
    w_sum->set_math_type(NODE_MATH_ADD);
    w_sum->set_value1(in2 != nullptr ? in2->w : 0.0f);
    mix->name = node.name;
    ctx.lowered_nodes.emplace(condition->name, condition);
    ctx.lowered_nodes.emplace(w_delta->name, w_delta);
    ctx.lowered_nodes.emplace(w_product->name, w_product);
    ctx.lowered_nodes.emplace(w_sum->name, w_sum);
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  if (is_color4_conditional(node.nodedef)) {
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MixNode *mix = graph->create_node<MixNode>();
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
    mix->name = node.name;
    ctx.lowered_nodes.emplace(condition->name, condition);
    ctx.lowered_nodes.emplace(alpha_delta->name, alpha_delta);
    ctx.lowered_nodes.emplace(alpha_product->name, alpha_product);
    ctx.lowered_nodes.emplace(alpha_sum->name, alpha_sum);
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  ShaderNode *lowered = nullptr;
  if (is_float_conditional(node.nodedef)) {
    /* True select (Value1 != 0 ? in1 : in2), not a 0/1-factor Mix: a Mix
     * still multiplies the unselected arm, so 0 * NaN (e.g. an unselected
     * 0/0 divide) or 0 * Inf leaked NaN into the selected result. */
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MathNode *select = graph->create_node<MathNode>();
    select->set_math_type(NODE_MATH_MATERIALX_SELECT);
    if (const auto value = node.inputs.find("in1"); value != node.inputs.end()) {
      select->set_value2(value->second);
    }
    if (const auto value = node.inputs.find("in2"); value != node.inputs.end()) {
      select->set_value3(value->second);
    }
    ctx.lowered_nodes.emplace(condition->name, condition);
    lowered = select;
  }
  else if (is_color_conditional(node.nodedef)) {
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MixNode *mix = graph->create_node<MixNode>();
    mix->set_mix_type(NODE_MIX_BLEND);
    if (const auto value = node.color3_inputs.find("in2"); value != node.color3_inputs.end())
      mix->set_color1(value->second);
    if (const auto value = node.color3_inputs.find("in1"); value != node.color3_inputs.end())
      mix->set_color2(value->second);
    ctx.lowered_nodes.emplace(condition->name, condition);
    lowered = mix;
  }
  else if (is_vector_conditional(node.nodedef)) {
    MathNode *condition = create_exact_float_predicate(node, ctx);
    MixVectorNode *mix = graph->create_node<MixVectorNode>();
    if (const auto v = node.vector3_inputs.find("in2"); v != node.vector3_inputs.end())
      mix->set_a(v->second);
    if (const auto v = node.vector3_inputs.find("in1"); v != node.vector3_inputs.end())
      mix->set_b(v->second);
    ctx.lowered_nodes.emplace(condition->name, condition);
    lowered = mix;
  }
  if (lowered == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") reached the conditionals creation handler without a branch");
  }
  /* The creation pass's shared registration tail (no conditional sets
   * preserve_lowered_name). */
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_conditionals(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (is_integer_result_conditional(node.nodedef)) {
    if (!node.inputs.contains("value1") || !node.inputs.contains("value2")) {
      return connect_exact_float_predicate(node, ctx);
    }
    return true;
  }
  if (is_vector2_conditional(node.nodedef)) {
    MathNode *condition = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".condition", node));
    MixVectorNode *mix = static_cast<MixVectorNode *>(ctx.require_lowered(node.name, node));
    if (condition == nullptr || mix == nullptr) {
      return false;
    }
    if (!connect_exact_float_predicate(node, ctx)) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("B"));
    }
    if (const auto link = node.links.find("in2"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("A"));
    }
    graph->connect(condition->output("Value"), mix->input("Factor"));
    return true;
  }
  if (is_vector4_conditional(node.nodedef)) {
    MathNode *condition = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".condition", node));
    MixVectorNode *mix = static_cast<MixVectorNode *>(ctx.require_lowered(node.name, node));
    MathNode *w_delta = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".W.delta", node));
    MathNode *w_product = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".W.product", node));
    MathNode *w_sum = static_cast<MathNode *>(ctx.require_lowered(node.name + ".W", node));
    if (condition == nullptr || mix == nullptr || w_delta == nullptr || w_product == nullptr ||
        w_sum == nullptr)
    {
      return false;
    }
    if (!connect_exact_float_predicate(node, ctx)) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("B"));
      graph->connect(ctx.resolve_vector4_w(link->second), w_delta->input("Value1"));
    }
    if (const auto link = node.links.find("in2"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("A"));
      graph->connect(ctx.resolve_vector4_w(link->second), w_delta->input("Value2"));
      graph->connect(ctx.resolve_vector4_w(link->second), w_sum->input("Value1"));
    }
    graph->connect(condition->output("Value"), mix->input("Factor"));
    graph->connect(w_delta->output("Value"), w_product->input("Value1"));
    graph->connect(condition->output("Value"), w_product->input("Value2"));
    graph->connect(w_product->output("Value"), w_sum->input("Value2"));
    return true;
  }
  if (is_color4_conditional(node.nodedef)) {
    MathNode *condition = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".condition", node));
    MixNode *mix = static_cast<MixNode *>(ctx.require_lowered(node.name, node));
    MathNode *alpha_delta = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".Alpha.delta", node));
    MathNode *alpha_product = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".Alpha.product", node));
    MathNode *alpha_sum = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".Alpha", node));
    if (condition == nullptr || mix == nullptr || alpha_delta == nullptr ||
        alpha_product == nullptr || alpha_sum == nullptr)
    {
      return false;
    }
    if (!connect_exact_float_predicate(node, ctx)) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("Color2"));
      graph->connect(ctx.resolve_color4_alpha(link->second), alpha_delta->input("Value1"));
    }
    if (const auto link = node.links.find("in2"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), mix->input("Color1"));
      graph->connect(ctx.resolve_color4_alpha(link->second), alpha_delta->input("Value2"));
      graph->connect(ctx.resolve_color4_alpha(link->second), alpha_sum->input("Value1"));
    }
    graph->connect(condition->output("Value"), mix->input("Fac"));
    graph->connect(alpha_delta->output("Value"), alpha_product->input("Value1"));
    graph->connect(condition->output("Value"), alpha_product->input("Value2"));
    graph->connect(alpha_product->output("Value"), alpha_sum->input("Value2"));
    return true;
  }
  if (is_float_conditional(node.nodedef)) {
    MathNode *condition = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".condition", node));
    MathNode *select = static_cast<MathNode *>(ctx.require_lowered(node.name, node));
    if (condition == nullptr || select == nullptr) {
      return false;
    }
    const auto connect_operand = [&](const char *input_name, ShaderInput *socket) {
      if (const auto input = node.links.find(input_name); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), socket);
      }
    };
    if (!connect_exact_float_predicate(node, ctx)) {
      return false;
    }
    connect_operand("in1", select->input("Value2"));
    connect_operand("in2", select->input("Value3"));
    graph->connect(condition->output("Value"), select->input("Value1"));
    return true;
  }
  if (is_color_conditional(node.nodedef)) {
    MathNode *condition = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".condition", node));
    MixNode *mix = static_cast<MixNode *>(ctx.require_lowered(node.name, node));
    if (condition == nullptr || mix == nullptr) {
      return false;
    }
    if (!connect_exact_float_predicate(node, ctx)) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end())
      graph->connect(ctx.resolve_output(link->second), mix->input("Color2"));
    if (const auto link = node.links.find("in2"); link != node.links.end())
      graph->connect(ctx.resolve_output(link->second), mix->input("Color1"));
    graph->connect(condition->output("Value"), mix->input("Fac"));
    return true;
  }
  if (is_vector_conditional(node.nodedef)) {
    MathNode *condition = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".condition", node));
    MixVectorNode *mix = static_cast<MixVectorNode *>(ctx.require_lowered(node.name, node));
    if (condition == nullptr || mix == nullptr) {
      return false;
    }
    if (!connect_exact_float_predicate(node, ctx)) {
      return false;
    }
    if (const auto link = node.links.find("in1"); link != node.links.end())
      graph->connect(ctx.resolve_output(link->second), mix->input("B"));
    if (const auto link = node.links.find("in2"); link != node.links.end())
      graph->connect(ctx.resolve_output(link->second), mix->input("A"));
    graph->connect(condition->output("Value"), mix->input("Factor"));
    return true;
  }
  /* boolean-result: only the predicate operands are wired. */
  return connect_exact_float_predicate(node, ctx);
}

/* Per (id, link.type) exactly what the old lowered_output() chain returned
 * for plain conditional producers: the Float section's is_float_conditional
 * branch (and tail) "Value", the Color3 section tail "Color", the typed
 * membership terms "Result" for Vector2/Vector3/Vector4 and "Color" for
 * Color4, the Boolean section's ".condition" for boolean results, the
 * Integer section's ".float" companion, and the unconditional Matrix
 * section's "Object" (the folded TextureCoordinateNode carrier). */
ShaderOutput *resolve_conditionals_output(const Link &link,
                                          const Node & /*source*/,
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
      ShaderNode *const *condition = ctx.find(ctx.lowered_nodes,
                                              link.source_node + ".condition");
      return condition == nullptr ? nullptr : (*condition)->output("Value");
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
 * Vector4 conditionals build ".Alpha" / ".W" companion networks in the
 * creation handler. */
ShaderOutput *lowered_conditionals_color4_alpha(const Link &link,
                                                const Node & /*source*/,
                                                const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

ShaderOutput *lowered_conditionals_vector4_w(const Link &link,
                                             const Node & /*source*/,
                                             const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_conditionals_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_predicate_conditional,
                           lower_create_conditionals,
                           lower_connect_conditionals,
                           resolve_conditionals_output};
  for (const char *id : {ifgreater_float_id,
                         ifgreatereq_float_id,
                         ifequal_float_id,
                         ifgreater_integer_id,
                         ifgreatereq_integer_id,
                         ifequal_integer_id,
                         ifgreater_color3_id,
                         ifgreatereq_color3_id,
                         ifequal_color3_id,
                         ifgreater_vector2_id,
                         ifgreatereq_vector2_id,
                         ifequal_vector2_id,
                         ifgreater_vector3_id,
                         ifgreatereq_vector3_id,
                         ifequal_vector3_id})
  {
    registry.add(id, handlers);
  }
  /* Matrix outputs fold in the creation handler and have no connect branch
   * (validate() admits only literal operands and arms for them). */
  handlers.lower_connect = nullptr;
  for (const char *id : {ifgreater_matrix33_id,
                         ifgreatereq_matrix33_id,
                         ifequal_matrix33_id,
                         ifgreater_matrix44_id,
                         ifgreatereq_matrix44_id,
                         ifequal_matrix44_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's hooks between id groups: a stale member
   * would silently attach the previous group's hook to a later id. */
  handlers.lower_connect = lower_connect_conditionals;
  /* The boolean-result trio keeps its own reachable validate branch (the
   * fused body never matched it). */
  handlers.validate = validate_boolean_result_conditional;
  for (const char *id : {ifgreater_boolean_id, ifgreatereq_boolean_id, ifequal_boolean_id}) {
    registry.add(id, handlers);
  }
  handlers.validate = validate_predicate_conditional;
  /* The Color4 conditionals own their alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_conditionals_color4_alpha;
  for (const char *id : {ifgreater_color4_id, ifgreatereq_color4_id, ifequal_color4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = nullptr;
  /* The Vector4 conditionals own their W sidecar. */
  handlers.lowered_vector4_w = lowered_conditionals_vector4_w;
  for (const char *id : {ifgreater_vector4_id, ifgreatereq_vector4_id, ifequal_vector4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
