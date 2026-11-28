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

/* MaterialX color4-sidecar boundary adapters (see lower_color4.cpp /
 * lower_color4_composite.cpp / lower_color4_mix.cpp for the family's
 * operation and compositing siblings): the Color4 converts in both
 * directions, the combine2/combine4 channel builders and separate4. These
 * were the hoisted Vector4/Color4 adapter branches of lower_nodes()'s
 * creation pass (hoisted out of the main else-if chain purely for MSVC's
 * block-nesting limit, C1061). Color4 values are represented internally as
 * RGB plus a parallel alpha scalar; each adapter builds or forwards the
 * ".Alpha" companion. */
constexpr const char *convert_color4_color3_id = "ND_convert_color4_color3";
constexpr const char *convert_color4_vector2_id = "ND_convert_color4_vector2";
constexpr const char *convert_color4_vector3_id = "ND_convert_color4_vector3";
constexpr const char *convert_color4_vector4_id = "ND_convert_color4_vector4";
constexpr const char *convert_vector4_color4_id = "ND_convert_vector4_color4";
constexpr const char *convert_vector2_color4_id = "ND_convert_vector2_color4";
constexpr const char *convert_vector3_color4_id = "ND_convert_vector3_color4";
constexpr const char *convert_float_color4_id = "ND_convert_float_color4";
constexpr const char *convert_boolean_color4_id = "ND_convert_boolean_color4";
constexpr const char *convert_integer_color4_id = "ND_convert_integer_color4";
constexpr const char *convert_color3_color4_id = "ND_convert_color3_color4";
constexpr const char *combine2_color4cf_id = "ND_combine2_color4CF";
constexpr const char *combine4_color4_id = "ND_combine4_color4";
constexpr const char *separate4_color4_id = "ND_separate4_color4";

/* Non-family ids named by the verbatim copies below (the fused scalar
 * convert validate/connect bodies admit the vector4 scalar converts too;
 * those ids never reach this file's handlers — only the registered color4
 * ids dispatch here). */
constexpr const char *convert_float_vector4_id = "ND_convert_float_vector4";
constexpr const char *convert_boolean_vector4_id = "ND_convert_boolean_vector4";
constexpr const char *convert_integer_vector4_id = "ND_convert_integer_vector4";

/* --- Validation (verbatim from validate()'s chain branches) --- */

/* REDUCED copy of the fused color4<->vector4 convert validate branch: this
 * handler registers only the three from-color4 ids, so the branch's
 * convert_vector4_color4 arms (the literal vector4 payload and the
 * has_native_w neighbor check on the vector4 producer) are unreachable here
 * and are not copied. convert_vector4_color4 keeps a null validate hook and
 * still validates through the staying chain branch, whose has_native_w list
 * is a neighbor check on arbitrary vector4 producers (a shared service this
 * family does not own). */
bool validate_color4_vector_convert(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.links.find("in");
  const auto literal_color4 = node.float4_inputs.find("in");
  const auto output = node.outputs.find("out");
  const Type output_type = node.nodedef == convert_color4_vector2_id ? Type::Vector2 :
                           node.nodedef == convert_color4_vector3_id ? Type::Vector3 :
                                                                       Type::Vector4;
  const bool has_link = input != node.links.end();
  const bool has_literal = literal_color4 != node.float4_inputs.end();
  if (has_link == has_literal ||
      (has_link && !ctx.valid_link(input->second, Type::Color4)) ||
      (literal_color4 != node.float4_inputs.end() && !ctx.finite(literal_color4->second)) ||
      output == node.outputs.end() || output->second != output_type ||
      node.links.size() != size_t(has_link) || node.outputs.size() != 1 ||
      !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      node.float4_inputs.size() != size_t(has_literal) ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_convert_color4_color3(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.links.find("in");
  const auto literal = node.float4_inputs.find("in");
  const auto output = node.outputs.find("out");
  const bool has_link = input != node.links.end();
  const bool has_literal = literal != node.float4_inputs.end();
  if (has_link == has_literal ||
      (has_link && !ctx.valid_link(input->second, Type::Color4)) ||
      (has_literal && !ctx.finite(literal->second)) || output == node.outputs.end() ||
      output->second != Type::Color3 || node.links.size() != size_t(has_link) ||
      node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || node.float4_inputs.size() != size_t(has_literal) ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_convert_to_color4(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.links.find("in");
  const auto output = node.outputs.find("out");
  const Type input_type = node.nodedef == convert_color3_color4_id  ? Type::Color3 :
                          node.nodedef == convert_vector2_color4_id ? Type::Vector2 :
                                                                      Type::Vector3;
  const float3 *literal_color3 = ValidateContext::find(node.color3_inputs, "in");
  const float2 *literal_vector2 = ValidateContext::find(node.vector2_inputs, "in");
  const float3 *literal_vector3 = ValidateContext::find(node.vector3_inputs, "in");
  const bool has_link = input != node.links.end();
  const bool has_literal = input_type == Type::Color3  ? literal_color3 != nullptr :
                           input_type == Type::Vector2 ? literal_vector2 != nullptr :
                                                         literal_vector3 != nullptr;
  const bool literal_is_finite = !has_literal                 ? true :
                                 input_type == Type::Color3   ? ctx.finite(*literal_color3) :
                                 input_type == Type::Vector2  ? ctx.finite(*literal_vector2) :
                                                                ctx.finite(*literal_vector3);
  if (has_link == has_literal ||
      (has_link && !ctx.valid_link(input->second, input_type)) ||
      !literal_is_finite || output == node.outputs.end() || output->second != Type::Color4 ||
      node.links.size() != size_t(has_link) || node.outputs.size() != 1 ||
      !node.inputs.empty() || !node.int_inputs.empty() ||
      node.color3_inputs.size() != size_t(input_type == Type::Color3 && has_literal) ||
      !node.float4_inputs.empty() ||
      node.vector2_inputs.size() != size_t(input_type == Type::Vector2 && has_literal) ||
      node.vector3_inputs.size() != size_t(input_type == Type::Vector3 && has_literal) ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_scalar_color4_convert(const Node &node, const ValidateContext &ctx)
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

bool validate_combine2_color4cf(const Node &node, const ValidateContext &ctx)
{
  const auto color_link = node.links.find("in1");
  const auto alpha_link = node.links.find("in2");
  const auto color_literal = node.color3_inputs.find("in1");
  const auto alpha_literal = node.inputs.find("in2");
  const auto output = node.outputs.find("out");
  const bool has_color_link = color_link != node.links.end();
  const bool has_alpha_link = alpha_link != node.links.end();
  const bool has_color_literal = color_literal != node.color3_inputs.end();
  const bool has_alpha_literal = alpha_literal != node.inputs.end();
  if (has_color_link == has_color_literal || has_alpha_link == has_alpha_literal ||
      (has_color_link && !ctx.valid_link(color_link->second, Type::Color3)) ||
      (has_alpha_link && !ctx.valid_link(alpha_link->second, Type::Float)) ||
      (has_color_literal && !ctx.finite(color_literal->second)) ||
      (has_alpha_literal && !std::isfinite(alpha_literal->second)) ||
      output == node.outputs.end() || output->second != Type::Color4 ||
      node.links.size() != size_t(has_color_link) + size_t(has_alpha_link) ||
      node.inputs.size() != size_t(has_alpha_literal) ||
      node.color3_inputs.size() != size_t(has_color_literal) || node.outputs.size() != 1 ||
      !node.int_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_combine4_color4(const Node &node, const ValidateContext &ctx)
{
  size_t literal_count = 0;
  size_t link_count = 0;
  for (const char *input_name : {"in1", "in2", "in3", "in4"}) {
    const float *literal = ValidateContext::find(node.inputs, input_name);
    const Link *link = ValidateContext::find(node.links, input_name);
    const bool has_literal = literal != nullptr;
    const bool has_link = link != nullptr;
    if (has_literal == has_link || (has_literal && !std::isfinite(*literal)) ||
        (has_link && !ctx.valid_link(*link, Type::Float)))
    {
      return false;
    }
    literal_count += size_t(has_literal);
    link_count += size_t(has_link);
  }
  const auto output = node.outputs.find("out");
  if (literal_count + link_count != 4 || node.inputs.size() != literal_count ||
      node.links.size() != link_count || output == node.outputs.end() ||
      output->second != Type::Color4 || node.outputs.size() != 1 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_separate4_color4(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.links.find("in");
  const auto literal = node.float4_inputs.find("in");
  const Type *outr = ValidateContext::find(node.outputs, "outr");
  const Type *outg = ValidateContext::find(node.outputs, "outg");
  const Type *outb = ValidateContext::find(node.outputs, "outb");
  const Type *outa = ValidateContext::find(node.outputs, "outa");
  if ((input == node.links.end()) == (literal == node.float4_inputs.end()) ||
      (input != node.links.end() && !ctx.valid_link(input->second, Type::Color4)) ||
      (literal != node.float4_inputs.end() && !ctx.finite(literal->second)) ||
      node.links.size() != size_t(input != node.links.end()) ||
      node.float4_inputs.size() != size_t(literal != node.float4_inputs.end()) ||
      node.outputs.size() != 4 || outr == nullptr || outg == nullptr || outb == nullptr ||
      outa == nullptr || *outr != Type::Float || *outg != Type::Float ||
      *outb != Type::Float || *outa != Type::Float ||
      !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* --- Creation handlers (verbatim from lower_nodes()'s creation pass; the
 * convert branches were the hoisted Color4 adapter members, each carrying
 * its own name/registration tail). --- */

bool lower_create_color4_adapters(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  bool preserve_lowered_name = false;
  if (node.nodedef == convert_color4_vector4_id) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    MathNode *w = graph->create_node<MathNode>();
    /* Literal operand: seed the RGB the connect pass would have wired in.
     * This branch is separate from the color4->vector2/vector3 one below and
     * needs its own seeding. */
    if (const auto value = node.float4_inputs.find("in"); value != node.float4_inputs.end()) {
      separate->set_color(make_float3(value->second.x, value->second.y, value->second.z));
      vector->set_x(value->second.x);
      vector->set_y(value->second.y);
      vector->set_z(value->second.z);
      w->set_value1(value->second.w);
    }
    w->name = node.name + ".W";
    w->set_math_type(NODE_MATH_ADD);
    w->set_value2(0.0f);
    ctx.lowered_nodes.emplace(separate->name, separate);
    ctx.lowered_nodes.emplace(w->name, w);
    lowered = vector;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_color4_vector3_id || node.nodedef == convert_color4_vector2_id) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    /* Literal operand: no upstream node for the connect pass to wire into
     * Color, so seed the socket. Color4 literals live in float4_inputs; the
     * separate node only consumes RGB, and W is handled by the caller for
     * the vector4 variant. */
    if (const auto value = node.float4_inputs.find("in"); value != node.float4_inputs.end()) {
      separate->set_color(make_float3(value->second.x, value->second.y, value->second.z));
      combine->set_x(value->second.x);
      combine->set_y(value->second.y);
      combine->set_z(value->second.z);
    }
    if (node.nodedef == convert_color4_vector2_id) {
      combine->set_z(0.0f);
    }
    ctx.lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_vector2_color4_id || node.nodedef == convert_vector3_color4_id) {
    const float2 *literal_vector2 = ctx.find(node.vector2_inputs, "in");
    const float3 *literal_vector3 = ctx.find(node.vector3_inputs, "in");
    const float3 vector = literal_vector2 != nullptr ?
                              make_float3(literal_vector2->x, literal_vector2->y, 0.0f) :
                          literal_vector3 != nullptr ? *literal_vector3 :
                                                       zero_float3();
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    separate->set_vector(vector);
    CombineColorNode *color = graph->create_node<CombineColorNode>();
    color->set_color_type(NODE_COMBSEP_COLOR_RGB);
    color->set_r(vector.x);
    color->set_g(vector.y);
    color->set_b(vector.z);
    MathNode *alpha = graph->create_node<MathNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_math_type(NODE_MATH_ADD);
    alpha->set_value1(1.0f);
    alpha->set_value2(0.0f);
    ctx.lowered_nodes.emplace(separate->name, separate);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    lowered = color;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_vector4_color4_id) {
    SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
    separate->name = node.name + ".separate";
    if (const auto value = node.vector4_inputs.find("in"); value != node.vector4_inputs.end()) {
      separate->set_vector(make_float3(value->second.x, value->second.y, value->second.z));
    }
    CombineColorNode *color = graph->create_node<CombineColorNode>();
    color->set_color_type(NODE_COMBSEP_COLOR_RGB);
    MathNode *alpha = graph->create_node<MathNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_math_type(NODE_MATH_ADD);
    alpha->set_value2(0.0f);
    if (const auto value = node.vector4_inputs.find("in"); value != node.vector4_inputs.end()) {
      alpha->set_value1(value->second.w);
    }
    ctx.lowered_nodes.emplace(separate->name, separate);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    lowered = color;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_float_color4_id || node.nodedef == convert_boolean_color4_id ||
      node.nodedef == convert_integer_color4_id)
  {
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    ValueNode *alpha = graph->create_node<ValueNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_value(0.0f);
    /* Literal operand: broadcast the scalar into RGB and the alpha sidecar,
     * since the connect pass has no upstream output to wire. */
    const float *literal_float = ctx.find(node.inputs, "in");
    const int *literal_int = ctx.find(node.int_inputs, "in");
    if (literal_float != nullptr || literal_int != nullptr) {
      const float scalar = literal_float != nullptr ? *literal_float : float(*literal_int);
      combine->set_r(scalar);
      combine->set_g(scalar);
      combine->set_b(scalar);
      alpha->set_value(scalar);
    }
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    lowered = combine;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == combine2_color4cf_id) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".input";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto input = node.color3_inputs.find("in1"); input != node.color3_inputs.end()) {
      separate->set_color(input->second);
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto input = node.color3_inputs.find("in1"); input != node.color3_inputs.end()) {
      combine->set_r(input->second.x);
      combine->set_g(input->second.y);
      combine->set_b(input->second.z);
    }
    ValueNode *alpha = graph->create_node<ValueNode>();
    alpha->name = node.name + ".Alpha";
    const float *alpha_literal = ctx.find(node.inputs, "in2");
    alpha->set_value(alpha_literal != nullptr ? *alpha_literal : 0.0f);
    ctx.lowered_nodes.emplace(separate->name, separate);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    lowered = combine;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == combine4_color4_id) {
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto input = node.inputs.find("in1"); input != node.inputs.end()) {
      combine->set_r(input->second);
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      combine->set_g(input->second);
    }
    if (const auto input = node.inputs.find("in3"); input != node.inputs.end()) {
      combine->set_b(input->second);
    }
    ValueNode *alpha = graph->create_node<ValueNode>();
    alpha->name = node.name + ".Alpha";
    const float *alpha_literal = ctx.find(node.inputs, "in4");
    alpha->set_value(alpha_literal != nullptr ? *alpha_literal : 0.0f);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    lowered = combine;
    lowered->name = node.name;
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == convert_color3_color4_id) {
    const float3 *color_literal = ctx.find(node.color3_inputs, "in");
    const float3 color = color_literal != nullptr ? *color_literal : zero_float3();
    ValueNode *alpha = graph->create_node<ValueNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_value(1.0f);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    if (color_literal != nullptr) {
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
      combine->set_r(color.x);
      combine->set_g(color.y);
      combine->set_b(color.z);
      lowered = combine;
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
  }
  else if (node.nodedef == convert_color4_color3_id) {
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      lowered = ctx.require_lowered(input->second.source_node, node);
      if (lowered == nullptr) {
        return false;
      }
      preserve_lowered_name = true;
    }
    else {
      const float4 *value_literal = ctx.require(node.float4_inputs, "in", node, "input");
      if (value_literal == nullptr) {
        return false;
      }
      const float4 value = *value_literal;
      CombineColorNode *color = graph->create_node<CombineColorNode>();
      color->set_color_type(NODE_COMBSEP_COLOR_RGB);
      color->set_r(value.x);
      color->set_g(value.y);
      color->set_b(value.z);
      lowered = color;
    }
  }
  else if (node.nodedef == separate4_color4_id) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto input = node.float4_inputs.find("in"); input != node.float4_inputs.end()) {
      separate->set_color(make_float3(input->second.x, input->second.y, input->second.z));
      ValueNode *alpha = graph->create_node<ValueNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_value(input->second.w);
      ctx.lowered_nodes.emplace(alpha->name, alpha);
    }
    lowered = separate;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") reached the color4 adapter family with no creation handler");
  }
  /* The creation pass's shared registration tail. */
  if (!preserve_lowered_name) {
    lowered->name = node.name;
  }
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection handlers (verbatim from lower_nodes()'s connection pass;
 * the scalar-convert branch is the fused color4/vector4 body, whose vector4
 * arms are unreachable here). --- */

bool lower_connect_color4_adapters(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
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
  if (node.nodedef == combine2_color4cf_id) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate->input("Color"));
    }
    graph->connect(separate->output("Red"), combine->input("Red"));
    graph->connect(separate->output("Green"), combine->input("Green"));
    graph->connect(separate->output("Blue"), combine->input("Blue"));
    return true;
  }
  if (node.nodedef == combine4_color4_id) {
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (combine == nullptr) {
      return false;
    }
    for (const auto &[input_name, socket_name] :
         {std::pair{"in1", "Red"}, std::pair{"in2", "Green"}, std::pair{"in3", "Blue"}})
    {
      if (const auto input = node.links.find(input_name); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), combine->input(socket_name));
      }
    }
    /* A linked alpha is forwarded by lowered_alpha_output(). The literal
     * .Alpha sidecar is a ValueNode and has no input socket to connect. */
    return true;
  }
  if (node.nodedef == convert_color4_vector2_id || node.nodedef == convert_color4_vector3_id ||
      node.nodedef == convert_color4_vector4_id)
  {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* Only the INPUT wire is conditional. separate -> combine is internal to
     * this lowering and is needed either way; lower() seeded separate's Color
     * from the literal, so it still has real values to split. */
    const auto c4_link = node.links.find("in");
    if (c4_link != node.links.end()) {
      graph->connect(ctx.resolve_output(c4_link->second), separate->input("Color"));
    }
    graph->connect(separate->output("Red"), combine->input("X"));
    graph->connect(separate->output("Green"), combine->input("Y"));
    if (node.nodedef != convert_color4_vector2_id) {
      graph->connect(separate->output("Blue"), combine->input("Z"));
    }
    if (node.nodedef == convert_color4_vector4_id) {
      ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
      if (w == nullptr) {
        return false;
      }
      if (c4_link != node.links.end()) {
        graph->connect(ctx.resolve_color4_alpha(c4_link->second), w->input("Value1"));
      }
      else {
        /* The alpha the W sidecar wants is the literal's own fourth
         * component; there is no upstream node to resolve. `.W` here is a
         * MathNode(ADD, value2=0) -- NOT a ValueNode -- so the literal goes
         * into Value1, which is exactly the socket the link would have fed. */
        const float4 *value = ctx.find(node.float4_inputs, "in");
        static_cast<MathNode *>(w)->set_value1(value != nullptr ? value->w : 0.0f);
      }
    }
    return true;
  }
  if (node.nodedef == convert_vector2_color4_id || node.nodedef == convert_vector3_color4_id) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    graph->connect(separate->output("X"), combine->input("Red"));
    graph->connect(separate->output("Y"), combine->input("Green"));
    if (node.nodedef == convert_vector3_color4_id) {
      graph->connect(separate->output("Z"), combine->input("Blue"));
    }
    return true;
  }
  if (node.nodedef == convert_vector4_color4_id) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
    if (separate == nullptr || combine == nullptr || alpha == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Vector"));
    }
    graph->connect(separate->output("X"), combine->input("Red"));
    graph->connect(separate->output("Y"), combine->input("Green"));
    graph->connect(separate->output("Z"), combine->input("Blue"));
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_vector4_w(_in_link->second), alpha->input("Value1"));
    }
    return true;
  }
  if (node.nodedef == separate4_color4_id) {
    /* Guarded: an unguarded raw links lookup throws std::out_of_range mid-render
     * as soon as validate() admits a literal for this input -- a renderer
     * abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      ShaderNode *separate = ctx.require_lowered(node.name, node);
      if (separate == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Color"));
    }
    return true;
  }
  if (node.nodedef == convert_color4_color3_id || node.nodedef == convert_color3_color4_id) {
    /* No connection-pass branch existed for these adapters: the color3<->
     * color4 converts either alias the upstream lowered node or seed
     * literals at creation, and their alpha forwards through the sidecar
     * chain. */
    return true;
  }
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") reached the color4 adapter family with no connection handler");
}

/* --- Output resolution (verbatim from lowered_output()'s pre-section
 * separate4 branch and its typed sections). --- */

ShaderOutput *resolve_color4_adapters_output(const Link &link,
                                             const Node &source,
                                             const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (source.nodedef == separate4_color4_id) {
    if (link.source_output == "outr")
      return lowered->output("Red");
    if (link.source_output == "outg")
      return lowered->output("Green");
    if (link.source_output == "outb")
      return lowered->output("Blue");
    if (link.source_output == "outa") {
      if (const auto input = source.links.find("in"); input != source.links.end()) {
        return ctx.resolve_color4_alpha(input->second);
      }
      ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
      return alpha == nullptr ? nullptr : (*alpha)->output("Value");
    }
    return nullptr;
  }
  if (link.type == Type::Color3) {
    if (source.nodedef == convert_color4_color3_id) {
      if (const auto input = source.links.find("in"); input != source.links.end()) {
        return ctx.resolve(input->second);
      }
      return lowered->output("Color");
    }
    return nullptr;
  }
  if (link.type == Type::Vector2) {
    if (source.nodedef == convert_color4_vector2_id) {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  if (link.type == Type::Vector3) {
    if (source.nodedef == convert_color4_vector3_id) {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  if (link.type == Type::Vector4) {
    if (source.nodedef == convert_color4_vector4_id) {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  if (link.type == Type::Color4) {
    if (source.nodedef == convert_color3_color4_id) {
      if (const auto input = source.links.find("in"); input != source.links.end()) {
        return ctx.resolve(input->second);
      }
      return lowered->output("Color");
    }
    return lowered->output("Color");
  }
  return nullptr;
}

/* Replaces this family's branches in graph.cpp's lowered_color4_alpha_output()
 * chain. */
ShaderOutput *lowered_color4_adapters_alpha(const Link &link,
                                            const Node &source,
                                            const ResolveContext &ctx)
{
  if (source.nodedef == convert_float_color4_id || source.nodedef == convert_boolean_color4_id ||
      source.nodedef == convert_integer_color4_id)
  {
    if (const auto input = source.links.find("in"); input != source.links.end()) {
      return ctx.resolve(input->second);
    }
  }
  if (source.nodedef == combine2_color4cf_id) {
    if (const auto input = source.links.find("in2"); input != source.links.end()) {
      return ctx.resolve(input->second);
    }
  }
  if (source.nodedef == combine4_color4_id) {
    if (const auto input = source.links.find("in4"); input != source.links.end()) {
      return ctx.resolve(input->second);
    }
  }
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

/* Replaces convert_color4_vector4's term in graph.cpp's
 * lowered_vector4_w_output() membership: its creation builds a real ".W"
 * MathNode companion. */
ShaderOutput *lowered_color4_adapters_vector4_w(const Link &link,
                                                const Node & /*source*/,
                                                const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_color4_adapter_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_color4_vector_convert,
                           lower_create_color4_adapters,
                           lower_connect_color4_adapters,
                           resolve_color4_adapters_output};
  /* The color4->vector converts produce no color4 output; only the vector4
   * variant owns a W sidecar. */
  for (const char *id : {convert_color4_vector2_id, convert_color4_vector3_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = lowered_color4_adapters_vector4_w;
  registry.add(convert_color4_vector4_id, handlers);
  handlers.lowered_vector4_w = nullptr;

  handlers.validate = validate_convert_color4_color3;
  registry.add(convert_color4_color3_id, handlers);

  /* convert_vector4_color4 keeps a NULL validate hook: its chain branch
   * stays in graph.cpp because its admission's has_native_w list is a
   * neighbor check on arbitrary vector4 producers through the shared
   * vector4 predicate surface, which this family does not own. */
  handlers.validate = nullptr;
  handlers.lowered_color4_alpha = lowered_color4_adapters_alpha;
  registry.add(convert_vector4_color4_id, handlers);

  handlers.validate = validate_convert_to_color4;
  for (const char *id :
       {convert_vector2_color4_id, convert_vector3_color4_id, convert_color3_color4_id})
  {
    registry.add(id, handlers);
  }
  handlers.validate = validate_scalar_color4_convert;
  for (const char *id :
       {convert_float_color4_id, convert_boolean_color4_id, convert_integer_color4_id})
  {
    registry.add(id, handlers);
  }
  handlers.validate = validate_combine2_color4cf;
  registry.add(combine2_color4cf_id, handlers);
  handlers.validate = validate_combine4_color4;
  registry.add(combine4_color4_id, handlers);
  /* Reset the reused aggregate's sidecar hook before the last id: separate4
   * emits Float outputs and owns no color4 alpha of its own (its "outa"
   * resolves through its own resolve_output branch). */
  handlers.lowered_color4_alpha = nullptr;
  handlers.validate = validate_separate4_color4;
  registry.add(separate4_color4_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
