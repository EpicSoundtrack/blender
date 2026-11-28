/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_defs.mtlx procedural2d 2D shapes: the checkerboard, grid
 * and crosshatch Color3 masks, the circle/cloverleaf/hexagon/line scalar
 * masks, and the splitlr/splittb two-value selections in every value type.
 * stdlib_ng.mtlx implements the masks as exact scale/offset/modulo/
 * signed-distance float math broadcast where needed, and the splits as a
 * value selection with a center threshold; Cycles' Math/VectorMath/Mix nodes
 * express each graph exactly. The tiledcircles/tiledcloverleafs/tiledhexagons
 * siblings live in lower_shapes2d_tiled.cpp. */
constexpr const char *checkerboard_color3_id = "ND_checkerboard_color3";
constexpr const char *grid_color3_id = "ND_grid_color3";
constexpr const char *crosshatch_color3_id = "ND_crosshatch_color3";
constexpr const char *circle_float_id = "ND_circle_float";
constexpr const char *cloverleaf_float_id = "ND_cloverleaf_float";
constexpr const char *hexagon_float_id = "ND_hexagon_float";
constexpr const char *line_float_id = "ND_line_float";
constexpr const char *splitlr_float_id = "ND_splitlr_float";
constexpr const char *splittb_float_id = "ND_splittb_float";
constexpr const char *splitlr_color3_id = "ND_splitlr_color3";
constexpr const char *splittb_color3_id = "ND_splittb_color3";
constexpr const char *splitlr_color4_id = "ND_splitlr_color4";
constexpr const char *splittb_color4_id = "ND_splittb_color4";
constexpr const char *splitlr_vector2_id = "ND_splitlr_vector2";
constexpr const char *splittb_vector2_id = "ND_splittb_vector2";
constexpr const char *splitlr_vector3_id = "ND_splitlr_vector3";
constexpr const char *splittb_vector3_id = "ND_splittb_vector3";
constexpr const char *splitlr_vector4_id = "ND_splitlr_vector4";
constexpr const char *splittb_vector4_id = "ND_splittb_vector4";

bool is_procedural2d_scalar_shape(const string &nodedef)
{
  return nodedef == circle_float_id || nodedef == cloverleaf_float_id ||
         nodedef == hexagon_float_id || nodedef == line_float_id;
}

bool is_scalar_split(const string &nodedef)
{
  return nodedef == splitlr_float_id || nodedef == splittb_float_id;
}

bool is_color3_split(const string &nodedef)
{
  return nodedef == splitlr_color3_id || nodedef == splittb_color3_id;
}

bool is_color4_split(const string &nodedef)
{
  return nodedef == splitlr_color4_id || nodedef == splittb_color4_id;
}

bool is_vector2_split(const string &nodedef)
{
  return nodedef == splitlr_vector2_id || nodedef == splittb_vector2_id;
}

bool is_vector3_split(const string &nodedef)
{
  return nodedef == splitlr_vector3_id || nodedef == splittb_vector3_id;
}

bool is_vector4_split(const string &nodedef)
{
  return nodedef == splitlr_vector4_id || nodedef == splittb_vector4_id;
}

bool is_vector_split(const string &nodedef)
{
  return is_vector2_split(nodedef) || is_vector3_split(nodedef) || is_vector4_split(nodedef);
}

bool split_is_top_to_bottom(const string &nodedef)
{
  return nodedef == splittb_float_id || nodedef == splittb_color3_id ||
         nodedef == splittb_color4_id || nodedef == splittb_vector2_id ||
         nodedef == splittb_vector3_id || nodedef == splittb_vector4_id;
}

/* uvtiling/uvoffset of checkerboard/grid/crosshatch: a finite literal XOR a
 * Vector2 link (literal-operand class: the lowered scale/offset VectorMath
 * nodes are seeded from the literal, or wired from the link). */
bool procedural2d_tiling_operand_valid(const Node &node,
                                       const char *name,
                                       const ValidateContext &ctx)
{
  const auto literal = node.vector2_inputs.find(name);
  const auto link = node.links.find(name);
  if (link != node.links.end()) {
    return literal == node.vector2_inputs.end() && ctx.valid_link(link->second, Type::Vector2);
  }
  return literal != node.vector2_inputs.end() && std::isfinite(literal->second.x) &&
         std::isfinite(literal->second.y);
}

/* The exact NG_line_float network, instantiated for the family's synthesized
 * line nodes (crosshatch's diagonals) as well as ND_line_float itself. The
 * synthesized nodes carry every control by construction; a missing one reads
 * as zero instead of the out-of-range throw the original raw map access
 * would have turned into a renderer abort. */
void add_line_procedural2d_lowering_nodes(const Node &node,
                                          ShaderGraph *graph,
                                          unordered_map<string, ShaderNode *> &lowered_nodes)
{
  const auto vector2_input = [&](const char *name) {
    const float2 *value = LowerContext::find(node.vector2_inputs, name);
    return value ? *value : zero_float2();
  };
  const float *radius_value = LowerContext::find(node.inputs, "radius");
  VectorMathNode *delta = graph->create_node<VectorMathNode>();
  delta->name = node.name + ".delta";
  delta->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  delta->set_vector2(make_float3(vector2_input("center").x, vector2_input("center").y, 0.0f));
  VectorMathNode *p_a = graph->create_node<VectorMathNode>();
  p_a->name = node.name + ".p_a";
  p_a->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  p_a->set_vector2(make_float3(vector2_input("point1").x, vector2_input("point1").y, 0.0f));
  VectorMathNode *b_a = graph->create_node<VectorMathNode>();
  b_a->name = node.name + ".b_a";
  b_a->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  b_a->set_vector1(make_float3(vector2_input("point2").x, vector2_input("point2").y, 0.0f));
  b_a->set_vector2(make_float3(vector2_input("point1").x, vector2_input("point1").y, 0.0f));
  VectorMathNode *dot_pa_ba = graph->create_node<VectorMathNode>();
  dot_pa_ba->name = node.name + ".dot_pa_ba";
  dot_pa_ba->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  VectorMathNode *dot_ba_ba = graph->create_node<VectorMathNode>();
  dot_ba_ba->name = node.name + ".dot_ba_ba";
  dot_ba_ba->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  MathNode *divide = graph->create_node<MathNode>();
  divide->name = node.name + ".divide_dots";
  divide->set_math_type(NODE_MATH_DIVIDE);
  ClampNode *clamp = graph->create_node<ClampNode>();
  clamp->name = node.name + ".clamp";
  clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  clamp->set_min(0.0f);
  clamp->set_max(1.0f);
  VectorMathNode *projected = graph->create_node<VectorMathNode>();
  projected->name = node.name + ".projected";
  projected->set_math_type(NODE_VECTOR_MATH_SCALE);
  VectorMathNode *distance = graph->create_node<VectorMathNode>();
  distance->name = node.name + ".distance";
  distance->set_math_type(NODE_VECTOR_MATH_DISTANCE);
  MathNode *condition = graph->create_node<MathNode>();
  condition->name = node.name + ".condition";
  condition->set_math_type(NODE_MATH_GREATER_THAN);
  condition->set_value2(radius_value ? *radius_value : 0.0f);
  MathNode *result = graph->create_node<MathNode>();
  result->name = node.name;
  result->set_math_type(NODE_MATH_SUBTRACT);
  result->set_value1(1.0f);
  for (ShaderNode *created : {static_cast<ShaderNode *>(delta),
                              static_cast<ShaderNode *>(p_a),
                              static_cast<ShaderNode *>(b_a),
                              static_cast<ShaderNode *>(dot_pa_ba),
                              static_cast<ShaderNode *>(dot_ba_ba),
                              static_cast<ShaderNode *>(divide),
                              static_cast<ShaderNode *>(clamp),
                              static_cast<ShaderNode *>(projected),
                              static_cast<ShaderNode *>(distance),
                              static_cast<ShaderNode *>(condition),
                              static_cast<ShaderNode *>(result)})
  {
    lowered_nodes.emplace(created->name, created);
  }
}

/* false when a required lowered node is missing (unreachable past the
 * family's lower_create; the caller routes the failure through ctx.fail
 * instead of the out-of-range throw the original raw lookups risked). */
bool connect_line_procedural2d_lowering_nodes(
    const Node &node,
    ShaderOutput *texcoord,
    ShaderGraph *graph,
    const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  const auto lowered = [&](const string &key) -> ShaderNode * {
    ShaderNode *const *entry = LowerContext::find(lowered_nodes, key);
    return entry ? *entry : nullptr;
  };
  ShaderNode *delta = lowered(node.name + ".delta");
  ShaderNode *p_a = lowered(node.name + ".p_a");
  ShaderNode *b_a = lowered(node.name + ".b_a");
  ShaderNode *dot_pa_ba = lowered(node.name + ".dot_pa_ba");
  ShaderNode *dot_ba_ba = lowered(node.name + ".dot_ba_ba");
  ShaderNode *divide = lowered(node.name + ".divide_dots");
  ShaderNode *clamp = lowered(node.name + ".clamp");
  ShaderNode *projected = lowered(node.name + ".projected");
  ShaderNode *distance = lowered(node.name + ".distance");
  ShaderNode *condition = lowered(node.name + ".condition");
  ShaderNode *result = lowered(node.name);
  if (!delta || !p_a || !b_a || !dot_pa_ba || !dot_ba_ba || !divide || !clamp || !projected ||
      !distance || !condition || !result)
  {
    return false;
  }
  graph->connect(texcoord, delta->input("Vector1"));
  graph->connect(delta->output("Vector"), p_a->input("Vector1"));
  graph->connect(p_a->output("Vector"), dot_pa_ba->input("Vector1"));
  graph->connect(b_a->output("Vector"), dot_pa_ba->input("Vector2"));
  graph->connect(b_a->output("Vector"), dot_ba_ba->input("Vector1"));
  graph->connect(b_a->output("Vector"), dot_ba_ba->input("Vector2"));
  graph->connect(dot_pa_ba->output("Value"), divide->input("Value1"));
  graph->connect(dot_ba_ba->output("Value"), divide->input("Value2"));
  graph->connect(divide->output("Value"), clamp->input("Value"));
  graph->connect(b_a->output("Vector"), projected->input("Vector1"));
  graph->connect(clamp->output("Result"), projected->input("Scale"));
  graph->connect(p_a->output("Vector"), distance->input("Vector1"));
  graph->connect(projected->output("Vector"), distance->input("Vector2"));
  graph->connect(distance->output("Value"), condition->input("Value1"));
  graph->connect(condition->output("Value"), result->input("Value2"));
  return true;
}

/* Replaces this family's validate() chain branches in graph.cpp. The guarded
 * raw map reads of the originals became checked ctx.find() pointers;
 * everything else is each branch body unchanged. */

bool validate_checkerboard(const Node &node, const ValidateContext &ctx)
{
  const auto color1 = node.color3_inputs.find("color1");
  const auto color2 = node.color3_inputs.find("color2");
  const auto color1_link = node.links.find("color1");
  const auto color2_link = node.links.find("color2");
  const auto tiling = node.vector2_inputs.find("uvtiling");
  const auto offset = node.vector2_inputs.find("uvoffset");
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const bool texcoord_link = texcoord_link_value != nullptr;
  const auto output = node.outputs.find("out");
  if ((color1 == node.color3_inputs.end()) == (color1_link == node.links.end()) ||
      (color2 == node.color3_inputs.end()) == (color2_link == node.links.end()) ||
      (color1 != node.color3_inputs.end() && !ctx.finite(color1->second)) ||
      (color2 != node.color3_inputs.end() && !ctx.finite(color2->second)) ||
      (color1_link != node.links.end() &&
       !ctx.valid_link(color1_link->second, Type::Color3)) ||
      (color2_link != node.links.end() &&
       !ctx.valid_link(color2_link->second, Type::Color3)) ||
      !procedural2d_tiling_operand_valid(node, "uvtiling", ctx) ||
      !procedural2d_tiling_operand_valid(node, "uvoffset", ctx) ||
      texcoord_literal == texcoord_link ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      output == node.outputs.end() || output->second != Type::Color3 ||
      node.color3_inputs.size() != size_t(color1 != node.color3_inputs.end()) +
                                       size_t(color2 != node.color3_inputs.end()) ||
      node.vector2_inputs.size() != size_t(tiling != node.vector2_inputs.end()) +
                                        size_t(offset != node.vector2_inputs.end()) +
                                        size_t(texcoord_literal) ||
      node.links.size() != size_t(texcoord_link) + size_t(color1_link != node.links.end()) +
                               size_t(color2_link != node.links.end()) +
                               size_t(node.links.contains("uvtiling")) +
                               size_t(node.links.contains("uvoffset")) ||
      node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_grid_crosshatch(const Node &node, const ValidateContext &ctx)
{
  const auto tiling = node.vector2_inputs.find("uvtiling");
  const auto offset = node.vector2_inputs.find("uvoffset");
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const bool texcoord_link = texcoord_link_value != nullptr;
  const auto thickness = node.inputs.find("thickness");
  const auto thickness_link = node.links.find("thickness");
  const auto staggered = node.int_inputs.find("staggered");
  const auto staggered_link = node.links.find("staggered");
  const auto output = node.outputs.find("out");
  if (!procedural2d_tiling_operand_valid(node, "uvtiling", ctx) ||
      !procedural2d_tiling_operand_valid(node, "uvoffset", ctx) ||
      texcoord_literal == texcoord_link ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      /* thickness: finite literal XOR connected float. */
      (thickness == node.inputs.end()) == (thickness_link == node.links.end()) ||
      (thickness != node.inputs.end() && !std::isfinite(thickness->second)) ||
      (thickness_link != node.links.end() &&
       !ctx.valid_link(thickness_link->second, Type::Float)) ||
      /* staggered: exact 0/1 literal XOR Boolean link. */
      (staggered == node.int_inputs.end()) == (staggered_link == node.links.end()) ||
      (staggered != node.int_inputs.end() && staggered->second != 0 &&
       staggered->second != 1) ||
      (staggered_link != node.links.end() &&
       !ctx.valid_link(staggered_link->second, Type::Boolean)) ||
      output == node.outputs.end() || output->second != Type::Color3 ||
      node.vector2_inputs.size() != size_t(tiling != node.vector2_inputs.end()) +
                                        size_t(offset != node.vector2_inputs.end()) +
                                        size_t(texcoord_literal) ||
      node.links.size() != size_t(texcoord_link) + size_t(node.links.contains("uvtiling")) +
                               size_t(node.links.contains("uvoffset")) +
                               size_t(thickness_link != node.links.end()) +
                               size_t(staggered_link != node.links.end()) ||
      node.inputs.size() != size_t(thickness != node.inputs.end()) ||
      node.int_inputs.size() != size_t(staggered != node.int_inputs.end()) ||
      node.outputs.size() != 1 || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_scalar_shape(const Node &node, const ValidateContext &ctx)
{
  /* texcoord: link XOR vector2 literal (defaultgeomprop="UV0"). */
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const bool texcoord_link = texcoord_link_value != nullptr;
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const bool line = node.nodedef == line_float_id;
  size_t vector_literals = size_t(texcoord_literal), control_links = 0;
  auto vector_control = [&](const char *name) {
    const auto literal = node.vector2_inputs.find(name);
    const auto link = node.links.find(name);
    if ((literal != node.vector2_inputs.end()) == (link != node.links.end()))
      return false;
    if (literal != node.vector2_inputs.end()) {
      ++vector_literals;
      return ctx.finite(literal->second);
    }
    ++control_links;
    return ctx.valid_link(link->second, Type::Vector2);
  };
  const bool controls_valid = vector_control("center") &&
                              (!line ||
                               (vector_control("point1") && vector_control("point2")));
  const float *radius_literal_value = ctx.find(node.inputs, "radius");
  const Link *radius_link_value = ctx.find(node.links, "radius");
  const bool radius_literal = radius_literal_value != nullptr;
  const bool radius_link = radius_link_value != nullptr;
  const float2 *point1 = ctx.find(node.vector2_inputs, "point1");
  const float2 *point2 = ctx.find(node.vector2_inputs, "point2");
  const auto output = node.outputs.find("out");
  if (texcoord_link == texcoord_literal ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      !controls_valid || radius_literal == radius_link ||
      (radius_literal && !std::isfinite(*radius_literal_value)) ||
      (radius_link && !ctx.valid_link(*radius_link_value, Type::Float)) ||
      (line && point1 != nullptr && point2 != nullptr && point1->x == point2->x &&
       point1->y == point2->y) ||
      node.vector2_inputs.size() != vector_literals ||
      node.inputs.size() != size_t(radius_literal) ||
      node.links.size() != size_t(texcoord_link) + control_links + size_t(radius_link) ||
      output == node.outputs.end() || output->second != Type::Float ||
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

bool validate_split(const Node &node, const ValidateContext &ctx)
{
  const auto texcoord = node.links.find("texcoord");
  const bool texcoord_link = texcoord != node.links.end();
  const bool texcoord_literal = node.vector2_inputs.contains("texcoord");
  const auto output = node.outputs.find("out");
  const Type value_type = is_scalar_split(node.nodedef)  ? Type::Float :
                          is_color3_split(node.nodedef)  ? Type::Color3 :
                          is_color4_split(node.nodedef)  ? Type::Color4 :
                          is_vector2_split(node.nodedef) ? Type::Vector2 :
                          is_vector3_split(node.nodedef) ? Type::Vector3 :
                                                           Type::Vector4;
  const auto finite_literal = [&](const char *name) {
    switch (value_type) {
      case Type::Float: {
        const float *value = ctx.find(node.inputs, name);
        return value == nullptr || std::isfinite(*value);
      }
      case Type::Color3: {
        const float3 *value = ctx.find(node.color3_inputs, name);
        return value == nullptr || ctx.finite(*value);
      }
      case Type::Color4: {
        const float4 *value = ctx.find(node.float4_inputs, name);
        return value == nullptr || ctx.finite(*value);
      }
      case Type::Vector2: {
        const float2 *value = ctx.find(node.vector2_inputs, name);
        return value == nullptr || ctx.finite(*value);
      }
      case Type::Vector3: {
        const float3 *value = ctx.find(node.vector3_inputs, name);
        return value == nullptr || ctx.finite(*value);
      }
      default: {
        const float4 *value = ctx.find(node.vector4_inputs, name);
        return value == nullptr || ctx.finite(*value);
      }
    }
  };
  const auto has_literal = [&](const char *name) {
    return value_type == Type::Float   ? node.inputs.contains(name) :
           value_type == Type::Color3  ? node.color3_inputs.contains(name) :
           value_type == Type::Color4  ? node.float4_inputs.contains(name) :
           value_type == Type::Vector2 ? node.vector2_inputs.contains(name) :
           value_type == Type::Vector3 ? node.vector3_inputs.contains(name) :
                                         node.vector4_inputs.contains(name);
  };
  const bool top_to_bottom = split_is_top_to_bottom(node.nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const bool first_literal = has_literal(first_name);
  const bool second_literal = has_literal(second_name);
  const Link *first_link_value = ctx.find(node.links, first_name);
  const Link *second_link_value = ctx.find(node.links, second_name);
  const bool first_link = first_link_value != nullptr;
  const bool second_link = second_link_value != nullptr;
  const float *center_literal_value = ctx.find(node.inputs, "center");
  const Link *center_link_value = ctx.find(node.links, "center");
  const bool center_literal = center_literal_value != nullptr;
  const bool center_link = center_link_value != nullptr;
  if ((first_literal && first_link) || (second_literal && second_link) ||
      (center_literal && center_link) || !finite_literal(first_name) ||
      !finite_literal(second_name) ||
      (center_literal && !std::isfinite(*center_literal_value)) ||
      (first_link && !ctx.valid_link(*first_link_value, value_type)) ||
      (second_link && !ctx.valid_link(*second_link_value, value_type)) ||
      (center_link && !ctx.valid_link(*center_link_value, Type::Float)) ||
      texcoord_link == texcoord_literal ||
      (texcoord_link && !ctx.valid_link(texcoord->second, Type::Vector2)) ||
      (texcoord_literal &&
       !ctx.finite(*ctx.find(node.vector2_inputs, "texcoord"))) ||
      output == node.outputs.end() || output->second != value_type ||
      node.inputs.size() !=
          size_t(value_type == Type::Float ?
                     int(first_literal) + int(second_literal) + int(center_literal) :
                     int(center_literal)) ||
      node.links.size() != size_t(texcoord_link) + size_t(first_link) + size_t(second_link) +
                               size_t(center_link) ||
      node.outputs.size() != 1 || !node.int_inputs.empty() ||
      (value_type != Type::Color3 && !node.color3_inputs.empty()) ||
      (value_type == Type::Color3 &&
       node.color3_inputs.size() != size_t(first_literal) + size_t(second_literal)) ||
      (value_type != Type::Color4 && !node.float4_inputs.empty()) ||
      (value_type == Type::Color4 &&
       node.float4_inputs.size() != size_t(first_literal) + size_t(second_literal)) ||
      (value_type != Type::Vector2 &&
       node.vector2_inputs.size() != size_t(texcoord_literal)) ||
      (value_type == Type::Vector2 &&
       node.vector2_inputs.size() !=
           size_t(texcoord_literal) + size_t(first_literal) + size_t(second_literal)) ||
      (value_type != Type::Vector3 && !node.vector3_inputs.empty()) ||
      (value_type == Type::Vector3 &&
       node.vector3_inputs.size() != size_t(first_literal) + size_t(second_literal)) ||
      (value_type != Type::Vector4 && !node.vector4_inputs.empty()) ||
      (value_type == Type::Vector4 &&
       node.vector4_inputs.size() != size_t(first_literal) + size_t(second_literal)) ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* Replaces this family's lower_nodes() creation-pass branches in graph.cpp,
 * including the constant-fold branches that were hoisted ahead of the main
 * chain for all-literal checkerboards/grids (a registered id skips the
 * hoisted region, so its handler must check the fold conditions first,
 * exactly in their old dispatch order). Raw map reads became checked
 * ctx.find()/require() pointers; branches that relied on the creation pass's
 * shared name-and-register tail perform it explicitly. */

bool lower_create_checkerboard(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  if (node.links.empty()) {
    /* All-literal checkerboard folds to its exact constant color. */
    const float2 *texcoord = ctx.require(node.vector2_inputs, "texcoord", node, "input");
    const float2 *uvtiling = ctx.require(node.vector2_inputs, "uvtiling", node, "input");
    const float2 *uvoffset = ctx.require(node.vector2_inputs, "uvoffset", node, "input");
    const float3 *color1_value = ctx.require(node.color3_inputs, "color1", node, "input");
    const float3 *color2_value = ctx.require(node.color3_inputs, "color2", node, "input");
    if (!texcoord || !uvtiling || !uvoffset || !color1_value || !color2_value) {
      return false;
    }
    const float2 biased = make_float2(texcoord->x * uvtiling->x - uvoffset->x,
                                      texcoord->y * uvtiling->y - uvoffset->y);
    const float parity = std::floor(biased.x) + std::floor(biased.y);
    const float mix_value = parity - std::floor(parity / 2.0f) * 2.0f;
    const float3 color1 = *color1_value;
    const float3 color2 = *color2_value;
    ColorNode *color = graph->create_node<ColorNode>();
    color->name = node.name;
    color->set_value(color2 * (1.0f - mix_value) + color1 * mix_value);
    lowered_nodes.emplace(node.name, color);
    return true;
  }
  VectorMathNode *scale = graph->create_node<VectorMathNode>();
  scale->name = node.name + ".scale";
  scale->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
  if (const auto texcoord = node.vector2_inputs.find("texcoord");
      texcoord != node.vector2_inputs.end())
  {
    scale->set_vector1(make_float3(texcoord->second, 0.0f));
  }
  if (const auto tiling = node.vector2_inputs.find("uvtiling");
      tiling != node.vector2_inputs.end())
  {
    scale->set_vector2(make_float3(tiling->second, 0.0f));
  }
  VectorMathNode *offset = graph->create_node<VectorMathNode>();
  offset->name = node.name + ".offset";
  offset->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  if (const auto uvoffset = node.vector2_inputs.find("uvoffset");
      uvoffset != node.vector2_inputs.end())
  {
    offset->set_vector2(make_float3(uvoffset->second, 0.0f));
  }
  VectorMathNode *floor = graph->create_node<VectorMathNode>();
  floor->name = node.name + ".floor";
  floor->set_math_type(NODE_VECTOR_MATH_FLOOR);
  VectorMathNode *dot = graph->create_node<VectorMathNode>();
  dot->name = node.name + ".dot";
  dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  dot->set_vector2(make_float3(1.0f, 1.0f, 0.0f));
  MathNode *modulo = graph->create_node<MathNode>();
  modulo->name = node.name + ".modulo";
  modulo->set_math_type(NODE_MATH_FLOORED_MODULO);
  modulo->set_value2(2.0f);
  MixNode *mix = graph->create_node<MixNode>();
  mix->set_mix_type(NODE_MIX_BLEND);
  if (const auto color2 = node.color3_inputs.find("color2");
      color2 != node.color3_inputs.end())
  {
    mix->set_color1(color2->second);
  }
  if (const auto color1 = node.color3_inputs.find("color1");
      color1 != node.color3_inputs.end())
  {
    mix->set_color2(color1->second);
  }
  lowered_nodes.emplace(scale->name, scale);
  lowered_nodes.emplace(offset->name, offset);
  lowered_nodes.emplace(floor->name, floor);
  lowered_nodes.emplace(dot->name, dot);
  lowered_nodes.emplace(modulo->name, modulo);
  mix->name = node.name;
  lowered_nodes.emplace(node.name, mix);
  return true;
}

bool lower_create_grid_crosshatch(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const int *staggered_literal = ctx.find(node.int_inputs, "staggered");
  if (node.nodedef == grid_color3_id && node.links.empty() &&
      (staggered_literal == nullptr || *staggered_literal == 0))
  {
    /* All-literal unstaggered grid folds to its exact constant mask. The
     * staggered literal is admitted by validate_grid_crosshatch(); a missing
     * key is unreachable here and reads as 0 (the fold still applies). */
    const float2 *texcoord_value = ctx.require(node.vector2_inputs, "texcoord", node, "input");
    const float2 *uvtiling_value = ctx.require(node.vector2_inputs, "uvtiling", node, "input");
    const float2 *uvoffset_value = ctx.require(node.vector2_inputs, "uvoffset", node, "input");
    const float *thickness_value = ctx.require(node.inputs, "thickness", node, "input");
    if (!texcoord_value || !uvtiling_value || !uvoffset_value || !thickness_value) {
      return false;
    }
    const float2 texcoord = *texcoord_value;
    const float2 uvtiling = *uvtiling_value;
    const float2 uvoffset = *uvoffset_value;
    const float2 biased = make_float2(texcoord.x * uvtiling.x - uvoffset.x,
                                      texcoord.y * uvtiling.y - uvoffset.y);
    const auto modulo = [](const float value, const float divisor) {
      return value - std::floor(value / divisor) * divisor;
    };
    const float mod_x = modulo(biased.x, 1.0f);
    const float mod_y = modulo(biased.y, 1.0f);
    const float thick_to_size = 1.0f - *thickness_value;
    const float x_detect = std::fabs(mod_x * 2.0f - 1.0f) > thick_to_size ? 0.0f : 1.0f;
    const float y_detect = std::fabs(mod_y * 2.0f - 1.0f) > thick_to_size ? 0.0f : 1.0f;
    const float value = 1.0f - std::min(x_detect, y_detect);
    ColorNode *color = graph->create_node<ColorNode>();
    color->name = node.name;
    color->set_value(make_float3(value, value, value));
    lowered_nodes.emplace(node.name, color);
    return true;
  }
  VectorMathNode *scale = graph->create_node<VectorMathNode>();
  scale->name = node.name + ".scale";
  scale->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
  if (const auto texcoord = node.vector2_inputs.find("texcoord");
      texcoord != node.vector2_inputs.end())
  {
    scale->set_vector1(make_float3(texcoord->second, 0.0f));
  }
  if (const auto tiling = node.vector2_inputs.find("uvtiling");
      tiling != node.vector2_inputs.end())
  {
    scale->set_vector2(make_float3(tiling->second, 0.0f));
  }
  VectorMathNode *offset = graph->create_node<VectorMathNode>();
  offset->name = node.name + ".offset";
  offset->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  if (const auto uvoffset = node.vector2_inputs.find("uvoffset");
      uvoffset != node.vector2_inputs.end())
  {
    offset->set_vector2(make_float3(uvoffset->second, 0.0f));
  }
  SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
  separate->name = node.name + ".separate";
  MathNode *thick_to_size = graph->create_node<MathNode>();
  thick_to_size->name = node.name + ".thick_to_size";
  thick_to_size->set_math_type(NODE_MATH_SUBTRACT);
  thick_to_size->set_value1(1.0f);
  /* Seed a literal thickness; a connected one is wired by the connect pass. */
  const float *thickness_literal = ctx.find(node.inputs, "thickness");
  const float thickness_seed = thickness_literal ? *thickness_literal : 0.0f;
  thick_to_size->set_value2(thickness_seed);
  MathNode *mod_y = graph->create_node<MathNode>();
  mod_y->name = node.name + ".mod_y";
  mod_y->set_math_type(NODE_MATH_FLOORED_MODULO);
  mod_y->set_value2(1.0f);
  MathNode *mod_y_row = graph->create_node<MathNode>();
  mod_y_row->name = node.name + ".mod_y_row";
  mod_y_row->set_math_type(NODE_MATH_FLOORED_MODULO);
  mod_y_row->set_value2(2.0f);
  MathNode *mod_y_double = graph->create_node<MathNode>();
  mod_y_double->name = node.name + ".mod_y_double";
  mod_y_double->set_math_type(NODE_MATH_MULTIPLY);
  mod_y_double->set_value2(2.0f);
  MathNode *alternate_row = graph->create_node<MathNode>();
  alternate_row->name = node.name + ".alternate_row";
  alternate_row->set_math_type(NODE_MATH_GREATER_THAN);
  alternate_row->set_value2(1.0f);
  MathNode *alternate_shift = graph->create_node<MathNode>();
  alternate_shift->name = node.name + ".alternate_shift";
  alternate_shift->set_math_type(NODE_MATH_MULTIPLY);
  alternate_shift->set_value2(0.5f);
  MathNode *shift_x = graph->create_node<MathNode>();
  shift_x->name = node.name + ".shift_x";
  shift_x->set_math_type(NODE_MATH_ADD);
  MathNode *mod_x = graph->create_node<MathNode>();
  mod_x->name = node.name + ".mod_x";
  mod_x->set_math_type(NODE_MATH_FLOORED_MODULO);
  mod_x->set_value2(1.0f);
  MathNode *mod_x_double = graph->create_node<MathNode>();
  mod_x_double->name = node.name + ".mod_x_double";
  mod_x_double->set_math_type(NODE_MATH_MULTIPLY);
  mod_x_double->set_value2(2.0f);
  MathNode *sub_x = graph->create_node<MathNode>();
  sub_x->name = node.name + ".sub_x";
  sub_x->set_math_type(NODE_MATH_SUBTRACT);
  sub_x->set_value2(1.0f);
  MathNode *sub_y = graph->create_node<MathNode>();
  sub_y->name = node.name + ".sub_y";
  sub_y->set_math_type(NODE_MATH_SUBTRACT);
  sub_y->set_value2(1.0f);
  MathNode *abs_x = graph->create_node<MathNode>();
  abs_x->name = node.name + ".abs_x";
  abs_x->set_math_type(NODE_MATH_ABSOLUTE);
  MathNode *abs_y = graph->create_node<MathNode>();
  abs_y->name = node.name + ".abs_y";
  abs_y->set_math_type(NODE_MATH_ABSOLUTE);
  MathNode *detect_x = graph->create_node<MathNode>();
  detect_x->name = node.name + ".detect_x";
  detect_x->set_math_type(NODE_MATH_GREATER_THAN);
  MathNode *detect_y = graph->create_node<MathNode>();
  detect_y->name = node.name + ".detect_y";
  detect_y->set_math_type(NODE_MATH_GREATER_THAN);
  MathNode *inside_x = graph->create_node<MathNode>();
  inside_x->name = node.name + ".inside_x";
  inside_x->set_math_type(NODE_MATH_SUBTRACT);
  inside_x->set_value1(1.0f);
  MathNode *inside_y = graph->create_node<MathNode>();
  inside_y->name = node.name + ".inside_y";
  inside_y->set_math_type(NODE_MATH_SUBTRACT);
  inside_y->set_value1(1.0f);
  MathNode *mask = graph->create_node<MathNode>();
  mask->name = node.name + ".mask";
  mask->set_math_type(NODE_MATH_MINIMUM);
  MathNode *invert = graph->create_node<MathNode>();
  invert->name = node.name + ".invert";
  invert->set_math_type(NODE_MATH_SUBTRACT);
  invert->set_value1(1.0f);
  CombineXYZNode *sample_vec = graph->create_node<CombineXYZNode>();
  sample_vec->name = node.name + ".sample_vec";
  sample_vec->set_z(0.0f);
  CombineColorNode *color = graph->create_node<CombineColorNode>();
  color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  if (node.links.contains("staggered")) {
    /* Connected staggered: shift = alternate_shift * staggered (exact 0/1),
     * so X + shift is X exactly when false and the staggered X when true. */
    MathNode *staggered_gate = graph->create_node<MathNode>();
    staggered_gate->name = node.name + ".staggered_gate";
    staggered_gate->set_math_type(NODE_MATH_MULTIPLY);
    lowered_nodes.emplace(staggered_gate->name, staggered_gate);
  }
  for (ShaderNode *created : {static_cast<ShaderNode *>(scale),
                              static_cast<ShaderNode *>(offset),
                              static_cast<ShaderNode *>(separate),
                              static_cast<ShaderNode *>(thick_to_size),
                              static_cast<ShaderNode *>(mod_y),
                              static_cast<ShaderNode *>(mod_y_row),
                              static_cast<ShaderNode *>(mod_y_double),
                              static_cast<ShaderNode *>(alternate_row),
                              static_cast<ShaderNode *>(alternate_shift),
                              static_cast<ShaderNode *>(shift_x),
                              static_cast<ShaderNode *>(mod_x),
                              static_cast<ShaderNode *>(mod_x_double),
                              static_cast<ShaderNode *>(sub_x),
                              static_cast<ShaderNode *>(sub_y),
                              static_cast<ShaderNode *>(abs_x),
                              static_cast<ShaderNode *>(abs_y),
                              static_cast<ShaderNode *>(detect_x),
                              static_cast<ShaderNode *>(detect_y),
                              static_cast<ShaderNode *>(inside_x),
                              static_cast<ShaderNode *>(inside_y),
                              static_cast<ShaderNode *>(mask),
                              static_cast<ShaderNode *>(invert),
                              static_cast<ShaderNode *>(sample_vec)})
  {
    lowered_nodes.emplace(created->name, created);
  }
  if (node.nodedef == crosshatch_color3_id) {
    for (const auto &[suffix, point1, point2] :
         {std::tuple<const char *, float2, float2>{
              "diag1", make_float2(1.0f, 1.0f), make_float2(-1.0f, -1.0f)},
          std::tuple<const char *, float2, float2>{
              "diag2", make_float2(-1.0f, 1.0f), make_float2(1.0f, -1.0f)}})
    {
      Node line_node;
      line_node.name = node.name + ".line_" + suffix;
      line_node.nodedef = line_float_id;
      line_node.vector2_inputs["center"] = zero_float2();
      line_node.vector2_inputs["point1"] = point1;
      line_node.vector2_inputs["point2"] = point2;
      line_node.inputs["radius"] = thickness_seed;
      line_node.outputs["out"] = Type::Float;
      add_line_procedural2d_lowering_nodes(line_node, graph, lowered_nodes);
    }
    MathNode *composite = graph->create_node<MathNode>();
    composite->name = node.name + ".composite_diags";
    composite->set_math_type(NODE_MATH_MAXIMUM);
    lowered_nodes.emplace(composite->name, composite);
  }
  color->name = node.name;
  lowered_nodes.emplace(node.name, color);
  return true;
}

bool lower_create_scalar_shape(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  /* Seed a literal texcoord onto every socket the connect pass would have
   * wired; it only wires them when texcoord was a LINK. */
  const auto texcoord_literal_uv = node.vector2_inputs.find("texcoord");
  const bool seed_texcoord = texcoord_literal_uv != node.vector2_inputs.end();
  const float3 seeded_texcoord = seed_texcoord ? make_float3(texcoord_literal_uv->second.x,
                                                             texcoord_literal_uv->second.y,
                                                             0.0f) :
                                                 zero_float3();
  auto literal_vector = [&](const char *name) {
    const auto value = node.vector2_inputs.find(name);
    return value == node.vector2_inputs.end() ? make_float2(0.0f, 0.0f) : value->second;
  };
  const float *radius_literal = ctx.find(node.inputs, "radius");
  const float shape_radius = radius_literal ? *radius_literal : 0.0f;
  VectorMathNode *delta = graph->create_node<VectorMathNode>();
  delta->name = node.name + ".delta";
  delta->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  if (const auto texcoord = node.vector2_inputs.find("texcoord");
      texcoord != node.vector2_inputs.end())
  {
    delta->set_vector1(make_float3(texcoord->second.x, texcoord->second.y, 0.0f));
  }
  delta->set_vector2(
      make_float3(literal_vector("center").x, literal_vector("center").y, 0.0f));
  if (seed_texcoord)
    delta->set_vector1(seeded_texcoord);
  lowered_nodes.emplace(delta->name, delta);

  if (node.links.contains("radius") && node.nodedef != line_float_id) {
    MathNode *square = graph->create_node<MathNode>();
    square->name = node.name + ".radius_square";
    square->set_math_type(NODE_MATH_MULTIPLY);
    lowered_nodes.emplace(square->name, square);
  }
  if (node.nodedef == circle_float_id) {
    VectorMathNode *dist_square = graph->create_node<VectorMathNode>();
    dist_square->name = node.name + ".dist_square";
    dist_square->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    lowered_nodes.emplace(dist_square->name, dist_square);
  }
  else if (node.nodedef == hexagon_float_id) {
    VectorMathNode *delta_abs = graph->create_node<VectorMathNode>();
    delta_abs->name = node.name + ".delta_abs";
    delta_abs->set_math_type(NODE_VECTOR_MATH_ABSOLUTE);
    SeparateXYZNode *delta_abs_separate = graph->create_node<SeparateXYZNode>();
    delta_abs_separate->name = node.name + ".delta_abs_separate";
    CombineXYZNode *p = graph->create_node<CombineXYZNode>();
    p->name = node.name + ".p";
    p->set_z(0.0f);
    const float radius = shape_radius;
    const float3 kxy = make_float3(-0.866025f, 0.5f, 0.0f);
    const float3 mkxy = make_float3(0.866025f, 0.5f, 0.0f);
    for (const auto &[suffix, vector] : {std::pair{"kxy", kxy}, std::pair{"mkxy", mkxy}}) {
      VectorMathNode *dot = graph->create_node<VectorMathNode>();
      dot->name = node.name + ".dot_" + suffix;
      dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
      dot->set_vector1(vector);
      MathNode *minimum = graph->create_node<MathNode>();
      minimum->name = node.name + ".min_" + suffix;
      minimum->set_math_type(NODE_MATH_MINIMUM);
      minimum->set_value2(0.0f);
      MathNode *double_min = graph->create_node<MathNode>();
      double_min->name = node.name + ".double_min_" + suffix;
      double_min->set_math_type(NODE_MATH_MULTIPLY);
      double_min->set_value2(2.0f);
      VectorMathNode *scale = graph->create_node<VectorMathNode>();
      scale->name = node.name + ".scale_" + suffix;
      scale->set_math_type(NODE_VECTOR_MATH_SCALE);
      scale->set_vector1(vector);
      lowered_nodes.emplace(dot->name, dot);
      lowered_nodes.emplace(minimum->name, minimum);
      lowered_nodes.emplace(double_min->name, double_min);
      lowered_nodes.emplace(scale->name, scale);
    }
    VectorMathNode *new_p1 = graph->create_node<VectorMathNode>();
    new_p1->name = node.name + ".new_p1";
    new_p1->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    VectorMathNode *new_p2 = graph->create_node<VectorMathNode>();
    new_p2->name = node.name + ".new_p2";
    new_p2->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    SeparateXYZNode *new_p2_separate = graph->create_node<SeparateXYZNode>();
    new_p2_separate->name = node.name + ".new_p2_separate";
    ClampNode *clamp = graph->create_node<ClampNode>();
    clamp->name = node.name + ".clamp";
    clamp->set_clamp_type(NODE_CLAMP_MINMAX);
    clamp->set_min(-0.57735f * radius);
    clamp->set_max(0.57735f * radius);
    if (node.links.contains("radius")) {
      /* A connected radius scales the clamp bounds at runtime. */
      for (const auto &[suffix, coefficient] :
           {std::pair{"radius_low", -0.57735f}, std::pair{"radius_high", 0.57735f}})
      {
        MathNode *bound = graph->create_node<MathNode>();
        bound->name = node.name + "." + suffix;
        bound->set_math_type(NODE_MATH_MULTIPLY);
        bound->set_value2(coefficient);
        lowered_nodes.emplace(bound->name, bound);
      }
    }
    CombineXYZNode *combine_clamp_rad = graph->create_node<CombineXYZNode>();
    combine_clamp_rad->name = node.name + ".combine_clamp_rad";
    combine_clamp_rad->set_y(radius);
    combine_clamp_rad->set_z(0.0f);
    VectorMathNode *new_p3 = graph->create_node<VectorMathNode>();
    new_p3->name = node.name + ".new_p3";
    new_p3->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    VectorMathNode *p3_sum = graph->create_node<VectorMathNode>();
    p3_sum->name = node.name + ".p3_sum";
    p3_sum->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    p3_sum->set_vector2(make_float3(1.0f, 1.0f, 0.0f));
    MathNode *p3_sqrt = graph->create_node<MathNode>();
    p3_sqrt->name = node.name + ".p3_sqrt";
    p3_sqrt->set_math_type(NODE_MATH_SQRT);
    MathNode *condition = graph->create_node<MathNode>();
    condition->name = node.name + ".condition";
    condition->set_math_type(NODE_MATH_GREATER_THAN);
    condition->set_value2(0.0f);
    lowered_nodes.emplace(delta_abs->name, delta_abs);
    lowered_nodes.emplace(delta_abs_separate->name, delta_abs_separate);
    lowered_nodes.emplace(p->name, p);
    lowered_nodes.emplace(new_p1->name, new_p1);
    lowered_nodes.emplace(new_p2->name, new_p2);
    lowered_nodes.emplace(new_p2_separate->name, new_p2_separate);
    lowered_nodes.emplace(clamp->name, clamp);
    lowered_nodes.emplace(combine_clamp_rad->name, combine_clamp_rad);
    lowered_nodes.emplace(new_p3->name, new_p3);
    lowered_nodes.emplace(p3_sum->name, p3_sum);
    lowered_nodes.emplace(p3_sqrt->name, p3_sqrt);
    lowered_nodes.emplace(condition->name, condition);
  }
  else if (node.nodedef == cloverleaf_float_id) {
    VectorMathNode *sample_double = graph->create_node<VectorMathNode>();
    sample_double->name = node.name + ".sample_double";
    sample_double->set_math_type(NODE_VECTOR_MATH_SCALE);
    sample_double->set_scale(2.0f);
    if (seed_texcoord)
      sample_double->set_vector1(seeded_texcoord);
    lowered_nodes.emplace(sample_double->name, sample_double);

    if (node.links.contains("center") || node.links.contains("radius")) {
      VectorMathNode *center_double = graph->create_node<VectorMathNode>();
      center_double->name = node.name + ".center_double";
      center_double->set_math_type(NODE_VECTOR_MATH_SCALE);
      center_double->set_vector1(make_float3(literal_vector("center"), 0.0f));
      center_double->set_scale(2.0f);
      lowered_nodes.emplace(center_double->name, center_double);
      for (int petal = 0; petal < 4; ++petal) {
        const string prefix = node.name + ".circle" + std::to_string(petal + 1);
        MathNode *signed_radius = graph->create_node<MathNode>();
        signed_radius->name = prefix + ".signed_radius";
        signed_radius->set_math_type(NODE_MATH_MULTIPLY);
        signed_radius->set_value1(shape_radius);
        signed_radius->set_value2(petal == 1 || petal == 2 ? -1.0f : 1.0f);
        CombineXYZNode *offset = graph->create_node<CombineXYZNode>();
        offset->name = prefix + ".radius_offset";
        VectorMathNode *center_offset = graph->create_node<VectorMathNode>();
        center_offset->name = prefix + ".center_offset";
        center_offset->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
        lowered_nodes.emplace(signed_radius->name, signed_radius);
        lowered_nodes.emplace(offset->name, offset);
        lowered_nodes.emplace(center_offset->name, center_offset);
      }
    }
    const float2 center = literal_vector("center");
    const float radius = shape_radius;
    const float2 offsets[] = {make_float2(radius, 0.0f),
                              make_float2(-radius, 0.0f),
                              make_float2(0.0f, -radius),
                              make_float2(0.0f, radius)};
    for (int petal = 0; petal < 4; petal++) {
      const string prefix = node.name + ".circle" + std::to_string(petal + 1);
      VectorMathNode *petal_delta = graph->create_node<VectorMathNode>();
      petal_delta->name = prefix + ".delta";
      petal_delta->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
      petal_delta->set_vector2(make_float3(
          2.0f * center.x - offsets[petal].x, 2.0f * center.y - offsets[petal].y, 0.0f));
      VectorMathNode *dist_square = graph->create_node<VectorMathNode>();
      dist_square->name = prefix + ".dist_square";
      dist_square->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
      MathNode *condition = graph->create_node<MathNode>();
      condition->name = prefix + ".condition";
      condition->set_math_type(NODE_MATH_GREATER_THAN);
      condition->set_value2(radius * radius);
      MathNode *mask = graph->create_node<MathNode>();
      mask->name = prefix + ".mask";
      mask->set_math_type(NODE_MATH_SUBTRACT);
      mask->set_value1(1.0f);
      lowered_nodes.emplace(petal_delta->name, petal_delta);
      lowered_nodes.emplace(dist_square->name, dist_square);
      lowered_nodes.emplace(condition->name, condition);
      lowered_nodes.emplace(mask->name, mask);
    }
    MathNode *max1 = graph->create_node<MathNode>();
    max1->name = node.name + ".max1";
    max1->set_math_type(NODE_MATH_MAXIMUM);
    MathNode *max2 = graph->create_node<MathNode>();
    max2->name = node.name + ".max2";
    max2->set_math_type(NODE_MATH_MAXIMUM);
    lowered_nodes.emplace(max1->name, max1);
    lowered_nodes.emplace(max2->name, max2);
  }
  else {
    VectorMathNode *p_a = graph->create_node<VectorMathNode>();
    p_a->name = node.name + ".p_a";
    p_a->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    p_a->set_vector2(
        make_float3(literal_vector("point1").x, literal_vector("point1").y, 0.0f));
    VectorMathNode *b_a = graph->create_node<VectorMathNode>();
    b_a->name = node.name + ".b_a";
    b_a->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    b_a->set_vector1(
        make_float3(literal_vector("point2").x, literal_vector("point2").y, 0.0f));
    b_a->set_vector2(
        make_float3(literal_vector("point1").x, literal_vector("point1").y, 0.0f));
    VectorMathNode *dot_pa_ba = graph->create_node<VectorMathNode>();
    dot_pa_ba->name = node.name + ".dot_pa_ba";
    dot_pa_ba->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    VectorMathNode *dot_ba_ba = graph->create_node<VectorMathNode>();
    dot_ba_ba->name = node.name + ".dot_ba_ba";
    dot_ba_ba->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    MathNode *divide = graph->create_node<MathNode>();
    divide->name = node.name + ".divide_dots";
    divide->set_math_type(NODE_MATH_DIVIDE);
    ClampNode *clamp = graph->create_node<ClampNode>();
    clamp->name = node.name + ".clamp";
    clamp->set_clamp_type(NODE_CLAMP_MINMAX);
    clamp->set_min(0.0f);
    clamp->set_max(1.0f);
    VectorMathNode *projected = graph->create_node<VectorMathNode>();
    projected->name = node.name + ".projected";
    projected->set_math_type(NODE_VECTOR_MATH_SCALE);
    VectorMathNode *distance = graph->create_node<VectorMathNode>();
    distance->name = node.name + ".distance";
    distance->set_math_type(NODE_VECTOR_MATH_DISTANCE);
    lowered_nodes.emplace(p_a->name, p_a);
    lowered_nodes.emplace(b_a->name, b_a);
    lowered_nodes.emplace(dot_pa_ba->name, dot_pa_ba);
    lowered_nodes.emplace(dot_ba_ba->name, dot_ba_ba);
    lowered_nodes.emplace(divide->name, divide);
    lowered_nodes.emplace(clamp->name, clamp);
    lowered_nodes.emplace(projected->name, projected);
    lowered_nodes.emplace(distance->name, distance);
  }

  ShaderNode *lowered = nullptr;
  if (node.nodedef == hexagon_float_id || node.nodedef == cloverleaf_float_id) {
    MathNode *result = graph->create_node<MathNode>();
    result->set_math_type(node.nodedef == hexagon_float_id ? NODE_MATH_SUBTRACT :
                                                             NODE_MATH_MAXIMUM);
    if (node.nodedef == hexagon_float_id) {
      result->set_value1(1.0f);
    }
    lowered = result;
  }
  else {
    MathNode *condition = graph->create_node<MathNode>();
    condition->name = node.name + ".condition";
    condition->set_math_type(NODE_MATH_GREATER_THAN);
    condition->set_value2(shape_radius *
                          (node.nodedef == circle_float_id ? shape_radius : 1.0f));
    MathNode *result = graph->create_node<MathNode>();
    result->set_math_type(NODE_MATH_SUBTRACT);
    result->set_value1(1.0f);
    lowered_nodes.emplace(condition->name, condition);
    lowered = result;
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_vector_split(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const bool vector2 = is_vector2_split(node.nodedef);
  const bool vector4 = is_vector4_split(node.nodedef);
  const bool top_to_bottom = split_is_top_to_bottom(node.nodedef);
  const char *first_name = top_to_bottom ? "valueb" : "valuer";
  const char *second_name = top_to_bottom ? "valuet" : "valuel";
  SeparateXYZNode *coordinate = graph->create_node<SeparateXYZNode>();
  coordinate->name = node.name + ".coordinate";
  if (const auto uv = node.vector2_inputs.find("texcoord"); uv != node.vector2_inputs.end()) {
    coordinate->set_vector(make_float3(uv->second.x, uv->second.y, 0.0f));
  }
  MathNode *factor = graph->create_node<MathNode>();
  factor->name = node.name + ".factor";
  /* Unfiltered MaterialX step: second (valueb/valuer) at axis >= center, no
   * coordinate clamp; factor = (axis < center) with reversed endpoints. */
  factor->set_math_type(NODE_MATH_LESS_THAN);
  const float *center = ctx.find(node.inputs, "center");
  factor->set_value2(center ? *center : 0.5f);
  MixVectorNode *mix = graph->create_node<MixVectorNode>();
  const auto vector_value = [&](const char *name) {
    if (vector2) {
      const float2 *value = ctx.find(node.vector2_inputs, name);
      const float2 v = value ? *value : zero_float2();
      return make_float3(v.x, v.y, 0.0f);
    }
    if (vector4) {
      const float4 *value = ctx.find(node.vector4_inputs, name);
      const float4 v = value ? *value : zero_float4();
      return make_float3(v.x, v.y, v.z);
    }
    const float3 *value = ctx.find(node.vector3_inputs, name);
    return value ? *value : zero_float3();
  };
  mix->set_a(vector_value(first_name));
  mix->set_b(vector_value(second_name));
  if (vector4) {
    const float4 *first_value = ctx.find(node.vector4_inputs, first_name);
    const float4 *second_value = ctx.find(node.vector4_inputs, second_name);
    const float4 first = first_value ? *first_value : zero_float4();
    const float4 second = second_value ? *second_value : zero_float4();
    MixFloatNode *w = graph->create_node<MixFloatNode>();
    w->name = node.name + ".W";
    w->set_use_clamp(true);
    w->set_a(first.w);
    w->set_b(second.w);
    lowered_nodes.emplace(w->name, w);
  }
  lowered_nodes.emplace(coordinate->name, coordinate);
  lowered_nodes.emplace(factor->name, factor);
  mix->name = node.name;
  lowered_nodes.emplace(node.name, mix);
  return true;
}

bool lower_create_split(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  const bool top_to_bottom = split_is_top_to_bottom(node.nodedef);
  const bool color4 = is_color4_split(node.nodedef);
  const char *first_name = top_to_bottom ? "valueb" : "valuer";
  const char *second_name = top_to_bottom ? "valuet" : "valuel";
  SeparateXYZNode *coordinate = graph->create_node<SeparateXYZNode>();
  coordinate->name = node.name + ".coordinate";
  if (const auto uv = node.vector2_inputs.find("texcoord"); uv != node.vector2_inputs.end()) {
    coordinate->set_vector(make_float3(uv->second.x, uv->second.y, 0.0f));
  }
  MathNode *factor = graph->create_node<MathNode>();
  factor->name = node.name + ".factor";
  /* Unfiltered MaterialX step: second (valueb/valuer) at axis >= center, no
   * coordinate clamp; factor = (axis < center) with reversed endpoints. */
  factor->set_math_type(NODE_MATH_LESS_THAN);
  const float *center = ctx.find(node.inputs, "center");
  factor->set_value2(center ? *center : 0.5f);
  lowered_nodes.emplace(coordinate->name, coordinate);
  lowered_nodes.emplace(factor->name, factor);
  ShaderNode *lowered = nullptr;
  if (is_scalar_split(node.nodedef)) {
    const float *first_value = ctx.find(node.inputs, first_name);
    const float *second_value = ctx.find(node.inputs, second_name);
    const float first = first_value ? *first_value : 0.0f;
    const float second = second_value ? *second_value : 0.0f;
    MixFloatNode *mix = graph->create_node<MixFloatNode>();
    mix->set_use_clamp(true);
    mix->set_a(first);
    mix->set_b(second);
    lowered = mix;
  }
  else {
    MixNode *mix = graph->create_node<MixNode>();
    mix->set_mix_type(NODE_MIX_BLEND);
    if (color4) {
      const float4 *first_value = ctx.find(node.float4_inputs, first_name);
      const float4 *second_value = ctx.find(node.float4_inputs, second_name);
      const float4 first = first_value ? *first_value : zero_float4();
      const float4 second = second_value ? *second_value : zero_float4();
      mix->set_color1(make_float3(first.x, first.y, first.z));
      mix->set_color2(make_float3(second.x, second.y, second.z));
      MixFloatNode *alpha = graph->create_node<MixFloatNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_use_clamp(true);
      alpha->set_a(first.w);
      alpha->set_b(second.w);
      lowered_nodes.emplace(alpha->name, alpha);
    }
    else {
      const float3 *first_value = ctx.find(node.color3_inputs, first_name);
      const float3 *second_value = ctx.find(node.color3_inputs, second_name);
      const float3 first = first_value ? *first_value : make_float3(0.0f);
      const float3 second = second_value ? *second_value : make_float3(0.0f);
      mix->set_color1(first);
      mix->set_color2(second);
    }
    lowered = mix;
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* Replaces this family's lower_nodes() connection-pass branches in graph.cpp.
 * Every raw lowered_nodes lookup of the originals became a checked
 * ctx.require_lowered() with an explicit bail-out, and the direct
 * lowered_output()/lowered_*_output() calls became the ctx.resolve_*()
 * forwarders; the wiring is otherwise each branch unchanged. */

bool lower_connect_checkerboard(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (node.links.empty()) {
    return true;
  }
  ShaderNode *scale = ctx.require_lowered(node.name + ".scale", node);
  ShaderNode *offset = ctx.require_lowered(node.name + ".offset", node);
  ShaderNode *floor = ctx.require_lowered(node.name + ".floor", node);
  ShaderNode *dot = ctx.require_lowered(node.name + ".dot", node);
  ShaderNode *modulo = ctx.require_lowered(node.name + ".modulo", node);
  ShaderNode *mix = ctx.require_lowered(node.name, node);
  if (!scale || !offset || !floor || !dot || !modulo || !mix) {
    return false;
  }
  if (const auto texcoord = node.links.find("texcoord"); texcoord != node.links.end()) {
    graph->connect(ctx.resolve_output(texcoord->second), scale->input("Vector1"));
  }
  for (const char *tiling_name : {"uvtiling", "uvoffset"}) {
    if (const auto link = node.links.find(tiling_name); link != node.links.end()) {
      ShaderNode *target = string(tiling_name) == "uvtiling" ? scale : offset;
      graph->connect(ctx.resolve_output(link->second), target->input("Vector2"));
    }
  }
  graph->connect(scale->output("Vector"), offset->input("Vector1"));
  graph->connect(offset->output("Vector"), floor->input("Vector1"));
  graph->connect(floor->output("Vector"), dot->input("Vector1"));
  graph->connect(dot->output("Value"), modulo->input("Value1"));
  graph->connect(modulo->output("Value"), mix->input("Fac"));
  if (const auto color1 = node.links.find("color1"); color1 != node.links.end()) {
    graph->connect(ctx.resolve_output(color1->second), mix->input("Color2"));
  }
  if (const auto color2 = node.links.find("color2"); color2 != node.links.end()) {
    graph->connect(ctx.resolve_output(color2->second), mix->input("Color1"));
  }
  return true;
}

bool lower_connect_grid_crosshatch(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const int *staggered_literal = ctx.find(node.int_inputs, "staggered");
  if (node.nodedef == grid_color3_id && node.links.empty() &&
      (staggered_literal == nullptr || *staggered_literal == 0))
  {
    return true;
  }
  ShaderNode *scale = ctx.require_lowered(node.name + ".scale", node);
  ShaderNode *offset = ctx.require_lowered(node.name + ".offset", node);
  ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
  ShaderNode *thick_to_size = ctx.require_lowered(node.name + ".thick_to_size", node);
  if (!scale || !offset || !separate || !thick_to_size) {
    return false;
  }
  /* Guarded: thickness is a literal (seeded by lower()) or a float link;
   * crosshatch's diagonal lines take the same value as their radius. */
  if (const auto thickness = node.links.find("thickness"); thickness != node.links.end()) {
    ShaderOutput *value = ctx.resolve_output(thickness->second);
    graph->connect(value, thick_to_size->input("Value2"));
    if (node.nodedef == crosshatch_color3_id) {
      for (const char *line : {".line_diag1.condition", ".line_diag2.condition"}) {
        ShaderNode *condition = ctx.require_lowered(node.name + line, node);
        if (!condition) {
          return false;
        }
        graph->connect(value, condition->input("Value2"));
      }
    }
  }
  ShaderNode *mod_y = ctx.require_lowered(node.name + ".mod_y", node);
  ShaderNode *mod_y_row = ctx.require_lowered(node.name + ".mod_y_row", node);
  ShaderNode *mod_y_double = ctx.require_lowered(node.name + ".mod_y_double", node);
  ShaderNode *alternate_row = ctx.require_lowered(node.name + ".alternate_row", node);
  ShaderNode *alternate_shift = ctx.require_lowered(node.name + ".alternate_shift", node);
  ShaderNode *shift_x = ctx.require_lowered(node.name + ".shift_x", node);
  ShaderNode *mod_x = ctx.require_lowered(node.name + ".mod_x", node);
  ShaderNode *mod_x_double = ctx.require_lowered(node.name + ".mod_x_double", node);
  ShaderNode *sub_x = ctx.require_lowered(node.name + ".sub_x", node);
  ShaderNode *sub_y = ctx.require_lowered(node.name + ".sub_y", node);
  ShaderNode *abs_x = ctx.require_lowered(node.name + ".abs_x", node);
  ShaderNode *abs_y = ctx.require_lowered(node.name + ".abs_y", node);
  ShaderNode *detect_x = ctx.require_lowered(node.name + ".detect_x", node);
  ShaderNode *detect_y = ctx.require_lowered(node.name + ".detect_y", node);
  ShaderNode *inside_x = ctx.require_lowered(node.name + ".inside_x", node);
  ShaderNode *inside_y = ctx.require_lowered(node.name + ".inside_y", node);
  ShaderNode *mask = ctx.require_lowered(node.name + ".mask", node);
  ShaderNode *color = ctx.require_lowered(node.name, node);
  if (!mod_y || !mod_y_row || !mod_y_double || !alternate_row || !alternate_shift || !shift_x ||
      !mod_x || !mod_x_double || !sub_x || !sub_y || !abs_x || !abs_y || !detect_x || !detect_y ||
      !inside_x || !inside_y || !mask || !color)
  {
    return false;
  }
  if (const auto texcoord = node.links.find("texcoord"); texcoord != node.links.end()) {
    graph->connect(ctx.resolve_output(texcoord->second), scale->input("Vector1"));
  }
  for (const char *tiling_name : {"uvtiling", "uvoffset"}) {
    if (const auto link = node.links.find(tiling_name); link != node.links.end()) {
      ShaderNode *target = string(tiling_name) == "uvtiling" ? scale : offset;
      graph->connect(ctx.resolve_output(link->second), target->input("Vector2"));
    }
  }
  graph->connect(scale->output("Vector"), offset->input("Vector1"));
  graph->connect(offset->output("Vector"), separate->input("Vector"));
  graph->connect(separate->output("Y"), mod_y->input("Value1"));
  graph->connect(separate->output("Y"), mod_y_row->input("Value1"));
  graph->connect(mod_y->output("Value"), mod_y_double->input("Value1"));
  graph->connect(mod_y_row->output("Value"), alternate_row->input("Value1"));
  graph->connect(alternate_row->output("Value"), alternate_shift->input("Value1"));
  graph->connect(separate->output("X"), shift_x->input("Value1"));
  if (const auto staggered = node.links.find("staggered"); staggered != node.links.end()) {
    ShaderNode *staggered_gate = ctx.require_lowered(node.name + ".staggered_gate", node);
    if (!staggered_gate) {
      return false;
    }
    graph->connect(alternate_shift->output("Value"), staggered_gate->input("Value1"));
    graph->connect(ctx.resolve_output(staggered->second), staggered_gate->input("Value2"));
    graph->connect(staggered_gate->output("Value"), shift_x->input("Value2"));
    graph->connect(shift_x->output("Value"), mod_x->input("Value1"));
  }
  else {
    graph->connect(alternate_shift->output("Value"), shift_x->input("Value2"));
    graph->connect((staggered_literal != nullptr && *staggered_literal) ?
                       shift_x->output("Value") :
                       separate->output("X"),
                   mod_x->input("Value1"));
  }
  graph->connect(mod_x->output("Value"), mod_x_double->input("Value1"));
  graph->connect(mod_x_double->output("Value"), sub_x->input("Value1"));
  graph->connect(mod_y_double->output("Value"), sub_y->input("Value1"));
  graph->connect(sub_x->output("Value"), abs_x->input("Value1"));
  graph->connect(sub_y->output("Value"), abs_y->input("Value1"));
  graph->connect(abs_x->output("Value"), detect_x->input("Value1"));
  graph->connect(abs_y->output("Value"), detect_y->input("Value1"));
  graph->connect(thick_to_size->output("Value"), detect_x->input("Value2"));
  graph->connect(thick_to_size->output("Value"), detect_y->input("Value2"));
  graph->connect(detect_x->output("Value"), inside_x->input("Value2"));
  graph->connect(detect_y->output("Value"), inside_y->input("Value2"));
  graph->connect(inside_x->output("Value"), mask->input("Value1"));
  graph->connect(inside_y->output("Value"), mask->input("Value2"));
  ShaderNode *invert = ctx.require_lowered(node.name + ".invert", node);
  if (!invert) {
    return false;
  }
  graph->connect(mask->output("Value"), invert->input("Value2"));
  ShaderOutput *pattern_output = invert->output("Value");
  if (node.nodedef == crosshatch_color3_id) {
    Node line1;
    line1.name = node.name + ".line_diag1";
    line1.nodedef = line_float_id;
    line1.vector2_inputs["center"] = zero_float2();
    line1.vector2_inputs["point1"] = make_float2(1.0f, 1.0f);
    line1.vector2_inputs["point2"] = make_float2(-1.0f, -1.0f);
    const float *thickness_literal = ctx.find(node.inputs, "thickness");
    line1.inputs["radius"] = thickness_literal ? *thickness_literal : 0.0f;
    line1.outputs["out"] = Type::Float;
    Node line2 = line1;
    line2.name = node.name + ".line_diag2";
    line2.vector2_inputs["point1"] = make_float2(-1.0f, 1.0f);
    line2.vector2_inputs["point2"] = make_float2(1.0f, -1.0f);
    ShaderNode *sample_vec = ctx.require_lowered(node.name + ".sample_vec", node);
    ShaderNode *composite = ctx.require_lowered(node.name + ".composite_diags", node);
    ShaderNode *line1_result = ctx.require_lowered(line1.name, node);
    ShaderNode *line2_result = ctx.require_lowered(line2.name, node);
    if (!sample_vec || !composite || !line1_result || !line2_result) {
      return false;
    }
    graph->connect(sub_x->output("Value"), sample_vec->input("X"));
    graph->connect(sub_y->output("Value"), sample_vec->input("Y"));
    if (!connect_line_procedural2d_lowering_nodes(
            line1, sample_vec->output("Vector"), graph, ctx.lowered_nodes) ||
        !connect_line_procedural2d_lowering_nodes(
            line2, sample_vec->output("Vector"), graph, ctx.lowered_nodes))
    {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing lowered crosshatch diagonal");
    }
    graph->connect(line1_result->output("Value"), composite->input("Value1"));
    graph->connect(line2_result->output("Value"), composite->input("Value2"));
    pattern_output = composite->output("Value");
  }
  for (const char *channel : {"Red", "Green", "Blue"}) {
    graph->connect(pattern_output, color->input(channel));
  }
  return true;
}

bool lower_connect_scalar_shape(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  /* Null when texcoord was a literal; lower() seeded those sockets instead. */
  const auto texcoord_link = node.links.find("texcoord");
  ShaderOutput *texcoord = texcoord_link == node.links.end() ?
                               nullptr :
                               ctx.resolve_output(texcoord_link->second);
  auto control_output = [&](const char *name) -> ShaderOutput * {
    const auto control = node.links.find(name);
    return control == node.links.end() ? nullptr : ctx.resolve_output(control->second);
  };
  ShaderOutput *center_control = control_output("center");
  ShaderOutput *radius_control = control_output("radius");
  if (center_control && node.nodedef != cloverleaf_float_id) {
    ShaderNode *delta = ctx.require_lowered(node.name + ".delta", node);
    if (!delta) {
      return false;
    }
    graph->connect(center_control, delta->input("Vector2"));
  }
  ShaderOutput *radius_square = nullptr;
  if (radius_control && node.nodedef != line_float_id) {
    ShaderNode *square = ctx.require_lowered(node.name + ".radius_square", node);
    if (!square) {
      return false;
    }
    graph->connect(radius_control, square->input("Value1"));
    graph->connect(radius_control, square->input("Value2"));
    radius_square = square->output("Value");
  }
  if (node.nodedef == hexagon_float_id) {
    ShaderNode *delta = ctx.require_lowered(node.name + ".delta", node);
    if (!delta) {
      return false;
    }
    if (texcoord)
      graph->connect(texcoord, delta->input("Vector1"));
    ShaderNode *delta_abs = ctx.require_lowered(node.name + ".delta_abs", node);
    ShaderNode *delta_abs_separate = ctx.require_lowered(node.name + ".delta_abs_separate", node);
    ShaderNode *p = ctx.require_lowered(node.name + ".p", node);
    if (!delta_abs || !delta_abs_separate || !p) {
      return false;
    }
    graph->connect(delta->output("Vector"), delta_abs->input("Vector1"));
    graph->connect(delta_abs->output("Vector"), delta_abs_separate->input("Vector"));
    graph->connect(delta_abs_separate->output("Y"), p->input("X"));
    graph->connect(delta_abs_separate->output("X"), p->input("Y"));
    ShaderNode *dot_kxy = ctx.require_lowered(node.name + ".dot_kxy", node);
    ShaderNode *min_kxy = ctx.require_lowered(node.name + ".min_kxy", node);
    ShaderNode *double_min_kxy = ctx.require_lowered(node.name + ".double_min_kxy", node);
    ShaderNode *scale_kxy = ctx.require_lowered(node.name + ".scale_kxy", node);
    ShaderNode *new_p1 = ctx.require_lowered(node.name + ".new_p1", node);
    if (!dot_kxy || !min_kxy || !double_min_kxy || !scale_kxy || !new_p1) {
      return false;
    }
    graph->connect(p->output("Vector"), dot_kxy->input("Vector2"));
    graph->connect(dot_kxy->output("Value"), min_kxy->input("Value1"));
    graph->connect(min_kxy->output("Value"), double_min_kxy->input("Value1"));
    graph->connect(double_min_kxy->output("Value"), scale_kxy->input("Scale"));
    graph->connect(p->output("Vector"), new_p1->input("Vector1"));
    graph->connect(scale_kxy->output("Vector"), new_p1->input("Vector2"));
    ShaderNode *dot_mkxy = ctx.require_lowered(node.name + ".dot_mkxy", node);
    ShaderNode *min_mkxy = ctx.require_lowered(node.name + ".min_mkxy", node);
    ShaderNode *double_min_mkxy = ctx.require_lowered(node.name + ".double_min_mkxy", node);
    ShaderNode *scale_mkxy = ctx.require_lowered(node.name + ".scale_mkxy", node);
    ShaderNode *new_p2 = ctx.require_lowered(node.name + ".new_p2", node);
    if (!dot_mkxy || !min_mkxy || !double_min_mkxy || !scale_mkxy || !new_p2) {
      return false;
    }
    graph->connect(new_p1->output("Vector"), dot_mkxy->input("Vector2"));
    graph->connect(dot_mkxy->output("Value"), min_mkxy->input("Value1"));
    graph->connect(min_mkxy->output("Value"), double_min_mkxy->input("Value1"));
    graph->connect(double_min_mkxy->output("Value"), scale_mkxy->input("Scale"));
    graph->connect(new_p1->output("Vector"), new_p2->input("Vector1"));
    graph->connect(scale_mkxy->output("Vector"), new_p2->input("Vector2"));
    ShaderNode *new_p2_separate = ctx.require_lowered(node.name + ".new_p2_separate", node);
    ShaderNode *clamp = ctx.require_lowered(node.name + ".clamp", node);
    ShaderNode *combine_clamp_rad = ctx.require_lowered(node.name + ".combine_clamp_rad", node);
    ShaderNode *new_p3 = ctx.require_lowered(node.name + ".new_p3", node);
    ShaderNode *p3_sum = ctx.require_lowered(node.name + ".p3_sum", node);
    ShaderNode *p3_sqrt = ctx.require_lowered(node.name + ".p3_sqrt", node);
    ShaderNode *condition = ctx.require_lowered(node.name + ".condition", node);
    ShaderNode *result = ctx.require_lowered(node.name, node);
    if (!new_p2_separate || !clamp || !combine_clamp_rad || !new_p3 || !p3_sum || !p3_sqrt ||
        !condition || !result)
    {
      return false;
    }
    if (radius_control) {
      ShaderNode *low = ctx.require_lowered(node.name + ".radius_low", node);
      ShaderNode *high = ctx.require_lowered(node.name + ".radius_high", node);
      if (!low || !high) {
        return false;
      }
      graph->connect(radius_control, low->input("Value1"));
      graph->connect(radius_control, high->input("Value1"));
      graph->connect(low->output("Value"), clamp->input("Min"));
      graph->connect(high->output("Value"), clamp->input("Max"));
      graph->connect(radius_control, combine_clamp_rad->input("Y"));
    }
    graph->connect(new_p2->output("Vector"), new_p2_separate->input("Vector"));
    graph->connect(new_p2_separate->output("X"), clamp->input("Value"));
    graph->connect(clamp->output("Result"), combine_clamp_rad->input("X"));
    graph->connect(new_p2->output("Vector"), new_p3->input("Vector1"));
    graph->connect(combine_clamp_rad->output("Vector"), new_p3->input("Vector2"));
    graph->connect(new_p3->output("Vector"), p3_sum->input("Vector1"));
    graph->connect(p3_sum->output("Value"), p3_sqrt->input("Value1"));
    graph->connect(p3_sqrt->output("Value"), condition->input("Value1"));
    graph->connect(condition->output("Value"), result->input("Value2"));
    return true;
  }
  if (node.nodedef == cloverleaf_float_id) {
    ShaderNode *sample_double = ctx.require_lowered(node.name + ".sample_double", node);
    if (!sample_double) {
      return false;
    }
    if (texcoord)
      graph->connect(texcoord, sample_double->input("Vector1"));
    for (int petal = 0; petal < 4; petal++) {
      const string prefix = node.name + ".circle" + std::to_string(petal + 1);
      ShaderNode *petal_delta = ctx.require_lowered(prefix + ".delta", node);
      ShaderNode *dist_square = ctx.require_lowered(prefix + ".dist_square", node);
      ShaderNode *condition = ctx.require_lowered(prefix + ".condition", node);
      ShaderNode *mask = ctx.require_lowered(prefix + ".mask", node);
      if (!petal_delta || !dist_square || !condition || !mask) {
        return false;
      }
      if (center_control || radius_control) {
        ShaderNode *center_double = ctx.require_lowered(node.name + ".center_double", node);
        ShaderNode *signed_radius = ctx.require_lowered(prefix + ".signed_radius", node);
        ShaderNode *offset = ctx.require_lowered(prefix + ".radius_offset", node);
        ShaderNode *center_offset = ctx.require_lowered(prefix + ".center_offset", node);
        if (!center_double || !signed_radius || !offset || !center_offset) {
          return false;
        }
        if (center_control)
          graph->connect(center_control, center_double->input("Vector1"));
        if (radius_control)
          graph->connect(radius_control, signed_radius->input("Value1"));
        graph->connect(signed_radius->output("Value"), offset->input(petal < 2 ? "X" : "Y"));
        graph->connect(center_double->output("Vector"), center_offset->input("Vector1"));
        graph->connect(offset->output("Vector"), center_offset->input("Vector2"));
        graph->connect(center_offset->output("Vector"), petal_delta->input("Vector2"));
      }
      if (radius_square)
        graph->connect(radius_square, condition->input("Value2"));
      graph->connect(sample_double->output("Vector"), petal_delta->input("Vector1"));
      graph->connect(petal_delta->output("Vector"), dist_square->input("Vector1"));
      graph->connect(petal_delta->output("Vector"), dist_square->input("Vector2"));
      graph->connect(dist_square->output("Value"), condition->input("Value1"));
      graph->connect(condition->output("Value"), mask->input("Value2"));
    }
    ShaderNode *max1 = ctx.require_lowered(node.name + ".max1", node);
    ShaderNode *max2 = ctx.require_lowered(node.name + ".max2", node);
    ShaderNode *result = ctx.require_lowered(node.name, node);
    ShaderNode *mask1 = ctx.require_lowered(node.name + ".circle1.mask", node);
    ShaderNode *mask2 = ctx.require_lowered(node.name + ".circle2.mask", node);
    ShaderNode *mask3 = ctx.require_lowered(node.name + ".circle3.mask", node);
    ShaderNode *mask4 = ctx.require_lowered(node.name + ".circle4.mask", node);
    if (!max1 || !max2 || !result || !mask1 || !mask2 || !mask3 || !mask4) {
      return false;
    }
    graph->connect(mask1->output("Value"), max1->input("Value1"));
    graph->connect(mask2->output("Value"), max1->input("Value2"));
    graph->connect(mask3->output("Value"), max2->input("Value1"));
    graph->connect(mask4->output("Value"), max2->input("Value2"));
    graph->connect(max1->output("Value"), result->input("Value1"));
    graph->connect(max2->output("Value"), result->input("Value2"));
    return true;
  }
  ShaderNode *delta = ctx.require_lowered(node.name + ".delta", node);
  ShaderNode *condition = ctx.require_lowered(node.name + ".condition", node);
  ShaderNode *result = ctx.require_lowered(node.name, node);
  if (!delta || !condition || !result) {
    return false;
  }
  if (texcoord)
    graph->connect(texcoord, delta->input("Vector1"));
  if (radius_control)
    graph->connect(node.nodedef == circle_float_id ? radius_square : radius_control,
                   condition->input("Value2"));
  if (node.nodedef == circle_float_id) {
    ShaderNode *dist_square = ctx.require_lowered(node.name + ".dist_square", node);
    if (!dist_square) {
      return false;
    }
    graph->connect(delta->output("Vector"), dist_square->input("Vector1"));
    graph->connect(delta->output("Vector"), dist_square->input("Vector2"));
    graph->connect(dist_square->output("Value"), condition->input("Value1"));
  }
  else {
    ShaderNode *p_a = ctx.require_lowered(node.name + ".p_a", node);
    ShaderNode *b_a = ctx.require_lowered(node.name + ".b_a", node);
    ShaderNode *dot_pa_ba = ctx.require_lowered(node.name + ".dot_pa_ba", node);
    ShaderNode *dot_ba_ba = ctx.require_lowered(node.name + ".dot_ba_ba", node);
    ShaderNode *divide = ctx.require_lowered(node.name + ".divide_dots", node);
    ShaderNode *clamp = ctx.require_lowered(node.name + ".clamp", node);
    ShaderNode *projected = ctx.require_lowered(node.name + ".projected", node);
    ShaderNode *distance = ctx.require_lowered(node.name + ".distance", node);
    if (!p_a || !b_a || !dot_pa_ba || !dot_ba_ba || !divide || !clamp || !projected ||
        !distance)
    {
      return false;
    }
    if (ShaderOutput *point1 = control_output("point1")) {
      graph->connect(point1, p_a->input("Vector2"));
      graph->connect(point1, b_a->input("Vector2"));
    }
    if (ShaderOutput *point2 = control_output("point2"))
      graph->connect(point2, b_a->input("Vector1"));
    graph->connect(delta->output("Vector"), p_a->input("Vector1"));
    graph->connect(p_a->output("Vector"), dot_pa_ba->input("Vector1"));
    graph->connect(b_a->output("Vector"), dot_pa_ba->input("Vector2"));
    graph->connect(b_a->output("Vector"), dot_ba_ba->input("Vector1"));
    graph->connect(b_a->output("Vector"), dot_ba_ba->input("Vector2"));
    graph->connect(dot_pa_ba->output("Value"), divide->input("Value1"));
    graph->connect(dot_ba_ba->output("Value"), divide->input("Value2"));
    graph->connect(divide->output("Value"), clamp->input("Value"));
    graph->connect(b_a->output("Vector"), projected->input("Vector1"));
    graph->connect(clamp->output("Result"), projected->input("Scale"));
    graph->connect(p_a->output("Vector"), distance->input("Vector1"));
    graph->connect(projected->output("Vector"), distance->input("Vector2"));
    graph->connect(distance->output("Value"), condition->input("Value1"));
  }
  graph->connect(condition->output("Value"), result->input("Value2"));
  return true;
}

bool lower_connect_vector_split(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool top_to_bottom = split_is_top_to_bottom(node.nodedef);
  const char *first_name = top_to_bottom ? "valueb" : "valuer";
  const char *second_name = top_to_bottom ? "valuet" : "valuel";
  ShaderNode *coordinate = ctx.require_lowered(node.name + ".coordinate", node);
  ShaderNode *factor = ctx.require_lowered(node.name + ".factor", node);
  ShaderNode *mix = ctx.require_lowered(node.name, node);
  if (!coordinate || !factor || !mix) {
    return false;
  }
  if (const auto uv = node.links.find("texcoord"); uv != node.links.end()) {
    graph->connect(ctx.resolve_output(uv->second), coordinate->input("Vector"));
  }
  graph->connect(coordinate->output(top_to_bottom ? "Y" : "X"), factor->input("Value1"));
  if (const auto center = node.links.find("center"); center != node.links.end()) {
    graph->connect(ctx.resolve_output(center->second), factor->input("Value2"));
  }
  graph->connect(factor->output("Value"), mix->input("Factor"));
  if (const auto first = node.links.find(first_name); first != node.links.end()) {
    graph->connect(ctx.resolve_output(first->second), mix->input("A"));
  }
  if (const auto second = node.links.find(second_name); second != node.links.end()) {
    graph->connect(ctx.resolve_output(second->second), mix->input("B"));
  }
  if (is_vector4_split(node.nodedef)) {
    ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
    if (!w) {
      return false;
    }
    if (const auto first = node.links.find(first_name); first != node.links.end()) {
      graph->connect(ctx.resolve_vector4_w(first->second), w->input("A"));
    }
    if (const auto second = node.links.find(second_name); second != node.links.end()) {
      graph->connect(ctx.resolve_vector4_w(second->second), w->input("B"));
    }
    graph->connect(factor->output("Value"), w->input("Factor"));
  }
  return true;
}

bool lower_connect_split(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool top_to_bottom = split_is_top_to_bottom(node.nodedef);
  const bool color4 = is_color4_split(node.nodedef);
  ShaderNode *coordinate = ctx.require_lowered(node.name + ".coordinate", node);
  ShaderNode *factor = ctx.require_lowered(node.name + ".factor", node);
  if (!coordinate || !factor) {
    return false;
  }
  if (const auto uv = node.links.find("texcoord"); uv != node.links.end()) {
    graph->connect(ctx.resolve_output(uv->second), coordinate->input("Vector"));
  }
  graph->connect(coordinate->output(top_to_bottom ? "Y" : "X"), factor->input("Value1"));
  if (const auto center = node.links.find("center"); center != node.links.end()) {
    graph->connect(ctx.resolve_output(center->second), factor->input("Value2"));
  }
  const char *first_name = top_to_bottom ? "valueb" : "valuer";
  const char *second_name = top_to_bottom ? "valuet" : "valuel";
  if (is_scalar_split(node.nodedef)) {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    if (!mix) {
      return false;
    }
    if (const auto first = node.links.find(first_name); first != node.links.end()) {
      graph->connect(ctx.resolve_output(first->second), mix->input("A"));
    }
    if (const auto second = node.links.find(second_name); second != node.links.end()) {
      graph->connect(ctx.resolve_output(second->second), mix->input("B"));
    }
    graph->connect(factor->output("Value"), mix->input("Factor"));
  }
  else {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    if (!mix) {
      return false;
    }
    graph->connect(factor->output("Value"), mix->input("Fac"));
    if (const auto first = node.links.find(first_name); first != node.links.end()) {
      graph->connect(ctx.resolve_output(first->second), mix->input("Color1"));
    }
    if (const auto second = node.links.find(second_name); second != node.links.end()) {
      graph->connect(ctx.resolve_output(second->second), mix->input("Color2"));
    }
    if (color4) {
      ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
      if (!alpha) {
        return false;
      }
      if (const auto first = node.links.find(first_name); first != node.links.end()) {
        graph->connect(ctx.resolve_color4_alpha(first->second), alpha->input("A"));
      }
      if (const auto second = node.links.find(second_name); second != node.links.end()) {
        graph->connect(ctx.resolve_color4_alpha(second->second), alpha->input("B"));
      }
      graph->connect(factor->output("Value"), alpha->input("Factor"));
    }
  }
  return true;
}

/* Replaces this family's lowered_output() resolution in graph.cpp: the split
 * membership terms of the Float/Vector2/Vector3/Color4/Vector4 sections
 * ("Result" from the Mix* nodes, "Color" for the color4 split), and the
 * generic tails the shape masks relied on (Float "Value", Color3 "Color",
 * Vector2 "Vector"). Other link types were unreachable past validate() and
 * keep the chain's trailing nullptr. The color4/vector4 splits' sidecars are
 * the lowered_color4_alpha / lowered_vector4_w hooks below. */
ShaderOutput *resolve_shapes2d_output(const Link &link,
                                      const Node &source,
                                      const ResolveContext &ctx)
{
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered == nullptr) {
    return nullptr;
  }
  switch (link.type) {
    case Type::Float:
      return (*lowered)->output(is_scalar_split(source.nodedef) ? "Result" : "Value");
    case Type::Color3:
      return (*lowered)->output("Color");
    case Type::Color4:
      return is_color4_split(source.nodedef) ? (*lowered)->output("Color") : nullptr;
    case Type::Vector2:
      return (*lowered)->output(is_vector2_split(source.nodedef) ? "Result" : "Vector");
    case Type::Vector3:
      return is_vector3_split(source.nodedef) ? (*lowered)->output("Result") : nullptr;
    case Type::Vector4:
      return is_vector4_split(source.nodedef) ? (*lowered)->output("Result") : nullptr;
    default:
      return nullptr;
  }
}

/* Replaces the color4 split's branch in graph.cpp's
 * lowered_color4_alpha_output(): lower_create registered the alpha
 * MixFloatNode under "<name>.Alpha". A missing entry is unreachable past
 * this family's lower_create and fails closed through the sidecar chain's
 * trailing-nullptr convention. */
ShaderOutput *lowered_split_color4_alpha(const Link &link,
                                         const Node & /*source*/,
                                         const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Result");
}

/* Replaces the vector4 split's branch in graph.cpp's
 * lowered_vector4_w_output(), the same shape as the alpha hook with the
 * ".W" companion MixFloatNode. */
ShaderOutput *lowered_split_vector4_w(const Link &link,
                                      const Node & /*source*/,
                                      const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Result");
}

}  // namespace

void register_shapes2d_nodedefs(NodeDefRegistry &registry)
{
  /* Checkerboard. */
  NodeDefHandlers handlers{validate_checkerboard,
                           lower_create_checkerboard,
                           lower_connect_checkerboard,
                           resolve_shapes2d_output};
  registry.add(checkerboard_color3_id, handlers);

  /* Grid and crosshatch. */
  handlers.validate = validate_grid_crosshatch;
  handlers.lower_create = lower_create_grid_crosshatch;
  handlers.lower_connect = lower_connect_grid_crosshatch;
  for (const char *id : {grid_color3_id, crosshatch_color3_id}) {
    registry.add(id, handlers);
  }

  /* Circle, cloverleaf, hexagon and line scalar masks. */
  handlers.validate = validate_scalar_shape;
  handlers.lower_create = lower_create_scalar_shape;
  handlers.lower_connect = lower_connect_scalar_shape;
  for (const char *id : {circle_float_id, cloverleaf_float_id, hexagon_float_id, line_float_id}) {
    registry.add(id, handlers);
  }

  /* Vector splits (the vector4 ids own their W sidecar). */
  handlers.validate = validate_split;
  handlers.lower_create = lower_create_vector_split;
  handlers.lower_connect = lower_connect_vector_split;
  for (const char *id : {splitlr_vector2_id,
                         splittb_vector2_id,
                         splitlr_vector3_id,
                         splittb_vector3_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = lowered_split_vector4_w;
  for (const char *id : {splitlr_vector4_id, splittb_vector4_id}) {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach the previous group's hook. */
  handlers.lowered_vector4_w = nullptr;

  /* Float, color3 and color4 splits (the color4 ids own their alpha). */
  handlers.lower_create = lower_create_split;
  handlers.lower_connect = lower_connect_split;
  for (const char *id : {splitlr_float_id,
                         splittb_float_id,
                         splitlr_color3_id,
                         splittb_color3_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = lowered_split_color4_alpha;
  for (const char *id : {splitlr_color4_id, splittb_color4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
