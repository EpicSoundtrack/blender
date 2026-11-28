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
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_defs.mtlx procedural2d tiled shapes
 * (tiledcircles/tiledcloverleafs/tiledhexagons): stdlib_ng.mtlx tiles and
 * biases the texcoord, wraps it into cell coordinates, recenters, evaluates
 * the cell's circle/cloverleaf/hexagon mask (three half-size shapes at the
 * cell corners for the staggered nets), and broadcasts the scalar mask to
 * RGB. This is the 2D-shapes family's tiled sub-split (the rest of the
 * family lives in lower_shapes2d.cpp). */
constexpr const char *tiledcircles_color3_id = "ND_tiledcircles_color3";
constexpr const char *tiledcloverleafs_color3_id = "ND_tiledcloverleafs_color3";
constexpr const char *tiledhexagons_color3_id = "ND_tiledhexagons_color3";

/* One tiled circle cell, 1 - (dot(p, p) > radius^2), the regular
 * NG_tiledcircles shape. The network builders below register every node they
 * create; their connect siblings fail closed (false) on a missing node
 * instead of the out-of-range throw the original raw lookups risked. */
ShaderNode *find_tiled_lowered(const unordered_map<string, ShaderNode *> &lowered_nodes,
                               const string &key)
{
  ShaderNode *const *entry = LowerContext::find(lowered_nodes, key);
  return entry ? *entry : nullptr;
}

void add_regular_tiled_cloverleaf_nodes(const string &prefix,
                                        const float radius,
                                        ShaderGraph *graph,
                                        unordered_map<string, ShaderNode *> &lowered_nodes)
{
  VectorMathNode *sample_double = graph->create_node<VectorMathNode>();
  sample_double->name = prefix + ".sample_double";
  sample_double->set_math_type(NODE_VECTOR_MATH_SCALE);
  sample_double->set_scale(2.0f);
  lowered_nodes.emplace(sample_double->name, sample_double);
  const float2 offsets[] = {make_float2(radius, 0.0f),
                            make_float2(-radius, 0.0f),
                            make_float2(0.0f, -radius),
                            make_float2(0.0f, radius)};
  for (int petal = 0; petal < 4; petal++) {
    const string name = prefix + ".circle" + std::to_string(petal + 1);
    VectorMathNode *delta = graph->create_node<VectorMathNode>();
    delta->name = name + ".delta";
    delta->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    delta->set_vector2(make_float3(-offsets[petal].x, -offsets[petal].y, 0.0f));
    VectorMathNode *dist_square = graph->create_node<VectorMathNode>();
    dist_square->name = name + ".dist_square";
    dist_square->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    MathNode *condition = graph->create_node<MathNode>();
    condition->name = name + ".condition";
    condition->set_math_type(NODE_MATH_GREATER_THAN);
    condition->set_value2(radius * radius);
    MathNode *mask = graph->create_node<MathNode>();
    mask->name = name + ".mask";
    mask->set_math_type(NODE_MATH_SUBTRACT);
    mask->set_value1(1.0f);
    lowered_nodes.emplace(delta->name, delta);
    lowered_nodes.emplace(dist_square->name, dist_square);
    lowered_nodes.emplace(condition->name, condition);
    lowered_nodes.emplace(mask->name, mask);
  }
  MathNode *max1 = graph->create_node<MathNode>();
  max1->name = prefix + ".max1";
  max1->set_math_type(NODE_MATH_MAXIMUM);
  MathNode *max2 = graph->create_node<MathNode>();
  max2->name = prefix + ".max2";
  max2->set_math_type(NODE_MATH_MAXIMUM);
  MathNode *result = graph->create_node<MathNode>();
  result->name = prefix;
  result->set_math_type(NODE_MATH_MAXIMUM);
  lowered_nodes.emplace(max1->name, max1);
  lowered_nodes.emplace(max2->name, max2);
  lowered_nodes.emplace(result->name, result);
}

bool connect_regular_tiled_cloverleaf_nodes(
    const string &prefix,
    ShaderOutput *texcoord,
    ShaderGraph *graph,
    const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  ShaderNode *sample_double = find_tiled_lowered(lowered_nodes, prefix + ".sample_double");
  if (!sample_double) {
    return false;
  }
  graph->connect(texcoord, sample_double->input("Vector1"));
  for (int petal = 0; petal < 4; petal++) {
    const string name = prefix + ".circle" + std::to_string(petal + 1);
    ShaderNode *delta = find_tiled_lowered(lowered_nodes, name + ".delta");
    ShaderNode *dist_square = find_tiled_lowered(lowered_nodes, name + ".dist_square");
    ShaderNode *condition = find_tiled_lowered(lowered_nodes, name + ".condition");
    ShaderNode *mask = find_tiled_lowered(lowered_nodes, name + ".mask");
    if (!delta || !dist_square || !condition || !mask) {
      return false;
    }
    graph->connect(sample_double->output("Vector"), delta->input("Vector1"));
    graph->connect(delta->output("Vector"), dist_square->input("Vector1"));
    graph->connect(delta->output("Vector"), dist_square->input("Vector2"));
    graph->connect(dist_square->output("Value"), condition->input("Value1"));
    graph->connect(condition->output("Value"), mask->input("Value2"));
  }
  ShaderNode *max1 = find_tiled_lowered(lowered_nodes, prefix + ".max1");
  ShaderNode *max2 = find_tiled_lowered(lowered_nodes, prefix + ".max2");
  ShaderNode *result = find_tiled_lowered(lowered_nodes, prefix);
  ShaderNode *mask1 = find_tiled_lowered(lowered_nodes, prefix + ".circle1.mask");
  ShaderNode *mask2 = find_tiled_lowered(lowered_nodes, prefix + ".circle2.mask");
  ShaderNode *mask3 = find_tiled_lowered(lowered_nodes, prefix + ".circle3.mask");
  ShaderNode *mask4 = find_tiled_lowered(lowered_nodes, prefix + ".circle4.mask");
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

void add_regular_tiled_circle_nodes(const string &prefix,
                                    const float radius,
                                    ShaderGraph *graph,
                                    unordered_map<string, ShaderNode *> &lowered_nodes)
{
  VectorMathNode *square = graph->create_node<VectorMathNode>();
  square->name = prefix + ".square";
  square->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  MathNode *condition = graph->create_node<MathNode>();
  condition->name = prefix + ".condition";
  condition->set_math_type(NODE_MATH_GREATER_THAN);
  condition->set_value2(radius * radius);
  MathNode *mask = graph->create_node<MathNode>();
  mask->name = prefix;
  mask->set_math_type(NODE_MATH_SUBTRACT);
  mask->set_value1(1.0f);
  lowered_nodes.emplace(square->name, square);
  lowered_nodes.emplace(condition->name, condition);
  lowered_nodes.emplace(mask->name, mask);
}

bool connect_regular_tiled_circle_nodes(
    const string &prefix,
    ShaderOutput *coordinate,
    ShaderGraph *graph,
    const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  ShaderNode *square = find_tiled_lowered(lowered_nodes, prefix + ".square");
  ShaderNode *condition = find_tiled_lowered(lowered_nodes, prefix + ".condition");
  ShaderNode *mask = find_tiled_lowered(lowered_nodes, prefix);
  if (!square || !condition || !mask) {
    return false;
  }
  graph->connect(coordinate, square->input("Vector1"));
  graph->connect(coordinate, square->input("Vector2"));
  graph->connect(square->output("Value"), condition->input("Value1"));
  graph->connect(condition->output("Value"), mask->input("Value2"));
  return true;
}

/* A connected tiled-hexagon radius drives the clamp bounds (+/-0.57735 r)
 * and the clamp-radius Y. */
void add_tiled_hexagon_linked_radius_nodes(const string &prefix,
                                           ShaderGraph *graph,
                                           unordered_map<string, ShaderNode *> &lowered_nodes)
{
  for (const auto &[suffix, coefficient] :
       {std::pair{"min", -0.57735f}, std::pair{"max", 0.57735f}})
  {
    MathNode *bound = graph->create_node<MathNode>();
    bound->name = prefix + ".radius_" + suffix;
    bound->set_math_type(NODE_MATH_MULTIPLY);
    bound->set_value2(coefficient);
    lowered_nodes.emplace(bound->name, bound);
  }
}

bool connect_tiled_hexagon_linked_radius_nodes(
    const string &prefix,
    ShaderOutput *radius,
    ShaderGraph *graph,
    const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  ShaderNode *minimum = find_tiled_lowered(lowered_nodes, prefix + ".radius_min");
  ShaderNode *maximum = find_tiled_lowered(lowered_nodes, prefix + ".radius_max");
  ShaderNode *clamp = find_tiled_lowered(lowered_nodes, prefix + ".clamp");
  ShaderNode *combine_clamp_rad = find_tiled_lowered(lowered_nodes, prefix + ".combine_clamp_rad");
  if (!minimum || !maximum || !clamp || !combine_clamp_rad) {
    return false;
  }
  graph->connect(radius, minimum->input("Value1"));
  graph->connect(radius, maximum->input("Value1"));
  graph->connect(minimum->output("Value"), clamp->input("Min"));
  graph->connect(maximum->output("Value"), clamp->input("Max"));
  graph->connect(radius, combine_clamp_rad->input("Y"));
  return true;
}

void add_regular_tiled_hexagon_nodes(const string &prefix,
                                     const float radius,
                                     ShaderGraph *graph,
                                     unordered_map<string, ShaderNode *> &lowered_nodes)
{
  VectorMathNode *delta = graph->create_node<VectorMathNode>();
  delta->name = prefix + ".delta";
  delta->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  lowered_nodes.emplace(delta->name, delta);

  VectorMathNode *delta_abs = graph->create_node<VectorMathNode>();
  delta_abs->name = prefix + ".delta_abs";
  delta_abs->set_math_type(NODE_VECTOR_MATH_ABSOLUTE);
  SeparateXYZNode *delta_abs_separate = graph->create_node<SeparateXYZNode>();
  delta_abs_separate->name = prefix + ".delta_abs_separate";
  CombineXYZNode *p = graph->create_node<CombineXYZNode>();
  p->name = prefix + ".p";
  p->set_z(0.0f);
  const float3 kxy = make_float3(-0.866025f, 0.5f, 0.0f);
  const float3 mkxy = make_float3(0.866025f, 0.5f, 0.0f);
  for (const auto &[suffix, vector] : {std::pair{"kxy", kxy}, std::pair{"mkxy", mkxy}}) {
    VectorMathNode *dot = graph->create_node<VectorMathNode>();
    dot->name = prefix + ".dot_" + suffix;
    dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    dot->set_vector1(vector);
    MathNode *minimum = graph->create_node<MathNode>();
    minimum->name = prefix + ".min_" + suffix;
    minimum->set_math_type(NODE_MATH_MINIMUM);
    minimum->set_value2(0.0f);
    MathNode *double_min = graph->create_node<MathNode>();
    double_min->name = prefix + ".double_min_" + suffix;
    double_min->set_math_type(NODE_MATH_MULTIPLY);
    double_min->set_value2(2.0f);
    VectorMathNode *scale = graph->create_node<VectorMathNode>();
    scale->name = prefix + ".scale_" + suffix;
    scale->set_math_type(NODE_VECTOR_MATH_SCALE);
    scale->set_vector1(vector);
    lowered_nodes.emplace(dot->name, dot);
    lowered_nodes.emplace(minimum->name, minimum);
    lowered_nodes.emplace(double_min->name, double_min);
    lowered_nodes.emplace(scale->name, scale);
  }
  VectorMathNode *new_p1 = graph->create_node<VectorMathNode>();
  new_p1->name = prefix + ".new_p1";
  new_p1->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  VectorMathNode *new_p2 = graph->create_node<VectorMathNode>();
  new_p2->name = prefix + ".new_p2";
  new_p2->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  SeparateXYZNode *new_p2_separate = graph->create_node<SeparateXYZNode>();
  new_p2_separate->name = prefix + ".new_p2_separate";
  ClampNode *clamp = graph->create_node<ClampNode>();
  clamp->name = prefix + ".clamp";
  clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  clamp->set_min(-0.57735f * radius);
  clamp->set_max(0.57735f * radius);
  CombineXYZNode *combine_clamp_rad = graph->create_node<CombineXYZNode>();
  combine_clamp_rad->name = prefix + ".combine_clamp_rad";
  combine_clamp_rad->set_y(radius);
  combine_clamp_rad->set_z(0.0f);
  VectorMathNode *new_p3 = graph->create_node<VectorMathNode>();
  new_p3->name = prefix + ".new_p3";
  new_p3->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  VectorMathNode *p3_sum = graph->create_node<VectorMathNode>();
  p3_sum->name = prefix + ".p3_sum";
  p3_sum->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  p3_sum->set_vector2(make_float3(1.0f, 1.0f, 0.0f));
  MathNode *p3_sqrt = graph->create_node<MathNode>();
  p3_sqrt->name = prefix + ".p3_sqrt";
  p3_sqrt->set_math_type(NODE_MATH_SQRT);
  MathNode *condition = graph->create_node<MathNode>();
  condition->name = prefix + ".condition";
  condition->set_math_type(NODE_MATH_GREATER_THAN);
  condition->set_value2(0.0f);
  MathNode *result = graph->create_node<MathNode>();
  result->name = prefix;
  result->set_math_type(NODE_MATH_SUBTRACT);
  result->set_value1(1.0f);
  for (ShaderNode *created : {static_cast<ShaderNode *>(delta_abs),
                              static_cast<ShaderNode *>(delta_abs_separate),
                              static_cast<ShaderNode *>(p),
                              static_cast<ShaderNode *>(new_p1),
                              static_cast<ShaderNode *>(new_p2),
                              static_cast<ShaderNode *>(new_p2_separate),
                              static_cast<ShaderNode *>(clamp),
                              static_cast<ShaderNode *>(combine_clamp_rad),
                              static_cast<ShaderNode *>(new_p3),
                              static_cast<ShaderNode *>(p3_sum),
                              static_cast<ShaderNode *>(p3_sqrt),
                              static_cast<ShaderNode *>(condition),
                              static_cast<ShaderNode *>(result)})
  {
    lowered_nodes.emplace(created->name, created);
  }
}

bool connect_regular_tiled_hexagon_nodes(
    const string &prefix,
    ShaderOutput *texcoord,
    ShaderGraph *graph,
    const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  ShaderNode *delta = find_tiled_lowered(lowered_nodes, prefix + ".delta");
  ShaderNode *delta_abs = find_tiled_lowered(lowered_nodes, prefix + ".delta_abs");
  ShaderNode *delta_abs_separate = find_tiled_lowered(lowered_nodes,
                                                      prefix + ".delta_abs_separate");
  ShaderNode *p = find_tiled_lowered(lowered_nodes, prefix + ".p");
  ShaderNode *dot_kxy = find_tiled_lowered(lowered_nodes, prefix + ".dot_kxy");
  ShaderNode *min_kxy = find_tiled_lowered(lowered_nodes, prefix + ".min_kxy");
  ShaderNode *double_min_kxy = find_tiled_lowered(lowered_nodes, prefix + ".double_min_kxy");
  ShaderNode *scale_kxy = find_tiled_lowered(lowered_nodes, prefix + ".scale_kxy");
  ShaderNode *new_p1 = find_tiled_lowered(lowered_nodes, prefix + ".new_p1");
  ShaderNode *dot_mkxy = find_tiled_lowered(lowered_nodes, prefix + ".dot_mkxy");
  ShaderNode *min_mkxy = find_tiled_lowered(lowered_nodes, prefix + ".min_mkxy");
  ShaderNode *double_min_mkxy = find_tiled_lowered(lowered_nodes, prefix + ".double_min_mkxy");
  ShaderNode *scale_mkxy = find_tiled_lowered(lowered_nodes, prefix + ".scale_mkxy");
  ShaderNode *new_p2 = find_tiled_lowered(lowered_nodes, prefix + ".new_p2");
  ShaderNode *new_p2_separate = find_tiled_lowered(lowered_nodes, prefix + ".new_p2_separate");
  ShaderNode *clamp = find_tiled_lowered(lowered_nodes, prefix + ".clamp");
  ShaderNode *combine_clamp_rad = find_tiled_lowered(lowered_nodes, prefix + ".combine_clamp_rad");
  ShaderNode *new_p3 = find_tiled_lowered(lowered_nodes, prefix + ".new_p3");
  ShaderNode *p3_sum = find_tiled_lowered(lowered_nodes, prefix + ".p3_sum");
  ShaderNode *p3_sqrt = find_tiled_lowered(lowered_nodes, prefix + ".p3_sqrt");
  ShaderNode *condition = find_tiled_lowered(lowered_nodes, prefix + ".condition");
  ShaderNode *result = find_tiled_lowered(lowered_nodes, prefix);
  if (!delta || !delta_abs || !delta_abs_separate || !p || !dot_kxy || !min_kxy ||
      !double_min_kxy || !scale_kxy || !new_p1 || !dot_mkxy || !min_mkxy || !double_min_mkxy ||
      !scale_mkxy || !new_p2 || !new_p2_separate || !clamp || !combine_clamp_rad || !new_p3 ||
      !p3_sum || !p3_sqrt || !condition || !result)
  {
    return false;
  }
  graph->connect(texcoord, delta->input("Vector1"));
  graph->connect(delta->output("Vector"), delta_abs->input("Vector1"));
  graph->connect(delta_abs->output("Vector"), delta_abs_separate->input("Vector"));
  graph->connect(delta_abs_separate->output("Y"), p->input("X"));
  graph->connect(delta_abs_separate->output("X"), p->input("Y"));
  graph->connect(p->output("Vector"), dot_kxy->input("Vector2"));
  graph->connect(dot_kxy->output("Value"), min_kxy->input("Value1"));
  graph->connect(min_kxy->output("Value"), double_min_kxy->input("Value1"));
  graph->connect(double_min_kxy->output("Value"), scale_kxy->input("Scale"));
  graph->connect(p->output("Vector"), new_p1->input("Vector1"));
  graph->connect(scale_kxy->output("Vector"), new_p1->input("Vector2"));
  graph->connect(new_p1->output("Vector"), dot_mkxy->input("Vector2"));
  graph->connect(dot_mkxy->output("Value"), min_mkxy->input("Value1"));
  graph->connect(min_mkxy->output("Value"), double_min_mkxy->input("Value1"));
  graph->connect(double_min_mkxy->output("Value"), scale_mkxy->input("Scale"));
  graph->connect(new_p1->output("Vector"), new_p2->input("Vector1"));
  graph->connect(scale_mkxy->output("Vector"), new_p2->input("Vector2"));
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

/* Replaces this trio's validate() chain branch in graph.cpp. */
bool validate_tiled_shape(const Node &node, const ValidateContext &ctx)
{
  /* tiledcircles/tiledhexagons also take connected uvtiling, uvoffset, size
   * and staggered, and circles a literal true staggered. */
  const bool connected_controls = node.nodedef == tiledcircles_color3_id ||
                                  node.nodedef == tiledhexagons_color3_id;
  const auto tiling = node.vector2_inputs.find("uvtiling");
  const auto offset = node.vector2_inputs.find("uvoffset");
  const bool tiling_literal = tiling != node.vector2_inputs.end();
  const bool offset_literal = offset != node.vector2_inputs.end();
  const Link *tiling_link_value = ctx.find(node.links, "uvtiling");
  const Link *offset_link_value = ctx.find(node.links, "uvoffset");
  const bool tiling_link = tiling_link_value != nullptr;
  const bool offset_link = offset_link_value != nullptr;
  const float2 *texcoord_literal_value = ctx.find(node.vector2_inputs, "texcoord");
  const Link *texcoord_link_value = ctx.find(node.links, "texcoord");
  const bool texcoord_literal = texcoord_literal_value != nullptr;
  const bool texcoord_link = texcoord_link_value != nullptr;
  const auto size = node.inputs.find("size");
  const bool size_literal = size != node.inputs.end();
  const Link *size_link_value = ctx.find(node.links, "size");
  const bool size_link = size_link_value != nullptr;
  const auto staggered = node.int_inputs.find("staggered");
  const bool staggered_literal = staggered != node.int_inputs.end();
  const Link *staggered_link_value = ctx.find(node.links, "staggered");
  const bool staggered_link = staggered_link_value != nullptr;
  const auto output = node.outputs.find("out");
  if (tiling_literal == tiling_link || offset_literal == offset_link ||
      (tiling_literal && !ctx.finite(tiling->second)) ||
      (offset_literal && !ctx.finite(offset->second)) ||
      (tiling_link &&
       (!connected_controls || !ctx.valid_link(*tiling_link_value, Type::Vector2))) ||
      (offset_link &&
       (!connected_controls || !ctx.valid_link(*offset_link_value, Type::Vector2))) ||
      texcoord_literal == texcoord_link ||
      (texcoord_literal && !ctx.finite(*texcoord_literal_value)) ||
      (texcoord_link && !ctx.valid_link(*texcoord_link_value, Type::Vector2)) ||
      size_literal == size_link ||
      (size_literal && (!std::isfinite(size->second) || size->second < 0.0f)) ||
      (size_link && (!connected_controls || !ctx.valid_link(*size_link_value, Type::Float))) ||
      staggered_literal == staggered_link ||
      (staggered_literal && staggered->second != 0 && staggered->second != 1) ||
      (staggered_link &&
       (!connected_controls || !ctx.valid_link(*staggered_link_value, Type::Boolean))) ||
      output == node.outputs.end() || output->second != Type::Color3 ||
      node.vector2_inputs.size() !=
          size_t(tiling_literal) + size_t(offset_literal) + size_t(texcoord_literal) ||
      node.links.size() != size_t(texcoord_link) + size_t(tiling_link) + size_t(offset_link) +
                               size_t(size_link) + size_t(staggered_link) ||
      node.inputs.size() != size_t(size_literal) ||
      node.int_inputs.size() != size_t(staggered_literal) || node.outputs.size() != 1 ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* Replaces this trio's lower_nodes() creation-pass branch in graph.cpp. */
bool lower_create_tiled_shape(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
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
  VectorMathNode *wrap = graph->create_node<VectorMathNode>();
  wrap->name = node.name + ".wrap";
  wrap->set_math_type(NODE_VECTOR_MATH_MODULO);
  wrap->set_vector2(make_float3(1.0f, 1.0f, 1.0f));
  VectorMathNode *double_coord = graph->create_node<VectorMathNode>();
  double_coord->name = node.name + ".double";
  double_coord->set_math_type(NODE_VECTOR_MATH_SCALE);
  double_coord->set_scale(2.0f);
  VectorMathNode *recenter = graph->create_node<VectorMathNode>();
  recenter->name = node.name + ".recenter";
  recenter->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
  recenter->set_vector2(make_float3(1.0f, 1.0f, 0.0f));
  VectorMathNode *dist_square = graph->create_node<VectorMathNode>();
  dist_square->name = node.name + ".dist_square";
  dist_square->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  MathNode *radius_square = graph->create_node<MathNode>();
  radius_square->name = node.name + ".radius_square";
  radius_square->set_math_type(NODE_MATH_MULTIPLY);
  const float *size_literal = ctx.find(node.inputs, "size");
  const float size = size_literal ? *size_literal : 0.0f;
  /* validate_tiled_shape() admits staggered as a 0/1 literal XOR a Boolean
   * link; a missing literal without a link is unreachable and reads as an
   * unstaggered net. */
  const int *staggered_literal = ctx.find(node.int_inputs, "staggered");
  const bool staggered_net = node.links.contains("staggered") ||
                             (staggered_literal != nullptr && *staggered_literal != 0);
  radius_square->set_value1(size);
  radius_square->set_value2(size);
  MathNode *condition = graph->create_node<MathNode>();
  condition->name = node.name + ".condition";
  condition->set_math_type(NODE_MATH_GREATER_THAN);
  MathNode *mask = graph->create_node<MathNode>();
  mask->name = node.name + ".mask";
  mask->set_math_type(NODE_MATH_SUBTRACT);
  mask->set_value1(1.0f);
  CombineColorNode *color = graph->create_node<CombineColorNode>();
  color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  for (ShaderNode *created : {static_cast<ShaderNode *>(scale),
                              static_cast<ShaderNode *>(offset),
                              static_cast<ShaderNode *>(wrap),
                              static_cast<ShaderNode *>(double_coord),
                              static_cast<ShaderNode *>(recenter),
                              static_cast<ShaderNode *>(dist_square),
                              static_cast<ShaderNode *>(radius_square),
                              static_cast<ShaderNode *>(condition),
                              static_cast<ShaderNode *>(mask)})
  {
    lowered_nodes.emplace(created->name, created);
  }
  if (node.nodedef == tiledcloverleafs_color3_id) {
    add_regular_tiled_cloverleaf_nodes(
        node.name + ".cloverleaf_regular", size, graph, lowered_nodes);
  }
  if (node.nodedef == tiledhexagons_color3_id) {
    add_regular_tiled_hexagon_nodes(
        node.name + ".hexagon_regular", size, graph, lowered_nodes);
  }
  if (staggered_net) {
    /* NG_tiledhexagons/NG_tiledcloverleafs_color3 staggered branch: rows of
     * period 1.73205 / 1 shifted by 0.5 above half a period, three size/2
     * shapes at the cell corners, max-combined (with the cloverleaf
     * constants stagg_Y mod 1, > 0.5; mod_Y_1 mod 0.5). */
    const bool hexagons = node.nodedef == tiledhexagons_color3_id;
    const bool circles = node.nodedef == tiledcircles_color3_id;
    /* NG_tiledcircles_color3 staggers with the hexagon row constants. */
    const float row_period = hexagons || circles ? 1.73205f : 1.0f;
    const float half_row = hexagons || circles ? 0.866025f : 0.5f;
    {
      SeparateXYZNode *staggered_separate = graph->create_node<SeparateXYZNode>();
      staggered_separate->name = node.name + ".staggered.separate";
      MathNode *staggered_row = graph->create_node<MathNode>();
      staggered_row->name = node.name + ".staggered.row";
      staggered_row->set_math_type(NODE_MATH_FLOORED_MODULO);
      staggered_row->set_value2(row_period);
      MathNode *staggered_gate = graph->create_node<MathNode>();
      staggered_gate->name = node.name + ".staggered.gate";
      staggered_gate->set_math_type(NODE_MATH_GREATER_THAN);
      staggered_gate->set_value2(half_row);
      MathNode *delta_x = graph->create_node<MathNode>();
      delta_x->name = node.name + ".staggered.delta_x";
      delta_x->set_math_type(NODE_MATH_MULTIPLY);
      delta_x->set_value2(0.5f);
      MathNode *shift_x = graph->create_node<MathNode>();
      shift_x->name = node.name + ".staggered.shift_x";
      shift_x->set_math_type(NODE_MATH_ADD);
      MathNode *mod_x = graph->create_node<MathNode>();
      mod_x->name = node.name + ".staggered.mod_x";
      mod_x->set_math_type(NODE_MATH_FLOORED_MODULO);
      mod_x->set_value2(1.0f);
      MathNode *mod_y = graph->create_node<MathNode>();
      mod_y->name = node.name + ".staggered.mod_y";
      mod_y->set_math_type(NODE_MATH_FLOORED_MODULO);
      mod_y->set_value2(half_row);
      MathNode *coord_adj1 = graph->create_node<MathNode>();
      coord_adj1->name = node.name + ".staggered.coord_adj1";
      coord_adj1->set_math_type(NODE_MATH_SUBTRACT);
      coord_adj1->set_value1(1.0f);
      MathNode *coord_adj2 = graph->create_node<MathNode>();
      coord_adj2->name = node.name + ".staggered.coord_adj2";
      coord_adj2->set_math_type(NODE_MATH_SUBTRACT);
      coord_adj2->set_value2(0.5f);
      MathNode *coord_adj3 = graph->create_node<MathNode>();
      coord_adj3->name = node.name + ".staggered.coord_adj3";
      coord_adj3->set_math_type(NODE_MATH_SUBTRACT);
      coord_adj3->set_value1(half_row);
      CombineXYZNode *coord1 = graph->create_node<CombineXYZNode>();
      coord1->name = node.name + ".staggered.coord1";
      coord1->set_z(0.0f);
      CombineXYZNode *coord2 = graph->create_node<CombineXYZNode>();
      coord2->name = node.name + ".staggered.coord2";
      coord2->set_z(0.0f);
      CombineXYZNode *coord3 = graph->create_node<CombineXYZNode>();
      coord3->name = node.name + ".staggered.coord3";
      coord3->set_z(0.0f);
      for (const char *suffix : {"1", "2", "3"}) {
        if (hexagons) {
          add_regular_tiled_hexagon_nodes(
              node.name + ".hexagon_staggered" + suffix, size * 0.5f, graph, lowered_nodes);
        }
        else if (circles) {
          add_regular_tiled_circle_nodes(
              node.name + ".circle_staggered" + suffix, size * 0.5f, graph, lowered_nodes);
        }
        else {
          add_regular_tiled_cloverleaf_nodes(
              node.name + ".cloverleaf_staggered" + suffix, size * 0.5f, graph, lowered_nodes);
        }
      }
      MathNode *max1 = graph->create_node<MathNode>();
      max1->name = node.name + ".staggered.max1";
      max1->set_math_type(NODE_MATH_MAXIMUM);
      MathNode *maximum = graph->create_node<MathNode>();
      maximum->name = node.name + ".staggered.max";
      maximum->set_math_type(NODE_MATH_MAXIMUM);
      for (ShaderNode *created : {static_cast<ShaderNode *>(staggered_separate),
                                  static_cast<ShaderNode *>(staggered_row),
                                  static_cast<ShaderNode *>(staggered_gate),
                                  static_cast<ShaderNode *>(delta_x),
                                  static_cast<ShaderNode *>(shift_x),
                                  static_cast<ShaderNode *>(mod_x),
                                  static_cast<ShaderNode *>(mod_y),
                                  static_cast<ShaderNode *>(coord_adj1),
                                  static_cast<ShaderNode *>(coord_adj2),
                                  static_cast<ShaderNode *>(coord_adj3),
                                  static_cast<ShaderNode *>(coord1),
                                  static_cast<ShaderNode *>(coord2),
                                  static_cast<ShaderNode *>(coord3),
                                  static_cast<ShaderNode *>(max1),
                                  static_cast<ShaderNode *>(maximum)})
      {
        lowered_nodes.emplace(created->name, created);
      }
    }
  }
  if (node.links.contains("size")) {
    const bool hexagons = node.nodedef == tiledhexagons_color3_id;
    if (hexagons) {
      add_tiled_hexagon_linked_radius_nodes(
          node.name + ".hexagon_regular", graph, lowered_nodes);
    }
    if (staggered_net) {
      MathNode *half = graph->create_node<MathNode>();
      half->name = node.name + ".staggered.radius_half";
      half->set_math_type(NODE_MATH_MULTIPLY);
      half->set_value2(0.5f);
      lowered_nodes.emplace(half->name, half);
      if (hexagons) {
        for (const char *suffix : {"1", "2", "3"}) {
          add_tiled_hexagon_linked_radius_nodes(
              node.name + ".hexagon_staggered" + suffix, graph, lowered_nodes);
        }
      }
      else {
        MathNode *half_square = graph->create_node<MathNode>();
        half_square->name = node.name + ".staggered.radius_half_square";
        half_square->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(half_square->name, half_square);
      }
    }
  }
  if (node.links.contains("staggered")) {
    MixFloatNode *select = graph->create_node<MixFloatNode>();
    select->name = node.name + ".staggered.select";
    select->set_use_clamp(true);
    lowered_nodes.emplace(select->name, select);
  }
  color->name = node.name;
  lowered_nodes.emplace(node.name, color);
  return true;
}

/* Replaces this trio's lower_nodes() connection-pass branch in graph.cpp. */
bool lower_connect_tiled_shape(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const auto fail_missing = [&]() {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): missing lowered tiled-shape node");
  };
  ShaderNode *scale = ctx.require_lowered(node.name + ".scale", node);
  ShaderNode *offset = ctx.require_lowered(node.name + ".offset", node);
  ShaderNode *wrap = ctx.require_lowered(node.name + ".wrap", node);
  ShaderNode *double_coord = ctx.require_lowered(node.name + ".double", node);
  ShaderNode *recenter = ctx.require_lowered(node.name + ".recenter", node);
  ShaderNode *dist_square = ctx.require_lowered(node.name + ".dist_square", node);
  ShaderNode *radius_square = ctx.require_lowered(node.name + ".radius_square", node);
  ShaderNode *condition = ctx.require_lowered(node.name + ".condition", node);
  ShaderNode *mask = ctx.require_lowered(node.name + ".mask", node);
  ShaderNode *color = ctx.require_lowered(node.name, node);
  if (!scale || !offset || !wrap || !double_coord || !recenter || !dist_square ||
      !radius_square || !condition || !mask || !color)
  {
    return false;
  }
  if (const auto texcoord = node.links.find("texcoord"); texcoord != node.links.end()) {
    graph->connect(ctx.resolve_output(texcoord->second), scale->input("Vector1"));
  }
  if (const auto tiling = node.links.find("uvtiling"); tiling != node.links.end()) {
    graph->connect(ctx.resolve_output(tiling->second), scale->input("Vector2"));
  }
  if (const auto bias = node.links.find("uvoffset"); bias != node.links.end()) {
    graph->connect(ctx.resolve_output(bias->second), offset->input("Vector2"));
  }
  const auto staggered_link = node.links.find("staggered");
  const int *staggered_literal = ctx.find(node.int_inputs, "staggered");
  const bool staggered_net = staggered_link != node.links.end() ||
                             (staggered_literal != nullptr && *staggered_literal != 0);
  const bool hexagons = node.nodedef == tiledhexagons_color3_id;
  const bool circles = node.nodedef == tiledcircles_color3_id;
  graph->connect(scale->output("Vector"), offset->input("Vector1"));
  graph->connect(offset->output("Vector"), wrap->input("Vector1"));
  graph->connect(wrap->output("Vector"), double_coord->input("Vector1"));
  graph->connect(double_coord->output("Vector"), recenter->input("Vector1"));
  if (node.nodedef == tiledcloverleafs_color3_id && !staggered_net) {
    if (!connect_regular_tiled_cloverleaf_nodes(
            node.name + ".cloverleaf_regular", recenter->output("Vector"), graph,
            ctx.lowered_nodes))
    {
      return fail_missing();
    }
    ShaderNode *shape = ctx.require_lowered(node.name + ".cloverleaf_regular", node);
    if (!shape) {
      return false;
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      graph->connect(shape->output("Value"), color->input(channel));
    }
    return true;
  }
  if (const auto size = node.links.find("size"); size != node.links.end()) {
    ShaderOutput *radius = ctx.resolve_output(size->second);
    if (circles) {
      graph->connect(radius, radius_square->input("Value1"));
      graph->connect(radius, radius_square->input("Value2"));
    }
    if (hexagons) {
      if (!connect_tiled_hexagon_linked_radius_nodes(
              node.name + ".hexagon_regular", radius, graph, ctx.lowered_nodes))
      {
        return fail_missing();
      }
    }
    if (staggered_net) {
      ShaderNode *half = ctx.require_lowered(node.name + ".staggered.radius_half", node);
      if (!half) {
        return false;
      }
      graph->connect(radius, half->input("Value1"));
      for (const char *suffix : {"1", "2", "3"}) {
        if (hexagons) {
          if (!connect_tiled_hexagon_linked_radius_nodes(node.name + ".hexagon_staggered" +
                                                             suffix,
                                                         half->output("Value"),
                                                         graph,
                                                         ctx.lowered_nodes))
          {
            return fail_missing();
          }
        }
      }
      if (circles) {
        ShaderNode *half_square = ctx.require_lowered(
            node.name + ".staggered.radius_half_square", node);
        if (!half_square) {
          return false;
        }
        graph->connect(half->output("Value"), half_square->input("Value1"));
        graph->connect(half->output("Value"), half_square->input("Value2"));
        for (const char *suffix : {"1", "2", "3"}) {
          ShaderNode *staggered_condition = ctx.require_lowered(
              node.name + ".circle_staggered" + suffix + ".condition", node);
          if (!staggered_condition) {
            return false;
          }
          graph->connect(half_square->output("Value"), staggered_condition->input("Value2"));
        }
      }
    }
  }
  ShaderOutput *staggered_pattern = nullptr;
  if (staggered_net) {
    const string shape_prefix = node.name + (hexagons ? ".hexagon_staggered" :
                                             circles  ? ".circle_staggered" :
                                                        ".cloverleaf_staggered");
    const auto connect_shape = [&](const string &prefix, ShaderOutput *texcoord) {
      if (hexagons) {
        return connect_regular_tiled_hexagon_nodes(prefix, texcoord, graph, ctx.lowered_nodes);
      }
      if (circles) {
        return connect_regular_tiled_circle_nodes(prefix, texcoord, graph, ctx.lowered_nodes);
      }
      return connect_regular_tiled_cloverleaf_nodes(prefix, texcoord, graph, ctx.lowered_nodes);
    };
    ShaderNode *staggered_separate = ctx.require_lowered(node.name + ".staggered.separate", node);
    ShaderNode *staggered_row = ctx.require_lowered(node.name + ".staggered.row", node);
    ShaderNode *staggered_gate = ctx.require_lowered(node.name + ".staggered.gate", node);
    ShaderNode *delta_x = ctx.require_lowered(node.name + ".staggered.delta_x", node);
    ShaderNode *shift_x = ctx.require_lowered(node.name + ".staggered.shift_x", node);
    ShaderNode *mod_x = ctx.require_lowered(node.name + ".staggered.mod_x", node);
    ShaderNode *mod_y = ctx.require_lowered(node.name + ".staggered.mod_y", node);
    ShaderNode *coord_adj1 = ctx.require_lowered(node.name + ".staggered.coord_adj1", node);
    ShaderNode *coord_adj2 = ctx.require_lowered(node.name + ".staggered.coord_adj2", node);
    ShaderNode *coord_adj3 = ctx.require_lowered(node.name + ".staggered.coord_adj3", node);
    ShaderNode *coord1 = ctx.require_lowered(node.name + ".staggered.coord1", node);
    ShaderNode *coord2 = ctx.require_lowered(node.name + ".staggered.coord2", node);
    ShaderNode *coord3 = ctx.require_lowered(node.name + ".staggered.coord3", node);
    if (!staggered_separate || !staggered_row || !staggered_gate || !delta_x || !shift_x ||
        !mod_x || !mod_y || !coord_adj1 || !coord_adj2 || !coord_adj3 || !coord1 || !coord2 ||
        !coord3)
    {
      return false;
    }
    graph->connect(offset->output("Vector"), staggered_separate->input("Vector"));
    graph->connect(staggered_separate->output("Y"), staggered_row->input("Value1"));
    graph->connect(staggered_row->output("Value"), staggered_gate->input("Value1"));
    graph->connect(staggered_gate->output("Value"), delta_x->input("Value1"));
    graph->connect(staggered_separate->output("X"), shift_x->input("Value1"));
    graph->connect(delta_x->output("Value"), shift_x->input("Value2"));
    graph->connect(shift_x->output("Value"), mod_x->input("Value1"));
    graph->connect(staggered_separate->output("Y"), mod_y->input("Value1"));
    graph->connect(mod_x->output("Value"), coord_adj1->input("Value2"));
    graph->connect(mod_x->output("Value"), coord_adj2->input("Value1"));
    graph->connect(mod_y->output("Value"), coord_adj3->input("Value2"));
    graph->connect(mod_x->output("Value"), coord1->input("X"));
    graph->connect(mod_y->output("Value"), coord1->input("Y"));
    graph->connect(coord_adj1->output("Value"), coord2->input("X"));
    graph->connect(mod_y->output("Value"), coord2->input("Y"));
    graph->connect(coord_adj2->output("Value"), coord3->input("X"));
    graph->connect(coord_adj3->output("Value"), coord3->input("Y"));
    if (!connect_shape(shape_prefix + "1", coord1->output("Vector")) ||
        !connect_shape(shape_prefix + "2", coord2->output("Vector")) ||
        !connect_shape(shape_prefix + "3", coord3->output("Vector")))
    {
      return fail_missing();
    }
    ShaderNode *max1 = ctx.require_lowered(node.name + ".staggered.max1", node);
    ShaderNode *maximum = ctx.require_lowered(node.name + ".staggered.max", node);
    ShaderNode *shape1 = ctx.require_lowered(shape_prefix + "1", node);
    ShaderNode *shape2 = ctx.require_lowered(shape_prefix + "2", node);
    ShaderNode *shape3 = ctx.require_lowered(shape_prefix + "3", node);
    if (!max1 || !maximum || !shape1 || !shape2 || !shape3) {
      return false;
    }
    graph->connect(shape1->output("Value"), max1->input("Value1"));
    graph->connect(shape2->output("Value"), max1->input("Value2"));
    graph->connect(max1->output("Value"), maximum->input("Value1"));
    graph->connect(shape3->output("Value"), maximum->input("Value2"));
    staggered_pattern = maximum->output("Value");
    if (staggered_link == node.links.end()) {
      for (const char *channel : {"Red", "Green", "Blue"}) {
        graph->connect(staggered_pattern, color->input(channel));
      }
      return true;
    }
  }
  ShaderOutput *pattern = nullptr;
  if (hexagons) {
    if (!connect_regular_tiled_hexagon_nodes(
            node.name + ".hexagon_regular", recenter->output("Vector"), graph,
            ctx.lowered_nodes))
    {
      return fail_missing();
    }
    ShaderNode *regular = ctx.require_lowered(node.name + ".hexagon_regular", node);
    if (!regular) {
      return false;
    }
    pattern = regular->output("Value");
  }
  else {
    graph->connect(recenter->output("Vector"), dist_square->input("Vector1"));
    graph->connect(recenter->output("Vector"), dist_square->input("Vector2"));
    graph->connect(dist_square->output("Value"), condition->input("Value1"));
    graph->connect(radius_square->output("Value"), condition->input("Value2"));
    graph->connect(condition->output("Value"), mask->input("Value2"));
    pattern = mask->output("Value");
  }
  if (staggered_link != node.links.end()) {
    ShaderNode *select = ctx.require_lowered(node.name + ".staggered.select", node);
    if (!select) {
      return false;
    }
    graph->connect(pattern, select->input("A"));
    graph->connect(staggered_pattern, select->input("B"));
    graph->connect(ctx.resolve_output(staggered_link->second), select->input("Factor"));
    pattern = select->output("Result");
  }
  for (const char *channel : {"Red", "Green", "Blue"}) {
    graph->connect(pattern, color->input(channel));
  }
  return true;
}

/* Replaces this trio's lowered_output() resolution: a Color3 link reads the
 * broadcast CombineColorNode's "Color" through the chain's generic Color3
 * tail; other link types were unreachable past validate() and keep the
 * chain's trailing nullptr. */
ShaderOutput *resolve_tiled_shape_output(const Link &link,
                                         const Node & /*source*/,
                                         const ResolveContext &ctx)
{
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered == nullptr) {
    return nullptr;
  }
  switch (link.type) {
    case Type::Float:
      return (*lowered)->output("Value");
    case Type::Color3:
      return (*lowered)->output("Color");
    case Type::Vector2:
      return (*lowered)->output("Vector");
    default:
      return nullptr;
  }
}

}  // namespace

void register_shapes2d_tiled_nodedefs(NodeDefRegistry &registry)
{
  const NodeDefHandlers handlers{validate_tiled_shape,
                                 lower_create_tiled_shape,
                                 lower_connect_tiled_shape,
                                 resolve_tiled_shape_output};
  for (const char *id :
       {tiledcircles_color3_id, tiledcloverleafs_color3_id, tiledhexagons_color3_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
