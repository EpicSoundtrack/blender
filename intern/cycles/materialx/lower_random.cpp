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
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_ng.mtlx randomfloat/randomcolor: hash a float or integer
 * input (plus an integer seed) through the exact mx_cell_noise_float lattice
 * (NG_randomfloat_* is cellnoise2d of the scaled input and seed; randomcolor
 * builds three independent HSV lanes the same way), remapped into the
 * artist-provided output ranges. */
constexpr const char *randomfloat_float_id = "ND_randomfloat_float";
constexpr const char *randomfloat_integer_id = "ND_randomfloat_integer";
constexpr const char *randomcolor_float_id = "ND_randomcolor_float";
constexpr const char *randomcolor_integer_id = "ND_randomcolor_integer";

/* Family-local copy: graph.cpp's original was family-own and moved with the
 * family (no staying god code reads it). */
bool is_randomfloat(const string &nodedef)
{
  return nodedef == randomfloat_float_id || nodedef == randomfloat_integer_id;
}

/* --- Validation (verbatim from validate()'s chain branches) --- */

bool validate_randomcolor(const Node &node, const ValidateContext &ctx)
{
  const Type input_type = node.nodedef == randomcolor_float_id ? Type::Float : Type::Integer;
  const auto input = node.inputs.find("in");
  const auto input_link = node.links.find("in");
  const auto output = node.outputs.find("out");
  const auto seed = node.int_inputs.find("seed");
  /* Each range is exactly one of a finite literal or a float link (wired
   * to MapRange To Min/To Max). */
  size_t range_links = 0;
  bool valid_ranges = true;
  for (const char *name : {"huelow",
                           "huehigh",
                           "saturationlow",
                           "saturationhigh",
                           "brightnesslow",
                           "brightnesshigh"})
  {
    const auto literal = node.inputs.find(name);
    const auto link = node.links.find(name);
    if ((literal != node.inputs.end()) == (link != node.links.end())) {
      valid_ranges = false;
    }
    else if (link != node.links.end()) {
      ++range_links;
      valid_ranges = valid_ranges && ctx.valid_link(link->second, Type::Float);
    }
    else {
      valid_ranges = valid_ranges && std::isfinite(literal->second);
    }
  }
  if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
      (input != node.inputs.end() && !std::isfinite(input->second)) ||
      (input_link != node.links.end() && !ctx.valid_link(input_link->second, input_type)) ||
      output == node.outputs.end() || output->second != Type::Color3 || !valid_ranges ||
      seed == node.int_inputs.end() ||
      node.links.size() != (input_link == node.links.end() ? 0 : 1) + range_links ||
      node.inputs.size() != (input == node.inputs.end() ? 6 : 7) - range_links ||
      node.int_inputs.size() != 1 || node.outputs.size() != 1 || !node.color3_inputs.empty() ||
      !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_randomfloat(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.inputs.find("in");
  const auto input_link = node.links.find("in");
  const auto minimum = node.inputs.find("min");
  const auto maximum = node.inputs.find("max");
  const auto seed = node.int_inputs.find("seed");
  const auto output = node.outputs.find("out");
  const Type input_type = node.nodedef == randomfloat_integer_id ? Type::Integer : Type::Float;
  /* min/max: exactly one of a finite literal or a float link. */
  const auto minimum_link = node.links.find("min");
  const auto maximum_link = node.links.find("max");
  const size_t range_links = size_t(minimum_link != node.links.end()) +
                             size_t(maximum_link != node.links.end());
  const auto valid_range = [&](const auto &literal, const auto &link) {
    if ((literal != node.inputs.end()) == (link != node.links.end())) {
      return false;
    }
    return link != node.links.end() ? ctx.valid_link(link->second, Type::Float) :
                                      std::isfinite(literal->second);
  };
  if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
      (input != node.inputs.end() && !std::isfinite(input->second)) ||
      (input_link != node.links.end() && !ctx.valid_link(input_link->second, input_type)) ||
      !valid_range(minimum, minimum_link) || !valid_range(maximum, maximum_link) ||
      (minimum != node.inputs.end() && maximum != node.inputs.end() &&
       minimum->second > maximum->second) ||
      seed == node.int_inputs.end() || output == node.outputs.end() ||
      output->second != Type::Float ||
      node.inputs.size() != (input == node.inputs.end() ? 2 : 3) - range_links ||
      node.int_inputs.size() != 1 ||
      node.links.size() != (input_link == node.links.end() ? 0 : 1) + range_links ||
      node.outputs.size() != 1 || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* --- Creation (verbatim from lower_nodes()'s creation pass; the two raw
 * seed `.at()` reads are converted to the checked accessor). --- */

bool lower_create_randomcolor(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  MathNode *scale_input = graph->create_node<MathNode>();
  scale_input->name = node.name + ".input.scale";
  scale_input->set_math_type(NODE_MATH_MULTIPLY);
  if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
    scale_input->set_value1(input->second);
  }
  scale_input->set_value2(4096.0f);
  ctx.lowered_nodes.emplace(scale_input->name, scale_input);

  const int *seed = ctx.require(node.int_inputs, "seed", node, "input");
  if (seed == nullptr) {
    return false;
  }
  for (const auto &[lane, offset, low, high] :
       {std::tuple{"hue", 413.3f, "huelow", "huehigh"},
        std::tuple{"saturation", 1522.4f, "saturationlow", "saturationhigh"},
        std::tuple{"brightness", 1813.8f, "brightnesslow", "brightnesshigh"}})
  {
    MathNode *ceil_seed = graph->create_node<MathNode>();
    ceil_seed->name = node.name + "." + lane + ".seed";
    ceil_seed->set_math_type(NODE_MATH_CEIL);
    ceil_seed->set_value1(float(*seed) + offset);
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->name = node.name + "." + lane + ".cell_position";
    combine->set_z(0.0f);
    VectorMathNode *floor = graph->create_node<VectorMathNode>();
    floor->name = node.name + "." + lane + ".floor";
    floor->set_math_type(NODE_VECTOR_MATH_FLOOR);
    MaterialXCellNoiseNode *noise = graph->create_node<MaterialXCellNoiseNode>();
    noise->name = node.name + "." + lane + ".noise";
    noise->set_dimensions(2);
    MapRangeNode *range = graph->create_node<MapRangeNode>();
    range->name = node.name + "." + lane;
    range->set_range_type(NODE_MAP_RANGE_LINEAR);
    range->set_clamp(true);
    range->set_from_min(0.0f);
    range->set_from_max(1.0f);
    if (const auto value = node.inputs.find(low); value != node.inputs.end()) {
      range->set_to_min(value->second);
    }
    if (const auto value = node.inputs.find(high); value != node.inputs.end()) {
      range->set_to_max(value->second);
    }
    ctx.lowered_nodes.emplace(ceil_seed->name, ceil_seed);
    ctx.lowered_nodes.emplace(combine->name, combine);
    ctx.lowered_nodes.emplace(floor->name, floor);
    ctx.lowered_nodes.emplace(noise->name, noise);
    ctx.lowered_nodes.emplace(range->name, range);
  }

  CombineColorNode *rgb = graph->create_node<CombineColorNode>();
  rgb->set_color_type(NODE_COMBSEP_COLOR_HSV);
  ShaderNode *lowered = rgb;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_randomfloat(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  CombineXYZNode *coordinate = graph->create_node<CombineXYZNode>();
  coordinate->name = node.name + ".coordinate";
  MathNode *scale = nullptr;
  if (node.nodedef == randomfloat_float_id) {
    scale = graph->create_node<MathNode>();
    scale->name = node.name + ".scale_input";
    scale->set_math_type(NODE_MATH_MULTIPLY);
    scale->set_value2(4096.0f);
    if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
      scale->set_value1(input->second);
    }
  }
  else if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
    coordinate->set_x(input->second);
  }
  const int *seed = ctx.require(node.int_inputs, "seed", node, "input");
  if (seed == nullptr) {
    return false;
  }
  coordinate->set_y(float(*seed));
  coordinate->set_z(0.0f);
  VectorMathNode *floor = graph->create_node<VectorMathNode>();
  floor->name = node.name + ".floor";
  floor->set_math_type(NODE_VECTOR_MATH_FLOOR);
  MaterialXCellNoiseNode *noise = graph->create_node<MaterialXCellNoiseNode>();
  noise->name = node.name + ".cellnoise";
  noise->set_dimensions(2);
  /* NG_randomfloat_*: cellnoise2d = exact mx_cell_noise_float. */
  MapRangeNode *range = graph->create_node<MapRangeNode>();
  range->name = node.name;
  range->set_range_type(NODE_MAP_RANGE_LINEAR);
  range->set_clamp(true);
  range->set_from_min(0.0f);
  range->set_from_max(1.0f);
  if (const auto value = node.inputs.find("min"); value != node.inputs.end()) {
    range->set_to_min(value->second);
  }
  if (const auto value = node.inputs.find("max"); value != node.inputs.end()) {
    range->set_to_max(value->second);
  }
  ctx.lowered_nodes.emplace(coordinate->name, coordinate);
  if (scale) {
    ctx.lowered_nodes.emplace(scale->name, scale);
  }
  ctx.lowered_nodes.emplace(floor->name, floor);
  ctx.lowered_nodes.emplace(noise->name, noise);
  ctx.lowered_nodes.emplace(node.name, range);
  return true;
}

/* --- Connection (verbatim from lower_nodes()'s connection pass; the raw
 * `lowered_nodes.at()` reads are converted to the checked accessor). --- */

bool lower_connect_randomcolor(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *scale_input = ctx.require_lowered(node.name + ".input.scale", node);
  ShaderNode *rgb = ctx.require_lowered(node.name, node);
  if (scale_input == nullptr || rgb == nullptr) {
    return false;
  }
  /* Guarded: an unguarded map lookup of links["in"] throws std::out_of_range
   * mid-render as soon as validate() admits a literal for this input -- a
   * renderer abort instead of a rejected graph. lower() seeds the literal. */
  if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
    graph->connect(ctx.resolve_output(_in_link->second), scale_input->input("Value1"));
  }
  for (const auto &[lane, socket] : {std::pair{"hue", "Red"},
                                     std::pair{"saturation", "Green"},
                                     std::pair{"brightness", "Blue"}})
  {
    ShaderNode *seed = ctx.require_lowered(node.name + "." + lane + ".seed", node);
    ShaderNode *cell_position = ctx.require_lowered(node.name + "." + lane + ".cell_position",
                                                    node);
    ShaderNode *floor = ctx.require_lowered(node.name + "." + lane + ".floor", node);
    ShaderNode *noise = ctx.require_lowered(node.name + "." + lane + ".noise", node);
    ShaderNode *range = ctx.require_lowered(node.name + "." + lane, node);
    if (seed == nullptr || cell_position == nullptr || floor == nullptr || noise == nullptr ||
        range == nullptr)
    {
      return false;
    }
    graph->connect(scale_input->output("Value"), cell_position->input("X"));
    graph->connect(seed->output("Value"), cell_position->input("Y"));
    graph->connect(cell_position->output("Vector"), floor->input("Vector1"));
    graph->connect(floor->output("Vector"), noise->input("Vector"));
    graph->connect(noise->output("Value"), range->input("Value"));
    graph->connect(range->output("Result"), rgb->input(socket));
    for (const auto &[suffix, range_socket] :
         {std::pair{"low", "To Min"}, std::pair{"high", "To Max"}})
    {
      if (const auto link = node.links.find(string(lane) + suffix); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), range->input(range_socket));
      }
    }
  }
  return true;
}

bool lower_connect_randomfloat(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *coordinate = ctx.require_lowered(node.name + ".coordinate", node);
  ShaderNode *floor = ctx.require_lowered(node.name + ".floor", node);
  ShaderNode *noise = ctx.require_lowered(node.name + ".cellnoise", node);
  ShaderNode *range = ctx.require_lowered(node.name, node);
  if (coordinate == nullptr || floor == nullptr || noise == nullptr || range == nullptr) {
    return false;
  }
  if (const auto input = node.links.find("in"); input != node.links.end()) {
    ShaderOutput *source = ctx.resolve_output(input->second);
    if (node.nodedef == randomfloat_float_id) {
      ShaderNode *scale = ctx.require_lowered(node.name + ".scale_input", node);
      if (scale == nullptr) {
        return false;
      }
      graph->connect(source, scale->input("Value1"));
      graph->connect(scale->output("Value"), coordinate->input("X"));
    }
    else {
      graph->connect(source, coordinate->input("X"));
    }
  }
  else if (node.nodedef == randomfloat_float_id) {
    ShaderNode *scale = ctx.require_lowered(node.name + ".scale_input", node);
    if (scale == nullptr) {
      return false;
    }
    graph->connect(scale->output("Value"), coordinate->input("X"));
  }
  graph->connect(coordinate->output("Vector"), floor->input("Vector1"));
  graph->connect(floor->output("Vector"), noise->input("Vector"));
  graph->connect(noise->output("Value"), range->input("Value"));
  for (const auto &[name, socket] : {std::pair{"min", "To Min"}, std::pair{"max", "To Max"}}) {
    if (const auto link = node.links.find(name); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), range->input(socket));
    }
  }
  return true;
}

/* --- Output resolution (verbatim from lowered_output()'s family arms:
 * randomfloat resolved "Result" in the Float type section; randomcolor
 * resolved "Color" through the Color3 section's generic tail. Off-type
 * links fail closed: validate_link() admits a link only when its type
 * equals the producer's declared 'out' type (Float / Color3 for this
 * family), so no other link type survives validate()). --- */

ShaderOutput *resolve_random_output(const Link &link,
                                    const Node &source,
                                    const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (is_randomfloat(source.nodedef)) {
    if (link.type == Type::Float) {
      return lowered->output("Result");
    }
    return nullptr;
  }
  if (link.type == Type::Color3) {
    return lowered->output("Color");
  }
  return nullptr;
}

}  // namespace

void register_random_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_randomcolor,
                           lower_create_randomcolor,
                           lower_connect_randomcolor,
                           resolve_random_output};
  for (const char *id : {randomcolor_float_id, randomcolor_integer_id}) {
    registry.add(id, handlers);
  }
  handlers.validate = validate_randomfloat;
  handlers.lower_create = lower_create_randomfloat;
  handlers.lower_connect = lower_connect_randomfloat;
  for (const char *id : {randomfloat_float_id, randomfloat_integer_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
