/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_defs.mtlx procedural2d 2D shapes (see lower_shapes2d.cpp /
 * lower_shapes2d_tiled.cpp for the family's lowering): the checkerboard,
 * grid, crosshatch and tiled Color3 masks, the circle/cloverleaf/hexagon/line
 * scalar masks, and the splitlr/splittb selections in every value type. */
constexpr const char *checkerboard_color3_id = "ND_checkerboard_color3";
constexpr const char *grid_color3_id = "ND_grid_color3";
constexpr const char *crosshatch_color3_id = "ND_crosshatch_color3";
constexpr const char *tiledcircles_color3_id = "ND_tiledcircles_color3";
constexpr const char *tiledcloverleafs_color3_id = "ND_tiledcloverleafs_color3";
constexpr const char *tiledhexagons_color3_id = "ND_tiledhexagons_color3";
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
/* Shared ids the tiled readers synthesize against (the same file-scope
 * spellings as the main reader). */
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_color4_id = "ND_constant_color4";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";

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

bool split_is_top_to_bottom(const string &nodedef)
{
  return nodedef == splittb_float_id || nodedef == splittb_color3_id ||
         nodedef == splittb_color4_id || nodedef == splittb_vector2_id ||
         nodedef == splittb_vector3_id || nodedef == splittb_vector4_id;
}

/* The bodies below are each typed read_*_output() chain's 2D-shapes branch:
 * chain-local services became the core_* forwarders, the chain's shader-local
 * maps/sets became the ReadContext members the dispatch hook wires, and
 * `return finish(x)` became `return x` (the hook applies the chain's
 * finish()). The split bodies are the split specializations of the branches
 * the ramps family left behind. */

/* Color3 chain branch for ND_checkerboard_color3. */
bool read_checkerboard_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node checker;
  checker.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  checker.nodedef = checkerboard_color3_id;
  for (const char *input_name : {"color1", "color2"}) {
    if (!core_read_color3_operand(source,
                                  nodedef,
                                  input_name,
                                  graph,
                                  &checker,
                                  ctx.active_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  error_message))
    {
      return false;
    }
  }
  /* uvtiling/uvoffset: finite literal XOR connected vector2 (graph-side
   * procedural2d tiling operand contract). */
  std::unordered_set<string> active_vector2_shaders;
  for (const char *input_name : {"uvtiling", "uvoffset"}) {
    if (!core_read_vector2_operand(source,
                                   nodedef,
                                   input_name,
                                   graph,
                                   &checker,
                                   &active_vector2_shaders,
                                   ctx.depth + 1,
                                   error_message))
    {
      return false;
    }
  }
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &checker,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  checker.outputs["out"] = Type::Color3;
  *result = {checker.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(checker));
  return true;
}

/* Color3 chain branch for ND_grid_color3 / ND_crosshatch_color3. */
bool read_grid_crosshatch_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  if (!core_shader_has_exact_signature(
          source,
          {"texcoord", "uvtiling", "uvoffset", "thickness", "staggered"},
          {"out"},
          error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Color3f)
  {
    return false;
  }
  Node grid;
  grid.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  grid.nodedef = nodedef;
  {
    /* uvtiling/uvoffset: finite literal XOR connected vector2. */
    std::unordered_set<string> active_tiling_shaders;
    for (const char *input_name : {"uvtiling", "uvoffset"}) {
      if (!core_read_vector2_operand(source,
                                     nodedef,
                                     input_name,
                                     graph,
                                     &grid,
                                     &active_tiling_shaders,
                                     ctx.depth + 1,
                                     error_message))
      {
        return false;
      }
    }
  }
  {
    /* thickness: finite literal XOR connected float. */
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    std::unordered_map<string, string> emitted_thickness_color4_shaders;
    if (!core_read_float_operand(source,
                                 nodedef,
                                 "thickness",
                                 graph,
                                 &grid,
                                 &active_float_shaders,
                                 &emitted_float_shaders,
                                 &emitted_thickness_color4_shaders,
                                 ctx.depth + 1,
                                 error_message))
    {
      return false;
    }
  }
  /* staggered: literal boolean XOR connected Boolean. A link gates the
   * alternate-row shift by its exact 0/1 value. */
  const pxr::UsdShadeInput staggered = source.GetInput(pxr::TfToken("staggered"));
  if (staggered && staggered.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
      staggered.HasConnectedSource())
  {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    Link link;
    if (!core_read_boolean_output(staggered,
                                  graph,
                                  &link,
                                  &active_boolean_shaders,
                                  &emitted_boolean_shaders,
                                  ctx.depth + 1,
                                  error_message))
    {
      return false;
    }
    grid.links["staggered"] = link;
  }
  else {
    bool staggered_value = false;
    if (!staggered || staggered.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
        !staggered.Get(&staggered_value))
    {
      core_set_error(error_message, nodedef + " requires literal boolean input 'staggered'");
      return false;
    }
    grid.int_inputs["staggered"] = staggered_value ? 1 : 0;
  }
  std::unordered_set<string> active_vector2_shaders;
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &grid,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  grid.outputs["out"] = Type::Color3;
  *result = {grid.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(grid));
  return true;
}

/* Color3 chain branch for the tiled circles/cloverleafs/hexagons trio. */
bool read_tiled_shape_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  if (!core_shader_has_exact_signature(
          source,
          {"texcoord", "uvtiling", "uvoffset", "size", "staggered"},
          {"out"},
          error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Color3f)
  {
    return false;
  }
  Node tiled;
  tiled.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  tiled.nodedef = nodedef;
  /* tiledcircles/tiledhexagons take connected uvtiling, uvoffset, size and
   * staggered (measured against the full-controls reference hosts). */
  const bool connected_controls = nodedef == tiledcircles_color3_id ||
                                  nodedef == tiledhexagons_color3_id;
  const auto single_link = [](const pxr::UsdShadeInput &control) {
    return core_composed_connection_count(control.GetAttr()) == 1 &&
           control.HasConnectedSource() && control.GetAttr().GetNumTimeSamples() == 0;
  };
  for (const char *input_name : {"uvtiling", "uvoffset"}) {
    const pxr::UsdShadeInput control = source.GetInput(pxr::TfToken(input_name));
    if (connected_controls && control &&
        core_composed_connection_count(control.GetAttr()) != 0)
    {
      std::unordered_set<string> active_controls;
      if (!single_link(control) || !core_read_vector2_operand(source,
                                                              nodedef,
                                                              input_name,
                                                              graph,
                                                              &tiled,
                                                              &active_controls,
                                                              ctx.depth + 1,
                                                              error_message))
      {
        core_set_error(error_message,
                       nodedef + " requires a single connected vector2 '" + input_name + "'");
        return false;
      }
    }
    else if (!core_read_literal_vector2_input(
                 source, nodedef, input_name, &tiled, error_message))
    {
      return false;
    }
  }
  const pxr::UsdShadeInput size = source.GetInput(pxr::TfToken("size"));
  bool size_linked = false;
  if (connected_controls && size && size.GetTypeName() == pxr::SdfValueTypeNames->Float &&
      single_link(size))
  {
    pxr::UsdShadeShader producer;
    pxr::TfToken producer_id;
    string ignored;
    size_linked = !(core_connected_shader(size, nullptr, &producer, &ignored) &&
                    producer.GetShaderId(&producer_id) &&
                    producer_id.GetString() == constant_float_id);
  }
  if (size_linked) {
    std::unordered_set<string> active_float_controls;
    std::unordered_map<string, string> emitted_float_controls;
    std::unordered_map<string, string> emitted_size_color4_shaders;
    Link link;
    /* The chain's 7-argument read_float_output wrapper expanded to a fresh
     * color4 memo; reproduce that expansion. */
    if (!core_read_float_output(size,
                                graph,
                                &link,
                                &active_float_controls,
                                &emitted_float_controls,
                                &emitted_size_color4_shaders,
                                ctx.depth + 1,
                                error_message))
    {
      return false;
    }
    tiled.links["size"] = link;
  }
  /* 'size' connected to a static literal ND_constant_float is that literal
   * (its output is exactly its value). */
  pxr::UsdAttribute size_attribute = size ? size.GetAttr() : pxr::UsdAttribute();
  if (size && size.GetTypeName() == pxr::SdfValueTypeNames->Float &&
      core_composed_connection_count(size.GetAttr()) == 1 && size.HasConnectedSource())
  {
    pxr::UsdShadeShader constant;
    string constant_error;
    const pxr::UsdShadeInput constant_value =
        core_connected_shader(size, constant_float_id, &constant, &constant_error) ?
            constant.GetInput(pxr::TfToken("value")) :
            pxr::UsdShadeInput();
    size_attribute = constant_value && constant.GetInputs().size() == 1 &&
                             constant_value.GetTypeName() == pxr::SdfValueTypeNames->Float &&
                             !constant_value.HasConnectedSource() ?
                         constant_value.GetAttr() :
                         pxr::UsdAttribute();
  }
  else if (size && core_composed_connection_count(size.GetAttr()) != 0) {
    size_attribute = pxr::UsdAttribute();
  }
  if (!size_linked &&
      (!size || size.GetTypeName() != pxr::SdfValueTypeNames->Float || !size_attribute ||
       size_attribute.GetNumTimeSamples() != 0 || !size_attribute.Get(&tiled.inputs["size"]) ||
       !std::isfinite(tiled.inputs["size"]) || tiled.inputs["size"] < 0.0f))
  {
    core_set_error(error_message,
                   nodedef + " requires literal finite non-negative float input 'size'");
    return false;
  }
  const pxr::UsdShadeInput staggered = source.GetInput(pxr::TfToken("staggered"));
  bool staggered_value = false;
  if (connected_controls && staggered &&
      staggered.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
      core_composed_connection_count(staggered.GetAttr()) != 0)
  {
    Link link;
    std::unordered_set<string> active_boolean_controls;
    std::unordered_map<string, string> emitted_boolean_controls;
    if (!single_link(staggered) || !core_read_boolean_output(staggered,
                                                             graph,
                                                             &link,
                                                             &active_boolean_controls,
                                                             &emitted_boolean_controls,
                                                             ctx.depth + 1,
                                                             error_message))
    {
      core_set_error(error_message, nodedef + " requires a single connected boolean 'staggered'");
      return false;
    }
    tiled.links["staggered"] = link;
  }
  else if (!staggered || staggered.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
           staggered.HasConnectedSource() || !staggered.Get(&staggered_value))
  {
    core_set_error(error_message, nodedef + " requires literal or connected boolean 'staggered'");
    return false;
  }
  else {
    tiled.int_inputs["staggered"] = staggered_value ? 1 : 0;
  }
  std::unordered_set<string> active_vector2_shaders;
  const pxr::UsdShadeInput texcoord_input = source.GetInput(pxr::TfToken("texcoord"));
  if (texcoord_input && texcoord_input.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
      !texcoord_input.GetAttr().HasAuthoredValueOpinion() &&
      core_composed_connection_count(texcoord_input.GetAttr()) == 0 &&
      texcoord_input.GetAttr().GetNumTimeSamples() == 0)
  {
    /* A declared but unvalued texcoord is the NodeDef's
     * defaultgeomprop="UV0", as for the glTF texture readers. */
    Node coordinate;
    coordinate.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".uv0", shader_path + ".uv0");
    coordinate.nodedef = geompropvalue_vector2_id;
    coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    coordinate.outputs["out"] = Type::Vector2;
    tiled.links["texcoord"] = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
  }
  else if (!core_read_vector2_operand(source,
                                      nodedef,
                                      "texcoord",
                                      graph,
                                      &tiled,
                                      &active_vector2_shaders,
                                      ctx.depth + 1,
                                      error_message))
  {
    return false;
  }
  tiled.outputs["out"] = Type::Color3;
  *result = {tiled.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(tiled));
  return true;
}

/* Float chain branch for the circle/cloverleaf/hexagon/line scalar masks.
 * The chain's recorded else-if section finished every branch through a
 * shared tail that set the output, memoized the node under the chain's
 * emitted key, and pushed it; reproduced through the ReadContext's float
 * section members. */
bool read_scalar_shape_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const bool line = nodedef == line_float_id;
  if (!core_shader_has_exact_signature(
          source,
          line ? std::initializer_list<const char *>(
                     {"center", "point1", "point2", "radius", "texcoord"}) :
                 std::initializer_list<const char *>({"center", "radius", "texcoord"}),
          {"out"},
          error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float ||
      !([&]() {
        /* hexagon center/radius take the same literal-or-connected contract
         * as the other shapes. */
        std::unordered_set<string> active_vector2_controls;
        return core_read_vector2_operand(source,
                                         nodedef,
                                         "center",
                                         graph,
                                         &node,
                                         &active_vector2_controls,
                                         ctx.depth + 1,
                                         error_message);
      })())
  {
    core_set_error(error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  if (line) {
    for (const char *name : {"point1", "point2"}) {
      std::unordered_set<string> active_vector2_controls;
      if (!core_read_vector2_operand(source,
                                     nodedef,
                                     name,
                                     graph,
                                     &node,
                                     &active_vector2_controls,
                                     ctx.depth + 1,
                                     error_message))
      {
        return false;
      }
    }
    const auto point1 = node.vector2_inputs.find("point1");
    const auto point2 = node.vector2_inputs.find("point2");
    if (point1 != node.vector2_inputs.end() && point2 != node.vector2_inputs.end() &&
        point1->second.x == point2->second.x && point1->second.y == point2->second.y)
    {
      core_set_error(error_message, "ND_line_float requires distinct point1 and point2 inputs");
      return false;
    }
  }
  /* The chain passed its own memo maps into the radius operand read; the
   * float section's maps arrive through ctx (name-checked:
   * ctx.float_emitted_shaders is the chain's float memo, wired by the float
   * hook; ctx.emitted_color4_shaders its color4 memo). */
  if (!core_read_float_operand(source,
                               nodedef,
                               "radius",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               error_message))
  {
    return false;
  }
  /* texcoord is legal as a vector2 LITERAL as well as a connection
   * (MaterialX gives it defaultgeomprop="UV0"). */
  std::unordered_set<string> active_vector2_shaders;
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &node,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  if (ctx.float_emitted_shaders && ctx.float_emitted_key) {
    ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  }
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Vector4 chain branch for the vector4 splits. */
bool read_vector4_split_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = split_is_top_to_bottom(nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  Node ramp;
  ramp.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  ramp.nodedef = nodedef;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float4 ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, nodedef + " requires exactly one Float4 output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &ramp_input : source.GetInputs()) {
    const string name = ramp_input.GetBaseName().GetString();
    if (name != first_name && name != second_name && name != "texcoord" && name != "center") {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  const pxr::UsdShadeInput center = source.GetInput(pxr::TfToken("center"));
  if (center) {
    if (center.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, nodedef + " requires float input 'center'");
      return false;
    }
    if (center.HasConnectedSource()) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      Link center_link;
      /* The chain passed its own vector4 memo as the float read's color4
       * memo slot; reproduce exactly (name-checked: ctx.emitted_shaders is
       * the vector4 chain's memo at this hook). */
      if (!core_read_float_output(center,
                                  graph,
                                  &center_link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.emitted_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      ramp.links["center"] = center_link;
    }
    else {
      float center_value = 0.0f;
      if (!center.Get(&center_value) || !std::isfinite(center_value)) {
        core_set_error(error_message, nodedef + " requires literal finite float input 'center'");
        return false;
      }
      ramp.inputs["center"] = center_value;
    }
  }
  else {
    ramp.inputs["center"] = 0.5f;
  }
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec4f value(0.0f, 0.0f, 0.0f, 0.0f);
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
        core_set_error(error_message,
                       nodedef + " requires literal finite vector4 input '" + input_name + "'");
        return false;
      }
      if (core_composed_connection_count(value_input.GetAttr()) != 0) {
        Link link;
        if (!core_read_vector4_output(value_input,
                                      graph,
                                      &link,
                                      ctx.active_shaders,
                                      ctx.emitted_shaders,
                                      ctx.depth + 1,
                                      error_message))
        {
          return false;
        }
        ramp.links[input_name] = link;
        continue;
      }
      if (value_input.HasConnectedSource() || !value_input.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(error_message,
                       nodedef + " requires literal finite vector4 input '" + input_name + "'");
        return false;
      }
    }
    ramp.vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
  }
  std::unordered_set<string> active_vector2_shaders;
  /* texcoord is legal as a vector2 LITERAL as well as a connection
   * (MaterialX gives it defaultgeomprop="UV0"). */
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &ramp,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  ramp.outputs["out"] = Type::Vector4;
  *result = {ramp.name, "out", Type::Vector4};
  if (ctx.emitted_shaders) {
    ctx.emitted_shaders->emplace(shader_path, ramp.name);
  }
  graph->nodes.push_back(std::move(ramp));
  return true;
}

/* Color4 chain branch for the color4 splits. */
bool read_color4_split_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = split_is_top_to_bottom(nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  Node ramp;
  ramp.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  ramp.nodedef = nodedef;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, nodedef + " requires exactly one color4 output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != first_name && name != second_name && name != "texcoord" && name != "center") {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  const pxr::UsdShadeInput center = source.GetInput(pxr::TfToken("center"));
  if (center) {
    if (center.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, nodedef + " requires float input 'center'");
      return false;
    }
    if (center.HasConnectedSource()) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      Link center_link;
      /* Name-checked: ctx.emitted_shaders is the color4 chain's memo here,
       * passed as the float read's color4 memo exactly as the chain did. */
      if (!core_read_float_output(center,
                                  graph,
                                  &center_link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.emitted_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      ramp.links["center"] = center_link;
    }
    else {
      float center_value = 0.0f;
      if (!center.Get(&center_value) || !std::isfinite(center_value)) {
        core_set_error(error_message, nodedef + " requires literal finite float input 'center'");
        return false;
      }
      ramp.inputs["center"] = center_value;
    }
  }
  else {
    ramp.inputs["center"] = 0.5f;
  }
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput color_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec4f color(0.0f, 0.0f, 0.0f, 0.0f);
    if (color_input) {
      if (color_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
        core_set_error(error_message, nodedef + " requires color4 input '" + input_name + "'");
        return false;
      }
      if (color_input.HasConnectedSource()) {
        pxr::UsdShadeShader connected;
        if (!core_connected_shader(color_input, nullptr, &connected, error_message)) {
          if (error_message) {
            *error_message = nodedef + " requires connectable color4 input '" + input_name +
                             "': " + *error_message;
          }
          return false;
        }
        pxr::TfToken connected_id;
        connected.GetShaderId(&connected_id);
        if (connected_id == pxr::TfToken(constant_color4_id)) {
          if (!core_read_constant_color4_output(connected, &color, error_message)) {
            return false;
          }
          Node constant;
          constant.name = core_unique_node_name(*graph,
                                                connected.GetPrim().GetName().GetString(),
                                                connected.GetPath().GetString());
          constant.nodedef = constant_color4_id;
          constant.float4_inputs["value"] = make_float4(color[0], color[1], color[2], color[3]);
          constant.outputs["out"] = Type::Color4;
          ramp.links[input_name] = {constant.name, "out", Type::Color4};
          if (ctx.emitted_shaders) {
            ctx.emitted_shaders->emplace(connected.GetPath().GetString(), constant.name);
          }
          graph->nodes.push_back(std::move(constant));
          continue;
        }
        Link color_link;
        if (!core_read_color4_output(color_input,
                                     graph,
                                     &color_link,
                                     ctx.active_shaders,
                                     ctx.emitted_shaders,
                                     ctx.depth + 1,
                                     error_message))
        {
          if (error_message) {
            *error_message = nodedef + " requires connectable color4 input '" + input_name +
                             "': " + *error_message;
          }
          return false;
        }
        ramp.links[input_name] = color_link;
        continue;
      }
      if (!color_input.Get(&color) || !core_color4_is_finite(color)) {
        core_set_error(error_message,
                       nodedef + " requires literal finite color4 input '" + input_name + "'");
        return false;
      }
    }
    ramp.float4_inputs[input_name] = make_float4(color[0], color[1], color[2], color[3]);
  }
  std::unordered_set<string> active_vector2_shaders;
  /* texcoord is legal as a vector2 LITERAL as well as a connection
   * (MaterialX gives it defaultgeomprop="UV0"). */
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &ramp,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  ramp.outputs["out"] = Type::Color4;
  *result = {ramp.name, "out", Type::Color4};
  if (ctx.emitted_shaders) {
    ctx.emitted_shaders->emplace(shader_path, ramp.name);
  }
  graph->nodes.push_back(std::move(ramp));
  return true;
}

/* Color3 chain branch for the color3 splits. */
bool read_color3_split_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = split_is_top_to_bottom(nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  Node ramp;
  ramp.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  ramp.nodedef = nodedef;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, nodedef + " requires exactly one color3 output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != first_name && name != second_name && name != "center" && name != "texcoord") {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  const pxr::UsdShadeInput center = source.GetInput(pxr::TfToken("center"));
  if (center) {
    if (center.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, nodedef + " requires float input 'center'");
      return false;
    }
    if (center.HasConnectedSource()) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      Link center_link;
      /* Name-checked: the color3 chain passed its color4 memo as the float
       * read's float memo slot; ctx.emitted_color4_shaders carries it. */
      std::unordered_map<string, string> local_emitted_color4_shaders;
      if (!core_read_float_output(center,
                                  graph,
                                  &center_link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      ramp.links["center"] = center_link;
    }
    else {
      float center_value = 0.0f;
      if (!center.Get(&center_value) || !std::isfinite(center_value)) {
        core_set_error(error_message, nodedef + " requires literal finite float input 'center'");
        return false;
      }
      ramp.inputs["center"] = center_value;
    }
  }
  else {
    ramp.inputs["center"] = 0.5f;
  }
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput color_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec3f color(0.0f, 0.0f, 0.0f);
    if (color_input) {
      if (color_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
        core_set_error(error_message, nodedef + " requires color3 input '" + input_name + "'");
        return false;
      }
      if (color_input.HasConnectedSource()) {
        Link color_link;
        if (!core_read_color_output(color_input,
                                    graph,
                                    &color_link,
                                    ctx.active_shaders,
                                    ctx.emitted_color4_shaders,
                                    ctx.depth + 1,
                                    error_message))
        {
          return false;
        }
        ramp.links[input_name] = color_link;
        continue;
      }
      if (!color_input.Get(&color) || !std::isfinite(color[0]) || !std::isfinite(color[1]) ||
          !std::isfinite(color[2]))
      {
        core_set_error(error_message,
                       nodedef + " requires literal finite color3 input '" + input_name + "'");
        return false;
      }
    }
    ramp.color3_inputs[input_name] = make_float3(color[0], color[1], color[2]);
  }
  std::unordered_set<string> active_vector2_shaders;
  /* texcoord is legal as a vector2 LITERAL as well as a connection
   * (MaterialX gives it defaultgeomprop="UV0"). */
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &ramp,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  ramp.outputs["out"] = Type::Color3;
  *result = {ramp.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(ramp));
  return true;
}

/* Color3 chain branch for the scalar splits: scalar splits are legal color
 * operands there and produce a Float link from the color chain, exactly as
 * the branch they replace did. */
bool read_scalar_split_color_chain_shader(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const string &shader_path,
                                          const ReadContext &ctx,
                                          Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = split_is_top_to_bottom(nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  Node ramp;
  ramp.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  ramp.nodedef = nodedef;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, nodedef + " requires exactly one float output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != first_name && name != second_name && name != "center" && name != "texcoord") {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  const pxr::UsdShadeInput center = source.GetInput(pxr::TfToken("center"));
  if (center) {
    if (center.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, nodedef + " requires float input 'center'");
      return false;
    }
    if (core_composed_connection_count(center.GetAttr()) != 0) {
      Link center_link;
      /* The color chain's 7-argument read_float_output wrapper passed its
       * color4 memo as the float memo and a fresh color4 memo; reproduce the
       * expansion (name-checked: ctx.emitted_color4_shaders is the color
       * chain's color4 memo). */
      std::unordered_map<string, string> local_emitted_color4_shaders;
      if (!core_read_float_output(center,
                                  graph,
                                  &center_link,
                                  ctx.active_shaders,
                                  ctx.emitted_color4_shaders,
                                  &local_emitted_color4_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      ramp.links["center"] = center_link;
    }
    else {
      float center_value = 0.0f;
      if (!center.Get(&center_value) || !std::isfinite(center_value)) {
        core_set_error(error_message, nodedef + " requires literal finite float input 'center'");
        return false;
      }
      ramp.inputs["center"] = center_value;
    }
  }
  else {
    ramp.inputs["center"] = 0.5f;
  }
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    float value = 0.0f;
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(error_message, nodedef + " requires float input '" + input_name + "'");
        return false;
      }
      if (core_composed_connection_count(value_input.GetAttr()) != 0) {
        Link value_link;
        std::unordered_map<string, string> local_emitted_color4_shaders;
        if (!core_read_float_output(value_input,
                                    graph,
                                    &value_link,
                                    ctx.active_shaders,
                                    ctx.emitted_color4_shaders,
                                    &local_emitted_color4_shaders,
                                    ctx.depth + 1,
                                    error_message))
        {
          return false;
        }
        ramp.links[input_name] = value_link;
        continue;
      }
      if (!value_input.Get(&value) || !std::isfinite(value)) {
        core_set_error(error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
    }
    ramp.inputs[input_name] = value;
  }
  /* MaterialX declares texcoord with defaultgeomprop="UV0", so it is very
   * often authored as a plain vector2 literal rather than a connection. */
  std::unordered_set<string> active_vector2_shaders;
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &ramp,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  ramp.outputs["out"] = Type::Float;
  *result = {ramp.name, "out", Type::Float};
  graph->nodes.push_back(std::move(ramp));
  return true;
}

/* Vector2 chain branch for the vector2 splits. The chain prepared its node
 * (name/nodedef/"out") before dispatching; reproduce that preparation and
 * its result/push tail here. */
bool read_vector2_split_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const bool top_to_bottom = split_is_top_to_bottom(nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const pxr::UsdShadeInput center = source.GetInput(pxr::TfToken("center"));
  if (center) {
    if (center.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, nodedef + " requires float input 'center'");
      return false;
    }
    if (core_composed_connection_count(center.GetAttr()) != 0) {
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> local_emitted_color4_shaders;
      Link center_link;
      if (!core_read_float_output(center,
                                  graph,
                                  &center_link,
                                  ctx.active_shaders,
                                  &emitted_float_shaders,
                                  &local_emitted_color4_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      node.links["center"] = center_link;
    }
    else {
      float center_value = 0.0f;
      if (!center.Get(&center_value) || !std::isfinite(center_value)) {
        core_set_error(error_message, nodedef + " requires literal finite float input 'center'");
        return false;
      }
      node.inputs["center"] = center_value;
    }
  }
  else {
    node.inputs["center"] = 0.5f;
  }
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    if (value_input && core_composed_connection_count(value_input.GetAttr()) != 0) {
      if (!core_read_vector2_operand(source,
                                     nodedef,
                                     input_name,
                                     graph,
                                     &node,
                                     ctx.active_shaders,
                                     ctx.depth + 1,
                                     error_message))
      {
        return false;
      }
      continue;
    }
    pxr::GfVec2f value(0.0f, 0.0f);
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
          !value_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]))
      {
        core_set_error(error_message,
                       nodedef + " requires literal finite vector2 input '" + input_name + "'");
        return false;
      }
    }
    node.vector2_inputs[input_name] = make_float2(value[0], value[1]);
  }
  /* texcoord is legal as a vector2 LITERAL as well as a connection
   * (MaterialX gives it defaultgeomprop="UV0"). */
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &node,
                                 ctx.active_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Float chain branch for the scalar splits (the chain's recorded else-if
 * section; the shared memoizing tail is reproduced through the ReadContext's
 * float section members). */
bool read_scalar_split_float_chain_shader(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const string &shader_path,
                                          const ReadContext &ctx,
                                          Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  /* Splits (which share the ramps' lr/tb axis and valuel/valuer or
   * valuet/valueb inputs, plus a 'center' threshold) produce a float, so they
   * must be recognized on the same recursive path as other scalar producers
   * (rather than only at a top-level input). */
  const bool top_to_bottom = split_is_top_to_bottom(nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, nodedef + " requires exactly one float output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &split_input : source.GetInputs()) {
    const string split_input_name = split_input.GetBaseName().GetString();
    if (split_input_name != first_name && split_input_name != second_name &&
        split_input_name != "center" && split_input_name != "texcoord")
    {
      core_set_error(error_message, nodedef + " has unsupported input '" + split_input_name + "'");
      return false;
    }
  }
  const pxr::UsdShadeInput center = source.GetInput(pxr::TfToken("center"));
  if (center) {
    if (center.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, nodedef + " requires float input 'center'");
      return false;
    }
    if (core_composed_connection_count(center.GetAttr()) != 0) {
      Link center_link;
      /* Name-checked: ctx.float_emitted_shaders is the float chain's memo
       * and ctx.emitted_color4_shaders its color4 memo, exactly the maps the
       * chain's recursion passed. */
      if (!core_read_float_output(center,
                                  graph,
                                  &center_link,
                                  ctx.active_shaders,
                                  ctx.float_emitted_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      node.links["center"] = center_link;
    }
    else {
      float center_value = 0.0f;
      if (!center.Get(&center_value) || !std::isfinite(center_value)) {
        core_set_error(error_message, nodedef + " requires literal finite float input 'center'");
        return false;
      }
      node.inputs["center"] = center_value;
    }
  }
  else {
    node.inputs["center"] = 0.5f;
  }
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    /* Scalar splits share the typed endpoint/default contract of the other
     * split reader paths. */
    float value = 0.0f;
    if (!value_input) {
      node.inputs[input_name] = value;
      continue;
    }
    if (value_input.GetTypeName() == pxr::SdfValueTypeNames->Float &&
        core_composed_connection_count(value_input.GetAttr()) != 0)
    {
      Link endpoint;
      if (!core_read_float_output(value_input,
                                  graph,
                                  &endpoint,
                                  ctx.active_shaders,
                                  ctx.float_emitted_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      node.links[input_name] = endpoint;
      continue;
    }
    if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        value_input.HasConnectedSource() || !value_input.Get(&value) || !std::isfinite(value))
    {
      core_set_error(error_message,
                     nodedef + " requires literal finite float input '" + input_name + "'");
      return false;
    }
    node.inputs[input_name] = value;
  }
  /* Literal OR connection -- MaterialX gives texcoord defaultgeomprop="UV0",
   * so a plain vector2 literal is the common authoring form. */
  std::unordered_set<string> active_vector2_shaders;
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &node,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  if (ctx.float_emitted_shaders && ctx.float_emitted_key) {
    ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  }
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Vector3 chain branch for the vector3 splits. */
bool read_vector3_split_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const bool top_to_bottom = split_is_top_to_bottom(nodedef);
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  const pxr::UsdShadeInput center = source.GetInput(pxr::TfToken("center"));
  if (center) {
    if (center.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, nodedef + " requires float input 'center'");
      return false;
    }
    if (core_composed_connection_count(center.GetAttr()) != 0) {
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> local_emitted_color4_shaders;
      Link center_link;
      if (!core_read_float_output(center,
                                  graph,
                                  &center_link,
                                  ctx.active_shaders,
                                  &emitted_float_shaders,
                                  &local_emitted_color4_shaders,
                                  ctx.depth + 1,
                                  error_message))
      {
        return false;
      }
      node.links["center"] = center_link;
    }
    else {
      float center_value = 0.0f;
      if (!center.Get(&center_value) || !std::isfinite(center_value)) {
        core_set_error(error_message, nodedef + " requires literal finite float input 'center'");
        return false;
      }
      node.inputs["center"] = center_value;
    }
  }
  else {
    node.inputs["center"] = 0.5f;
  }
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    if (value_input && core_composed_connection_count(value_input.GetAttr()) != 0) {
      if (!core_read_vector3_operand(source,
                                     nodedef,
                                     input_name,
                                     graph,
                                     &node,
                                     ctx.active_shaders,
                                     ctx.depth + 1,
                                     error_message))
      {
        return false;
      }
      continue;
    }
    pxr::GfVec3f value(0.0f, 0.0f, 0.0f);
    if (value_input) {
      if (!core_is_usd_vector3_type(value_input.GetTypeName()) || !value_input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(error_message,
                       nodedef + " requires literal finite vector3 input '" + input_name + "'");
        return false;
      }
    }
    node.vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  }
  std::unordered_set<string> active_vector2_shaders;
  /* texcoord is legal as a vector2 LITERAL as well as a connection
   * (MaterialX gives it defaultgeomprop="UV0"). */
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &node,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The registry entry: each typed chain's 2D-shapes branches, dispatched by
 * the calling chain's output type. A family id reaching a chain that had no
 * branch for it fell through to that chain's unsupported-node tail; the
 * per-type else arms reproduce those tails verbatim. */
bool read_shapes2d(const pxr::UsdShadeShader &source,
                   const string &nodedef,
                   const string &shader_path,
                   const Type output_type,
                   const ReadContext &ctx,
                   Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (is_vector4_split(nodedef)) {
        return read_vector4_split_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (is_color4_split(nodedef)) {
        return read_color4_split_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == checkerboard_color3_id) {
        return read_checkerboard_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == grid_color3_id || nodedef == crosshatch_color3_id) {
        return read_grid_crosshatch_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == tiledcircles_color3_id || nodedef == tiledcloverleafs_color3_id ||
          nodedef == tiledhexagons_color3_id)
      {
        return read_tiled_shape_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color3_split(nodedef)) {
        return read_color3_split_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_scalar_split(nodedef)) {
        return read_scalar_split_color_chain_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (is_vector2_split(nodedef)) {
        return read_vector2_split_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (is_procedural2d_scalar_shape(nodedef)) {
        return read_scalar_shape_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_scalar_split(nodedef)) {
        return read_scalar_split_float_chain_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (is_vector3_split(nodedef)) {
        return read_vector3_split_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Boolean:
      core_set_error(ctx.error_message,
                     "MaterialX Boolean node '" + nodedef +
                         "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                         "integer-to-boolean convert are "
                         "implemented)");
      return false;
    case Type::Integer:
      core_set_error(ctx.error_message,
                     "MaterialX Integer node '" + nodedef +
                         "' is not a supported native Integer lowerer (ND_constant_integer, "
                         "literal "
                         "integer math, and bool/int converts are "
                         "implemented)");
      return false;
    case Type::Matrix33:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix33 node '" + nodedef +
                         "' is not a supported native Matrix33 lowerer (only "
                         "ND_constant_matrix33, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    case Type::Matrix44:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix44 node '" + nodedef +
                         "' is not a supported native Matrix44 lowerer (only "
                         "ND_constant_matrix44, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    default:
      /* Only the ten typed chains dispatch through the reader registry;
       * any other output type is unreachable. */
      return false;
  }
}

}  // namespace

void register_shapes2d_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_shapes2d};
  for (const char *id : {checkerboard_color3_id,
                         grid_color3_id,
                         crosshatch_color3_id,
                         tiledcircles_color3_id,
                         tiledcloverleafs_color3_id,
                         tiledhexagons_color3_id,
                         circle_float_id,
                         cloverleaf_float_id,
                         hexagon_float_id,
                         line_float_id,
                         splitlr_float_id,
                         splittb_float_id,
                         splitlr_color3_id,
                         splittb_color3_id,
                         splitlr_color4_id,
                         splittb_color4_id,
                         splitlr_vector2_id,
                         splittb_vector2_id,
                         splitlr_vector3_id,
                         splittb_vector3_id,
                         splitlr_vector4_id,
                         splittb_vector4_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
