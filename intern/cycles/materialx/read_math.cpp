/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include "materialx/graph.h"

#include "util/math.h"

#include <cmath>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX scalar and color3 math readers (the UsdShade mirror of
 * lower_math.cpp and lower_math_color.cpp): the float-chain scalar math,
 * smoothstep/remap/range, safepower, trianglewave and clamp branches, and
 * the color3-chain smoothstep, remap/range, fused color math and clamp
 * branches. */
constexpr const char *add_float_id = "ND_add_float";
constexpr const char *subtract_float_id = "ND_subtract_float";
constexpr const char *multiply_float_id = "ND_multiply_float";
constexpr const char *power_float_id = "ND_power_float";
constexpr const char *modulo_float_id = "ND_modulo_float";
constexpr const char *divide_float_id = "ND_divide_float";
constexpr const char *invert_float_id = "ND_invert_float";
constexpr const char *clamp_float_id = "ND_clamp_float";
constexpr const char *absval_float_id = "ND_absval_float";
constexpr const char *floor_float_id = "ND_floor_float";
constexpr const char *ceil_float_id = "ND_ceil_float";
constexpr const char *round_float_id = "ND_round_float";
constexpr const char *sqrt_float_id = "ND_sqrt_float";
constexpr const char *fract_float_id = "ND_fract_float";
constexpr const char *sign_float_id = "ND_sign_float";
constexpr const char *min_float_id = "ND_min_float";
constexpr const char *max_float_id = "ND_max_float";
constexpr const char *sin_float_id = "ND_sin_float";
constexpr const char *cos_float_id = "ND_cos_float";
constexpr const char *tan_float_id = "ND_tan_float";
constexpr const char *exp_float_id = "ND_exp_float";
constexpr const char *acos_float_id = "ND_acos_float";
constexpr const char *asin_float_id = "ND_asin_float";
constexpr const char *atan2_float_id = "ND_atan2_float";
constexpr const char *ln_float_id = "ND_ln_float";
constexpr const char *safepower_float_id = "ND_safepower_float";
constexpr const char *trianglewave_float_id = "ND_trianglewave_float";
constexpr const char *smoothstep_float_id = "ND_smoothstep_float";
constexpr const char *remap_float_id = "ND_remap_float";
constexpr const char *range_float_id = "ND_range_float";
constexpr const char *smoothstep_color3_id = "ND_smoothstep_color3";
constexpr const char *smoothstep_color3fa_id = "ND_smoothstep_color3FA";
constexpr const char *remap_color3_id = "ND_remap_color3";
constexpr const char *remap_color3fa_id = "ND_remap_color3FA";
constexpr const char *range_color3_id = "ND_range_color3";
constexpr const char *range_color3fa_id = "ND_range_color3FA";
constexpr const char *add_color3_id = "ND_add_color3";
constexpr const char *subtract_color3_id = "ND_subtract_color3";
constexpr const char *multiply_color3_id = "ND_multiply_color3";
constexpr const char *divide_color3_id = "ND_divide_color3";
constexpr const char *min_color3_id = "ND_min_color3";
constexpr const char *max_color3_id = "ND_max_color3";
constexpr const char *invert_color3_id = "ND_invert_color3";
constexpr const char *invert_color3fa_id = "ND_invert_color3FA";
constexpr const char *modulo_color3_id = "ND_modulo_color3";
constexpr const char *power_color3_id = "ND_power_color3";
constexpr const char *safepower_color3_id = "ND_safepower_color3";
constexpr const char *clamp_color3_id = "ND_clamp_color3";
constexpr const char *clamp_color3fa_id = "ND_clamp_color3FA";

/* Family-domain predicates MOVED from usdshade_reader.cpp (each had exactly
 * one caller: the branch its handler replaces). */
bool is_scalar_math(const string &nodedef)
{
  return nodedef == add_float_id || nodedef == subtract_float_id || nodedef == multiply_float_id ||
         nodedef == power_float_id || nodedef == modulo_float_id || nodedef == divide_float_id ||
         nodedef == absval_float_id || nodedef == floor_float_id || nodedef == ceil_float_id ||
         nodedef == round_float_id || nodedef == sqrt_float_id || nodedef == fract_float_id ||
         nodedef == sign_float_id || nodedef == min_float_id || nodedef == max_float_id ||
         nodedef == sin_float_id || nodedef == cos_float_id || nodedef == tan_float_id ||
         nodedef == exp_float_id || nodedef == acos_float_id || nodedef == asin_float_id ||
         nodedef == atan2_float_id || nodedef == ln_float_id;
}

bool is_color_math(const string &nodedef)
{
  return nodedef == add_color3_id || nodedef == subtract_color3_id ||
         nodedef == multiply_color3_id || nodedef == divide_color3_id ||
         nodedef == min_color3_id || nodedef == max_color3_id;
}

bool is_color_binary_component_math(const string &nodedef)
{
  return nodedef == modulo_color3_id || nodedef == power_color3_id ||
         nodedef == safepower_color3_id;
}

bool is_smoothstep_color3(const string &nodedef)
{
  return nodedef == smoothstep_color3_id || nodedef == smoothstep_color3fa_id;
}

/* Checked lookup for a key the handler itself just filled (the insert-
 * then-read replacement for the raw map lookup idiom). */
template<class Map>
const typename Map::mapped_type *find_value(const Map &map, const string &key)
{
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

/* --- Float chain branches (members of the chain's recorded else-if
 * section: each commits through the section's shared memoizing tail,
 * reproduced here through the float_emitted members). --- */

bool read_smoothstep_float_shader(const pxr::UsdShadeShader &source,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  /* Literal edge ordering can be checked here. Linked float edges remain live
   * shader inputs and are evaluated by the target within its defined domain. */
  for (const char *input_name : {"low", "high"}) {
    if (!source.GetInput(pxr::TfToken(input_name))) {
      float declared_default;
      if (!core_scalar_math_nodedef_default(nodedef, input_name, &declared_default)) {
        return false;
      }
      node.inputs[input_name] = declared_default;
    }
    else if (!core_read_float_operand(source,
                                      nodedef,
                                      input_name,
                                      graph,
                                      &node,
                                      ctx.active_shaders,
                                      ctx.float_emitted_shaders,
                                      ctx.emitted_color4_shaders,
                                      ctx.depth + 1,
                                      ctx.error_message))
    {
      return false;
    }
  }
  const float *low = find_value(node.inputs, "low");
  const float *high = find_value(node.inputs, "high");
  if (low != nullptr && high != nullptr && *low >= *high) {
    core_set_error(ctx.error_message, "ND_smoothstep_float requires low < high");
    return false;
  }
  if (!source.GetInput(pxr::TfToken("in"))) {
    node.inputs["in"] = 0.0f;
  }
  else if (!core_read_float_operand(source,
                                    nodedef,
                                    "in",
                                    graph,
                                    &node,
                                    ctx.active_shaders,
                                    ctx.float_emitted_shaders,
                                    ctx.emitted_color4_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_remap_range_float_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  /* The scalar Map Range node has the same linear formula as remap.  Its zero-width
   * input range deliberately produces zero, whereas MaterialX remap divides by zero;
   * reject provable equality. Distinct connected bounds can still coincide at
   * runtime, so this path does not establish parity at those samples. */
  for (const char *input_name : {"inlow", "inhigh", "outlow", "outhigh"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    float value;
    if (!value_input) {
      node.inputs[input_name] = string(input_name).find("high") != string::npos ? 1.0f : 0.0f;
      continue;
    }
    if (nodedef == remap_float_id && value_input.HasConnectedSource()) {
      if (!core_read_float_operand(source,
                                   nodedef,
                                   input_name,
                                   graph,
                                   &node,
                                   ctx.active_shaders,
                                   ctx.float_emitted_shaders,
                                   ctx.emitted_color4_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      continue;
    }
    if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        value_input.HasConnectedSource() || !value_input.Get(&value) || !std::isfinite(value))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite float input '" + string(input_name) +
                         "'");
      return false;
    }
    node.inputs[input_name] = value;
  }
  const float *inlow = find_value(node.inputs, "inlow");
  const float *inhigh = find_value(node.inputs, "inhigh");
  if (inlow != nullptr && inhigh != nullptr && *inlow == *inhigh) {
    core_set_error(ctx.error_message, nodedef + " requires inlow != inhigh");
    return false;
  }
  if (nodedef == range_float_id) {
    /* gamma was pinned to 1.0 because the lowering was a single Cycles
     * MapRange node, which has no gamma stage. MaterialX defines it (see
     * NG_range_float in stdlib_ng.mtlx) as
     *     sign(t) * pow(abs(t), 1/gamma)
     * applied to the 0..1 normalised value, so any gamma is representable
     * with four extra math nodes; lower() now builds them. Only gamma == 0
     * is genuinely undefined, because the exponent is its reciprocal. */
    const pxr::UsdShadeInput gamma_input = source.GetInput(pxr::TfToken("gamma"));
    if (!gamma_input) {
      node.inputs["gamma"] = 1.0f;
    }
    else {
      float gamma;
      if (gamma_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma) || gamma == 0.0f)
      {
        core_set_error(ctx.error_message,
                       "ND_range_float requires a literal finite non-zero gamma");
        return false;
      }
      node.inputs["gamma"] = gamma;
    }
    const pxr::UsdShadeInput clamp_input = source.GetInput(pxr::TfToken("doclamp"));
    bool do_clamp = false;
    if (clamp_input && (clamp_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
                        clamp_input.HasConnectedSource() || !clamp_input.Get(&do_clamp)))
    {
      core_set_error(ctx.error_message, "ND_range_float requires literal boolean 'doclamp'");
      return false;
    }
    if (do_clamp && node.inputs["outlow"] > node.inputs["outhigh"]) {
      core_set_error(ctx.error_message,
                     "ND_range_float requires outlow <= outhigh when doclamp is true");
      return false;
    }
    node.int_inputs["doclamp"] = do_clamp ? 1 : 0;
  }
  if (!source.GetInput(pxr::TfToken("in"))) {
    node.inputs["in"] = 0.0f;
  }
  else if (!core_read_float_operand(source,
                                    nodedef,
                                    "in",
                                    graph,
                                    &node,
                                    ctx.active_shaders,
                                    ctx.float_emitted_shaders,
                                    ctx.emitted_color4_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_safepower_float_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  if (!core_read_float_operand(source,
                               nodedef,
                               "in1",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message) ||
      !core_read_float_operand(source,
                               nodedef,
                               "in2",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_trianglewave_float_shader(const pxr::UsdShadeShader &source,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const pxr::UsdShadeInput wave_input = source.GetInput(pxr::TfToken("in"));
  if (!(wave_input ? core_shader_has_exact_signature(source, {"in"}, {"out"}, ctx.error_message) :
                     core_shader_has_exact_signature(source, {}, {"out"}, ctx.error_message)) ||
      (wave_input && wave_input.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float)
  {
    core_set_error(ctx.error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  if (!core_read_float_operand(source,
                               nodedef,
                               "in",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_scalar_math_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const bool is_unary = nodedef == absval_float_id || nodedef == floor_float_id ||
                        nodedef == ceil_float_id || nodedef == round_float_id ||
                        nodedef == sqrt_float_id || nodedef == fract_float_id ||
                        nodedef == sign_float_id || nodedef == sin_float_id ||
                        nodedef == cos_float_id || nodedef == tan_float_id ||
                        nodedef == exp_float_id || nodedef == acos_float_id ||
                        nodedef == asin_float_id || nodedef == ln_float_id;
  const bool is_atan2 = nodedef == atan2_float_id;
  const char *first_input = is_unary ? "in" :
                                       (nodedef == invert_float_id ? "amount" :
                                                                     (is_atan2 ? "iny" : "in1"));
  const char *second_input = nodedef == invert_float_id ? "in" : (is_atan2 ? "inx" : "in2");
  if (!core_read_float_operand(source,
                               nodedef,
                               first_input,
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message) ||
      (!is_unary && !core_read_float_operand(source,
                                             nodedef,
                                             second_input,
                                             graph,
                                             &node,
                                             ctx.active_shaders,
                                             ctx.float_emitted_shaders,
                                             ctx.emitted_color4_shaders,
                                             ctx.depth + 1,
                                             ctx.error_message)))
  {
    return false;
  }
  /* Finite authored zero is legal: MaterialX divide evaluates it to NaN. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_clamp_float_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  if (!core_read_float_operand(source,
                               nodedef,
                               "in",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message) ||
      !core_read_float_operand(source,
                               nodedef,
                               "low",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message) ||
      !core_read_float_operand(source,
                               nodedef,
                               "high",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message))
  {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Color3 chain branches (self-contained bodies; the chain keeps no
 * color3 memo, only the color4 recursion map it wires through ctx). --- */

bool read_smoothstep_color3_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_edges = nodedef == smoothstep_color3fa_id;
  Node smooth;
  smooth.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  smooth.nodedef = nodedef;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!value_input) {
    smooth.color3_inputs["in"] = zero_float3();
  }
  else if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message, nodedef + " requires color3 input 'in'");
    return false;
  }
  else if (value_input.HasConnectedSource()) {
    Link link;
    if (!core_read_color_output(value_input,
                                graph,
                                &link,
                                ctx.active_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    smooth.links["in"] = link;
  }
  else {
    pxr::GfVec3f value;
    if (!value_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal finite color3 input 'in'");
      return false;
    }
    smooth.color3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  for (const char *name : {"low", "high"}) {
    const pxr::UsdShadeInput edge = source_shader.GetInput(pxr::TfToken(name));
    if (!edge) {
      if (scalar_edges) {
        smooth.inputs[name] = name[0] == 'l' ? 0.0f : 1.0f;
      }
      else {
        smooth.color3_inputs[name] = make_float3(name[0] == 'l' ? 0.0f : 1.0f);
      }
      continue;
    }
    if (edge.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal edges");
      return false;
    }
    if (scalar_edges) {
      float value;
      if (edge.GetTypeName() != pxr::SdfValueTypeNames->Float || !edge.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + name + "'");
        return false;
      }
      smooth.inputs[name] = value;
    }
    else {
      pxr::GfVec3f value;
      if (edge.GetTypeName() != pxr::SdfValueTypeNames->Color3f || !edge.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite color3 input '" + name + "'");
        return false;
      }
      smooth.color3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
  }
  const float *low_scalar = find_value(smooth.inputs, "low");
  const float *high_scalar = find_value(smooth.inputs, "high");
  const float3 *low_edge = find_value(smooth.color3_inputs, "low");
  const float3 *high_edge = find_value(smooth.color3_inputs, "high");
  if (scalar_edges ?
          (low_scalar == nullptr || high_scalar == nullptr || *low_scalar >= *high_scalar) :
          (low_edge == nullptr || high_edge == nullptr || low_edge->x >= high_edge->x ||
           low_edge->y >= high_edge->y || low_edge->z >= high_edge->z))
  {
    core_set_error(ctx.error_message, nodedef + " requires low < high per component");
    return false;
  }
  smooth.outputs["out"] = Type::Color3;
  *result = {smooth.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(smooth));
  return true;
}

bool read_remap_range_color3_shader(const pxr::UsdShadeShader &source_shader,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_bounds = nodedef == remap_color3fa_id || nodedef == range_color3fa_id;
  Node range;
  range.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  range.nodedef = nodedef;
  for (const char *input_name : {"inlow", "inhigh", "outlow", "outhigh"}) {
    const pxr::UsdShadeInput range_input = source_shader.GetInput(pxr::TfToken(input_name));
    const bool high_default = string(input_name).find("high") != string::npos;
    if (!range_input) {
      if (scalar_bounds) {
        range.inputs[input_name] = high_default ? 1.0f : 0.0f;
      }
      else {
        range.color3_inputs[input_name] = make_float3(high_default ? 1.0f : 0.0f);
      }
      continue;
    }
    if (range_input.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
    }
    if (scalar_bounds) {
      float value;
      if (range_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          !range_input.Get(&value) || !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
      range.inputs[input_name] = value;
    }
    else {
      pxr::GfVec3f value;
      if (range_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
          !range_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite color3 input '" + input_name + "'");
        return false;
      }
      range.color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
    }
  }
  const float *inlow_scalar = find_value(range.inputs, "inlow");
  const float *inhigh_scalar = find_value(range.inputs, "inhigh");
  const float3 *inlow_color = find_value(range.color3_inputs, "inlow");
  const float3 *inhigh_color = find_value(range.color3_inputs, "inhigh");
  if (scalar_bounds ? (inlow_scalar == nullptr || inhigh_scalar == nullptr ||
                       *inlow_scalar == *inhigh_scalar) :
                      (inlow_color == nullptr || inhigh_color == nullptr ||
                       inlow_color->x == inhigh_color->x || inlow_color->y == inhigh_color->y ||
                       inlow_color->z == inhigh_color->z))
  {
    core_set_error(ctx.error_message, nodedef + " requires inlow != inhigh in every component");
    return false;
  }
  if (nodedef == range_color3_id || nodedef == range_color3fa_id) {
    const pxr::UsdShadeInput gamma_input = source_shader.GetInput(pxr::TfToken("gamma"));
    /* Any finite non-zero gamma is representable -- lower() builds
     * MaterialX's sign(t) * pow(abs(t), 1/gamma) stage per channel. Only 0 is
     * undefined, the exponent being its reciprocal. Stored per channel so the
     * non-FA form keeps its independent per-component gammas. Omitted gamma is
     * the MaterialX default 1.0 and lower() installs that default. */
    if (!gamma_input) {
      if (scalar_bounds) {
        range.color3_inputs["gamma"] = make_float3(1.0f);
      }
      else {
        range.color3_inputs["gamma"] = make_float3(1.0f);
      }
    }
    else if (scalar_bounds) {
      float gamma;
      if (gamma_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma) || gamma == 0.0f)
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires a literal finite non-zero gamma");
        return false;
      }
      range.color3_inputs["gamma"] = make_float3(gamma, gamma, gamma);
    }
    else if (!scalar_bounds) {
      pxr::GfVec3f gamma;
      if (gamma_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma[0]) || !std::isfinite(gamma[1]) || !std::isfinite(gamma[2]) ||
          gamma[0] == 0.0f || gamma[1] == 0.0f || gamma[2] == 0.0f)
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires a literal finite non-zero gamma");
        return false;
      }
      range.color3_inputs["gamma"] = make_float3(gamma[0], gamma[1], gamma[2]);
    }
    const pxr::UsdShadeInput clamp_input = source_shader.GetInput(pxr::TfToken("doclamp"));
    bool do_clamp = false;
    if (clamp_input && (clamp_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
                        clamp_input.HasConnectedSource() || !clamp_input.Get(&do_clamp)))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal boolean 'doclamp'");
      return false;
    }
    const float *outlow_scalar = find_value(range.inputs, "outlow");
    const float *outhigh_scalar = find_value(range.inputs, "outhigh");
    const float3 *outlow_color = find_value(range.color3_inputs, "outlow");
    const float3 *outhigh_color = find_value(range.color3_inputs, "outhigh");
    if (scalar_bounds ? (outlow_scalar == nullptr || outhigh_scalar == nullptr) :
                        (outlow_color == nullptr || outhigh_color == nullptr))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
    }
    const float3 outlow = scalar_bounds ? make_float3(*outlow_scalar) : *outlow_color;
    const float3 outhigh = scalar_bounds ? make_float3(*outhigh_scalar) : *outhigh_color;
    if (do_clamp && (outlow.x > outhigh.x || outlow.y > outhigh.y || outlow.z > outhigh.z)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires outlow <= outhigh in every component when clamped");
      return false;
    }
    range.int_inputs["doclamp"] = do_clamp ? 1 : 0;
  }
  const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
  if (!input) {
    range.color3_inputs["in"] = zero_float3();
  }
  else if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message, nodedef + " requires color3 input 'in'");
    return false;
  }
  else if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_color_output(input,
                                graph,
                                &link,
                                ctx.active_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    range.links["in"] = link;
  }
  else {
    pxr::GfVec3f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected color3 input 'in'");
      return false;
    }
    range.color3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  range.outputs["out"] = Type::Color3;
  *result = {range.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(range));
  return true;
}

bool read_color_math_shader(const pxr::UsdShadeShader &source_shader,
                            const string &nodedef,
                            const string &shader_path,
                            const ReadContext &ctx,
                            Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_amount = nodedef == invert_color3fa_id;
  const char *first_input = (nodedef == invert_color3_id || scalar_amount) ? "amount" : "in1";
  const char *second_input = (nodedef == invert_color3_id || scalar_amount) ? "in" : "in2";
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  Node math;

  /* A color3 operand may be authored as a LITERAL or as a connection. This
   * branch previously called read_color_output() for both operands, which
   * requires a connected source, so a perfectly valid graph with literal
   * operands failed with "MaterialX input has no connected source".
   *
   * That made ND_divide_color3 / ND_multiply_color3 (and the rest of
   * is_color_math / is_color_binary_component_math) unlowerable while their
   * vector3 counterparts lowered fine on identical values -- the vector3
   * path admits literals. The literal-or-connected shape below is the same
   * one the conditional branch of this function already uses. */
  const auto read_color3_operand = [&](const char *name) -> bool {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
    if (!operand && nodedef == modulo_color3_id) {
      const float value = string(name) == "in2" ? 1.0f : 0.0f;
      math.color3_inputs[name] = make_float3(value, value, value);
      return true;
    }
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      core_set_error(ctx.error_message,
                     nodedef + " requires color3 input '" + string(name) + "'");
      return false;
    }
    if (nodedef == modulo_color3_id) {
      const pxr::UsdAttribute attr = operand.GetAttr();
      pxr::SdfPathVector connections;
      const bool resolved = attr.GetConnections(&connections);
      if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
          (!connections.empty() && (connections.size() != 1 || !operand.HasConnectedSource())))
      {
        core_set_error(ctx.error_message,
                       nodedef + " has time samples or an invalid color3 input connection");
        return false;
      }
      if (!attr.HasAuthoredValueOpinion() && connections.empty()) {
        const float value = string(name) == "in2" ? 1.0f : 0.0f;
        math.color3_inputs[name] = make_float3(value, value, value);
        return true;
      }
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_color_output(operand,
                                  graph,
                                  &link,
                                  ctx.active_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      math.links[name] = link;
      return true;
    }
    pxr::GfVec3f value;
    if (!operand.Get(&value) ||
        (nodedef == modulo_color3_id &&
         (!std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected color3 input '" + string(name) +
                         "'");
      return false;
    }
    math.color3_inputs[name] = make_float3(value[0], value[1], value[2]);
    return true;
  };

  if (scalar_amount) {
    if (!core_read_float_operand(source_shader,
                                 nodedef,
                                 first_input,
                                 graph,
                                 &math,
                                 &active_float_shaders,
                                 &emitted_float_shaders,
                                 ctx.emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
  }
  else if (!read_color3_operand(first_input)) {
    return false;
  }
  if (!read_color3_operand(second_input)) {
    return false;
  }

  /* Name is computed AFTER the operands are read: reading them can push
   * nodes into the graph, and unique_node_name must see those. */
  math.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  math.nodedef = nodedef;
  math.outputs["out"] = Type::Color3;
  *result = {math.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(math));
  return true;
}

bool read_clamp_color3_shader(const pxr::UsdShadeShader &source_shader,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_bounds = nodedef == clamp_color3fa_id;
  Node clamp;
  clamp.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  clamp.nodedef = nodedef;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  for (const char *name : {"low", "high"}) {
    const bool read = scalar_bounds ? core_read_float_operand(source_shader,
                                                              nodedef,
                                                              name,
                                                              graph,
                                                              &clamp,
                                                              &active_float_shaders,
                                                              &emitted_float_shaders,
                                                              ctx.emitted_color4_shaders,
                                                              ctx.depth + 1,
                                                              ctx.error_message) :
                                      core_read_color3_operand(source_shader,
                                                               nodedef,
                                                               name,
                                                               graph,
                                                               &clamp,
                                                               ctx.active_shaders,
                                                               ctx.emitted_color4_shaders,
                                                               ctx.depth + 1,
                                                               ctx.error_message);
    if (!read) {
      return false;
    }
  }
  if (!core_read_color3_operand(source_shader,
                                nodedef,
                                "in",
                                graph,
                                &clamp,
                                ctx.active_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
  {
    return false;
  }
  clamp.outputs["out"] = Type::Color3;
  *result = {clamp.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(clamp));
  return true;
}

/* --- Dispatch: one registered surface, routed per calling chain. The
 * per-type else arms reproduce the chains' unsupported-node tails verbatim
 * (every registered id intercepts all ten hooked chains). --- */
bool read_math_family(const pxr::UsdShadeShader &source,
                      const string &nodedef,
                      const string &shader_path,
                      const Type output_type,
                      const ReadContext &ctx,
                      Link *result)
{
  switch (output_type) {
    case Type::Float:
      if (nodedef == smoothstep_float_id) {
        return read_smoothstep_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == remap_float_id || nodedef == range_float_id) {
        return read_remap_range_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == safepower_float_id) {
        return read_safepower_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == trianglewave_float_id) {
        return read_trianglewave_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_scalar_math(nodedef) || nodedef == invert_float_id) {
        return read_scalar_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == clamp_float_id) {
        return read_clamp_float_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (is_smoothstep_color3(nodedef)) {
        return read_smoothstep_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == remap_color3_id || nodedef == range_color3_id ||
          nodedef == remap_color3fa_id || nodedef == range_color3fa_id)
      {
        return read_remap_range_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color_math(nodedef) || is_color_binary_component_math(nodedef) ||
          nodedef == invert_color3_id || nodedef == invert_color3fa_id)
      {
        return read_color_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == clamp_color3_id || nodedef == clamp_color3fa_id) {
        return read_clamp_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector4:
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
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

void register_math_reader_nodedefs(ReaderRegistry &registry)
{
  ReaderHandlers handlers;
  handlers.read = read_math_family;
  for (const char *id : {add_float_id,
                         subtract_float_id,
                         multiply_float_id,
                         power_float_id,
                         modulo_float_id,
                         divide_float_id,
                         invert_float_id,
                         clamp_float_id,
                         absval_float_id,
                         floor_float_id,
                         ceil_float_id,
                         round_float_id,
                         sqrt_float_id,
                         fract_float_id,
                         sign_float_id,
                         min_float_id,
                         max_float_id,
                         sin_float_id,
                         cos_float_id,
                         tan_float_id,
                         exp_float_id,
                         acos_float_id,
                         asin_float_id,
                         atan2_float_id,
                         ln_float_id,
                         safepower_float_id,
                         trianglewave_float_id,
                         smoothstep_float_id,
                         remap_float_id,
                         range_float_id,
                         smoothstep_color3_id,
                         smoothstep_color3fa_id,
                         remap_color3_id,
                         remap_color3fa_id,
                         range_color3_id,
                         range_color3fa_id,
                         add_color3_id,
                         subtract_color3_id,
                         multiply_color3_id,
                         divide_color3_id,
                         min_color3_id,
                         max_color3_id,
                         invert_color3_id,
                         invert_color3fa_id,
                         modulo_color3_id,
                         power_color3_id,
                         safepower_color3_id,
                         clamp_color3_id,
                         clamp_color3fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
