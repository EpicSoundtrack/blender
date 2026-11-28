/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX color4-sidecar family reader (the UsdShade mirror of
 * lower_color4.cpp, lower_color4_composite.cpp, lower_color4_mix.cpp and
 * lower_color4_adapters.cpp): the color4 math/adjustment operations, the
 * compositing blends/burn-dodge/alpha composites, mix and inside/outside,
 * and the Color4 boundary converts, combines and separate4. One dispatcher
 * serves all registered ids over the eight hooked typed chains with
 * per-chain mismatch arms reproducing each chain's unsupported-node tail. */
constexpr const char *absval_color4_id = "ND_absval_color4";
constexpr const char *ceil_color4_id = "ND_ceil_color4";
constexpr const char *floor_color4_id = "ND_floor_color4";
constexpr const char *fract_color4_id = "ND_fract_color4";
constexpr const char *round_color4_id = "ND_round_color4";
constexpr const char *sign_color4_id = "ND_sign_color4";
constexpr const char *invert_color4_id = "ND_invert_color4";
constexpr const char *invert_color4fa_id = "ND_invert_color4FA";
constexpr const char *safepower_color4_id = "ND_safepower_color4";
constexpr const char *safepower_color4fa_id = "ND_safepower_color4FA";
constexpr const char *clamp_color4_id = "ND_clamp_color4";
constexpr const char *clamp_color4fa_id = "ND_clamp_color4FA";
constexpr const char *add_color4_id = "ND_add_color4";
constexpr const char *add_color4fa_id = "ND_add_color4FA";
constexpr const char *subtract_color4_id = "ND_subtract_color4";
constexpr const char *subtract_color4fa_id = "ND_subtract_color4FA";
constexpr const char *multiply_color4_id = "ND_multiply_color4";
constexpr const char *multiply_color4fa_id = "ND_multiply_color4FA";
constexpr const char *divide_color4_id = "ND_divide_color4";
constexpr const char *divide_color4fa_id = "ND_divide_color4FA";
constexpr const char *min_color4_id = "ND_min_color4";
constexpr const char *min_color4fa_id = "ND_min_color4FA";
constexpr const char *max_color4_id = "ND_max_color4";
constexpr const char *max_color4fa_id = "ND_max_color4FA";
constexpr const char *modulo_color4_id = "ND_modulo_color4";
constexpr const char *modulo_color4fa_id = "ND_modulo_color4FA";
constexpr const char *power_color4_id = "ND_power_color4";
constexpr const char *power_color4fa_id = "ND_power_color4FA";
constexpr const char *contrast_color4_id = "ND_contrast_color4";
constexpr const char *contrast_color4fa_id = "ND_contrast_color4FA";
constexpr const char *smoothstep_color4_id = "ND_smoothstep_color4";
constexpr const char *smoothstep_color4fa_id = "ND_smoothstep_color4FA";
constexpr const char *remap_color4_id = "ND_remap_color4";
constexpr const char *remap_color4fa_id = "ND_remap_color4FA";
constexpr const char *range_color4_id = "ND_range_color4";
constexpr const char *range_color4fa_id = "ND_range_color4FA";
constexpr const char *plus_color4_id = "ND_plus_color4";
constexpr const char *minus_color4_id = "ND_minus_color4";
constexpr const char *difference_color4_id = "ND_difference_color4";
constexpr const char *burn_color4_id = "ND_burn_color4";
constexpr const char *dodge_color4_id = "ND_dodge_color4";
constexpr const char *screen_color4_id = "ND_screen_color4";
constexpr const char *overlay_color4_id = "ND_overlay_color4";
constexpr const char *disjointover_color4_id = "ND_disjointover_color4";
constexpr const char *in_color4_id = "ND_in_color4";
constexpr const char *mask_color4_id = "ND_mask_color4";
constexpr const char *matte_color4_id = "ND_matte_color4";
constexpr const char *out_color4_id = "ND_out_color4";
constexpr const char *over_color4_id = "ND_over_color4";
constexpr const char *mix_color4_id = "ND_mix_color4";
constexpr const char *mix_color4_color4_id = "ND_mix_color4_color4";
constexpr const char *inside_color4_id = "ND_inside_color4";
constexpr const char *outside_color4_id = "ND_outside_color4";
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

/* Family-local copies: usdshade_reader.cpp keeps its own originals because
 * the staying typed-chain structure and is_multi_output_source_nodedef
 * inspect ids through them. */
bool is_smoothstep_color4(const string &nodedef)
{
  return nodedef == smoothstep_color4_id || nodedef == smoothstep_color4fa_id;
}

bool is_linear_range_color4(const string &nodedef)
{
  return nodedef == remap_color4_id || nodedef == range_color4_id ||
         nodedef == remap_color4fa_id || nodedef == range_color4fa_id;
}

bool linear_range_uses_scalar_bounds(const string &nodedef)
{
  return nodedef == remap_color4fa_id || nodedef == range_color4fa_id;
}

bool is_inside_outside_color4(const string &nodedef)
{
  return nodedef == inside_color4_id || nodedef == outside_color4_id;
}

bool is_color4_blend(const string &nodedef)
{
  return nodedef == plus_color4_id || nodedef == minus_color4_id ||
         nodedef == difference_color4_id || nodedef == burn_color4_id ||
         nodedef == dodge_color4_id || nodedef == screen_color4_id ||
         nodedef == overlay_color4_id;
}

bool is_color4_alpha_composite(const string &nodedef)
{
  return nodedef == disjointover_color4_id || nodedef == in_color4_id ||
         nodedef == mask_color4_id || nodedef == matte_color4_id || nodedef == out_color4_id ||
         nodedef == over_color4_id;
}

bool is_contrast_color4(const string &nodedef)
{
  return nodedef == contrast_color4_id || nodedef == contrast_color4fa_id;
}

bool contrast_uses_scalar_parameters(const string &nodedef)
{
  return nodedef == contrast_color4fa_id;
}

bool is_color4_unary_math(const string &nodedef)
{
  return nodedef == absval_color4_id || nodedef == ceil_color4_id ||
         nodedef == floor_color4_id || nodedef == fract_color4_id ||
         nodedef == round_color4_id || nodedef == sign_color4_id;
}

bool is_color4_binary_math(const string &nodedef)
{
  return nodedef == add_color4_id || nodedef == subtract_color4_id ||
         nodedef == multiply_color4_id || nodedef == divide_color4_id ||
         nodedef == min_color4_id || nodedef == max_color4_id ||
         nodedef == modulo_color4_id || nodedef == power_color4_id;
}

bool is_color4_scalar_math(const string &nodedef)
{
  return nodedef == add_color4fa_id || nodedef == subtract_color4fa_id ||
         nodedef == multiply_color4fa_id || nodedef == divide_color4fa_id ||
         nodedef == min_color4fa_id || nodedef == max_color4fa_id ||
         nodedef == modulo_color4fa_id || nodedef == power_color4fa_id ||
         nodedef == safepower_color4fa_id || nodedef == invert_color4fa_id;
}

bool is_color4_operation(const string &nodedef)
{
  return is_color4_unary_math(nodedef) || nodedef == invert_color4_id ||
         nodedef == invert_color4fa_id || nodedef == safepower_color4_id ||
         nodedef == safepower_color4fa_id || nodedef == clamp_color4_id ||
         nodedef == clamp_color4fa_id || is_color4_binary_math(nodedef) ||
         is_color4_scalar_math(nodedef);
}

/* Checked replacement for the chains' insert-then-read raw-lookup idiom on the
 * locally built node's literal maps. */
template<class Map>
const typename Map::mapped_type *find_value(const Map &map, const string &key)
{
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

/* MOVED from usdshade_reader.cpp (this family owns every caller): a
 * connected ND_range/remap_color4(FA) bound/gamma operand. */
bool read_range4_linked_operand(const pxr::UsdShadeInput &input,
                                const string &nodedef,
                                const char *name,
                                const bool scalar,
                                Graph *graph,
                                Node *node,
                                std::unordered_set<string> *active_shaders,
                                std::unordered_map<string, string> *emitted_shaders,
                                const int depth,
                                string *error_message)
{
  if (input.GetTypeName() !=
          (scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Color4f) ||
      input.GetAttr().GetNumTimeSamples() != 0 ||
      core_composed_connection_count(input.GetAttr()) != 1)
  {
    core_set_error(error_message,
                   nodedef + " requires a single connected " + (scalar ? "float" : "color4") +
                       " input '" + name + "'");
    return false;
  }
  Link link;
  if (scalar) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    if (!core_read_float_output(input,
                                graph,
                                &link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                emitted_shaders,
                                depth + 1,
                                error_message))
    {
      return false;
    }
  }
  else if (!core_read_color4_output(
               input, graph, &link, active_shaders, emitted_shaders, depth + 1, error_message))
  {
    return false;
  }
  node->links[name] = link;
  return true;
}

/* --- Color4 chain handlers (verbatim from read_color4_output()'s family
 * branches; the chain's finish() unwrap is applied by the hook, and the
 * chain records the produced node in emitted_shaders at the dispatch
 * position, so every success path keeps its emplace). --- */

bool read_smoothstep_color4_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_edges = nodedef == smoothstep_color4fa_id;
  Node smooth;
  smooth.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  smooth.nodedef = nodedef;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!value_input) {
    smooth.float4_inputs["in"] = zero_float4();
  }
  else if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
    return false;
  }
  else if (value_input.HasConnectedSource()) {
    Link link;
    if (!core_read_color4_output(value_input,
                                 graph,
                                 &link,
                                 ctx.active_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    smooth.links["in"] = link;
  }
  else {
    pxr::GfVec4f value;
    if (!value_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected color4 input 'in'");
      return false;
    }
    smooth.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  for (const char *name : {"low", "high"}) {
    const pxr::UsdShadeInput edge = source_shader.GetInput(pxr::TfToken(name));
    if (!edge) {
      if (scalar_edges) {
        smooth.inputs[name] = name[0] == 'l' ? 0.0f : 1.0f;
      }
      else {
        smooth.float4_inputs[name] = make_float4(name[0] == 'l' ? 0.0f : 1.0f);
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
      pxr::GfVec4f value;
      if (edge.GetTypeName() != pxr::SdfValueTypeNames->Color4f || !edge.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite color4 input '" + name + "'");
        return false;
      }
      smooth.float4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const float *low_scalar = find_value(smooth.inputs, "low");
  const float *high_scalar = find_value(smooth.inputs, "high");
  const float4 *low_color4 = find_value(smooth.float4_inputs, "low");
  const float4 *high_color4 = find_value(smooth.float4_inputs, "high");
  if (scalar_edges ? (low_scalar == nullptr || high_scalar == nullptr ||
                      *low_scalar >= *high_scalar) :
                     (low_color4 == nullptr || high_color4 == nullptr ||
                      low_color4->x >= high_color4->x || low_color4->y >= high_color4->y ||
                      low_color4->z >= high_color4->z || low_color4->w >= high_color4->w))
  {
    core_set_error(ctx.error_message, nodedef + " requires low < high per component");
    return false;
  }
  smooth.outputs["out"] = Type::Color4;
  *result = {smooth.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, smooth.name);
  graph->nodes.push_back(std::move(smooth));
  return true;
}

bool read_linear_range_color4_shader(const pxr::UsdShadeShader &source_shader,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_bounds = linear_range_uses_scalar_bounds(nodedef);
  Node range;
  range.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  range.nodedef = nodedef;
  for (const char *name : {"inlow", "inhigh", "outlow", "outhigh"}) {
    const pxr::UsdShadeInput bound = source_shader.GetInput(pxr::TfToken(name));
    const bool high_default = string(name).find("high") != string::npos;
    if (!bound) {
      if (scalar_bounds) {
        range.inputs[name] = high_default ? 1.0f : 0.0f;
      }
      else {
        range.float4_inputs[name] = make_float4(high_default ? 1.0f : 0.0f);
      }
      continue;
    }
    if (bound.HasConnectedSource()) {
      /* Connected bounds evaluate per channel at shader time. */
      if (!read_range4_linked_operand(bound,
                                      nodedef,
                                      name,
                                      scalar_bounds,
                                      graph,
                                      &range,
                                      ctx.active_shaders,
                                      ctx.emitted_shaders,
                                      ctx.depth,
                                      ctx.error_message))
      {
        return false;
      }
      continue;
    }
    if (scalar_bounds) {
      float value;
      if (bound.GetTypeName() != pxr::SdfValueTypeNames->Float || !bound.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + name + "'");
        return false;
      }
      range.inputs[name] = value;
    }
    else {
      pxr::GfVec4f value;
      if (bound.GetTypeName() != pxr::SdfValueTypeNames->Color4f || !bound.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite color4 input '" + name + "'");
        return false;
      }
      range.float4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const bool linked_in_bounds = range.links.contains("inlow") || range.links.contains("inhigh");
  const float *inlow_scalar = find_value(range.inputs, "inlow");
  const float *inhigh_scalar = find_value(range.inputs, "inhigh");
  const float4 *inlow_color4 = find_value(range.float4_inputs, "inlow");
  const float4 *inhigh_color4 = find_value(range.float4_inputs, "inhigh");
  if (!linked_in_bounds &&
      (scalar_bounds ? (inlow_scalar == nullptr || inhigh_scalar == nullptr ||
                        *inlow_scalar == *inhigh_scalar) :
                       (inlow_color4 == nullptr || inhigh_color4 == nullptr ||
                        inlow_color4->x == inhigh_color4->x ||
                        inlow_color4->y == inhigh_color4->y ||
                        inlow_color4->z == inhigh_color4->z ||
                        inlow_color4->w == inhigh_color4->w)))
  {
    core_set_error(ctx.error_message, nodedef + " requires inlow != inhigh in every component");
    return false;
  }
  if (nodedef == range_color4_id || nodedef == range_color4fa_id) {
    const pxr::UsdShadeInput gamma_input = source_shader.GetInput(pxr::TfToken("gamma"));
    if (!gamma_input) {
      if (scalar_bounds) {
        range.inputs["gamma"] = 1.0f;
      }
      else {
        range.float4_inputs["gamma"] = make_float4(1.0f);
      }
    }
    else if (gamma_input.HasConnectedSource()) {
      if (!read_range4_linked_operand(gamma_input,
                                      nodedef,
                                      "gamma",
                                      scalar_bounds,
                                      graph,
                                      &range,
                                      ctx.active_shaders,
                                      ctx.emitted_shaders,
                                      ctx.depth,
                                      ctx.error_message))
      {
        return false;
      }
    }
    else if (scalar_bounds) {
      float gamma;
      if (gamma_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma) || gamma == 0.0f)
      {
        core_set_error(ctx.error_message, nodedef + " requires literal finite non-zero gamma");
        return false;
      }
      range.inputs["gamma"] = gamma;
    }
    else {
      pxr::GfVec4f gamma;
      if (gamma_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma[0]) || !std::isfinite(gamma[1]) || !std::isfinite(gamma[2]) ||
          !std::isfinite(gamma[3]) || gamma[0] == 0.0f || gamma[1] == 0.0f || gamma[2] == 0.0f ||
          gamma[3] == 0.0f)
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite non-zero color4 gamma");
        return false;
      }
      range.float4_inputs["gamma"] = make_float4(gamma[0], gamma[1], gamma[2], gamma[3]);
    }
    const pxr::UsdShadeInput clamp_input = source_shader.GetInput(pxr::TfToken("doclamp"));
    bool do_clamp = false;
    if (clamp_input && clamp_input.HasConnectedSource()) {
      if (clamp_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
          clamp_input.GetAttr().GetNumTimeSamples() != 0 ||
          core_composed_connection_count(clamp_input.GetAttr()) != 1)
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires a single connected boolean 'doclamp'");
        return false;
      }
      Link link;
      std::unordered_set<string> active_boolean_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      if (!core_read_boolean_output(clamp_input,
                                    graph,
                                    &link,
                                    &active_boolean_shaders,
                                    &emitted_boolean_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      range.links["doclamp"] = link;
    }
    else if (clamp_input && (clamp_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
                             !clamp_input.Get(&do_clamp)))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal boolean 'doclamp'");
      return false;
    }
    const bool runtime_clamp = range.links.contains("doclamp") ||
                               range.links.contains("outlow") || range.links.contains("outhigh");
    const float *outlow_scalar = find_value(range.inputs, "outlow");
    const float *outhigh_scalar = find_value(range.inputs, "outhigh");
    const float4 *outlow_color4 = find_value(range.float4_inputs, "outlow");
    const float4 *outhigh_color4 = find_value(range.float4_inputs, "outhigh");
    const float4 outlow = runtime_clamp ? zero_float4() :
                          scalar_bounds ?
                          make_float4(outlow_scalar != nullptr ? *outlow_scalar : 0.0f) :
                          (outlow_color4 != nullptr ? *outlow_color4 : zero_float4());
    const float4 outhigh = runtime_clamp ? zero_float4() :
                           scalar_bounds ?
                           make_float4(outhigh_scalar != nullptr ? *outhigh_scalar : 0.0f) :
                           (outhigh_color4 != nullptr ? *outhigh_color4 : zero_float4());
    if (!runtime_clamp && do_clamp &&
        (outlow.x > outhigh.x || outlow.y > outhigh.y || outlow.z > outhigh.z ||
         outlow.w > outhigh.w))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires outlow <= outhigh in every component when clamped");
      return false;
    }
    if (!range.links.contains("doclamp")) {
      range.int_inputs["doclamp"] = do_clamp ? 1 : 0;
    }
  }
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!value_input) {
    range.float4_inputs["in"] = zero_float4();
  }
  else if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
    return false;
  }
  else if (value_input.HasConnectedSource()) {
    Link link;
    if (!core_read_color4_output(value_input,
                                 graph,
                                 &link,
                                 ctx.active_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    range.links["in"] = link;
  }
  else {
    pxr::GfVec4f value;
    if (!value_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite color4 input 'in'");
      return false;
    }
    range.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  range.outputs["out"] = Type::Color4;
  *result = {range.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, range.name);
  graph->nodes.push_back(std::move(range));
  return true;
}

bool read_inside_outside_color4_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  Node mask_node;
  mask_node.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  mask_node.nodedef = nodedef;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
    return false;
  }
  if (value_input.HasConnectedSource()) {
    Link link;
    if (!core_read_color4_output(value_input,
                                 graph,
                                 &link,
                                 ctx.active_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    mask_node.links["in"] = link;
  }
  else {
    pxr::GfVec4f value;
    if (!value_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected color4 input 'in'");
      return false;
    }
    mask_node.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  if (!core_read_float_operand(source_shader,
                               nodedef,
                               "mask",
                               graph,
                               &mask_node,
                               ctx.active_shaders,
                               ctx.emitted_shaders,
                               ctx.emitted_shaders,
                               ctx.depth + 1,
                               ctx.error_message))
  {
    return false;
  }
  mask_node.outputs["out"] = Type::Color4;
  *result = {mask_node.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, mask_node.name);
  graph->nodes.push_back(std::move(mask_node));
  return true;
}

bool read_color4_composite_shader(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  Node mix;
  mix.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  mix.nodedef = nodedef;
  for (const char *name : {"bg", "fg"}) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
    if (!operand) {
      mix.float4_inputs[name] = zero_float4();
      continue;
    }
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(ctx.error_message, nodedef + " requires color4 input '" + name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_color4_output(operand,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      mix.links[name] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!operand.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color4 input '" + name +
                           "'");
        return false;
      }
      mix.float4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const bool color_factor = nodedef == mix_color4_color4_id;
  const pxr::UsdShadeInput factor = source_shader.GetInput(pxr::TfToken("mix"));
  if (!factor) {
    if (color_factor) {
      mix.float4_inputs["mix"] = zero_float4();
    }
    else {
      /* stdlib_defs.mtlx gives the compositing color4 blend/alpha operators a
       * default mix of 1.0, while ND_mix_color4 defaults to 0.0. */
      mix.inputs["mix"] = nodedef == mix_color4_id ? 0.0f : 1.0f;
    }
  }
  else if (factor.GetTypeName() !=
           (color_factor ? pxr::SdfValueTypeNames->Color4f : pxr::SdfValueTypeNames->Float))
  {
    core_set_error(ctx.error_message,
                   nodedef + " requires " + string(color_factor ? "color4" : "float") +
                       " input 'mix'");
    return false;
  }
  else if (factor.HasConnectedSource()) {
    Link link;
    if (color_factor) {
      if (!core_read_color4_output(factor,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
    }
    else {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(factor,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.emitted_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
    }
    mix.links["mix"] = link;
  }
  else if (color_factor) {
    pxr::GfVec4f value;
    if (!factor.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected color4 input 'mix'");
      return false;
    }
    mix.float4_inputs["mix"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  else {
    float value;
    if (!factor.Get(&value) || !std::isfinite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected float input 'mix'");
      return false;
    }
    mix.inputs["mix"] = value;
  }
  mix.outputs["out"] = Type::Color4;
  *result = {mix.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, mix.name);
  graph->nodes.push_back(std::move(mix));
  return true;
}

bool read_contrast_color4_shader(const pxr::UsdShadeShader &source_shader,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_parameters = contrast_uses_scalar_parameters(nodedef);
  Node contrast;
  contrast.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  contrast.nodedef = nodedef;
  for (const char *input_name : {"pivot", "amount"}) {
    const pxr::UsdShadeInput parameter = source_shader.GetInput(pxr::TfToken(input_name));
    if (!parameter) {
      if (scalar_parameters) {
        contrast.inputs[input_name] = input_name[0] == 'p' ? 0.5f : 1.0f;
      }
      else {
        contrast.float4_inputs[input_name] = make_float4(input_name[0] == 'p' ? 0.5f : 1.0f);
      }
      continue;
    }
    if (parameter.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal parameter inputs");
      return false;
    }
    if (scalar_parameters) {
      float value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float || !parameter.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
      contrast.inputs[input_name] = value;
    }
    else {
      pxr::GfVec4f value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Color4f || !parameter.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite color4 input '" + input_name + "'");
        return false;
      }
      contrast.float4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
  if (!input) {
    contrast.float4_inputs["in"] = zero_float4();
  }
  else if (input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
    return false;
  }
  else if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_color4_output(input,
                                 graph,
                                 &link,
                                 ctx.active_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    contrast.links["in"] = link;
  }
  else {
    pxr::GfVec4f value;
    if (!input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected color4 input 'in'");
      return false;
    }
    contrast.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Color4f)
  {
    core_set_error(ctx.error_message, nodedef + " requires Color4f output 'out'");
    return false;
  }
  contrast.outputs["out"] = Type::Color4;
  *result = {contrast.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, contrast.name);
  graph->nodes.push_back(std::move(contrast));
  return true;
}

bool read_color4_operation_shader(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  Node operation;
  operation.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  operation.nodedef = nodedef;
  const bool unary = is_color4_unary_math(nodedef);
  const bool scalar_second = is_color4_scalar_math(nodedef);
  const bool scalar_invert = nodedef == invert_color4fa_id;
  const bool invert = nodedef == invert_color4_id || scalar_invert;
  const bool full_clamp = nodedef == clamp_color4_id;
  const bool scalar_clamp = nodedef == clamp_color4fa_id;
  const bool clamp = full_clamp || scalar_clamp;
  const char *first_name = (unary || scalar_invert || clamp) ? "in" :
                                                               (invert ? "amount" : "in1");
  const char *second_name = scalar_invert ? "amount" : (invert ? "in" : "in2");
  for (const char *input_name : {first_name, second_name}) {
    if ((unary || clamp) && input_name == second_name) {
      break;
    }
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(input_name));
    if (!operand) {
      continue;
    }
    if (scalar_second && input_name == second_name) {
      if (operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(ctx.error_message,
                       nodedef + " requires float input '" + input_name + "'");
        return false;
      }
      const bool sdk_scalar_default = nodedef == add_color4fa_id ||
                                      nodedef == subtract_color4fa_id ||
                                      nodedef == multiply_color4fa_id ||
                                      nodedef == divide_color4fa_id;
      if (sdk_scalar_default &&
          (operand.GetAttr().GetNumTimeSamples() != 0 ||
           (core_composed_connection_count(operand.GetAttr()) != 0 &&
            !operand.HasConnectedSource())))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires a static resolved float input '" + input_name + "'");
        return false;
      }
      if (operand.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        if (!core_read_float_output(operand,
                                    graph,
                                    &link,
                                    &active_float_shaders,
                                    &emitted_float_shaders,
                                    ctx.emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
        {
          return false;
        }
        operation.links[input_name] = link;
      }
      else {
        const bool sdk_default = sdk_scalar_default &&
                                 !operand.GetAttr().HasAuthoredValueOpinion();
        float value = (nodedef == multiply_color4fa_id || nodedef == divide_color4fa_id) ? 1.0f :
                                                                                           0.0f;
        if ((!sdk_default && !operand.Get(&value)) || !std::isfinite(value) ||
            ((nodedef == modulo_color4fa_id) && value == 0.0f))
        {
          core_set_error(ctx.error_message,
                         nodedef + " requires literal finite" +
                             ((nodedef == modulo_color4fa_id) ? " nonzero" : "") +
                             " float input '" + input_name + "'");
          return false;
        }
        operation.inputs[input_name] = value;
      }
      continue;
    }
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(ctx.error_message,
                     nodedef + " requires color4 input '" + input_name + "'");
      return false;
    }
    const bool sdk_color4_default = nodedef == add_color4_id || nodedef == subtract_color4_id ||
                                    nodedef == multiply_color4_id ||
                                    nodedef == divide_color4_id || nodedef == add_color4fa_id ||
                                    nodedef == subtract_color4fa_id ||
                                    nodedef == multiply_color4fa_id ||
                                    nodedef == divide_color4fa_id ||
                                    nodedef == absval_color4_id || nodedef == ceil_color4_id ||
                                    nodedef == floor_color4_id || nodedef == sign_color4_id;
    if (sdk_color4_default &&
        (operand.GetAttr().GetNumTimeSamples() != 0 ||
         (core_composed_connection_count(operand.GetAttr()) != 0 &&
          !operand.HasConnectedSource())))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires a static resolved color4 input 'in'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_color4_output(operand,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      operation.links[input_name] = link;
    }
    else {
      const bool sdk_default = sdk_color4_default &&
                               !operand.GetAttr().HasAuthoredValueOpinion();
      pxr::GfVec4f value((nodedef == multiply_color4_id || nodedef == divide_color4_id) &&
                                 input_name == second_name ?
                             1.0f :
                             0.0f);
      if ((!sdk_default && !operand.Get(&value)) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color4 input '" +
                           input_name + "'");
        return false;
      }
      if ((nodedef == modulo_color4_id) && input_name == second_name &&
          (value[0] == 0.0f || value[1] == 0.0f || value[2] == 0.0f || value[3] == 0.0f))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite nonzero color4 input '" + input_name +
                           "'");
        return false;
      }
      operation.float4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  if (clamp) {
    for (const char *edge_name : {"low", "high"}) {
      const pxr::UsdShadeInput edge = source_shader.GetInput(pxr::TfToken(edge_name));
      if (!edge) {
        continue;
      }
      if (scalar_clamp) {
        if (edge.GetTypeName() != pxr::SdfValueTypeNames->Float) {
          core_set_error(ctx.error_message,
                         nodedef + " requires float input '" + edge_name + "'");
          return false;
        }
        if (edge.HasConnectedSource()) {
          Link link;
          std::unordered_set<string> active_float_shaders;
          std::unordered_map<string, string> emitted_float_shaders;
          if (!core_read_float_output(edge,
                                      graph,
                                      &link,
                                      &active_float_shaders,
                                      &emitted_float_shaders,
                                      ctx.emitted_shaders,
                                      ctx.depth + 1,
                                      ctx.error_message))
          {
            return false;
          }
          operation.links[edge_name] = link;
        }
        else {
          float value = 0.0f;
          if (!edge.Get(&value) || !std::isfinite(value)) {
            core_set_error(ctx.error_message,
                           nodedef + " requires literal finite or connected float input '" +
                               edge_name + "'");
            return false;
          }
          operation.inputs[edge_name] = value;
        }
      }
      else {
        if (edge.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
          core_set_error(ctx.error_message,
                         nodedef + " requires color4 input '" + edge_name + "'");
          return false;
        }
        if (edge.HasConnectedSource()) {
          Link link;
          if (!core_read_color4_output(edge,
                                       graph,
                                       &link,
                                       ctx.active_shaders,
                                       ctx.emitted_shaders,
                                       ctx.depth + 1,
                                       ctx.error_message))
          {
            return false;
          }
          operation.links[edge_name] = link;
        }
        else {
          pxr::GfVec4f value;
          if (!edge.Get(&value) || !core_color4_is_finite(value)) {
            core_set_error(ctx.error_message,
                           nodedef + " requires literal finite or connected color4 input '" +
                               edge_name + "'");
            return false;
          }
          operation.float4_inputs[edge_name] = make_float4(
              value[0], value[1], value[2], value[3]);
        }
      }
    }
    const float *low_scalar = find_value(operation.inputs, "low");
    const float *high_scalar = find_value(operation.inputs, "high");
    if (low_scalar != nullptr && high_scalar != nullptr && *low_scalar > *high_scalar) {
      core_set_error(ctx.error_message, nodedef + " requires low <= high");
      return false;
    }
    const float4 *low_color4 = find_value(operation.float4_inputs, "low");
    const float4 *high_color4 = find_value(operation.float4_inputs, "high");
    if (low_color4 != nullptr && high_color4 != nullptr &&
        (low_color4->x > high_color4->x || low_color4->y > high_color4->y ||
         low_color4->z > high_color4->z || low_color4->w > high_color4->w))
    {
      core_set_error(ctx.error_message, nodedef + " requires low <= high in every component");
      return false;
    }
  }
  operation.outputs["out"] = Type::Color4;
  *result = {operation.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, operation.name);
  graph->nodes.push_back(std::move(operation));
  return true;
}

bool read_scalar_color4_convert_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  Link value;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  /* Literal-or-connected: lower() broadcasts the scalar into RGB and the
   * alpha sidecar, and the connect pass skips the wire when there is no
   * link. */
  const pxr::UsdShadeInput c4_in = source_shader.GetInput(pxr::TfToken("in"));
  if (c4_in && !c4_in.HasConnectedSource()) {
    if (nodedef == convert_float_color4_id) {
      /* The SDK defines an unvalued Float input as zero. Keep authored
       * values strict, including blocked, sampled, and non-finite values. */
      float literal = 0.0f;
      const pxr::UsdAttribute attr = c4_in.GetAttr();
      if (c4_in.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          attr.GetNumTimeSamples() != 0 || attr.HasAuthoredConnections() ||
          (attr.HasAuthoredValueOpinion() && !c4_in.Get(&literal)) || !std::isfinite(literal))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal or connected float 'in'");
        return false;
      }
      convert.inputs["in"] = literal;
    }
    else if (nodedef == convert_boolean_color4_id) {
      bool literal;
      if (!c4_in.Get(&literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected boolean 'in'");
        return false;
      }
      convert.int_inputs["in"] = literal ? 1 : 0;
    }
    else {
      int literal;
      if (!c4_in.Get(&literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected integer 'in'");
        return false;
      }
      convert.int_inputs["in"] = literal;
    }
    convert.outputs["out"] = Type::Color4;
    *result = {convert.name, "out", Type::Color4};
    ctx.emitted_shaders->emplace(shader_path, convert.name);
    graph->nodes.push_back(std::move(convert));
    return true;
  }
  if (nodedef == convert_float_color4_id) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    if (!core_read_float_output(source_shader.GetInput(pxr::TfToken("in")),
                                graph,
                                &value,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.emitted_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
  }
  else if (nodedef == convert_boolean_color4_id) {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_output(source_shader.GetInput(pxr::TfToken("in")),
                                  graph,
                                  &value,
                                  &active_boolean_shaders,
                                  &emitted_boolean_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  else {
    std::unordered_set<string> active_integer_shaders;
    std::unordered_map<string, string> emitted_integer_shaders;
    if (!core_read_integer_output(source_shader.GetInput(pxr::TfToken("in")),
                                  graph,
                                  &value,
                                  &active_integer_shaders,
                                  &emitted_integer_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  convert.links["in"] = value;
  convert.outputs["out"] = Type::Color4;
  *result = {convert.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_combine2_color4cf_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node combine;
  combine.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  combine.nodedef = nodedef;
  const pxr::UsdShadeInput color_input = source_shader.GetInput(pxr::TfToken("in1"));
  if (!color_input || color_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message, nodedef + " requires color3 input 'in1'");
    return false;
  }
  if (color_input.HasConnectedSource()) {
    Link color;
    std::unordered_set<string> active_color_shaders;
    if (!core_read_color_output(color_input,
                                graph,
                                &color,
                                &active_color_shaders,
                                ctx.emitted_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    combine.links["in1"] = color;
  }
  else {
    pxr::GfVec3f color;
    if (!color_input.Get(&color) || !std::isfinite(color[0]) || !std::isfinite(color[1]) ||
        !std::isfinite(color[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected color3 input 'in1'");
      return false;
    }
    combine.color3_inputs["in1"] = make_float3(color[0], color[1], color[2]);
  }

  const pxr::UsdShadeInput alpha_input = source_shader.GetInput(pxr::TfToken("in2"));
  if (!alpha_input || alpha_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(ctx.error_message, nodedef + " requires float input 'in2'");
    return false;
  }
  if (alpha_input.HasConnectedSource()) {
    Link alpha;
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    if (!core_read_float_output(alpha_input,
                                graph,
                                &alpha,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.emitted_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    combine.links["in2"] = alpha;
  }
  else if (!alpha_input.Get(&combine.inputs["in2"]) || !std::isfinite(combine.inputs["in2"])) {
    core_set_error(ctx.error_message,
                   nodedef + " requires finite literal or connected float input 'in2'");
    return false;
  }
  combine.outputs["out"] = Type::Color4;
  *result = {combine.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, combine.name);
  graph->nodes.push_back(std::move(combine));
  return true;
}

bool read_combine4_color4_shader(const pxr::UsdShadeShader &source_shader,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node combine;
  combine.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  combine.nodedef = nodedef;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  for (const char *input_name : {"in1", "in2", "in3", "in4"}) {
    const pxr::UsdShadeInput component = source_shader.GetInput(pxr::TfToken(input_name));
    if (!component || component.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     nodedef + " requires float input '" + input_name + "'");
      return false;
    }
    if (component.HasConnectedSource()) {
      Link value;
      if (!core_read_float_output(component,
                                  graph,
                                  &value,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.emitted_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      combine.links[input_name] = value;
    }
    else {
      float value = 0.0f;
      if (!component.Get(&value) || !std::isfinite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite float input '" + input_name + "'");
        return false;
      }
      combine.inputs[input_name] = value;
    }
  }
  combine.outputs["out"] = Type::Color4;
  *result = {combine.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, combine.name);
  graph->nodes.push_back(std::move(combine));
  return true;
}

bool read_convert_vector4_color4_shader(const pxr::UsdShadeShader &source_shader,
                                        const string & /*nodedef*/,
                                        const string &shader_path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = convert_vector4_color4_id;
  const pxr::UsdShadeInput convert_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!convert_input || convert_input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
    core_set_error(ctx.error_message, "ND_convert_vector4_color4 requires vector4 input 'in'");
    return false;
  }
  if (convert_input.HasConnectedSource()) {
    Link vector4;
    std::unordered_set<string> active_vector4_shaders;
    std::unordered_map<string, string> emitted_vector4_shaders;
    if (!core_read_vector4_output(convert_input,
                                  graph,
                                  &vector4,
                                  &active_vector4_shaders,
                                  &emitted_vector4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    convert.links["in"] = vector4;
  }
  else {
    pxr::GfVec4f value;
    if (!convert_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(
          ctx.error_message,
          "ND_convert_vector4_color4 requires finite literal or connected vector4 input 'in'");
      return false;
    }
    convert.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  convert.outputs["out"] = Type::Color4;
  *result = {convert.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_convert_to_color4_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  if (nodedef == convert_color3_color4_id) {
    std::unordered_set<string> active_color_shaders;
    if (!core_read_color3_operand(source_shader,
                                  nodedef,
                                  "in",
                                  graph,
                                  &convert,
                                  &active_color_shaders,
                                  ctx.emitted_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  else if (nodedef == convert_vector2_color4_id) {
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_operand(source_shader,
                                   nodedef,
                                   "in",
                                   graph,
                                   &convert,
                                   &active_vector2_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  else {
    std::unordered_set<string> active_vector3_shaders;
    if (!core_read_vector3_operand(source_shader,
                                   nodedef,
                                   "in",
                                   graph,
                                   &convert,
                                   &active_vector3_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Color4f)
  {
    core_set_error(ctx.error_message, nodedef + " requires Color4f output 'out'");
    return false;
  }
  convert.outputs["out"] = Type::Color4;
  *result = {convert.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

/* --- Color3 chain handler (verbatim from read_color_output()'s branch; the
 * color3 chain records nothing at the dispatch position). --- */

bool read_convert_color4_color3_shader(const pxr::UsdShadeShader &source_shader,
                                       const string & /*nodedef*/,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = convert_color4_color3_id;
  const pxr::UsdShadeInput convert_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!convert_input || convert_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, "ND_convert_color4_color3 requires color4 input 'in'");
    return false;
  }
  if (convert_input.HasConnectedSource()) {
    Link color4;
    std::unordered_set<string> active_color4_shaders;
    if (!core_read_color4_output(convert_input,
                                 graph,
                                 &color4,
                                 &active_color4_shaders,
                                 ctx.emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    convert.links["in"] = color4;
  }
  else {
    pxr::GfVec4f value;
    if (!convert_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(
          ctx.error_message,
          "ND_convert_color4_color3 requires finite literal or connected color4 input 'in'");
      return false;
    }
    convert.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  convert.outputs["out"] = Type::Color3;
  *result = {convert.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(convert));
  return true;
}

/* --- Vector2 chain handler (node preamble above the hook, shared commit
 * tail). REDUCED copy of the fused convert_vector3/vector4/color4_vector2
 * arm: only convert_color4_vector2 is registered by this family, so the
 * vector3/vector4 sibling arms (which read through chain-internal operand
 * services) are unreachable here and are not copied. --- */

bool read_convert_color4_vector2_shader(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        const string &path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const pxr::UsdShadeInput color4_input = source.GetInput(pxr::TfToken("in"));
  if (!color4_input || color4_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
    return false;
  }
  if (color4_input.HasConnectedSource()) {
    Link value;
    std::unordered_set<string> active_color4_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    if (!core_read_color4_output(color4_input,
                                 graph,
                                 &value,
                                 &active_color4_shaders,
                                 &emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    node.links["in"] = value;
  }
  else {
    pxr::GfVec4f value;
    if (!color4_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected color4 input 'in'");
      return false;
    }
    node.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  /* The chain's shared commit tail. */
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain handler (node preamble above the hook, shared commit
 * tail). --- */

bool read_convert_color4_vector3_shader(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        const string &path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  /* Literal-or-connected. Color4 literals live in float4_inputs; lower()
   * seeds the separate node's Color from XYZ and the connect pass skips the
   * input wire when there is no link. */
  const pxr::UsdShadeInput c4v3_in = source.GetInput(pxr::TfToken("in"));
  if (c4v3_in && !c4v3_in.HasConnectedSource()) {
    pxr::GfVec4f literal;
    if (!c4v3_in.Get(&literal) || !std::isfinite(literal[0]) || !std::isfinite(literal[1]) ||
        !std::isfinite(literal[2]) || !std::isfinite(literal[3]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected color4 'in'");
      return false;
    }
    node.float4_inputs["in"] = make_float4(literal[0], literal[1], literal[2], literal[3]);
  }
  else {
    Link value;
    std::unordered_set<string> active_color4_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    if (!core_read_color4_output(source.GetInput(pxr::TfToken("in")),
                                 graph,
                                 &value,
                                 &active_color4_shaders,
                                 &emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    node.links["in"] = value;
  }
  /* The chain's shared commit tail. */
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector4 chain handler. REDUCED copy of the fused
 * convert_vector3/color3/vector2/color4_vector4 branch: only
 * convert_color4_vector4 is registered by this family, so the sibling arms
 * are unreachable here and are not copied. The vector4 chain records the
 * produced node in emitted_shaders at the dispatch position. --- */

bool read_convert_color4_vector4_shader(const pxr::UsdShadeShader &source_shader,
                                        const string &nodedef,
                                        const string &shader_path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  const pxr::UsdShadeInput convert_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!convert_input || convert_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
    return false;
  }
  if (convert_input.HasConnectedSource()) {
    Link vector_source;
    std::unordered_set<string> active_color4_shaders;
    if (!core_read_color4_output(convert_input,
                                 graph,
                                 &vector_source,
                                 &active_color4_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    convert.links["in"] = vector_source;
  }
  else {
    pxr::GfVec4f literal;
    if (!convert_input.Get(&literal) || !core_color4_is_finite(literal)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected color4 input 'in'");
      return false;
    }
    convert.float4_inputs["in"] = make_float4(literal[0], literal[1], literal[2], literal[3]);
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Float4)
  {
    return false;
  }
  convert.outputs["out"] = Type::Vector4;
  *result = {convert.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

/* --- Float chain handler (the chain's recorded section: the hook carries
 * the chain's memo and exact key through the float_* ReadContext members;
 * the requested output name is the key's tail past "<shader_path>.", exactly
 * how the chain composed it). --- */

bool read_separate4_color4_shader(const pxr::UsdShadeShader &source,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const string source_output = ctx.float_emitted_key->substr(shader_path.size() + 1);
  if (source_output != "outr" && source_output != "outg" && source_output != "outb" &&
      source_output != "outa")
  {
    core_set_error(ctx.error_message,
                   "ND_separate4_color4 requires outr, outg, outb, or outa output");
    return false;
  }
  if (!ctx.emitted_color4_shaders) {
    core_set_error(ctx.error_message, "ND_separate4_color4 requires Color4 emission state");
    return false;
  }
  const pxr::UsdShadeInput input_value = source.GetInput(pxr::TfToken("in"));
  if (!input_value || input_value.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, "ND_separate4_color4 requires color4 input 'in'");
    return false;
  }
  if (input_value.HasConnectedSource()) {
    Link color;
    std::unordered_set<string> active_color_shaders;
    if (!core_read_color4_output(input_value,
                                 graph,
                                 &color,
                                 &active_color_shaders,
                                 ctx.emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    node.links["in"] = color;
  }
  else {
    pxr::GfVec4f value;
    if (!input_value.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     "ND_separate4_color4 requires literal finite or connected color4 input 'in'");
      return false;
    }
    node.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  node.outputs = {{"outr", Type::Float},
                  {"outg", Type::Float},
                  {"outb", Type::Float},
                  {"outa", Type::Float}};
  *result = {node.name, source_output, Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The one dispatch entry for the family's 67 registered ids. Each chain arm
 * admits exactly the ids the old chain branch handled; a (nodedef,
 * output_type) combination with no old branch reproduces that chain's
 * unsupported-node tail verbatim (every registered id intercepts all eight
 * typed chains). */
bool read_color4_family(const pxr::UsdShadeShader &source,
                        const string &nodedef,
                        const string &shader_path,
                        const Type output_type,
                        const ReadContext &ctx,
                        Link *result)
{
  switch (output_type) {
    case Type::Color4:
      if (is_smoothstep_color4(nodedef)) {
        return read_smoothstep_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_linear_range_color4(nodedef)) {
        return read_linear_range_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_inside_outside_color4(nodedef)) {
        return read_inside_outside_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color4_blend(nodedef) || is_color4_alpha_composite(nodedef) ||
          nodedef == mix_color4_id || nodedef == mix_color4_color4_id)
      {
        return read_color4_composite_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_contrast_color4(nodedef)) {
        return read_contrast_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color4_operation(nodedef)) {
        return read_color4_operation_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_float_color4_id || nodedef == convert_boolean_color4_id ||
          nodedef == convert_integer_color4_id)
      {
        return read_scalar_color4_convert_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == combine2_color4cf_id) {
        return read_combine2_color4cf_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == combine4_color4_id) {
        return read_combine4_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_vector4_color4_id) {
        return read_convert_vector4_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_color3_color4_id || nodedef == convert_vector2_color4_id ||
          nodedef == convert_vector3_color4_id)
      {
        return read_convert_to_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == convert_color4_color3_id) {
        return read_convert_color4_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == convert_color4_vector2_id) {
        return read_convert_color4_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == convert_color4_vector3_id) {
        return read_convert_color4_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector4:
      if (nodedef == convert_color4_vector4_id) {
        return read_convert_color4_vector4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Float:
      if (nodedef == separate4_color4_id) {
        return read_separate4_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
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

void register_color4_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_color4_family};
  for (const char *id : {absval_color4_id,
                         ceil_color4_id,
                         floor_color4_id,
                         fract_color4_id,
                         round_color4_id,
                         sign_color4_id,
                         invert_color4_id,
                         invert_color4fa_id,
                         safepower_color4_id,
                         safepower_color4fa_id,
                         clamp_color4_id,
                         clamp_color4fa_id,
                         add_color4_id,
                         add_color4fa_id,
                         subtract_color4_id,
                         subtract_color4fa_id,
                         multiply_color4_id,
                         multiply_color4fa_id,
                         divide_color4_id,
                         divide_color4fa_id,
                         min_color4_id,
                         min_color4fa_id,
                         max_color4_id,
                         max_color4fa_id,
                         modulo_color4_id,
                         modulo_color4fa_id,
                         power_color4_id,
                         power_color4fa_id,
                         contrast_color4_id,
                         contrast_color4fa_id,
                         smoothstep_color4_id,
                         smoothstep_color4fa_id,
                         remap_color4_id,
                         remap_color4fa_id,
                         range_color4_id,
                         range_color4fa_id,
                         plus_color4_id,
                         minus_color4_id,
                         difference_color4_id,
                         burn_color4_id,
                         dodge_color4_id,
                         screen_color4_id,
                         overlay_color4_id,
                         disjointover_color4_id,
                         in_color4_id,
                         mask_color4_id,
                         matte_color4_id,
                         out_color4_id,
                         over_color4_id,
                         mix_color4_id,
                         mix_color4_color4_id,
                         inside_color4_id,
                         outside_color4_id,
                         convert_color4_color3_id,
                         convert_color4_vector2_id,
                         convert_color4_vector3_id,
                         convert_color4_vector4_id,
                         convert_vector4_color4_id,
                         convert_vector2_color4_id,
                         convert_vector3_color4_id,
                         convert_float_color4_id,
                         convert_boolean_color4_id,
                         convert_integer_color4_id,
                         convert_color3_color4_id,
                         combine2_color4cf_id,
                         combine4_color4_id,
                         separate4_color4_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
