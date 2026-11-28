/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <functional>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_defs.mtlx procedural2d ramps (see lower_ramps.cpp for the
 * family's lowering). The reader admits the two-endpoint lr/tb ramps, the
 * four-corner ramp4 siblings, and ND_ramp / ND_ramp_gradient with literal
 * controls (plus ND_ramp's and ND_ramp_gradient's per-pixel connected
 * texcoord / x routes). */
constexpr const char *ramplr_color3_id = "ND_ramplr_color3";
constexpr const char *ramptb_color3_id = "ND_ramptb_color3";
constexpr const char *ramplr_color4_id = "ND_ramplr_color4";
constexpr const char *ramptb_color4_id = "ND_ramptb_color4";
constexpr const char *ramplr_float_id = "ND_ramplr_float";
constexpr const char *ramptb_float_id = "ND_ramptb_float";
constexpr const char *ramplr_vector2_id = "ND_ramplr_vector2";
constexpr const char *ramptb_vector2_id = "ND_ramptb_vector2";
constexpr const char *ramplr_vector3_id = "ND_ramplr_vector3";
constexpr const char *ramptb_vector3_id = "ND_ramptb_vector3";
constexpr const char *ramplr_vector4_id = "ND_ramplr_vector4";
constexpr const char *ramptb_vector4_id = "ND_ramptb_vector4";
/* Full ND_ramp reader support is intentionally literal-only on the control
 * side: graph.cpp folds stdlib_ng.mtlx's exact Color4 ramp graph after
 * authenticating all scalar and color controls as literals. */
constexpr const char *ramp_id = "ND_ramp";
constexpr const char *ramp_gradient_id = "ND_ramp_gradient";
constexpr const char *ramp4_float_id = "ND_ramp4_float";
constexpr const char *ramp4_color3_id = "ND_ramp4_color3";
constexpr const char *ramp4_color4_id = "ND_ramp4_color4";
constexpr const char *ramp4_vector2_id = "ND_ramp4_vector2";
constexpr const char *ramp4_vector3_id = "ND_ramp4_vector3";
constexpr const char *ramp4_vector4_id = "ND_ramp4_vector4";
/* Synthesized constant carrier the color4 ramp endpoints fold through. */
constexpr const char *constant_color4_id = "ND_constant_color4";

bool is_scalar_ramp(const string &nodedef)
{
  return nodedef == ramplr_float_id || nodedef == ramptb_float_id;
}

bool is_color3_ramp(const string &nodedef)
{
  return nodedef == ramplr_color3_id || nodedef == ramptb_color3_id;
}

bool is_color4_ramp(const string &nodedef)
{
  return nodedef == ramplr_color4_id || nodedef == ramptb_color4_id;
}

bool is_vector2_ramp(const string &nodedef)
{
  return nodedef == ramplr_vector2_id || nodedef == ramptb_vector2_id;
}

bool is_vector3_ramp(const string &nodedef)
{
  return nodedef == ramplr_vector3_id || nodedef == ramptb_vector3_id;
}

bool is_vector4_ramp(const string &nodedef)
{
  return nodedef == ramplr_vector4_id || nodedef == ramptb_vector4_id;
}

/* OVRTX public exports carry ramp literals as static ND_combine4_color4 /
 * ND_constant_* producers. Fold exactly those (literal, unconnected, untimed
 * operands) back to the literal they carry. */
bool ramp_static_literal_input(const pxr::UsdShadeInput &input)
{
  return input && !input.HasConnectedSource() &&
         core_composed_connection_count(input.GetAttr()) == 0 &&
         input.GetAttr().GetNumTimeSamples() == 0 && input.GetAttr().HasAuthoredValueOpinion();
}

bool ramp_static_source(const pxr::UsdShadeInput &input,
                        pxr::UsdShadeShader *producer,
                        string *producer_id)
{
  if (!input || !input.HasConnectedSource() ||
      core_composed_connection_count(input.GetAttr()) != 1)
  {
    return false;
  }
  string ignored;
  pxr::TfToken id;
  if (!core_connected_shader(input, nullptr, producer, &ignored) || !producer->GetShaderId(&id)) {
    return false;
  }
  *producer_id = id.GetString();
  return true;
}

bool ramp_static_float(const pxr::UsdShadeInput &input, float *value)
{
  pxr::UsdShadeShader producer;
  string id;
  if (!ramp_static_source(input, &producer, &id) || id != "ND_constant_float") {
    return false;
  }
  const pxr::UsdShadeInput literal = producer.GetInput(pxr::TfToken("value"));
  return ramp_static_literal_input(literal) &&
         literal.GetTypeName() == pxr::SdfValueTypeNames->Float && literal.Get(value) &&
         std::isfinite(*value);
}

bool ramp_static_color4_at(const pxr::UsdShadeInput &input,
                           pxr::GfVec4f *value,
                           const int carrier_depth)
{
  pxr::UsdShadeShader producer;
  string id;
  if (carrier_depth > 4 || !ramp_static_source(input, &producer, &id)) {
    return false;
  }
  if (id == "ND_constant_color4") {
    const pxr::UsdShadeInput literal = producer.GetInput(pxr::TfToken("value"));
    if (!literal || literal.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      return false;
    }
    /* OVRTX exports also nest the carrier as
     * ND_constant_color4(value -> ND_combine4_color4(literals)); follow
     * that static chain (bounded) back to the literal it carries. */
    if (literal.HasConnectedSource()) {
      return ramp_static_color4_at(literal, value, carrier_depth + 1);
    }
    return ramp_static_literal_input(literal) && literal.Get(value) &&
           core_color4_is_finite(*value);
  }
  if (id != "ND_combine4_color4") {
    return false;
  }
  const char *names[] = {"in1", "in2", "in3", "in4"};
  for (int i = 0; i < 4; i++) {
    const pxr::UsdShadeInput literal = producer.GetInput(pxr::TfToken(names[i]));
    float component;
    if (!ramp_static_literal_input(literal) ||
        literal.GetTypeName() != pxr::SdfValueTypeNames->Float || !literal.Get(&component) ||
        !std::isfinite(component))
    {
      return false;
    }
    (*value)[i] = component;
  }
  return producer.GetInputs().size() == 4;
}

bool ramp_static_color4(const pxr::UsdShadeInput &input, pxr::GfVec4f *value)
{
  return ramp_static_color4_at(input, value, 0);
}

/* The bodies below are each typed read_*_output() chain's ramp branch,
 * specialized to the ramps (the splits that shared some of the fused
 * branches keep their arms in usdshade_reader.cpp until their own family
 * moves): chain-local services became the core_* forwarders, the chain's
 * shader-local maps/sets became the ReadContext members the dispatch hook
 * wires, and `return finish(x)` became `return x` (the hook applies the
 * chain's finish()). */

/* Vector4 chain branch for ramplr/ramptb_vector4. */
bool read_vector4_ramp_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = nodedef == ramptb_vector4_id;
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
    if (name != first_name && name != second_name && name != "texcoord") {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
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

/* Vector4 chain branch for ND_ramp4_vector4. */
bool read_vector4_ramp4_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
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
  for (const char *input_name : {"valuetl", "valuetr", "valuebl", "valuebr"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec4f value(0.0f, 0.0f, 0.0f, 0.0f);
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float4 ||
          value_input.HasConnectedSource() || !value_input.Get(&value) ||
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

/* Color4 chain branch for ND_ramp. */
bool read_ramp_shader(const pxr::UsdShadeShader &source,
                      const string &nodedef,
                      const string &shader_path,
                      const ReadContext &ctx,
                      Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node ramp;
  ramp.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  ramp.nodedef = nodedef;
  if (!core_shader_has_exact_signature(
          source,
          {"texcoord",  "type",   "interpolation", "num_intervals", "interval1",  "color1",
           "interval2", "color2", "interval3",     "color3",        "interval4",  "color4",
           "interval5", "color5", "interval6",     "color6",        "interval7",  "color7",
           "interval8", "color8", "interval9",     "color9",        "interval10", "color10"},
          {"out"},
          error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Color4f)
  {
    core_set_error(error_message,
                   string(ramp_id) + " does not match its exact MaterialX signature");
    return false;
  }
  const pxr::UsdShadeInput texcoord = source.GetInput(pxr::TfToken("texcoord"));
  const bool texcoord_unvalued = !texcoord ||
                                 (texcoord.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
                                  texcoord.GetAttr().GetNumTimeSamples() == 0 &&
                                  !texcoord.GetAttr().HasAuthoredValueOpinion() &&
                                  !texcoord.GetAttr().HasAuthoredConnections() &&
                                  core_composed_connection_count(texcoord.GetAttr()) == 0);
  if (texcoord_unvalued ||
      (texcoord && texcoord.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
       texcoord.HasConnectedSource()))
  {
    /* A connected texcoord lowers to a per-pixel math-node expansion of
     * NG_ramp (lower_ramps.cpp); an omitted/unvalued texcoord is the UV0
     * coordinate (defaultgeomprop="UV0") on the same per-pixel route. */
    std::unordered_set<string> active_texcoord_shaders;
    if (!core_read_vector2_operand(source,
                                   nodedef,
                                   "texcoord",
                                   graph,
                                   &ramp,
                                   &active_texcoord_shaders,
                                   ctx.depth + 1,
                                   error_message))
    {
      return false;
    }
  }
  else {
    pxr::GfVec2f texcoord_value;
    if (!texcoord || texcoord.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
        !texcoord.Get(&texcoord_value) || !std::isfinite(texcoord_value[0]) ||
        !std::isfinite(texcoord_value[1]))
    {
      core_set_error(error_message,
                     string(ramp_id) + " requires literal finite vector2 input 'texcoord'");
      return false;
    }
    ramp.vector2_inputs["texcoord"] = make_float2(texcoord_value[0], texcoord_value[1]);
  }
  for (const char *name : {"type", "interpolation", "num_intervals"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
    if (value_input && value_input.GetTypeName() == pxr::SdfValueTypeNames->Int &&
        value_input.HasConnectedSource())
    {
      string ignored;
      int value = 0;
      if (core_read_uniform_integer_selector(value_input, ramp_id, name, &value, &ignored)) {
        ramp.int_inputs[name] = value;
        continue;
      }
    }
    if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        value_input.HasConnectedSource() || !value_input.Get(&ramp.int_inputs[name]))
    {
      core_set_error(error_message,
                     string(ramp_id) + " requires literal integer input '" + name + "'");
      return false;
    }
  }
  /* The three selector keys were all inserted by the loop above, so the
   * plain map reads below cannot insert (an unguarded throwing accessor here
   * would abort the renderer instead). */
  if (ramp.int_inputs["type"] < 0 || ramp.int_inputs["type"] > 3 ||
      ramp.int_inputs["interpolation"] < 0 || ramp.int_inputs["interpolation"] > 2 ||
      ramp.int_inputs["num_intervals"] < 2 || ramp.int_inputs["num_intervals"] > 10)
  {
    core_set_error(error_message,
                   string(ramp_id) +
                       " requires type 0..3, interpolation 0..2, and num_intervals 2..10");
    return false;
  }
  for (int index = 1; index <= 10; index++) {
    const string interval_name = "interval" + std::to_string(index);
    const pxr::UsdShadeInput interval_input = source.GetInput(pxr::TfToken(interval_name));
    float folded_interval = 0.0f;
    if (interval_input && interval_input.GetTypeName() == pxr::SdfValueTypeNames->Float &&
        ramp_static_float(interval_input, &folded_interval))
    {
      ramp.inputs[interval_name] = folded_interval;
    }
    else if (!interval_input || interval_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
             interval_input.HasConnectedSource() ||
             !interval_input.Get(&ramp.inputs[interval_name]) ||
             !std::isfinite(ramp.inputs[interval_name]))
    {
      core_set_error(error_message,
                     string(ramp_id) + " requires literal finite float input '" + interval_name +
                         "'");
      return false;
    }
    const string color_name = "color" + std::to_string(index);
    const pxr::UsdShadeInput color_input = source.GetInput(pxr::TfToken(color_name));
    pxr::GfVec4f color;
    const bool folded_color = color_input &&
                              color_input.GetTypeName() == pxr::SdfValueTypeNames->Color4f &&
                              ramp_static_color4(color_input, &color);
    if (!folded_color &&
        (!color_input || color_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
         color_input.HasConnectedSource() || !color_input.Get(&color) ||
         !core_color4_is_finite(color)))
    {
      core_set_error(error_message,
                     string(ramp_id) + " requires literal finite color4 input '" + color_name +
                         "'");
      return false;
    }
    ramp.float4_inputs[color_name] = make_float4(color[0], color[1], color[2], color[3]);
  }
  /* A static (literal) texcoord evaluates NG_ramp exactly for any interval
   * order in lower_ramps.cpp; only the per-pixel route needs increasing
   * active intervals. */
  for (int index = 1;
       ramp.links.contains("texcoord") && index < ramp.int_inputs["num_intervals"];
       index++)
  {
    if (ramp.inputs["interval" + std::to_string(index)] >=
        ramp.inputs["interval" + std::to_string(index + 1)])
    {
      core_set_error(error_message, string(ramp_id) + " requires increasing active intervals");
      return false;
    }
  }
  ramp.outputs["out"] = Type::Color4;
  *result = {ramp.name, "out", Type::Color4};
  if (ctx.emitted_shaders) {
    ctx.emitted_shaders->emplace(shader_path, ramp.name);
  }
  graph->nodes.push_back(std::move(ramp));
  return true;
}

/* Color4 chain branch for ND_ramp_gradient. */
bool read_ramp_gradient_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node gradient;
  gradient.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  gradient.nodedef = nodedef;
  if (!core_shader_has_exact_signature(source,
                                       {"x",
                                        "interval1",
                                        "interval2",
                                        "color1",
                                        "color2",
                                        "interpolation",
                                        "prev_color",
                                        "interval_num",
                                        "num_intervals"},
                                       {"out"},
                                       error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Color4f)
  {
    core_set_error(error_message,
                   string(ramp_gradient_id) + " does not match its exact MaterialX signature");
    return false;
  }
  /* x may be connected (per-pixel route in lower_ramps.cpp); every other
   * control is a literal or a static ND_constant_* / combine4 carrier folded
   * back to its literal (as ND_ramp). */
  for (const char *name : {"x", "interval1", "interval2"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
    float folded = 0.0f;
    if (value_input && value_input.GetTypeName() == pxr::SdfValueTypeNames->Float &&
        ramp_static_float(value_input, &folded))
    {
      gradient.inputs[name] = folded;
      continue;
    }
    if (string(name) == "x" && value_input &&
        value_input.GetTypeName() == pxr::SdfValueTypeNames->Float &&
        value_input.HasConnectedSource())
    {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> emitted_x_color4_shaders;
      if (!core_read_float_operand(source,
                                   nodedef,
                                   "x",
                                   graph,
                                   &gradient,
                                   &active_float_shaders,
                                   &emitted_float_shaders,
                                   &emitted_x_color4_shaders,
                                   ctx.depth + 1,
                                   error_message))
      {
        return false;
      }
      continue;
    }
    if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        value_input.HasConnectedSource() || !value_input.Get(&gradient.inputs[name]) ||
        !std::isfinite(gradient.inputs[name]))
    {
      core_set_error(error_message,
                     string(ramp_gradient_id) + " requires literal finite float input '" + name +
                         "'");
      return false;
    }
  }
  for (const char *name : {"interpolation", "interval_num", "num_intervals"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
    if (value_input && value_input.GetTypeName() == pxr::SdfValueTypeNames->Int &&
        value_input.HasConnectedSource())
    {
      string ignored;
      int value = 0;
      if (core_read_uniform_integer_selector(
              value_input, ramp_gradient_id, name, &value, &ignored))
      {
        gradient.int_inputs[name] = value;
        continue;
      }
    }
    if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        value_input.HasConnectedSource() || !value_input.Get(&gradient.int_inputs[name]))
    {
      core_set_error(error_message,
                     string(ramp_gradient_id) + " requires literal integer input '" + name + "'");
      return false;
    }
  }
  /* NG_ramp_gradient is defined for any interval order and any integer
   * interpolation/interval counts (lower_ramps.cpp evaluates it exactly);
   * graph validate() refuses only the linear interval1 == interval2 0/0. */
  for (const char *name : {"color1", "color2", "prev_color"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
    pxr::GfVec4f value;
    const bool folded_color = value_input &&
                              value_input.GetTypeName() == pxr::SdfValueTypeNames->Color4f &&
                              ramp_static_color4(value_input, &value);
    if (!folded_color &&
        (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
         value_input.HasConnectedSource() || !value_input.Get(&value) ||
         !core_color4_is_finite(value)))
    {
      core_set_error(error_message,
                     string(ramp_gradient_id) + " requires literal finite color4 input '" + name +
                         "'");
      return false;
    }
    gradient.float4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
  }
  gradient.outputs["out"] = Type::Color4;
  *result = {gradient.name, "out", Type::Color4};
  if (ctx.emitted_shaders) {
    ctx.emitted_shaders->emplace(shader_path, gradient.name);
  }
  graph->nodes.push_back(std::move(gradient));
  return true;
}

/* Color4 chain branch for ramplr/ramptb_color4. */
bool read_color4_ramp_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = nodedef == ramptb_color4_id;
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
    if (name != first_name && name != second_name && name != "texcoord") {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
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

/* Color4 chain branch for ND_ramp4_color4. */
bool read_color4_ramp4_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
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
  for (const char *input_name : {"valuetl", "valuetr", "valuebl", "valuebr"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec4f value(0.0f, 0.0f, 0.0f, 0.0f);
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
          value_input.HasConnectedSource() || !value_input.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(error_message,
                       nodedef + " requires literal finite color4 input '" + input_name + "'");
        return false;
      }
    }
    ramp.float4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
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

/* Color3 chain branch for ramplr/ramptb_color3. The original fused
 * ramp/split branch validated the output prim only on the split arm, so the
 * ramp specialization keeps no output check. */
bool read_color3_ramp_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = nodedef == ramptb_color3_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  Node ramp;
  ramp.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  ramp.nodedef = nodedef;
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

/* Color3 chain branch for ND_ramp4_color3. */
bool read_color3_ramp4_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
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
  for (const char *input_name : {"valuetl", "valuetr", "valuebl", "valuebr"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec3f value(0.0f, 0.0f, 0.0f);
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
          value_input.HasConnectedSource() || !value_input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(error_message,
                       nodedef + " requires literal finite color3 input '" + input_name + "'");
        return false;
      }
    }
    ramp.color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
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

/* Color3 chain branch for ramplr/ramptb_float: scalar ramps are legal color
 * operands there and produce a Float link from the color chain, exactly as
 * the branch they replace did. */
bool read_scalar_ramp_color_chain_shader(const pxr::UsdShadeShader &source,
                                         const string &nodedef,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  const bool top_to_bottom = nodedef == ramptb_float_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  Node ramp;
  ramp.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString(), shader_path);
  ramp.nodedef = nodedef;
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    float value = 0.0f;
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(error_message, nodedef + " requires float input '" + input_name + "'");
        return false;
      }
      if (value_input.HasConnectedSource()) {
        Link value_link;
        /* The color chain's 7-argument read_float_output wrapper passed its
         * emitted_color4_shaders map as the float chain's emitted-node memo
         * and gave the recursion a fresh color4 memo; reproduce that
         * expansion exactly (name-checked: ctx.emitted_color4_shaders is the
         * color chain's color4 memo). */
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
   * often authored as a plain vector2 literal rather than a connection.
   * Requiring a link here is what kept every ramp node from lowering. */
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

/* Vector2 chain branch for ramplr/ramptb_vector2. The chain prepared its
 * node (name/nodedef/"out") before dispatching and recorded nothing;
 * reproduce that preparation and its result/push tail here. */
bool read_vector2_ramp_shader(const pxr::UsdShadeShader &source,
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
  const bool top_to_bottom = nodedef == ramptb_vector2_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec2f value(0.0f, 0.0f);
    if (value_input) {
      if (value_input.HasConnectedSource() ||
          core_composed_connection_count(value_input.GetAttr()) != 0 ||
          value_input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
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

/* Vector2 chain branch for ND_ramp4_vector2. */
bool read_vector2_ramp4_shader(const pxr::UsdShadeShader &source,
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
  for (const char *input_name : {"valuetl", "valuetr", "valuebl", "valuebr"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec2f value(0.0f, 0.0f);
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
          value_input.HasConnectedSource() || !value_input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]))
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

/* Float chain branch for ND_ramp4_float. The chain's recorded else-if
 * section finished every branch through a shared tail that set the output,
 * memoized the node under the chain's emitted key, and pushed it; the two
 * float handlers below reproduce that tail through the ReadContext's float
 * section members. */
bool read_scalar_ramp4_float_chain_shader(const pxr::UsdShadeShader &source,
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
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, nodedef + " requires exactly one float output 'out'");
    return false;
  }
  for (const char *input_name : {"valuetl", "valuetr", "valuebl", "valuebr"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    float value = 0.0f;
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          value_input.HasConnectedSource() || !value_input.Get(&value) || !std::isfinite(value))
      {
        core_set_error(error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
    }
    node.inputs[input_name] = value;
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
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  if (ctx.float_emitted_shaders && ctx.float_emitted_key) {
    ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  }
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Float chain branch for ramplr/ramptb_float. Ramps produce a float, so they
 * must be recognized on the same recursive path as other scalar producers
 * (rather than only at a top-level input). */
bool read_scalar_ramp_float_chain_shader(const pxr::UsdShadeShader &source,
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
  const bool top_to_bottom = nodedef == ramptb_float_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    /* Keep ramp endpoints on their existing literal route. */
    float value = 0.0f;
    if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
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

/* Vector3 chain branch for ramplr/ramptb_vector3. */
bool read_vector3_ramp_shader(const pxr::UsdShadeShader &source,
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
  const bool top_to_bottom = nodedef == ramptb_vector3_id;
  const char *first_name = top_to_bottom ? "valuet" : "valuel";
  const char *second_name = top_to_bottom ? "valueb" : "valuer";
  for (const char *input_name : {first_name, second_name}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec3f value(0.0f, 0.0f, 0.0f);
    if (value_input) {
      if (value_input.HasConnectedSource() ||
          core_composed_connection_count(value_input.GetAttr()) != 0 ||
          value_input.GetTypeName() != pxr::SdfValueTypeNames->Float3 ||
          !value_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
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

/* Vector3 chain branch for ND_ramp4_vector3. */
bool read_vector3_ramp4_shader(const pxr::UsdShadeShader &source,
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
  for (const char *input_name : {"valuetl", "valuetr", "valuebl", "valuebr"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec3f value(0.0f, 0.0f, 0.0f);
    if (value_input) {
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float3 ||
          value_input.HasConnectedSource() || !value_input.Get(&value) ||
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

/* The registry entry: each typed chain's ramp branches, dispatched by the
 * calling chain's output type. A ramp id reaching a chain that had no branch
 * for it fell through to that chain's unsupported-node tail; the per-type
 * else arms reproduce those tails verbatim. */
bool read_ramps(const pxr::UsdShadeShader &source,
                const string &nodedef,
                const string &shader_path,
                const Type output_type,
                const ReadContext &ctx,
                Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (is_vector4_ramp(nodedef)) {
        return read_vector4_ramp_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == ramp4_vector4_id) {
        return read_vector4_ramp4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (nodedef == ramp_id) {
        return read_ramp_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == ramp_gradient_id) {
        return read_ramp_gradient_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color4_ramp(nodedef)) {
        return read_color4_ramp_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == ramp4_color4_id) {
        return read_color4_ramp4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (is_color3_ramp(nodedef)) {
        return read_color3_ramp_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == ramp4_color3_id) {
        return read_color3_ramp4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_scalar_ramp(nodedef)) {
        return read_scalar_ramp_color_chain_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (is_vector2_ramp(nodedef)) {
        return read_vector2_ramp_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == ramp4_vector2_id) {
        return read_vector2_ramp4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (nodedef == ramp4_float_id) {
        return read_scalar_ramp4_float_chain_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_scalar_ramp(nodedef)) {
        return read_scalar_ramp_float_chain_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (is_vector3_ramp(nodedef)) {
        return read_vector3_ramp_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == ramp4_vector3_id) {
        return read_vector3_ramp4_shader(source, nodedef, shader_path, ctx, result);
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

void register_ramps_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_ramps};
  for (const char *id : {ramplr_color3_id, ramptb_color3_id, ramplr_color4_id,
                         ramptb_color4_id, ramplr_float_id,   ramptb_float_id,
                         ramplr_vector2_id, ramptb_vector2_id, ramplr_vector3_id,
                         ramptb_vector3_id, ramplr_vector4_id, ramptb_vector4_id,
                         ramp_id,           ramp_gradient_id,  ramp4_float_id,
                         ramp4_color3_id,   ramp4_color4_id,   ramp4_vector2_id,
                         ramp4_vector3_id,  ramp4_vector4_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
