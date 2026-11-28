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

/* MaterialX vector2/vector3/vector4 component-math readers (the UsdShade
 * mirror of lower_math_vector.cpp and lower_math_vector4.cpp, plus the
 * vector remap/range/smoothstep readers mirroring lower_math_range.cpp and
 * lower_math_smoothstep.cpp): the fused binary/unary/FA vector math, atan2,
 * modulo, invert, smoothstep, clamp, and remap/range branches of the three
 * vector chains. The norm/metric/cross/reflect/refract/rotate/transform
 * members live in read_vector.cpp (phase3j). */
constexpr const char *safepower_vector2_id = "ND_safepower_vector2";
constexpr const char *multiply_vector2_fa_id = "ND_multiply_vector2FA";
constexpr const char *add_vector2_fa_id = "ND_add_vector2FA";
constexpr const char *subtract_vector2_fa_id = "ND_subtract_vector2FA";
constexpr const char *safepower_vector2_fa_id = "ND_safepower_vector2FA";
constexpr const char *invert_vector2_id = "ND_invert_vector2";
constexpr const char *invert_vector2_fa_id = "ND_invert_vector2FA";
constexpr const char *smoothstep_vector2_id = "ND_smoothstep_vector2";
constexpr const char *smoothstep_vector2_fa_id = "ND_smoothstep_vector2FA";
constexpr const char *clamp_vector2_id = "ND_clamp_vector2";
constexpr const char *clamp_vector2fa_id = "ND_clamp_vector2FA";
constexpr const char *remap_vector2_id = "ND_remap_vector2";
constexpr const char *remap_vector2fa_id = "ND_remap_vector2FA";
constexpr const char *range_vector2_id = "ND_range_vector2";
constexpr const char *range_vector2fa_id = "ND_range_vector2FA";
constexpr const char *absval_vector3_id = "ND_absval_vector3";
constexpr const char *floor_vector3_id = "ND_floor_vector3";
constexpr const char *ceil_vector3_id = "ND_ceil_vector3";
constexpr const char *fract_vector3_id = "ND_fract_vector3";
constexpr const char *sin_vector3_id = "ND_sin_vector3";
constexpr const char *cos_vector3_id = "ND_cos_vector3";
constexpr const char *tan_vector3_id = "ND_tan_vector3";
constexpr const char *sign_vector3_id = "ND_sign_vector3";
constexpr const char *acos_vector3_id = "ND_acos_vector3";
constexpr const char *asin_vector3_id = "ND_asin_vector3";
constexpr const char *exp_vector3_id = "ND_exp_vector3";
constexpr const char *ln_vector3_id = "ND_ln_vector3";
constexpr const char *sqrt_vector3_id = "ND_sqrt_vector3";
constexpr const char *min_vector3_id = "ND_min_vector3";
constexpr const char *max_vector3_id = "ND_max_vector3";
constexpr const char *safepower_vector3_id = "ND_safepower_vector3";
constexpr const char *multiply_vector3_fa_id = "ND_multiply_vector3FA";
constexpr const char *add_vector3_fa_id = "ND_add_vector3FA";
constexpr const char *subtract_vector3_fa_id = "ND_subtract_vector3FA";
constexpr const char *safepower_vector3_fa_id = "ND_safepower_vector3FA";
constexpr const char *invert_vector3_id = "ND_invert_vector3";
constexpr const char *invert_vector3_fa_id = "ND_invert_vector3FA";
constexpr const char *smoothstep_vector3_id = "ND_smoothstep_vector3";
constexpr const char *smoothstep_vector3_fa_id = "ND_smoothstep_vector3FA";
constexpr const char *clamp_vector3_id = "ND_clamp_vector3";
constexpr const char *clamp_vector3fa_id = "ND_clamp_vector3FA";
constexpr const char *remap_vector3_id = "ND_remap_vector3";
constexpr const char *remap_vector3fa_id = "ND_remap_vector3FA";
constexpr const char *range_vector3_id = "ND_range_vector3";
constexpr const char *range_vector3fa_id = "ND_range_vector3FA";
constexpr const char *add_vector4_id = "ND_add_vector4";
constexpr const char *subtract_vector4_id = "ND_subtract_vector4";
constexpr const char *multiply_vector4_id = "ND_multiply_vector4";
constexpr const char *divide_vector4_id = "ND_divide_vector4";
constexpr const char *add_vector4fa_id = "ND_add_vector4FA";
constexpr const char *subtract_vector4fa_id = "ND_subtract_vector4FA";
constexpr const char *multiply_vector4fa_id = "ND_multiply_vector4FA";
constexpr const char *divide_vector4fa_id = "ND_divide_vector4FA";
constexpr const char *min_vector4_id = "ND_min_vector4";
constexpr const char *max_vector4_id = "ND_max_vector4";
constexpr const char *modulo_vector4_id = "ND_modulo_vector4";
constexpr const char *power_vector4_id = "ND_power_vector4";
constexpr const char *min_vector4fa_id = "ND_min_vector4FA";
constexpr const char *max_vector4fa_id = "ND_max_vector4FA";
constexpr const char *modulo_vector4fa_id = "ND_modulo_vector4FA";
constexpr const char *power_vector4fa_id = "ND_power_vector4FA";
constexpr const char *absval_vector4_id = "ND_absval_vector4";
constexpr const char *ceil_vector4_id = "ND_ceil_vector4";
constexpr const char *floor_vector4_id = "ND_floor_vector4";
constexpr const char *fract_vector4_id = "ND_fract_vector4";
constexpr const char *round_vector4_id = "ND_round_vector4";
constexpr const char *sign_vector4_id = "ND_sign_vector4";
constexpr const char *sin_vector4_id = "ND_sin_vector4";
constexpr const char *cos_vector4_id = "ND_cos_vector4";
constexpr const char *tan_vector4_id = "ND_tan_vector4";
constexpr const char *asin_vector4_id = "ND_asin_vector4";
constexpr const char *acos_vector4_id = "ND_acos_vector4";
constexpr const char *atan2_vector4_id = "ND_atan2_vector4";
constexpr const char *sqrt_vector4_id = "ND_sqrt_vector4";
constexpr const char *ln_vector4_id = "ND_ln_vector4";
constexpr const char *exp_vector4_id = "ND_exp_vector4";
constexpr const char *invert_vector4_id = "ND_invert_vector4";
constexpr const char *invert_vector4fa_id = "ND_invert_vector4FA";
constexpr const char *safepower_vector4_id = "ND_safepower_vector4";
constexpr const char *safepower_vector4fa_id = "ND_safepower_vector4FA";
constexpr const char *clamp_vector4_id = "ND_clamp_vector4";
constexpr const char *clamp_vector4fa_id = "ND_clamp_vector4FA";
constexpr const char *smoothstep_vector4_id = "ND_smoothstep_vector4";
constexpr const char *smoothstep_vector4_fa_id = "ND_smoothstep_vector4FA";
constexpr const char *remap_vector4_id = "ND_remap_vector4";
constexpr const char *remap_vector4fa_id = "ND_remap_vector4FA";
constexpr const char *range_vector4_id = "ND_range_vector4";
constexpr const char *range_vector4fa_id = "ND_range_vector4FA";

/* Family-domain predicates MOVED from usdshade_reader.cpp (every caller was
 * a branch this file's handlers replace). */
bool vector4_smoothstep_type(const string &nodedef, bool *scalar_edges)
{
  if (nodedef == smoothstep_vector4_id) {
    if (scalar_edges) {
      *scalar_edges = false;
    }
    return true;
  }
  if (nodedef == smoothstep_vector4_fa_id) {
    if (scalar_edges) {
      *scalar_edges = true;
    }
    return true;
  }
  return false;
}

bool is_linear_range_vector4(const string &nodedef)
{
  return nodedef == remap_vector4_id || nodedef == remap_vector4fa_id ||
         nodedef == range_vector4_id || nodedef == range_vector4fa_id;
}

/* REDUCED copy of usdshade_reader.cpp's linear_range_uses_scalar_bounds:
 * only the vector2 and vector4 remap/range handlers in this file reach it,
 * so the color3FA/color4FA/vector3FA terms of the original are unreachable
 * here and are not copied (read_color4.cpp carries the color4FA pair the
 * same way). */
bool linear_range_uses_scalar_bounds(const string &nodedef)
{
  return nodedef == remap_vector2fa_id || nodedef == range_vector2fa_id ||
         nodedef == remap_vector4fa_id || nodedef == range_vector4fa_id;
}

bool is_vector4_math(const string &nodedef)
{
  return nodedef == add_vector4_id || nodedef == subtract_vector4_id ||
         nodedef == multiply_vector4_id || nodedef == divide_vector4_id ||
         nodedef == min_vector4_id || nodedef == max_vector4_id || nodedef == modulo_vector4_id ||
         nodedef == power_vector4_id || nodedef == add_vector4fa_id ||
         nodedef == subtract_vector4fa_id || nodedef == multiply_vector4fa_id ||
         nodedef == divide_vector4fa_id || nodedef == min_vector4fa_id ||
         nodedef == max_vector4fa_id || nodedef == modulo_vector4fa_id ||
         nodedef == power_vector4fa_id || nodedef == absval_vector4_id ||
         nodedef == ceil_vector4_id || nodedef == floor_vector4_id ||
         nodedef == fract_vector4_id || nodedef == round_vector4_id ||
         nodedef == sign_vector4_id || nodedef == sin_vector4_id || nodedef == cos_vector4_id ||
         nodedef == tan_vector4_id || nodedef == asin_vector4_id || nodedef == acos_vector4_id ||
         nodedef == atan2_vector4_id || nodedef == sqrt_vector4_id || nodedef == ln_vector4_id ||
         nodedef == exp_vector4_id || nodedef == invert_vector4_id ||
         nodedef == invert_vector4fa_id || nodedef == safepower_vector4_id ||
         nodedef == safepower_vector4fa_id;
}

bool vector4_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == add_vector4fa_id || nodedef == subtract_vector4fa_id ||
         nodedef == multiply_vector4fa_id || nodedef == divide_vector4fa_id ||
         nodedef == min_vector4fa_id || nodedef == max_vector4fa_id ||
         nodedef == modulo_vector4fa_id || nodedef == power_vector4fa_id ||
         nodedef == invert_vector4fa_id || nodedef == safepower_vector4fa_id;
}

bool is_vector4_unary_math(const string &nodedef)
{
  return nodedef == fract_vector4_id || nodedef == absval_vector4_id ||
         nodedef == floor_vector4_id || nodedef == ceil_vector4_id ||
         nodedef == round_vector4_id || nodedef == sign_vector4_id || nodedef == sin_vector4_id ||
         nodedef == cos_vector4_id || nodedef == tan_vector4_id || nodedef == asin_vector4_id ||
         nodedef == acos_vector4_id || nodedef == sqrt_vector4_id || nodedef == ln_vector4_id ||
         nodedef == exp_vector4_id;
}

bool is_vector4_math_or_clamp(const string &nodedef)
{
  return is_vector4_unary_math(nodedef) || is_vector4_math(nodedef) ||
         nodedef == clamp_vector4_id || nodedef == clamp_vector4fa_id;
}

/* Checked lookup for a key the handler itself just filled (the insert-
 * then-read replacement for the raw map lookup idiom). */
template<class Map>
const typename Map::mapped_type *find_value(const Map &map, const string &key)
{
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

/* MOVED from usdshade_reader.cpp (both callers were the vector2/vector3
 * modulo branches this file's handlers replace). */
bool read_modulo_vector_operands(const pxr::UsdShadeShader &shader,
                                 const string &nodedef,
                                 Graph *graph,
                                 Node *node,
                                 std::unordered_set<string> *active_shaders,
                                 const int depth,
                                 string *error_message)
{
  const bool vector3 = nodedef == "ND_modulo_vector3" || nodedef == "ND_modulo_vector3FA";
  const bool scalar_divisor = nodedef == "ND_modulo_vector2FA" || nodedef == "ND_modulo_vector3FA";
  if (!vector3 && nodedef != "ND_modulo_vector2" && nodedef != "ND_modulo_vector2FA")
    return false;
  const auto output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || shader.GetOutputs().size() != 1 ||
      (vector3 ? !core_is_usd_vector3_type(output.GetTypeName()) :
                 output.GetTypeName() != pxr::SdfValueTypeNames->Float2))
  {
    core_set_error(error_message, nodedef + " requires one correctly typed output 'out'");
    return false;
  }
  for (const auto &input : shader.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "in1" && name != "in2") {
      core_set_error(error_message, nodedef + " has an unsupported input role '" + name + "'");
      return false;
    }
  }
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  for (const char *name : {"in1", "in2"}) {
    const bool divisor = string(name) == "in2";
    const bool scalar = scalar_divisor && divisor;
    const auto store_uniform = [&](const float value) {
      if (scalar)
        node->inputs[name] = value;
      else if (vector3)
        node->vector3_inputs[name] = make_float3(value, value, value);
      else
        node->vector2_inputs[name] = make_float2(value, value);
    };
    const auto input = shader.GetInput(pxr::TfToken(name));
    if (!input) {
      store_uniform(divisor ? 1.0f : 0.0f);
      continue;
    }
    const bool correct_type = scalar  ? input.GetTypeName() == pxr::SdfValueTypeNames->Float :
                              vector3 ? core_is_usd_vector3_type(input.GetTypeName()) :
                                        input.GetTypeName() == pxr::SdfValueTypeNames->Float2;
    if (!correct_type) {
      core_set_error(error_message, nodedef + " has an incorrectly typed input '" + name + "'");
      return false;
    }
    const auto attr = input.GetAttr();
    pxr::SdfPathVector connections;
    const bool resolved = attr.GetConnections(&connections);
    if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
        (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
    {
      core_set_error(error_message, nodedef + " has time samples or an invalid input connection");
      return false;
    }
    if (attr.HasAuthoredValueOpinion()) {
      pxr::VtValue value;
      if (!attr.Get(&value)) {
        core_set_error(error_message, nodedef + " has a blocked input value");
        return false;
      }
    }
    if (!connections.empty()) {
      Link link;
      const bool read =
          scalar ?
              core_read_float_output(input,
                                     graph,
                                     &link,
                                     &active_float_shaders,
                                     &emitted_float_shaders,
                                     depth + 1,
                                     error_message) :
          vector3 ? core_read_vector3_output(
                        input, graph, &link, active_shaders, depth + 1, error_message) :
                    core_read_vector2_output(
                        input, graph, &link, active_shaders, depth + 1, error_message);
      if (!read)
        return false;
      node->links[name] = link;
      continue;
    }
    if (!attr.HasAuthoredValueOpinion()) {
      store_uniform(divisor ? 1.0f : 0.0f);
      continue;
    }
    if (scalar) {
      float value;
      if (!input.Get(&value) || !std::isfinite(value)) {
        core_set_error(error_message,
                       nodedef + " requires a finite literal or connected float input '" + name +
                           "'");
        return false;
      }
      node->inputs[name] = value;
    }
    else if (vector3) {
      pxr::GfVec3f value;
      if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(error_message,
                       nodedef + " requires a finite literal or connected vector3 input '" +
                           name + "'");
        return false;
      }
      node->vector3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
    else {
      pxr::GfVec2f value;
      if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(error_message,
                       nodedef + " requires a finite literal or connected vector2 input '" +
                           name + "'");
        return false;
      }
      node->vector2_inputs[name] = make_float2(value[0], value[1]);
    }
  }
  return true;
}

/* MOVED from usdshade_reader.cpp (both callers were the vector2/vector3
 * linked-bounds remap branches this file's handlers replace). */
bool inspect_remap4_sdk_default(const pxr::UsdShadeShader &shader,
                                const string &nodedef,
                                const char *role,
                                bool *use_default,
                                float *default_value,
                                string *error_message)
{
  const bool vector2 = nodedef == remap_vector2_id || nodedef == remap_vector2fa_id;
  const bool vector3 = nodedef == remap_vector3_id || nodedef == remap_vector3fa_id;
  const bool scalar_bounds = nodedef == remap_vector2fa_id || nodedef == remap_vector3fa_id;
  const auto output = shader.GetOutput(pxr::TfToken("out"));
  if ((!vector2 && !vector3) || !output || shader.GetOutputs().size() != 1 ||
      (vector2 ? output.GetTypeName() != pxr::SdfValueTypeNames->Float2 :
                 !core_is_usd_vector3_type(output.GetTypeName())))
  {
    core_set_error(error_message, nodedef + " requires one correctly typed vector output 'out'");
    return false;
  }
  for (const auto &input : shader.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "in" && name != "inlow" && name != "inhigh" && name != "outlow" &&
        name != "outhigh")
    {
      core_set_error(error_message, nodedef + " has an unsupported input role '" + name + "'");
      return false;
    }
    const bool scalar = scalar_bounds && name != "in";
    if (scalar  ? input.GetTypeName() != pxr::SdfValueTypeNames->Float :
        vector2 ? input.GetTypeName() != pxr::SdfValueTypeNames->Float2 :
                  !core_is_usd_vector3_type(input.GetTypeName()))
    {
      core_set_error(error_message, nodedef + " has an incorrectly typed input '" + name + "'");
      return false;
    }
  }
  const auto input = shader.GetInput(pxr::TfToken(role));
  *default_value = string(role).find("high") != string::npos ? 1.0f : 0.0f;
  *use_default = !input;
  if (!input)
    return true;
  const auto attr = input.GetAttr();
  pxr::SdfPathVector connections;
  const bool resolved = attr.GetConnections(&connections);
  if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
      (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
  {
    core_set_error(error_message, nodedef + " has time samples or an invalid input connection");
    return false;
  }
  if (attr.HasAuthoredValueOpinion()) {
    pxr::VtValue value;
    if (!attr.Get(&value)) {
      core_set_error(error_message, nodedef + " has a blocked input value");
      return false;
    }
  }
  if (connections.empty() && attr.HasAuthoredValueOpinion()) {
    bool finite;
    if (scalar_bounds && string(role) != "in") {
      float value;
      finite = input.Get(&value) && std::isfinite(value);
    }
    else if (vector2) {
      pxr::GfVec2f value;
      finite = input.Get(&value) && std::isfinite(value[0]) && std::isfinite(value[1]);
    }
    else {
      pxr::GfVec3f value;
      finite = input.Get(&value) && std::isfinite(value[0]) && std::isfinite(value[1]) &&
               std::isfinite(value[2]);
    }
    if (!finite) {
      core_set_error(error_message, nodedef + " requires finite literal input '" + role + "'");
      return false;
    }
  }
  *use_default = connections.empty() && !attr.HasAuthoredValueOpinion();
  return true;
}

/* --- Vector2 chain branches. The chain's shared commit tail is reproduced
 * at the bottom of each handler. --- */

bool read_modulo_vector2_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  if (!read_modulo_vector_operands(
          source, nodedef, graph, &node, ctx.active_shaders, ctx.depth, ctx.error_message))
    return false;
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector2_binary_math_shader(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  for (const char *name : {"in1", "in2"}) {
    const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(name));
    /* Exact SDK divide defaults only; never replace an authored value/edge. */
    if (!operand && nodedef == "ND_divide_vector2") {
      const float value = string(name) == "in2" ? 1.0f : 0.0f;
      node.vector2_inputs[name] = make_float2(value, value);
      continue;
    }
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      core_set_error(ctx.error_message, nodedef + " requires vector2 input '" + name + "'");
      return false;
    }
    if ((nodedef == "ND_divide_vector2" &&
         core_composed_connection_count(operand.GetAttr()) != 0) ||
        operand.HasConnectedSource())
    {
      Link link;
      if (!core_read_vector2_output(
              operand, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
        return false;
      node.links[name] = link;
    }
    else {
      pxr::GfVec2f value;
      if (!operand.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected vector2 input '" + name +
                           "'");
        return false;
      }
      if (nodedef == "ND_divide_vector2" && string(name) == "in2" &&
          (!std::isfinite(value[0]) || !std::isfinite(value[1])))
      {
        core_set_error(ctx.error_message,
                       "ND_divide_vector2 requires a literal finite vector2 input 'in2'");
        return false;
      }
      node.vector2_inputs[name] = make_float2(value[0], value[1]);
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector2_unary_math_shader(const pxr::UsdShadeShader &source,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  if (nodedef == "ND_acos_vector2" || nodedef == "ND_asin_vector2" ||
      nodedef == "ND_ln_vector2")
  {
    if (!core_read_vector2_operand(
            source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
            ctx.error_message))
      return false;
  }
  else {
    const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken("in"));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      core_set_error(ctx.error_message, "ND_normalize_vector2 requires vector2 input 'in'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_vector2_output(
              operand, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links["in"] = link;
    }
    else {
      pxr::GfVec2f value;
      if (!operand.Get(&value)) {
        core_set_error(ctx.error_message,
                       "ND_normalize_vector2 requires literal or connected vector2 input 'in'");
        return false;
      }
      node.vector2_inputs["in"] = make_float2(value[0], value[1]);
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_atan2_vector2_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  for (const char *name : {"iny", "inx"}) {
    if (!core_read_vector2_operand(
            source, nodedef, name, graph, &node, ctx.active_shaders, ctx.depth + 1,
            ctx.error_message))
      return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector2_fa_math_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const pxr::UsdShadeInput vector = source.GetInput(pxr::TfToken("in1"));
  if (!vector || vector.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
    core_set_error(ctx.error_message, nodedef + " requires vector2 input 'in1'");
    return false;
  }
  if (vector.HasConnectedSource()) {
    Link link;
    if (!core_read_vector2_output(
            vector, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      return false;
    node.links["in1"] = link;
  }
  else {
    pxr::GfVec2f value;
    if (!vector.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected vector2 input 'in1'");
      return false;
    }
    node.vector2_inputs["in1"] = make_float2(value[0], value[1]);
  }
  const pxr::UsdShadeInput scale = source.GetInput(pxr::TfToken("in2"));
  if (!scale || scale.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(ctx.error_message, nodedef + " requires float input 'in2'");
    return false;
  }
  if (scale.HasConnectedSource()) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    Link link;
    if (!core_read_float_output(scale,
                                graph,
                                &link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
      return false;
    node.links["in2"] = link;
  }
  else if (!scale.Get(&node.inputs["in2"]) || !std::isfinite(node.inputs["in2"])) {
    core_set_error(ctx.error_message,
                   nodedef + " requires literal or connected float input 'in2'");
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_invert_vector2_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
    core_set_error(ctx.error_message, nodedef + " requires vector2 input 'in'");
    return false;
  }
  if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector2_output(
            input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      return false;
    node.links["in"] = link;
  }
  else {
    pxr::GfVec2f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected vector2 input 'in'");
      return false;
    }
    node.vector2_inputs["in"] = make_float2(value[0], value[1]);
  }
  const bool scalar_amount = nodedef == invert_vector2_fa_id;
  const pxr::UsdShadeInput amount = source.GetInput(pxr::TfToken("amount"));
  if (!amount || amount.GetTypeName() != (scalar_amount ? pxr::SdfValueTypeNames->Float :
                                                          pxr::SdfValueTypeNames->Float2))
  {
    core_set_error(ctx.error_message,
                   nodedef + " requires " + string(scalar_amount ? "float" : "vector2") +
                       " input 'amount'");
    return false;
  }
  if (amount.HasConnectedSource()) {
    Link link;
    if (scalar_amount) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(amount,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
        return false;
    }
    else if (!core_read_vector2_output(
                 amount, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      return false;
    node.links["amount"] = link;
  }
  else if (scalar_amount) {
    if (!amount.Get(&node.inputs["amount"]) || !std::isfinite(node.inputs["amount"])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected float input 'amount'");
      return false;
    }
  }
  else {
    pxr::GfVec2f value;
    if (!amount.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected vector2 input 'amount'");
      return false;
    }
    node.vector2_inputs["amount"] = make_float2(value[0], value[1]);
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_smoothstep_vector2_shader(const pxr::UsdShadeShader &source,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
    core_set_error(ctx.error_message, nodedef + " requires vector2 input 'in'");
    return false;
  }
  if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector2_output(
            input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      return false;
    node.links["in"] = link;
  }
  else {
    pxr::GfVec2f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected vector2 input 'in'");
      return false;
    }
    node.vector2_inputs["in"] = make_float2(value[0], value[1]);
  }
  const bool scalar_edges = nodedef == smoothstep_vector2_fa_id;
  for (const char *name : {"low", "high"}) {
    const pxr::UsdShadeInput edge = source.GetInput(pxr::TfToken(name));
    if (!edge || edge.HasConnectedSource() ||
        edge.GetTypeName() !=
            (scalar_edges ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float2))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal " +
                         string(scalar_edges ? "float" : "vector2") + " input '" + name + "'");
      return false;
    }
    if (scalar_edges) {
      if (!edge.Get(&node.inputs[name]) || !std::isfinite(node.inputs[name])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite float input '" + name + "'");
        return false;
      }
    }
    else {
      pxr::GfVec2f value;
      if (!edge.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite vector2 input '" + name + "'");
        return false;
      }
      node.vector2_inputs[name] = make_float2(value[0], value[1]);
    }
  }
  if (scalar_edges ? node.inputs["low"] >= node.inputs["high"] :
                     node.vector2_inputs["low"].x >= node.vector2_inputs["high"].x ||
                         node.vector2_inputs["low"].y >= node.vector2_inputs["high"].y)
  {
    core_set_error(ctx.error_message, nodedef + " requires low < high per component");
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_clamp_vector2fa_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  for (const char *name : {"low", "high"}) {
    if (!core_read_float_operand(source,
                                 nodedef,
                                 name,
                                 graph,
                                 &node,
                                 &active_float_shaders,
                                 &emitted_float_shaders,
                                 &emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
      return false;
  }
  const float *low = find_value(node.inputs, "low");
  const float *high = find_value(node.inputs, "high");
  if (!node.links.contains("low") && !node.links.contains("high") && low != nullptr &&
      high != nullptr && *low > *high)
  {
    core_set_error(ctx.error_message, "ND_clamp_vector2FA requires low <= high");
    return false;
  }
  if (!core_read_vector2_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message))
    return false;
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_remap_vector2_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const bool scalar_bounds = nodedef == remap_vector2fa_id;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
    bool use_default;
    float default_value;
    if (!inspect_remap4_sdk_default(
            source, nodedef, role, &use_default, &default_value, ctx.error_message))
      return false;
    const bool scalar = scalar_bounds && string(role) != "in";
    if (use_default) {
      if (scalar)
        node.inputs[role] = default_value;
      else
        node.vector2_inputs[role] = make_float2(default_value);
      continue;
    }
    const bool read = scalar ? core_read_float_operand(source,
                                                       nodedef,
                                                       role,
                                                       graph,
                                                       &node,
                                                       &active_float_shaders,
                                                       &emitted_float_shaders,
                                                       &emitted_color4_shaders,
                                                       ctx.depth + 1,
                                                       ctx.error_message) :
                               core_read_vector2_operand(source,
                                                         nodedef,
                                                         role,
                                                         graph,
                                                         &node,
                                                         ctx.active_shaders,
                                                         ctx.depth + 1,
                                                         ctx.error_message);
    if (!read)
      return false;
  }
  if (!node.links.contains("inlow") && !node.links.contains("inhigh")) {
    const float *inlow_scalar = find_value(node.inputs, "inlow");
    const float *inhigh_scalar = find_value(node.inputs, "inhigh");
    const float2 *inlow_vector = find_value(node.vector2_inputs, "inlow");
    const float2 *inhigh_vector = find_value(node.vector2_inputs, "inhigh");
    const bool equal = scalar_bounds ? (inlow_scalar != nullptr && inhigh_scalar != nullptr &&
                                        *inlow_scalar == *inhigh_scalar) :
                                       (inlow_vector != nullptr && inhigh_vector != nullptr &&
                                        (inlow_vector->x == inhigh_vector->x ||
                                         inlow_vector->y == inhigh_vector->y));
    if (equal) {
      core_set_error(ctx.error_message,
                     nodedef + " requires inlow != inhigh in every component");
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_range_vector2_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const bool scalar_bounds = linear_range_uses_scalar_bounds(nodedef);
  for (const char *input_name : {"inlow", "inhigh", "outlow", "outhigh"}) {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(input_name));
    const bool high_default = string(input_name).find("high") != string::npos;
    if (!input) {
      if (scalar_bounds) {
        node.inputs[input_name] = high_default ? 1.0f : 0.0f;
      }
      else {
        node.vector2_inputs[input_name] = make_float2(high_default ? 1.0f : 0.0f);
      }
      continue;
    }
    if (input.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
    }
    if (scalar_bounds) {
      float value;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || !input.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
      node.inputs[input_name] = value;
    }
    else {
      pxr::GfVec2f value;
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2 || !input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector2 input '" + input_name + "'");
        return false;
      }
      node.vector2_inputs[input_name] = make_float2(value[0], value[1]);
    }
  }
  const float *inlow_scalar = find_value(node.inputs, "inlow");
  const float *inhigh_scalar = find_value(node.inputs, "inhigh");
  const float2 *inlow_vector = find_value(node.vector2_inputs, "inlow");
  const float2 *inhigh_vector = find_value(node.vector2_inputs, "inhigh");
  if (scalar_bounds ? (inlow_scalar == nullptr || inhigh_scalar == nullptr ||
                       *inlow_scalar == *inhigh_scalar) :
                      (inlow_vector == nullptr || inhigh_vector == nullptr ||
                       inlow_vector->x == inhigh_vector->x ||
                       inlow_vector->y == inhigh_vector->y))
  {
    core_set_error(ctx.error_message, nodedef + " requires inlow != inhigh in every component");
    return false;
  }
  if (nodedef == range_vector2_id || nodedef == range_vector2fa_id) {
    const pxr::UsdShadeInput gamma_input = source.GetInput(pxr::TfToken("gamma"));
    /* Second dispatch path for the same nodedef (read_vector2_output); the
     * first edit landed in the other one and moved nothing. Omitted gamma is
     * the MaterialX default 1.0 and lower() installs that default. */
    if (!gamma_input) {
      if (scalar_bounds) {
        node.vector2_inputs["gamma"] = make_float2(1.0f, 1.0f);
      }
      else {
        node.vector2_inputs["gamma"] = make_float2(1.0f, 1.0f);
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
      node.vector2_inputs["gamma"] = make_float2(gamma, gamma);
    }
    else {
      pxr::GfVec2f gamma;
      if (gamma_input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma[0]) || !std::isfinite(gamma[1]) || gamma[0] == 0.0f ||
          gamma[1] == 0.0f)
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires a literal finite non-zero gamma");
        return false;
      }
      node.vector2_inputs["gamma"] = make_float2(gamma[0], gamma[1]);
    }
    const pxr::UsdShadeInput clamp_input = source.GetInput(pxr::TfToken("doclamp"));
    bool do_clamp = false;
    if (clamp_input && (clamp_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
                        clamp_input.HasConnectedSource() || !clamp_input.Get(&do_clamp)))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal boolean 'doclamp'");
      return false;
    }
    const float *outlow_scalar = find_value(node.inputs, "outlow");
    const float *outhigh_scalar = find_value(node.inputs, "outhigh");
    const float2 *outlow_vector = find_value(node.vector2_inputs, "outlow");
    const float2 *outhigh_vector = find_value(node.vector2_inputs, "outhigh");
    if (scalar_bounds ? (outlow_scalar == nullptr || outhigh_scalar == nullptr) :
                        (outlow_vector == nullptr || outhigh_vector == nullptr))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
    }
    const float2 outlow = scalar_bounds ? make_float2(*outlow_scalar) : *outlow_vector;
    const float2 outhigh = scalar_bounds ? make_float2(*outhigh_scalar) : *outhigh_vector;
    if (do_clamp && (outlow.x > outhigh.x || outlow.y > outhigh.y)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires outlow <= outhigh in every component when clamped");
      return false;
    }
    node.int_inputs["doclamp"] = do_clamp ? 1 : 0;
  }
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input) {
    node.vector2_inputs["in"] = make_float2(0.0f);
  }
  else if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
    core_set_error(ctx.error_message, nodedef + " requires vector2 input 'in'");
    return false;
  }
  else if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector2_output(
            input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.links["in"] = link;
  }
  else {
    pxr::GfVec2f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite vector2 input 'in'");
      return false;
    }
    node.vector2_inputs["in"] = make_float2(value[0], value[1]);
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_clamp_vector2_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  for (const char *name : {"low", "high"}) {
    if (!core_read_vector2_operand(
            source, nodedef, name, graph, &node, ctx.active_shaders, ctx.depth + 1,
            ctx.error_message))
      return false;
  }
  if (!node.links.contains("low") && !node.links.contains("high")) {
    const float2 *low = find_value(node.vector2_inputs, "low");
    const float2 *high = find_value(node.vector2_inputs, "high");
    if (low != nullptr && high != nullptr && (low->x > high->x || low->y > high->y)) {
      core_set_error(ctx.error_message,
                     "ND_clamp_vector2 requires low <= high in every component");
      return false;
    }
  }
  if (!core_read_vector2_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message))
    return false;
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain branches. --- */

bool read_vector3_unary_math_shader(const pxr::UsdShadeShader &source,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (!core_read_vector3_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_remap_vector3_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const bool scalar_bounds = nodedef == remap_vector3fa_id;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
    bool use_default;
    float default_value;
    if (!inspect_remap4_sdk_default(
            source, nodedef, role, &use_default, &default_value, ctx.error_message))
      return false;
    const bool scalar = scalar_bounds && string(role) != "in";
    if (use_default) {
      if (scalar)
        node.inputs[role] = default_value;
      else
        node.vector3_inputs[role] = make_float3(default_value);
      continue;
    }
    const bool read = scalar ? core_read_float_operand(source,
                                                       nodedef,
                                                       role,
                                                       graph,
                                                       &node,
                                                       &active_float_shaders,
                                                       &emitted_float_shaders,
                                                       &emitted_color4_shaders,
                                                       ctx.depth + 1,
                                                       ctx.error_message) :
                               core_read_vector3_operand(source,
                                                         nodedef,
                                                         role,
                                                         graph,
                                                         &node,
                                                         ctx.active_shaders,
                                                         ctx.depth + 1,
                                                         ctx.error_message);
    if (!read)
      return false;
  }
  if (!node.links.contains("inlow") && !node.links.contains("inhigh")) {
    const float *inlow_scalar = find_value(node.inputs, "inlow");
    const float *inhigh_scalar = find_value(node.inputs, "inhigh");
    const float3 *inlow_vector = find_value(node.vector3_inputs, "inlow");
    const float3 *inhigh_vector = find_value(node.vector3_inputs, "inhigh");
    const bool equal = scalar_bounds ? (inlow_scalar != nullptr && inhigh_scalar != nullptr &&
                                        *inlow_scalar == *inhigh_scalar) :
                                       (inlow_vector != nullptr && inhigh_vector != nullptr &&
                                        (inlow_vector->x == inhigh_vector->x ||
                                         inlow_vector->y == inhigh_vector->y ||
                                         inlow_vector->z == inhigh_vector->z));
    if (equal) {
      core_set_error(ctx.error_message,
                     nodedef + " requires inlow != inhigh in every component");
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_range_vector3_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const bool scalar_bounds = nodedef == remap_vector3fa_id || nodedef == range_vector3fa_id;
  for (const char *name : {"inlow", "inhigh", "outlow", "outhigh"}) {
    const pxr::UsdShadeInput bound = source.GetInput(pxr::TfToken(name));
    const bool high_default = string(name).find("high") != string::npos;
    if (!bound) {
      if (scalar_bounds) {
        node.inputs[name] = high_default ? 1.0f : 0.0f;
      }
      else {
        node.vector3_inputs[name] = make_float3(high_default ? 1.0f : 0.0f);
      }
      continue;
    }
    if (bound.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
    }
    if (scalar_bounds) {
      float value;
      if (bound.GetTypeName() != pxr::SdfValueTypeNames->Float || !bound.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message, nodedef + " requires finite float bounds");
        return false;
      }
      node.inputs[name] = value;
    }
    else {
      pxr::GfVec3f value;
      if (!core_is_usd_vector3_type(bound.GetTypeName()) || !bound.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message, nodedef + " requires finite vector3 bounds");
        return false;
      }
      node.vector3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
  }
  const float *inlow_scalar = find_value(node.inputs, "inlow");
  const float *inhigh_scalar = find_value(node.inputs, "inhigh");
  const float3 *inlow_vector = find_value(node.vector3_inputs, "inlow");
  const float3 *inhigh_vector = find_value(node.vector3_inputs, "inhigh");
  if (scalar_bounds ? (inlow_scalar == nullptr || inhigh_scalar == nullptr ||
                       *inlow_scalar == *inhigh_scalar) :
                      (inlow_vector == nullptr || inhigh_vector == nullptr ||
                       inlow_vector->x == inhigh_vector->x ||
                       inlow_vector->y == inhigh_vector->y ||
                       inlow_vector->z == inhigh_vector->z))
  {
    core_set_error(ctx.error_message, nodedef + " requires inlow != inhigh in every component");
    return false;
  }
  if (nodedef == range_vector3_id || nodedef == range_vector3fa_id) {
    const pxr::UsdShadeInput gamma_input = source.GetInput(pxr::TfToken("gamma"));
    /* Any finite non-zero gamma is representable: lower() builds MaterialX's
     * sign(t) * pow(abs(t), 1/gamma) stage from vector math. Omitted gamma is
     * the MaterialX default 1.0 and lower() installs that default. */
    if (!gamma_input) {
      if (scalar_bounds) {
        node.vector3_inputs["gamma"] = make_float3(1.0f);
      }
      else {
        node.vector3_inputs["gamma"] = make_float3(1.0f);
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
      node.vector3_inputs["gamma"] = make_float3(gamma, gamma, gamma);
    }
    else {
      pxr::GfVec3f gamma;
      if (!core_is_usd_vector3_type(gamma_input.GetTypeName()) ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma[0]) || !std::isfinite(gamma[1]) || !std::isfinite(gamma[2]) ||
          gamma[0] == 0.0f || gamma[1] == 0.0f || gamma[2] == 0.0f)
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires a literal finite non-zero gamma");
        return false;
      }
      node.vector3_inputs["gamma"] = make_float3(gamma[0], gamma[1], gamma[2]);
    }
    const pxr::UsdShadeInput clamp_input = source.GetInput(pxr::TfToken("doclamp"));
    bool do_clamp = false;
    if (clamp_input && (clamp_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
                        clamp_input.HasConnectedSource() || !clamp_input.Get(&do_clamp)))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal boolean 'doclamp'");
      return false;
    }
    const float *outlow_scalar = find_value(node.inputs, "outlow");
    const float *outhigh_scalar = find_value(node.inputs, "outhigh");
    const float3 *outlow_vector = find_value(node.vector3_inputs, "outlow");
    const float3 *outhigh_vector = find_value(node.vector3_inputs, "outhigh");
    if (scalar_bounds ? (outlow_scalar == nullptr || outhigh_scalar == nullptr) :
                        (outlow_vector == nullptr || outhigh_vector == nullptr))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
    }
    const float3 outlow = scalar_bounds ? make_float3(*outlow_scalar) : *outlow_vector;
    const float3 outhigh = scalar_bounds ? make_float3(*outhigh_scalar) : *outhigh_vector;
    if (do_clamp && (outlow.x > outhigh.x || outlow.y > outhigh.y || outlow.z > outhigh.z)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires outlow <= outhigh in every component when clamped");
      return false;
    }
    node.int_inputs["doclamp"] = do_clamp ? 1 : 0;
  }
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input) {
    node.vector3_inputs["in"] = zero_float3();
  }
  else if (!core_is_usd_vector3_type(input.GetTypeName())) {
    core_set_error(ctx.error_message, nodedef + " requires vector3 input 'in'");
    return false;
  }
  else if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector3_output(
            input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.links["in"] = link;
  }
  else {
    pxr::GfVec3f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite vector3 input 'in'");
      return false;
    }
    node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_clamp_vector3_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const bool scalar_bounds = nodedef == clamp_vector3fa_id;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  for (const char *name : {"low", "high"}) {
    const bool read = scalar_bounds ? core_read_float_operand(source,
                                                              nodedef,
                                                              name,
                                                              graph,
                                                              &node,
                                                              &active_float_shaders,
                                                              &emitted_float_shaders,
                                                              &emitted_color4_shaders,
                                                              ctx.depth + 1,
                                                              ctx.error_message) :
                                      core_read_vector3_operand(source,
                                                                nodedef,
                                                                name,
                                                                graph,
                                                                &node,
                                                                ctx.active_shaders,
                                                                ctx.depth + 1,
                                                                ctx.error_message);
    if (!read)
      return false;
  }
  if (!node.links.contains("low") && !node.links.contains("high")) {
    if (scalar_bounds) {
      const float *low = find_value(node.inputs, "low");
      const float *high = find_value(node.inputs, "high");
      if (low != nullptr && high != nullptr && *low > *high) {
        core_set_error(ctx.error_message, nodedef + " requires low <= high");
        return false;
      }
    }
    else {
      const float3 *low = find_value(node.vector3_inputs, "low");
      const float3 *high = find_value(node.vector3_inputs, "high");
      if (low != nullptr && high != nullptr &&
          (low->x > high->x || low->y > high->y || low->z > high->z))
      {
        core_set_error(ctx.error_message, nodedef + " requires low <= high in every component");
        return false;
      }
    }
  }
  if (!core_read_vector3_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message))
    return false;
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_atan2_vector3_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  for (const char *name : {"iny", "inx"}) {
    if (!core_read_vector3_operand(
            source, nodedef, name, graph, &node, ctx.active_shaders, ctx.depth + 1,
            ctx.error_message))
    {
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_modulo_vector3_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (!read_modulo_vector_operands(
          source, nodedef, graph, &node, ctx.active_shaders, ctx.depth, ctx.error_message))
    return false;
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector3_binary_math_shader(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  for (const char *input_name : {"in1", "in2"}) {
    const bool divisor = nodedef == "ND_divide_vector3" && string(input_name) == "in2";
    const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(input_name));
    /* Exact SDK divide defaults only; preserve the checked connected route. */
    if (!operand && nodedef == "ND_divide_vector3") {
      const float value = divisor ? 1.0f : 0.0f;
      node.vector3_inputs[input_name] = make_float3(value, value, value);
      continue;
    }
    if (!core_read_vector3_operand(
            source, nodedef, input_name, graph, &node, ctx.active_shaders, ctx.depth + 1,
            ctx.error_message))
    {
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector3_fa_math_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (!core_read_vector3_operand(
          source, nodedef, "in1", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message))
  {
    return false;
  }
  const pxr::UsdShadeInput scale = source.GetInput(pxr::TfToken("in2"));
  if (!scale || scale.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(ctx.error_message, nodedef + " requires float input 'in2'");
    return false;
  }
  if (core_composed_connection_count(scale.GetAttr()) != 0) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    Link source_link;
    if (!core_read_float_output(scale,
                                graph,
                                &source_link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    node.links["in2"] = source_link;
  }
  else if (!scale.Get(&node.inputs["in2"]) || !std::isfinite(node.inputs["in2"])) {
    core_set_error(ctx.error_message,
                   nodedef + " requires literal or connected float input 'in2'");
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_invert_vector3_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input || !core_is_usd_vector3_type(input.GetTypeName())) {
    core_set_error(ctx.error_message, nodedef + " requires vector3 input 'in'");
    return false;
  }
  if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector3_output(
            input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      return false;
    node.links["in"] = link;
  }
  else {
    pxr::GfVec3f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected vector3 input 'in'");
      return false;
    }
    node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  const bool scalar_amount = nodedef == invert_vector3_fa_id;
  const pxr::UsdShadeInput amount = source.GetInput(pxr::TfToken("amount"));
  if (!amount || (scalar_amount ? amount.GetTypeName() != pxr::SdfValueTypeNames->Float :
                                  !core_is_usd_vector3_type(amount.GetTypeName())))
  {
    core_set_error(ctx.error_message,
                   nodedef + " requires " + string(scalar_amount ? "float" : "vector3") +
                       " input 'amount'");
    return false;
  }
  if (amount.HasConnectedSource()) {
    Link link;
    if (scalar_amount) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(amount,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
        return false;
    }
    else if (!core_read_vector3_output(
                 amount, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      return false;
    node.links["amount"] = link;
  }
  else if (scalar_amount) {
    if (!amount.Get(&node.inputs["amount"]) || !std::isfinite(node.inputs["amount"])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected float input 'amount'");
      return false;
    }
  }
  else {
    pxr::GfVec3f value;
    if (!amount.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected vector3 input 'amount'");
      return false;
    }
    node.vector3_inputs["amount"] = make_float3(value[0], value[1], value[2]);
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_smoothstep_vector3_shader(const pxr::UsdShadeShader &source,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input || !core_is_usd_vector3_type(input.GetTypeName())) {
    core_set_error(ctx.error_message, nodedef + " requires vector3 input 'in'");
    return false;
  }
  if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector3_output(
            input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      return false;
    node.links["in"] = link;
  }
  else {
    pxr::GfVec3f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected vector3 input 'in'");
      return false;
    }
    node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  const bool scalar_edges = nodedef == smoothstep_vector3_fa_id;
  for (const char *name : {"low", "high"}) {
    const pxr::UsdShadeInput edge = source.GetInput(pxr::TfToken(name));
    if (!edge || edge.HasConnectedSource() ||
        (scalar_edges ? edge.GetTypeName() != pxr::SdfValueTypeNames->Float :
                        !core_is_usd_vector3_type(edge.GetTypeName())))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal " +
                         string(scalar_edges ? "float" : "vector3") + " input '" + name + "'");
      return false;
    }
    if (scalar_edges) {
      if (!edge.Get(&node.inputs[name]) || !std::isfinite(node.inputs[name])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite float input '" + name + "'");
        return false;
      }
    }
    else {
      pxr::GfVec3f value;
      if (!edge.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite vector3 input '" + name + "'");
        return false;
      }
      node.vector3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
  }
  if (scalar_edges ? node.inputs["low"] >= node.inputs["high"] :
                     node.vector3_inputs["low"].x >= node.vector3_inputs["high"].x ||
                         node.vector3_inputs["low"].y >= node.vector3_inputs["high"].y ||
                         node.vector3_inputs["low"].z >= node.vector3_inputs["high"].z)
  {
    core_set_error(ctx.error_message, nodedef + " requires low < high per component");
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector4 chain branches (self-contained bodies: each creates its own
 * node and memoizes through the chain's emitted map). --- */

bool read_smoothstep_vector4_shader(const pxr::UsdShadeShader &source_shader,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_edges = nodedef == smoothstep_vector4_fa_id;
  Node smooth;
  smooth.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  smooth.nodedef = nodedef;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!value_input) {
    smooth.vector4_inputs["in"] = zero_float4();
  }
  else if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
    core_set_error(ctx.error_message, nodedef + " requires vector4 input 'in'");
    return false;
  }
  else if (value_input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector4_output(value_input,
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
                     nodedef + " requires literal finite vector4 input 'in'");
      return false;
    }
    smooth.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  for (const char *name : {"low", "high"}) {
    const pxr::UsdShadeInput edge = source_shader.GetInput(pxr::TfToken(name));
    if (!edge) {
      if (scalar_edges) {
        smooth.inputs[name] = name[0] == 'l' ? 0.0f : 1.0f;
      }
      else {
        smooth.vector4_inputs[name] = make_float4(name[0] == 'l' ? 0.0f : 1.0f);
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
      if (edge.GetTypeName() != pxr::SdfValueTypeNames->Float4 || !edge.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector4 input '" + name + "'");
        return false;
      }
      smooth.vector4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const float *low_scalar = find_value(smooth.inputs, "low");
  const float *high_scalar = find_value(smooth.inputs, "high");
  const float4 *low_edge = find_value(smooth.vector4_inputs, "low");
  const float4 *high_edge = find_value(smooth.vector4_inputs, "high");
  if (scalar_edges ?
          (low_scalar == nullptr || high_scalar == nullptr || *low_scalar >= *high_scalar) :
          (low_edge == nullptr || high_edge == nullptr || low_edge->x >= high_edge->x ||
           low_edge->y >= high_edge->y || low_edge->z >= high_edge->z ||
           low_edge->w >= high_edge->w))
  {
    core_set_error(ctx.error_message, nodedef + " requires low < high per component");
    return false;
  }
  smooth.outputs["out"] = Type::Vector4;
  *result = {smooth.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, smooth.name);
  graph->nodes.push_back(std::move(smooth));
  return true;
}

bool read_range_vector4_shader(const pxr::UsdShadeShader &source_shader,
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
        range.vector4_inputs[name] = make_float4(high_default ? 1.0f : 0.0f);
      }
      continue;
    }
    if (bound.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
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
      if (bound.GetTypeName() != pxr::SdfValueTypeNames->Float4 || !bound.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector4 input '" + name + "'");
        return false;
      }
      range.vector4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const float *inlow_scalar = find_value(range.inputs, "inlow");
  const float *inhigh_scalar = find_value(range.inputs, "inhigh");
  const float4 *inlow_vector = find_value(range.vector4_inputs, "inlow");
  const float4 *inhigh_vector = find_value(range.vector4_inputs, "inhigh");
  if (scalar_bounds ? (inlow_scalar == nullptr || inhigh_scalar == nullptr ||
                       *inlow_scalar == *inhigh_scalar) :
                      (inlow_vector == nullptr || inhigh_vector == nullptr ||
                       inlow_vector->x == inhigh_vector->x ||
                       inlow_vector->y == inhigh_vector->y ||
                       inlow_vector->z == inhigh_vector->z ||
                       inlow_vector->w == inhigh_vector->w))
  {
    core_set_error(ctx.error_message, nodedef + " requires inlow != inhigh in every component");
    return false;
  }
  if (nodedef == range_vector4_id || nodedef == range_vector4fa_id) {
    const pxr::UsdShadeInput gamma_input = source_shader.GetInput(pxr::TfToken("gamma"));
    if (!gamma_input) {
      if (scalar_bounds) {
        range.inputs["gamma"] = 1.0f;
      }
      else {
        range.vector4_inputs["gamma"] = make_float4(1.0f);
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
      if (gamma_input.GetTypeName() != pxr::SdfValueTypeNames->Float4 ||
          gamma_input.HasConnectedSource() || !gamma_input.Get(&gamma) ||
          !std::isfinite(gamma[0]) || !std::isfinite(gamma[1]) || !std::isfinite(gamma[2]) ||
          !std::isfinite(gamma[3]) || gamma[0] == 0.0f || gamma[1] == 0.0f ||
          gamma[2] == 0.0f || gamma[3] == 0.0f)
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite non-zero vector4 gamma");
        return false;
      }
      range.vector4_inputs["gamma"] = make_float4(gamma[0], gamma[1], gamma[2], gamma[3]);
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
    const float4 *outlow_vector = find_value(range.vector4_inputs, "outlow");
    const float4 *outhigh_vector = find_value(range.vector4_inputs, "outhigh");
    if (scalar_bounds ? (outlow_scalar == nullptr || outhigh_scalar == nullptr) :
                        (outlow_vector == nullptr || outhigh_vector == nullptr))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal bounds");
      return false;
    }
    const float4 outlow = scalar_bounds ? make_float4(*outlow_scalar) : *outlow_vector;
    const float4 outhigh = scalar_bounds ? make_float4(*outhigh_scalar) : *outhigh_vector;
    if (do_clamp && (outlow.x > outhigh.x || outlow.y > outhigh.y || outlow.z > outhigh.z ||
                     outlow.w > outhigh.w))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires outlow <= outhigh in every component when clamped");
      return false;
    }
    range.int_inputs["doclamp"] = do_clamp ? 1 : 0;
  }
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!value_input) {
    range.vector4_inputs["in"] = zero_float4();
  }
  else if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
    core_set_error(ctx.error_message, nodedef + " requires vector4 input 'in'");
    return false;
  }
  else if (value_input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector4_output(value_input,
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
                     nodedef + " requires literal finite vector4 input 'in'");
      return false;
    }
    range.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  range.outputs["out"] = Type::Vector4;
  *result = {range.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, range.name);
  graph->nodes.push_back(std::move(range));
  return true;
}

bool read_vector4_math_or_clamp_shader(const pxr::UsdShadeShader &source_shader,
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
  if (is_vector4_unary_math(nodedef)) {
    const bool sdk_zero_default = nodedef == absval_vector4_id || nodedef == ceil_vector4_id ||
                                  nodedef == floor_vector4_id || nodedef == sign_vector4_id ||
                                  nodedef == fract_vector4_id || nodedef == round_vector4_id ||
                                  nodedef == sin_vector4_id || nodedef == cos_vector4_id ||
                                  nodedef == tan_vector4_id || nodedef == asin_vector4_id ||
                                  nodedef == acos_vector4_id || nodedef == sqrt_vector4_id ||
                                  nodedef == exp_vector4_id;
    const bool sdk_one_default = nodedef == ln_vector4_id;
    const bool sdk_declared_default = sdk_zero_default || sdk_one_default;
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken("in"));
    if (!(sdk_declared_default && !operand ?
              core_shader_has_exact_signature(source_shader, {}, {"out"}, ctx.error_message) :
              core_shader_has_exact_signature(
                  source_shader, {"in"}, {"out"}, ctx.error_message)))
    {
      return false;
    }
    if ((!operand && !sdk_declared_default) ||
        (operand && operand.GetTypeName() != pxr::SdfValueTypeNames->Float4))
    {
      core_set_error(ctx.error_message, nodedef + " requires vector4 input 'in'");
      return false;
    }
    if (sdk_declared_default && operand &&
        (operand.GetAttr().GetNumTimeSamples() != 0 ||
         (core_composed_connection_count(operand.GetAttr()) != 0 &&
          !operand.HasConnectedSource())))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires a static resolved vector4 input 'in'");
      return false;
    }
    if (operand && operand.HasConnectedSource()) {
      Link link;
      if (!core_read_vector4_output(operand,
                                    graph,
                                    &link,
                                    ctx.active_shaders,
                                    ctx.emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      operation.links["in"] = link;
    }
    else {
      /* The SDK declares zero for most unary operands and one for Ln.
       * Omission or a typed, unvalued input is not an authored literal. */
      const bool sdk_default = sdk_declared_default &&
                               (!operand || !operand.GetAttr().HasAuthoredValueOpinion());
      pxr::GfVec4f value(sdk_one_default ? 1.0f : 0.0f);
      if ((!sdk_default && !operand.Get(&value)) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector4 input 'in'");
        return false;
      }
      operation.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Float4)
    {
      core_set_error(ctx.error_message, nodedef + " requires Float4 output 'out'");
      return false;
    }
    operation.outputs["out"] = Type::Vector4;
    *result = {operation.name, "out", Type::Vector4};
    ctx.emitted_shaders->emplace(shader_path, operation.name);
    graph->nodes.push_back(std::move(operation));
    return true;
  }

  const bool clamp = nodedef == clamp_vector4_id || nodedef == clamp_vector4fa_id;
  const bool unary_component = nodedef == absval_vector4_id || nodedef == ceil_vector4_id ||
                               nodedef == floor_vector4_id || nodedef == fract_vector4_id ||
                               nodedef == round_vector4_id || nodedef == sign_vector4_id ||
                               nodedef == sin_vector4_id || nodedef == cos_vector4_id ||
                               nodedef == tan_vector4_id || nodedef == asin_vector4_id ||
                               nodedef == acos_vector4_id || nodedef == sqrt_vector4_id ||
                               nodedef == ln_vector4_id || nodedef == exp_vector4_id;
  const bool atan2_component = nodedef == atan2_vector4_id;
  const bool invert_component = nodedef == invert_vector4_id || nodedef == invert_vector4fa_id;
  const bool scalar_second = vector4_math_uses_scalar_second(nodedef);
  const bool scalar_clamp = nodedef == clamp_vector4fa_id;
  const bool sdk_zero_default = nodedef == add_vector4_id || nodedef == subtract_vector4_id ||
                                nodedef == add_vector4fa_id || nodedef == subtract_vector4fa_id;
  const bool sdk_multiply_vector4_default = nodedef == multiply_vector4_id;
  const bool sdk_invert_vector4_default = nodedef == invert_vector4_id ||
                                          nodedef == invert_vector4fa_id;
  const bool sdk_zero_scalar_second_default = nodedef == add_vector4fa_id ||
                                              nodedef == subtract_vector4fa_id;
  const auto read_vector4_operand = [&](const char *input_name) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(input_name));
    const bool sdk_default_supported = sdk_zero_default || sdk_multiply_vector4_default ||
                                       sdk_invert_vector4_default;
    const float sdk_default_value = (sdk_multiply_vector4_default &&
                                     input_name == string("in2")) ||
                                            (nodedef == invert_vector4_id &&
                                             input_name == string("amount")) ?
                                        1.0f :
                                        0.0f;
    if (!operand) {
      if (sdk_default_supported) {
        operation.vector4_inputs[input_name] = make_float4(sdk_default_value);
      }
      return true;
    }
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
      core_set_error(ctx.error_message,
                     nodedef + " requires vector4 input '" + input_name + "'");
      return false;
    }
    if (sdk_default_supported &&
        (operand.GetAttr().GetNumTimeSamples() != 0 ||
         (core_composed_connection_count(operand.GetAttr()) != 0 &&
          !operand.HasConnectedSource())))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires a static resolved vector4 input '" + input_name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_vector4_output(operand,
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
      const bool sdk_default = sdk_default_supported &&
                               !operand.GetAttr().HasAuthoredValueOpinion();
      pxr::GfVec4f value(sdk_default_value);
      if ((!sdk_default && !operand.Get(&value)) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector4 input '" + input_name + "'");
        return false;
      }
      if ((nodedef == modulo_vector4_id) && input_name == string("in2") &&
          (value[0] == 0.0f || value[1] == 0.0f || value[2] == 0.0f || value[3] == 0.0f))
      {
        core_set_error(ctx.error_message, nodedef + " requires nonzero vector4 input 'in2'");
        return false;
      }
      operation.vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
    }
    return true;
  };
  const auto read_float_operand = [&](const char *input_name) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(input_name));
    const bool sdk_zero_second = sdk_zero_scalar_second_default && input_name == string("in2");
    const bool sdk_invert_amount = nodedef == invert_vector4fa_id &&
                                   input_name == string("amount");
    const bool sdk_default_supported = sdk_zero_second || sdk_invert_amount;
    const float sdk_default_value = sdk_invert_amount ? 1.0f : 0.0f;
    if (!operand) {
      if (sdk_default_supported) {
        operation.inputs[input_name] = sdk_default_value;
      }
      return true;
    }
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     nodedef + " requires float input '" + input_name + "'");
      return false;
    }
    if (sdk_default_supported &&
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
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      operation.links[input_name] = link;
    }
    else {
      const bool sdk_default = sdk_default_supported &&
                               !operand.GetAttr().HasAuthoredValueOpinion();
      float value = sdk_default_value;
      if ((!sdk_default && !operand.Get(&value)) || !std::isfinite(value) ||
          ((nodedef == modulo_vector4fa_id) && input_name == string("in2") && value == 0.0f))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
      operation.inputs[input_name] = value;
    }
    return true;
  };
  if (clamp) {
    if (!read_vector4_operand("in") ||
        !(scalar_clamp ? (read_float_operand("low") && read_float_operand("high")) :
                         (read_vector4_operand("low") && read_vector4_operand("high"))))
    {
      return false;
    }
  }
  else if (unary_component) {
    if (!read_vector4_operand("in")) {
      return false;
    }
  }
  else if (atan2_component) {
    if (!read_vector4_operand("iny") || !read_vector4_operand("inx")) {
      return false;
    }
  }
  else if (invert_component) {
    if (!read_vector4_operand("in") ||
        !(scalar_second ? read_float_operand("amount") : read_vector4_operand("amount")))
    {
      return false;
    }
  }
  else if (!read_vector4_operand("in1") ||
           !(scalar_second ? read_float_operand("in2") : read_vector4_operand("in2")))
  {
    return false;
  }
  operation.outputs["out"] = Type::Vector4;
  *result = {operation.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, operation.name);
  graph->nodes.push_back(std::move(operation));
  return true;
}

/* --- Dispatch: one registered surface, routed per calling chain. The
 * per-type else arms reproduce the chains' unsupported-node tails verbatim
 * (every registered id intercepts all ten hooked chains). The vector2 and
 * vector3 chains each had TWO branches matching the remap ids: the
 * linked-bounds branch sat first in chain order and won, so the remap ids
 * route to it and the later fused literal-bounds branch serves only the
 * range ids (its remap terms were dead by order and stay dead here). --- */
bool read_math_vector_family(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const Type output_type,
                             const ReadContext &ctx,
                             Link *result)
{
  switch (output_type) {
    case Type::Vector2:
      if (nodedef == "ND_modulo_vector2" || nodedef == "ND_modulo_vector2FA") {
        return read_modulo_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == "ND_add_vector2" || nodedef == "ND_subtract_vector2" ||
          nodedef == "ND_multiply_vector2" || nodedef == "ND_divide_vector2" ||
          nodedef == "ND_min_vector2" || nodedef == "ND_max_vector2" ||
          nodedef == "ND_power_vector2" || nodedef == safepower_vector2_id)
      {
        return read_vector2_binary_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == "ND_absval_vector2" || nodedef == "ND_floor_vector2" ||
          nodedef == "ND_ceil_vector2" || nodedef == "ND_fract_vector2" ||
          nodedef == "ND_sin_vector2" || nodedef == "ND_cos_vector2" ||
          nodedef == "ND_tan_vector2" || nodedef == "ND_sign_vector2" ||
          nodedef == "ND_acos_vector2" || nodedef == "ND_asin_vector2" ||
          nodedef == "ND_exp_vector2" || nodedef == "ND_ln_vector2" ||
          nodedef == "ND_sqrt_vector2" || nodedef == "ND_round_vector2")
      {
        return read_vector2_unary_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == "ND_atan2_vector2") {
        return read_atan2_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == multiply_vector2_fa_id || nodedef == add_vector2_fa_id ||
          nodedef == subtract_vector2_fa_id || nodedef == "ND_power_vector2FA" ||
          nodedef == "ND_min_vector2FA" || nodedef == "ND_max_vector2FA" ||
          nodedef == "ND_divide_vector2FA" || nodedef == safepower_vector2_fa_id)
      {
        return read_vector2_fa_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == invert_vector2_id || nodedef == invert_vector2_fa_id) {
        return read_invert_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == smoothstep_vector2_id || nodedef == smoothstep_vector2_fa_id) {
        return read_smoothstep_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == clamp_vector2fa_id) {
        return read_clamp_vector2fa_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == remap_vector2_id || nodedef == remap_vector2fa_id) {
        return read_remap_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == range_vector2_id || nodedef == range_vector2fa_id) {
        return read_range_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == clamp_vector2_id) {
        return read_clamp_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == absval_vector3_id || nodedef == floor_vector3_id ||
          nodedef == ceil_vector3_id || nodedef == fract_vector3_id ||
          nodedef == sin_vector3_id || nodedef == cos_vector3_id ||
          nodedef == tan_vector3_id || nodedef == sign_vector3_id ||
          nodedef == acos_vector3_id || nodedef == asin_vector3_id ||
          nodedef == exp_vector3_id || nodedef == ln_vector3_id ||
          nodedef == sqrt_vector3_id || nodedef == "ND_round_vector3")
      {
        return read_vector3_unary_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == remap_vector3_id || nodedef == remap_vector3fa_id) {
        return read_remap_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == range_vector3_id || nodedef == range_vector3fa_id) {
        return read_range_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == clamp_vector3_id || nodedef == clamp_vector3fa_id) {
        return read_clamp_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == "ND_atan2_vector3") {
        return read_atan2_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == "ND_modulo_vector3" || nodedef == "ND_modulo_vector3FA") {
        return read_modulo_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == "ND_add_vector3" || nodedef == "ND_subtract_vector3" ||
          nodedef == "ND_multiply_vector3" || nodedef == "ND_divide_vector3" ||
          nodedef == min_vector3_id || nodedef == max_vector3_id ||
          nodedef == "ND_power_vector3" || nodedef == safepower_vector3_id)
      {
        return read_vector3_binary_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == multiply_vector3_fa_id || nodedef == add_vector3_fa_id ||
          nodedef == subtract_vector3_fa_id || nodedef == "ND_power_vector3FA" ||
          nodedef == "ND_min_vector3FA" || nodedef == "ND_max_vector3FA" ||
          nodedef == "ND_divide_vector3FA" || nodedef == safepower_vector3_fa_id)
      {
        return read_vector3_fa_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == invert_vector3_id || nodedef == invert_vector3_fa_id) {
        return read_invert_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == smoothstep_vector3_id || nodedef == smoothstep_vector3_fa_id) {
        return read_smoothstep_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector4:
      if (vector4_smoothstep_type(nodedef, nullptr)) {
        return read_smoothstep_vector4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_linear_range_vector4(nodedef)) {
        return read_range_vector4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_vector4_math_or_clamp(nodedef)) {
        return read_vector4_math_or_clamp_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Float:
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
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

void register_math_vector_reader_nodedefs(ReaderRegistry &registry)
{
  ReaderHandlers handlers;
  handlers.read = read_math_vector_family;
  for (const char *id : {"ND_modulo_vector2",
                         "ND_modulo_vector2FA",
                         "ND_add_vector2",
                         "ND_subtract_vector2",
                         "ND_multiply_vector2",
                         "ND_divide_vector2",
                         "ND_min_vector2",
                         "ND_max_vector2",
                         "ND_power_vector2",
                         safepower_vector2_id,
                         "ND_absval_vector2",
                         "ND_floor_vector2",
                         "ND_ceil_vector2",
                         "ND_fract_vector2",
                         "ND_sin_vector2",
                         "ND_cos_vector2",
                         "ND_tan_vector2",
                         "ND_sign_vector2",
                         "ND_acos_vector2",
                         "ND_asin_vector2",
                         "ND_exp_vector2",
                         "ND_ln_vector2",
                         "ND_sqrt_vector2",
                         "ND_round_vector2",
                         "ND_atan2_vector2",
                         multiply_vector2_fa_id,
                         add_vector2_fa_id,
                         subtract_vector2_fa_id,
                         "ND_power_vector2FA",
                         "ND_min_vector2FA",
                         "ND_max_vector2FA",
                         "ND_divide_vector2FA",
                         safepower_vector2_fa_id,
                         invert_vector2_id,
                         invert_vector2_fa_id,
                         smoothstep_vector2_id,
                         smoothstep_vector2_fa_id,
                         clamp_vector2_id,
                         clamp_vector2fa_id,
                         remap_vector2_id,
                         remap_vector2fa_id,
                         range_vector2_id,
                         range_vector2fa_id,
                         absval_vector3_id,
                         floor_vector3_id,
                         ceil_vector3_id,
                         fract_vector3_id,
                         sin_vector3_id,
                         cos_vector3_id,
                         tan_vector3_id,
                         sign_vector3_id,
                         acos_vector3_id,
                         asin_vector3_id,
                         exp_vector3_id,
                         ln_vector3_id,
                         sqrt_vector3_id,
                         "ND_round_vector3",
                         "ND_atan2_vector3",
                         "ND_modulo_vector3",
                         "ND_modulo_vector3FA",
                         "ND_add_vector3",
                         "ND_subtract_vector3",
                         "ND_multiply_vector3",
                         "ND_divide_vector3",
                         min_vector3_id,
                         max_vector3_id,
                         "ND_power_vector3",
                         safepower_vector3_id,
                         multiply_vector3_fa_id,
                         add_vector3_fa_id,
                         subtract_vector3_fa_id,
                         "ND_power_vector3FA",
                         "ND_min_vector3FA",
                         "ND_max_vector3FA",
                         "ND_divide_vector3FA",
                         safepower_vector3_fa_id,
                         invert_vector3_id,
                         invert_vector3_fa_id,
                         smoothstep_vector3_id,
                         smoothstep_vector3_fa_id,
                         clamp_vector3_id,
                         clamp_vector3fa_id,
                         remap_vector3_id,
                         remap_vector3fa_id,
                         range_vector3_id,
                         range_vector3fa_id,
                         add_vector4_id,
                         subtract_vector4_id,
                         multiply_vector4_id,
                         divide_vector4_id,
                         add_vector4fa_id,
                         subtract_vector4fa_id,
                         multiply_vector4fa_id,
                         divide_vector4fa_id,
                         min_vector4_id,
                         max_vector4_id,
                         modulo_vector4_id,
                         power_vector4_id,
                         min_vector4fa_id,
                         max_vector4fa_id,
                         modulo_vector4fa_id,
                         power_vector4fa_id,
                         absval_vector4_id,
                         ceil_vector4_id,
                         floor_vector4_id,
                         fract_vector4_id,
                         round_vector4_id,
                         sign_vector4_id,
                         sin_vector4_id,
                         cos_vector4_id,
                         tan_vector4_id,
                         asin_vector4_id,
                         acos_vector4_id,
                         atan2_vector4_id,
                         sqrt_vector4_id,
                         ln_vector4_id,
                         exp_vector4_id,
                         invert_vector4_id,
                         invert_vector4fa_id,
                         safepower_vector4_id,
                         safepower_vector4fa_id,
                         clamp_vector4_id,
                         clamp_vector4fa_id,
                         smoothstep_vector4_id,
                         smoothstep_vector4_fa_id,
                         remap_vector4_id,
                         remap_vector4fa_id,
                         range_vector4_id,
                         range_vector4fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
