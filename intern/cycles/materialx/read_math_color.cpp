/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <unordered_map>
#include <unordered_set>

#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX color3 per-channel math readers (see lower_math_color.cpp for
 * the family's lowering): the unary absval/floor/ceil/fract/round/sign
 * forms and the color3-by-float FA/componentwise operators. */
constexpr const char *absval_color3_id = "ND_absval_color3";
constexpr const char *floor_color3_id = "ND_floor_color3";
constexpr const char *ceil_color3_id = "ND_ceil_color3";
constexpr const char *fract_color3_id = "ND_fract_color3";
constexpr const char *round_color3_id = "ND_round_color3";
constexpr const char *sign_color3_id = "ND_sign_color3";
constexpr const char *add_color3_fa_id = "ND_add_color3FA";
constexpr const char *subtract_color3_fa_id = "ND_subtract_color3FA";
constexpr const char *multiply_color3_fa_id = "ND_multiply_color3FA";
constexpr const char *divide_color3_fa_id = "ND_divide_color3FA";
constexpr const char *min_color3_fa_id = "ND_min_color3FA";
constexpr const char *max_color3_fa_id = "ND_max_color3FA";
constexpr const char *modulo_color3fa_id = "ND_modulo_color3FA";
constexpr const char *power_color3fa_id = "ND_power_color3FA";
constexpr const char *safepower_color3fa_id = "ND_safepower_color3FA";

bool is_color_unary_math(const string &nodedef)
{
  return nodedef == absval_color3_id || nodedef == floor_color3_id || nodedef == ceil_color3_id ||
         nodedef == fract_color3_id || nodedef == round_color3_id || nodedef == sign_color3_id;
}

bool is_color_scalar_math(const string &nodedef)
{
  return nodedef == add_color3_fa_id || nodedef == subtract_color3_fa_id ||
         nodedef == multiply_color3_fa_id || nodedef == divide_color3_fa_id ||
         nodedef == min_color3_fa_id || nodedef == max_color3_fa_id;
}

bool is_color_scalar_component_math(const string &nodedef)
{
  return nodedef == modulo_color3fa_id || nodedef == power_color3fa_id ||
         nodedef == safepower_color3fa_id;
}

/* --- Color3 chain (verbatim from read_color_output()'s branches; each was
 * self-contained). --- */

bool read_color3_unary_math_shader(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node math;
  /* Literal-or-connected: absval/floor/ceil/fract/round/sign_color3 all
   * rejected a literal operand before this. Name is assigned AFTER the read,
   * which can push nodes that unique_node_name must see. */
  if (!core_read_color3_operand(source_shader,
                                nodedef,
                                "in",
                                graph,
                                &math,
                                ctx.active_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
  {
    return false;
  }
  math.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  math.nodedef = nodedef;
  math.outputs["out"] = Type::Color3;
  *result = {math.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(math));
  return true;
}

bool read_color3_scalar_component_math_shader(const pxr::UsdShadeShader &source_shader,
                                              const string &nodedef,
                                              const string &shader_path,
                                              const ReadContext &ctx,
                                              Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  Node math;
  if (!core_read_color3_operand(source_shader,
                                nodedef,
                                "in1",
                                graph,
                                &math,
                                ctx.active_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
  {
    return false;
  }
  if (!core_read_float_operand(source_shader,
                               nodedef,
                               "in2",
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
  math.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  math.nodedef = nodedef;
  math.outputs["out"] = Type::Color3;
  *result = {math.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(math));
  return true;
}

bool read_color3_scalar_math_shader(const pxr::UsdShadeShader &source_shader,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  Node math;
  if (!core_read_color3_operand(source_shader,
                                nodedef,
                                "in1",
                                graph,
                                &math,
                                ctx.active_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message) ||
      !core_read_float_operand(source_shader,
                               nodedef,
                               "in2",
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
  math.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  math.nodedef = nodedef;
  math.outputs["out"] = Type::Color3;
  *result = {math.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(math));
  return true;
}

/* The registry entry: the color3 chain's per-channel math branches,
 * dispatched by the calling chain's output type. A family id reaching a
 * chain that had no branch for it fell through to that chain's
 * unsupported-node tail; the per-type else arms reproduce those tails
 * verbatim. */
bool read_math_color(const pxr::UsdShadeShader &source,
                     const string &nodedef,
                     const string &shader_path,
                     const Type output_type,
                     const ReadContext &ctx,
                     Link *result)
{
  switch (output_type) {
    case Type::Color3:
      if (is_color_unary_math(nodedef)) {
        return read_color3_unary_math_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color_scalar_component_math(nodedef)) {
        return read_color3_scalar_component_math_shader(source, nodedef, shader_path, ctx,
                                                        result);
      }
      if (is_color_scalar_math(nodedef)) {
        return read_color3_scalar_math_shader(source, nodedef, shader_path, ctx, result);
      }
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
    case Type::Float:
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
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

void register_math_color_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_math_color};
  for (const char *id : {absval_color3_id,
                         floor_color3_id,
                         ceil_color3_id,
                         fract_color3_id,
                         round_color3_id,
                         sign_color3_id,
                         add_color3_fa_id,
                         subtract_color3_fa_id,
                         multiply_color3_fa_id,
                         divide_color3_fa_id,
                         min_color3_fa_id,
                         max_color3_fa_id,
                         modulo_color3fa_id,
                         power_color3fa_id,
                         safepower_color3fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
