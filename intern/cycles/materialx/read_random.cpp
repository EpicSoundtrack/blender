/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_ng.mtlx randomfloat/randomcolor readers (see
 * lower_random.cpp for the family's lowering): a float or integer input plus
 * an integer seed, hashed through the exact mx_cell_noise_float lattice and
 * remapped into artist-provided ranges (three independent HSV lanes for
 * randomcolor). */
constexpr const char *randomfloat_float_id = "ND_randomfloat_float";
constexpr const char *randomfloat_integer_id = "ND_randomfloat_integer";
constexpr const char *randomcolor_float_id = "ND_randomcolor_float";
constexpr const char *randomcolor_integer_id = "ND_randomcolor_integer";

/* Family-local copy: the reader's original was family-own and moved with the
 * family (no staying chain code reads it). */
bool is_randomfloat(const string &nodedef)
{
  return nodedef == randomfloat_float_id || nodedef == randomfloat_integer_id;
}

/* Optional float-reader bookkeeping of the caller: the same shape the shared
 * float-control reader in usdshade_reader.cpp takes, forwarded through its
 * core_ wrapper so the moved bodies keep their original call sites. */
struct ProceduralFloatContext {
  std::unordered_set<string> *active_shaders = nullptr;
  std::unordered_map<string, string> *emitted_shaders = nullptr;
  std::unordered_map<string, string> *emitted_color4_shaders = nullptr;
};

bool read_procedural_float_control(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const char *name,
                                   const float default_value,
                                   const bool require_positive,
                                   Graph *graph,
                                   Node *node,
                                   const int depth,
                                   string *error_message,
                                   const ProceduralFloatContext &context = {})
{
  return core_read_procedural_float_control(source,
                                            nodedef,
                                            name,
                                            default_value,
                                            require_positive,
                                            graph,
                                            node,
                                            context.active_shaders,
                                            context.emitted_shaders,
                                            context.emitted_color4_shaders,
                                            depth,
                                            error_message);
}

/* --- Color3 chain (verbatim from read_color_output()'s randomcolor branch;
 * the branch was self-contained: it builds, records and appends its own
 * node). --- */

bool read_color3_randomcolor_shader(const pxr::UsdShadeShader &source_shader,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  const bool integer_input = nodedef == randomcolor_integer_id;
  if (!core_shader_inputs_within_signature(source_shader,
                                           nodedef,
                                           {"in",
                                            "huelow",
                                            "huehigh",
                                            "saturationlow",
                                            "saturationhigh",
                                            "brightnesslow",
                                            "brightnesshigh",
                                            "seed"},
                                           {"out"},
                                           ctx.error_message))
  {
    return false;
  }
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message, nodedef + " requires Color3f output 'out'");
    return false;
  }
  Node random;
  random.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  random.nodedef = nodedef;
  /* Ranges: literal, link (MapRange To Min/To Max) or stdlib default;
   * seed: literal, constant-driven or omitted. */
  for (const auto &[input_name, default_value] : {std::pair{"huelow", 0.0f},
                                                  std::pair{"huehigh", 1.0f},
                                                  std::pair{"saturationlow", 0.825f},
                                                  std::pair{"saturationhigh", 1.0f},
                                                  std::pair{"brightnesslow", 1.0f},
                                                  std::pair{"brightnesshigh", 1.0f}})
  {
    if (!read_procedural_float_control(source_shader,
                                       nodedef,
                                       input_name,
                                       default_value,
                                       false,
                                       graph,
                                       &random,
                                       ctx.depth + 1,
                                       ctx.error_message))
    {
      return false;
    }
  }
  if (!core_read_uniform_procedural_control(source_shader,
                                            nodedef,
                                            "seed",
                                            pxr::SdfValueTypeNames->Int,
                                            0,
                                            &random.int_inputs["seed"],
                                            ctx.error_message))
  {
    return false;
  }
  const pxr::UsdShadeInput integer_in = source_shader.GetInput(pxr::TfToken("in"));
  if (integer_input && core_procedural_control_state(integer_in) == ProceduralControl::Default &&
      (!integer_in || integer_in.GetTypeName() == pxr::SdfValueTypeNames->Int))
  {
    random.inputs["in"] = 0.0f;
  }
  else if (integer_input) {
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
      core_set_error(ctx.error_message, nodedef + " requires integer input 'in'");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!core_read_integer_output(input,
                                    graph,
                                    &link,
                                    &active_integer_shaders,
                                    &emitted_integer_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      random.links["in"] = link;
    }
    else {
      int value;
      if (!input.Get(&value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected integer input 'in'");
        return false;
      }
      random.inputs["in"] = float(value);
    }
  }
  else if (core_procedural_control_state(integer_in) == ProceduralControl::Default &&
           (!integer_in || integer_in.GetTypeName() == pxr::SdfValueTypeNames->Float))
  {
    random.inputs["in"] = 0.0f;
  }
  else {
    /* read_color_output's emitted_float_shaders (and possibly the color4
     * map) is an optional nullptr parameter; read_float_output dereferences
     * both, so a connected float 'in' (primvar-driven) took an access
     * violation here. Fall back to local maps. */
    std::unordered_map<string, string> local_emitted_float_shaders;
    std::unordered_map<string, string> local_emitted_color4_shaders;
    if (!core_read_float_operand(source_shader,
                                 nodedef,
                                 "in",
                                 graph,
                                 &random,
                                 ctx.active_shaders,
                                 ctx.color_float_emitted_shaders ? ctx.color_float_emitted_shaders :
                                                                   &local_emitted_float_shaders,
                                 ctx.emitted_color4_shaders ? ctx.emitted_color4_shaders :
                                                              &local_emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
  }
  random.outputs["out"] = Type::Color3;
  *result = {random.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(random));
  return true;
}

/* --- Float chain (verbatim from read_float_output()'s randomfloat branch,
 * a member of the chain's recorded else-if section: the handler reproduces
 * the section's node preamble and its shared memoizing tail; the one raw
 * min/max map-lookup comparison is converted to checked finds). --- */

bool read_float_randomfloat_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;

  /* in/min/max: literal, link or omitted; seed: literal, constant-driven
   * or omitted (it is folded into the cell coordinate). */
  if (!core_shader_inputs_within_signature(
          source, nodedef, {"in", "min", "max", "seed"}, {"out"}, ctx.error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float)
  {
    core_set_error(ctx.error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  if (nodedef == randomfloat_float_id) {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
    if (core_procedural_control_state(input) == ProceduralControl::Default &&
        (!input || input.GetTypeName() == pxr::SdfValueTypeNames->Float))
    {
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
  }
  else if (core_procedural_control_state(source.GetInput(pxr::TfToken("in"))) ==
               ProceduralControl::Default &&
           (!source.GetInput(pxr::TfToken("in")) ||
            source.GetInput(pxr::TfToken("in")).GetTypeName() == pxr::SdfValueTypeNames->Int))
  {
    node.inputs["in"] = 0.0f;
  }
  else {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
      core_set_error(ctx.error_message, nodedef + " requires integer input 'in'");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link input_link;
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!core_read_integer_output(input,
                                    graph,
                                    &input_link,
                                    &active_integer_shaders,
                                    &emitted_integer_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      node.links["in"] = input_link;
    }
    else {
      int value;
      if (!input.Get(&value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected integer input 'in'");
        return false;
      }
      node.inputs["in"] = float(value);
    }
  }
  for (const auto &[name, default_value] : {std::pair{"min", 0.0f}, std::pair{"max", 1.0f}}) {
    if (!read_procedural_float_control(
            source,
            nodedef,
            name,
            default_value,
            false,
            graph,
            &node,
            ctx.depth + 1,
            ctx.error_message,
            {ctx.active_shaders, ctx.float_emitted_shaders, ctx.emitted_color4_shaders}))
    {
      return false;
    }
  }
  const auto minimum = node.inputs.find("min");
  const auto maximum = node.inputs.find("max");
  if (minimum != node.inputs.end() && maximum != node.inputs.end() &&
      minimum->second > maximum->second)
  {
    core_set_error(ctx.error_message, nodedef + " requires min <= max");
    return false;
  }
  if (!core_read_uniform_procedural_control(source,
                                            nodedef,
                                            "seed",
                                            pxr::SdfValueTypeNames->Int,
                                            0,
                                            &node.int_inputs["seed"],
                                            ctx.error_message))
  {
    return false;
  }
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The registry entry: the color3 and float chains' random branches,
 * dispatched by the calling chain's output type. A random id reaching a
 * chain that had no branch for it fell through to that chain's
 * unsupported-node tail; the per-type else arms reproduce those tails
 * verbatim. */
bool read_random(const pxr::UsdShadeShader &source,
                 const string &nodedef,
                 const string &shader_path,
                 const Type output_type,
                 const ReadContext &ctx,
                 Link *result)
{
  switch (output_type) {
    case Type::Color3:
      if (nodedef == randomcolor_float_id || nodedef == randomcolor_integer_id) {
        return read_color3_randomcolor_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (is_randomfloat(nodedef)) {
        return read_float_randomfloat_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Color4:
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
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

void register_random_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_random};
  for (const char *id : {randomfloat_float_id,
                         randomfloat_integer_id,
                         randomcolor_float_id,
                         randomcolor_integer_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
