/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib_defs.mtlx procedural noise (see lower_noise.cpp for the
 * family's lowering): the Perlin noise2d/3d and fBm fractal2d/3d variants in
 * every value type, the integer-lattice cellnoise, the Worley/Voronoi
 * distance subset, and the artist-facing unifiednoise switch. */
constexpr const char *noise2d_float_id = "ND_noise2d_float";
constexpr const char *noise2d_color3_id = "ND_noise2d_color3";
constexpr const char *noise2d_color3fa_id = "ND_noise2d_color3FA";
constexpr const char *noise2d_vector2_id = "ND_noise2d_vector2";
constexpr const char *noise2d_vector2fa_id = "ND_noise2d_vector2FA";
constexpr const char *noise2d_vector3_id = "ND_noise2d_vector3";
constexpr const char *noise2d_vector3fa_id = "ND_noise2d_vector3FA";
constexpr const char *cellnoise2d_float_id = "ND_cellnoise2d_float";
constexpr const char *cellnoise3d_float_id = "ND_cellnoise3d_float";
constexpr const char *worleynoise2d_float_id = "ND_worleynoise2d_float";
constexpr const char *worleynoise2d_vector2_id = "ND_worleynoise2d_vector2";
constexpr const char *worleynoise2d_vector3_id = "ND_worleynoise2d_vector3";
constexpr const char *worleynoise3d_float_id = "ND_worleynoise3d_float";
constexpr const char *worleynoise3d_vector2_id = "ND_worleynoise3d_vector2";
constexpr const char *worleynoise3d_vector3_id = "ND_worleynoise3d_vector3";
/* MaterialX unifiednoise is an authored switch over Perlin/cell/Worley/fractal
 * noise; the branch selectors must be compile-time (literal or
 * constant-driven) while the value controls may vary. */
constexpr const char *unifiednoise2d_float_id = "ND_unifiednoise2d_float";
constexpr const char *unifiednoise3d_float_id = "ND_unifiednoise3d_float";
constexpr const char *noise3d_float_id = "ND_noise3d_float";
constexpr const char *noise3d_color3_id = "ND_noise3d_color3";
constexpr const char *noise3d_color3fa_id = "ND_noise3d_color3FA";
constexpr const char *noise3d_vector2_id = "ND_noise3d_vector2";
constexpr const char *noise3d_vector2fa_id = "ND_noise3d_vector2FA";
constexpr const char *noise3d_vector3_id = "ND_noise3d_vector3";
constexpr const char *noise3d_vector3fa_id = "ND_noise3d_vector3FA";
constexpr const char *fractal2d_float_id = "ND_fractal2d_float";
constexpr const char *fractal3d_float_id = "ND_fractal3d_float";
constexpr const char *fractal2d_color3_id = "ND_fractal2d_color3";
constexpr const char *fractal3d_color3_id = "ND_fractal3d_color3";
constexpr const char *fractal2d_color3fa_id = "ND_fractal2d_color3FA";
constexpr const char *fractal3d_color3fa_id = "ND_fractal3d_color3FA";
constexpr const char *fractal2d_vector2_id = "ND_fractal2d_vector2";
constexpr const char *fractal3d_vector2_id = "ND_fractal3d_vector2";
constexpr const char *fractal2d_vector2fa_id = "ND_fractal2d_vector2FA";
constexpr const char *fractal3d_vector2fa_id = "ND_fractal3d_vector2FA";
constexpr const char *fractal2d_vector3_id = "ND_fractal2d_vector3";
constexpr const char *fractal3d_vector3_id = "ND_fractal3d_vector3";
constexpr const char *fractal2d_vector3fa_id = "ND_fractal2d_vector3FA";
constexpr const char *fractal3d_vector3fa_id = "ND_fractal3d_vector3FA";
/* The four-channel Perlin/fBm siblings; the reader shape follows
 * the genosl mx_noise*_vector4/mx_fractal*_vector4 definitions as authority. */
constexpr const char *noise2d_color4_id = "ND_noise2d_color4";
constexpr const char *noise2d_color4fa_id = "ND_noise2d_color4FA";
constexpr const char *noise2d_vector4_id = "ND_noise2d_vector4";
constexpr const char *noise2d_vector4fa_id = "ND_noise2d_vector4FA";
constexpr const char *noise3d_color4_id = "ND_noise3d_color4";
constexpr const char *noise3d_color4fa_id = "ND_noise3d_color4FA";
constexpr const char *noise3d_vector4_id = "ND_noise3d_vector4";
constexpr const char *noise3d_vector4fa_id = "ND_noise3d_vector4FA";
constexpr const char *fractal2d_color4_id = "ND_fractal2d_color4";
constexpr const char *fractal2d_color4fa_id = "ND_fractal2d_color4FA";
constexpr const char *fractal2d_vector4_id = "ND_fractal2d_vector4";
constexpr const char *fractal2d_vector4fa_id = "ND_fractal2d_vector4FA";
constexpr const char *fractal3d_color4_id = "ND_fractal3d_color4";
constexpr const char *fractal3d_color4fa_id = "ND_fractal3d_color4FA";
constexpr const char *fractal3d_vector4_id = "ND_fractal3d_vector4";
constexpr const char *fractal3d_vector4fa_id = "ND_fractal3d_vector4FA";
/* Coordinate producers the default/literal procedural coordinate synthesizes
 * (family-local copies; the originals stay in usdshade_reader.cpp with the
 * families still dispatching through its chains). */
constexpr const char *position_vector3_id = "ND_position_vector3";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
constexpr const char *constant_vector3_id = "ND_constant_vector3";
constexpr const char *constant_vector2_id = "ND_constant_vector2";

bool is_native_noise_family(const string &nodedef)
{
  return nodedef == noise2d_float_id || nodedef == noise2d_color3_id ||
         nodedef == noise2d_color3fa_id || nodedef == noise2d_color4_id ||
         nodedef == noise2d_color4fa_id || nodedef == noise2d_vector2_id ||
         nodedef == noise2d_vector2fa_id || nodedef == noise2d_vector3_id ||
         nodedef == noise2d_vector3fa_id || nodedef == noise2d_vector4_id ||
         nodedef == noise2d_vector4fa_id || nodedef == noise3d_float_id ||
         nodedef == noise3d_color3_id || nodedef == noise3d_color3fa_id ||
         nodedef == noise3d_color4_id || nodedef == noise3d_color4fa_id ||
         nodedef == noise3d_vector2_id || nodedef == noise3d_vector2fa_id ||
         nodedef == noise3d_vector3_id || nodedef == noise3d_vector3fa_id ||
         nodedef == noise3d_vector4_id || nodedef == noise3d_vector4fa_id;
}

bool is_native_fractal2d_family(const string &nodedef)
{
  return nodedef == fractal2d_float_id || nodedef == fractal2d_color3_id ||
         nodedef == fractal2d_color3fa_id || nodedef == fractal2d_color4_id ||
         nodedef == fractal2d_color4fa_id || nodedef == fractal2d_vector2_id ||
         nodedef == fractal2d_vector2fa_id || nodedef == fractal2d_vector3_id ||
         nodedef == fractal2d_vector3fa_id || nodedef == fractal2d_vector4_id ||
         nodedef == fractal2d_vector4fa_id;
}

bool is_native_fractal3d_family(const string &nodedef)
{
  return nodedef == fractal3d_float_id || nodedef == fractal3d_color3_id ||
         nodedef == fractal3d_color3fa_id || nodedef == fractal3d_color4_id ||
         nodedef == fractal3d_color4fa_id || nodedef == fractal3d_vector2_id ||
         nodedef == fractal3d_vector2fa_id || nodedef == fractal3d_vector3_id ||
         nodedef == fractal3d_vector3fa_id || nodedef == fractal3d_vector4_id ||
         nodedef == fractal3d_vector4fa_id;
}

bool is_native_noise_or_fractal_family(const string &nodedef)
{
  return is_native_noise_family(nodedef) || is_native_fractal2d_family(nodedef) ||
         is_native_fractal3d_family(nodedef);
}

bool native_noise_or_fractal_is_3d(const string &nodedef)
{
  return nodedef.find("noise3d") != string::npos || nodedef.find("fractal3d") != string::npos;
}

bool native_noise_or_fractal_is_float(const string &nodedef)
{
  return nodedef == noise2d_float_id || nodedef == noise3d_float_id ||
         nodedef == fractal2d_float_id || nodedef == fractal3d_float_id;
}

bool native_noise_or_fractal_is_color3(const string &nodedef)
{
  return nodedef == noise2d_color3_id || nodedef == noise2d_color3fa_id ||
         nodedef == noise3d_color3_id || nodedef == noise3d_color3fa_id ||
         nodedef == fractal2d_color3_id || nodedef == fractal2d_color3fa_id ||
         nodedef == fractal3d_color3_id || nodedef == fractal3d_color3fa_id;
}

bool native_noise_or_fractal_is_color4(const string &nodedef)
{
  return nodedef == noise2d_color4_id || nodedef == noise2d_color4fa_id ||
         nodedef == noise3d_color4_id || nodedef == noise3d_color4fa_id ||
         nodedef == fractal2d_color4_id || nodedef == fractal2d_color4fa_id ||
         nodedef == fractal3d_color4_id || nodedef == fractal3d_color4fa_id;
}

bool native_noise_or_fractal_is_vector2(const string &nodedef)
{
  return nodedef == noise2d_vector2_id || nodedef == noise2d_vector2fa_id ||
         nodedef == noise3d_vector2_id || nodedef == noise3d_vector2fa_id ||
         nodedef == fractal2d_vector2_id || nodedef == fractal2d_vector2fa_id ||
         nodedef == fractal3d_vector2_id || nodedef == fractal3d_vector2fa_id;
}

bool native_noise_or_fractal_uses_scalar_amplitude(const string &nodedef)
{
  return nodedef == noise2d_float_id || nodedef == noise2d_color3fa_id ||
         nodedef == noise2d_color4fa_id || nodedef == noise2d_vector2fa_id ||
         nodedef == noise2d_vector3fa_id || nodedef == noise2d_vector4fa_id ||
         nodedef == noise3d_float_id || nodedef == noise3d_color3fa_id ||
         nodedef == noise3d_color4fa_id || nodedef == noise3d_vector2fa_id ||
         nodedef == noise3d_vector3fa_id || nodedef == noise3d_vector4fa_id ||
         nodedef == fractal2d_float_id || nodedef == fractal2d_color3fa_id ||
         nodedef == fractal2d_color4fa_id || nodedef == fractal2d_vector2fa_id ||
         nodedef == fractal2d_vector3fa_id || nodedef == fractal2d_vector4fa_id ||
         nodedef == fractal3d_float_id || nodedef == fractal3d_color3fa_id ||
         nodedef == fractal3d_color4fa_id || nodedef == fractal3d_vector2fa_id ||
         nodedef == fractal3d_vector3fa_id || nodedef == fractal3d_vector4fa_id;
}

const pxr::SdfValueTypeName &native_noise_or_fractal_usd_output_type(const string &nodedef)
{
  if (native_noise_or_fractal_is_float(nodedef)) {
    return pxr::SdfValueTypeNames->Float;
  }
  if (native_noise_or_fractal_is_color3(nodedef)) {
    return pxr::SdfValueTypeNames->Color3f;
  }
  if (native_noise_or_fractal_is_vector2(nodedef)) {
    return pxr::SdfValueTypeNames->Float2;
  }
  if (native_noise_or_fractal_is_color4(nodedef)) {
    return pxr::SdfValueTypeNames->Color4f;
  }
  if (nodedef.find("vector4") != string::npos) {
    return pxr::SdfValueTypeNames->Float4;
  }
  return pxr::SdfValueTypeNames->Float3;
}

struct CellNoiseSpec {
  const char *nodedef;
  const char *input_name;
  Type input_type;
};

const CellNoiseSpec *cellnoise_spec(const string &nodedef)
{
  static const CellNoiseSpec specs[] = {
      {cellnoise2d_float_id, "texcoord", Type::Vector2},
      {cellnoise3d_float_id, "position", Type::Vector3},
  };
  for (const CellNoiseSpec &spec : specs) {
    if (nodedef == spec.nodedef) {
      return &spec;
    }
  }
  return nullptr;
}

struct WorleyNoiseSpec {
  const char *nodedef;
  const char *input_name;
  Type input_type;
  Type output_type;
};

const WorleyNoiseSpec *worleynoise_spec(const string &nodedef)
{
  static const WorleyNoiseSpec specs[] = {
      {worleynoise2d_float_id, "texcoord", Type::Vector2, Type::Float},
      {worleynoise2d_vector2_id, "texcoord", Type::Vector2, Type::Vector2},
      {worleynoise2d_vector3_id, "texcoord", Type::Vector2, Type::Vector3},
      {worleynoise3d_float_id, "position", Type::Vector3, Type::Float},
      {worleynoise3d_vector2_id, "position", Type::Vector3, Type::Vector2},
      {worleynoise3d_vector3_id, "position", Type::Vector3, Type::Vector3},
  };
  for (const WorleyNoiseSpec &spec : specs) {
    if (nodedef == spec.nodedef) {
      return &spec;
    }
  }
  return nullptr;
}

bool is_unifiednoise(const string &nodedef)
{
  return nodedef == unifiednoise2d_float_id || nodedef == unifiednoise3d_float_id;
}

bool unifiednoise_is_3d(const string &nodedef)
{
  return nodedef == unifiednoise3d_float_id;
}

const char *unifiednoise_coordinate_input(const string &nodedef)
{
  return unifiednoise_is_3d(nodedef) ? "position" : "texcoord";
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

bool read_procedural_octaves_control(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     Graph *graph,
                                     Node *node,
                                     const int depth,
                                     string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("octaves"));
  const string message =
      nodedef + " requires a literal (>= 1), connected or omitted integer input 'octaves'";
  if (input && input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
    core_set_error(error_message, message);
    return false;
  }
  switch (core_procedural_control_state(input)) {
    case ProceduralControl::Default:
      node->int_inputs["octaves"] = 3;
      return true;
    case ProceduralControl::Literal: {
      int value;
      if (!input.Get(&value) || value < 1) {
        core_set_error(error_message, message);
        return false;
      }
      node->int_inputs["octaves"] = value;
      return true;
    }
    case ProceduralControl::Connected: {
      std::unordered_set<string> active_shaders;
      std::unordered_map<string, string> emitted_shaders;
      Link link;
      if (!core_read_integer_output(
              input, graph, &link, &active_shaders, &emitted_shaders, depth, error_message))
      {
        return false;
      }
      node->links["octaves"] = link;
      return true;
    }
    case ProceduralControl::Invalid:
      break;
  }
  core_set_error(error_message, message);
  return false;
}

/* The coordinate of a 2D (texcoord) or 3D (position) procedural. Omitted or
 * typed-but-unvalued resolves to the NodeDef defaultgeomprop: UV0 for
 * texcoord (the renderer's default UV set, as for the image and other
 * procedural nodes) and Pobject for position. A literal becomes a constant
 * producer, so the lowered node always reads a linked coordinate. */
bool read_procedural_coordinate(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const char *name,
                                const bool is_3d,
                                Graph *graph,
                                Link *result,
                                const int depth,
                                string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
  const string message = nodedef + " requires a finite literal, connected or omitted " +
                         (is_3d ? "vector3" : "vector2") + " input '" + name + "'";
  if (input && (is_3d ? !core_is_usd_vector3_type(input.GetTypeName()) :
                        input.GetTypeName() != pxr::SdfValueTypeNames->Float2))
  {
    core_set_error(error_message, message);
    return false;
  }
  const ProceduralControl state = core_procedural_control_state(input);
  if (state == ProceduralControl::Invalid) {
    core_set_error(error_message, message);
    return false;
  }
  if (state == ProceduralControl::Connected) {
    std::unordered_set<string> active_shaders;
    return is_3d ? core_read_vector3_output(
                       input, graph, result, &active_shaders, depth, error_message) :
                   core_read_vector2_output(
                       input, graph, result, &active_shaders, depth, error_message);
  }
  Node coordinate;
  coordinate.name = core_unique_node_name(*graph,
                                          source.GetPrim().GetName().GetString() + "." + name,
                                          source.GetPrim().GetPath().GetString() + "." + name);
  const Type type = is_3d ? Type::Vector3 : Type::Vector2;
  coordinate.outputs["out"] = type;
  if (state == ProceduralControl::Default) {
    if (is_3d) {
      coordinate.nodedef = position_vector3_id;
      coordinate.string_inputs["space"] = "object";
    }
    else {
      coordinate.nodedef = geompropvalue_vector2_id;
      coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    }
  }
  else if (is_3d) {
    pxr::GfVec3f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(error_message, message);
      return false;
    }
    coordinate.nodedef = constant_vector3_id;
    coordinate.vector3_inputs["value"] = make_float3(value[0], value[1], value[2]);
  }
  else {
    pxr::GfVec2f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(error_message, message);
      return false;
    }
    coordinate.nodedef = constant_vector2_id;
    coordinate.vector2_inputs["value"] = make_float2(value[0], value[1]);
  }
  *result = {coordinate.name, "out", type};
  graph->nodes.push_back(std::move(coordinate));
  return true;
}

/* Coordinate operand of cellnoise/worleynoise/unifiednoise: an omitted or
 * typed-but-unvalued port resolves to UV0/Pobject; a literal or connection
 * keeps the existing operand reader. */
bool read_procedural_coordinate_operand(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        const char *name,
                                        const bool is_3d,
                                        Graph *graph,
                                        Node *node,
                                        const int depth,
                                        string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
  if (input && (is_3d ? !core_is_usd_vector3_type(input.GetTypeName()) :
                        input.GetTypeName() != pxr::SdfValueTypeNames->Float2))
  {
    core_set_error(error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  if (core_procedural_control_state(input) == ProceduralControl::Default) {
    Link link;
    if (!read_procedural_coordinate(
            source, nodedef, name, is_3d, graph, &link, depth, error_message))
    {
      return false;
    }
    node->links[name] = link;
    return true;
  }
  std::unordered_set<string> active_shaders;
  return is_3d ? core_read_vector3_operand(
                     source, nodedef, name, graph, node, &active_shaders, depth, error_message) :
                 core_read_vector2_operand(
                     source, nodedef, name, graph, node, &active_shaders, depth, error_message);
}

/* Reads every ND_noise2d/3d and ND_fractal2d/3d variant into one IR shape.
 * Each control may be a literal, a connection (constant or varying) or
 * omitted (NodeDef default); the coordinate defaults to UV0/Pobject. Only
 * the inputs the NodeDef declares are accepted. The math is unchanged:
 * lower_noise.cpp lowers literals and links through the same nodes. */
bool read_native_noise_or_fractal_node(const pxr::UsdShadeShader &source,
                                       Graph *graph,
                                       Node *node,
                                       const int depth,
                                       string *error_message,
                                       const ProceduralFloatContext &context = {})
{
  const string nodedef = node->nodedef;
  const bool is_fractal = is_native_fractal2d_family(nodedef) ||
                          is_native_fractal3d_family(nodedef);
  const bool is_3d = native_noise_or_fractal_is_3d(nodedef);
  const char *coordinate_name = is_3d ? "position" : "texcoord";
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    const bool declared = name == "amplitude" || name == coordinate_name ||
                          (is_fractal ?
                               (name == "octaves" || name == "lacunarity" || name == "diminish") :
                               name == "pivot");
    if (!declared) {
      core_set_error(error_message, nodedef + " has an unsupported input '" + name + "'");
      return false;
    }
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  const pxr::SdfValueTypeName &expected_output = native_noise_or_fractal_usd_output_type(nodedef);
  if (source.GetOutputs().size() != 1 || !output ||
      (expected_output == pxr::SdfValueTypeNames->Float3 ?
           !core_is_usd_vector3_type(output.GetTypeName()) :
           output.GetTypeName() != expected_output))
  {
    core_set_error(error_message, nodedef + " requires one correctly typed output 'out'");
    return false;
  }

  const bool scalar_amplitude = native_noise_or_fractal_uses_scalar_amplitude(nodedef);
  const bool is_vector2 = native_noise_or_fractal_is_vector2(nodedef);
  const bool is_four_channel = expected_output == pxr::SdfValueTypeNames->Color4f ||
                               expected_output == pxr::SdfValueTypeNames->Float4;
  if (scalar_amplitude) {
    if (!read_procedural_float_control(
            source, nodedef, "amplitude", 1.0f, false, graph, node, depth, error_message, context))
    {
      return false;
    }
  }
  else {
    const pxr::UsdShadeInput amplitude = source.GetInput(pxr::TfToken("amplitude"));
    const char *type_name = is_vector2 ? "vector2" : is_four_channel ? "vector4" : "vector3";
    const string message = nodedef + " requires a finite literal, connected or omitted " +
                           type_name + " input 'amplitude'";
    if (amplitude && (is_vector2      ? amplitude.GetTypeName() != pxr::SdfValueTypeNames->Float2 :
                      is_four_channel ? amplitude.GetTypeName() != pxr::SdfValueTypeNames->Float4 :
                                        !core_is_usd_vector3_type(amplitude.GetTypeName())))
    {
      core_set_error(error_message, message);
      return false;
    }
    switch (core_procedural_control_state(amplitude)) {
      case ProceduralControl::Default:
        if (is_vector2) {
          node->vector2_inputs["amplitude"] = make_float2(1.0f, 1.0f);
        }
        else if (is_four_channel) {
          node->vector4_inputs["amplitude"] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
        else {
          node->vector3_inputs["amplitude"] = make_float3(1.0f, 1.0f, 1.0f);
        }
        break;
      case ProceduralControl::Literal:
        if (is_vector2) {
          pxr::GfVec2f value;
          if (!amplitude.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
            core_set_error(error_message, message);
            return false;
          }
          node->vector2_inputs["amplitude"] = make_float2(value[0], value[1]);
        }
        else if (is_four_channel) {
          pxr::GfVec4f value;
          if (!amplitude.Get(&value) || !core_color4_is_finite(value)) {
            core_set_error(error_message, message);
            return false;
          }
          node->vector4_inputs["amplitude"] = make_float4(value[0], value[1], value[2], value[3]);
        }
        else {
          pxr::GfVec3f value;
          if (!amplitude.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
              !std::isfinite(value[2]))
          {
            core_set_error(error_message, message);
            return false;
          }
          node->vector3_inputs["amplitude"] = make_float3(value[0], value[1], value[2]);
        }
        break;
      case ProceduralControl::Connected: {
        std::unordered_set<string> active_shaders;
        std::unordered_map<string, string> emitted_shaders;
        Link link;
        const bool read = is_vector2 ?
                              core_read_vector2_output(
                                  amplitude, graph, &link, &active_shaders, depth, error_message) :
                          is_four_channel ?
                              core_read_vector4_output(amplitude,
                                                       graph,
                                                       &link,
                                                       &active_shaders,
                                                       &emitted_shaders,
                                                       depth,
                                                       error_message) :
                              core_read_vector3_output(
                                  amplitude, graph, &link, &active_shaders, depth, error_message);
        if (!read) {
          return false;
        }
        node->links["amplitude"] = link;
        break;
      }
      case ProceduralControl::Invalid:
        core_set_error(error_message, message);
        return false;
    }
  }

  if (is_fractal) {
    if (!read_procedural_octaves_control(source, nodedef, graph, node, depth, error_message) ||
        !read_procedural_float_control(source,
                                       nodedef,
                                       "lacunarity",
                                       2.0f,
                                       true,
                                       graph,
                                       node,
                                       depth,
                                       error_message,
                                       context) ||
        !read_procedural_float_control(
            source, nodedef, "diminish", 0.5f, false, graph, node, depth, error_message, context))
    {
      return false;
    }
  }
  else if (!read_procedural_float_control(
               source, nodedef, "pivot", 0.0f, false, graph, node, depth, error_message, context))
  {
    return false;
  }

  Link coordinate;
  if (!read_procedural_coordinate(
          source, nodedef, coordinate_name, is_3d, graph, &coordinate, depth, error_message))
  {
    return false;
  }
  node->links[coordinate_name] = coordinate;
  return true;
}

/* ND_worleynoise2d/3d (float, vector2, vector3): jitter is a literal in
 * [0,1], a connection (Voronoi Randomness socket) or omitted (1.0); style is
 * a literal, constant-connected or omitted Distance (0); the coordinate may
 * be omitted (UV0 / Pobject), a literal or a link. */
bool read_worleynoise_node(const pxr::UsdShadeShader &source,
                           const string &nodedef,
                           const WorleyNoiseSpec &spec,
                           Graph *graph,
                           Node *node,
                           const int depth,
                           string *error_message)
{
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  const pxr::SdfValueTypeName output_type = spec.output_type == Type::Float ?
                                                pxr::SdfValueTypeNames->Float :
                                            spec.output_type == Type::Vector2 ?
                                                pxr::SdfValueTypeNames->Float2 :
                                                pxr::SdfValueTypeNames->Float3;
  if (!core_shader_inputs_within_signature(
          source, nodedef, {spec.input_name, "jitter", "style"}, {"out"}, error_message) ||
      !output || !core_usd_value_types_match(output.GetTypeName(), output_type))
  {
    core_set_error(error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  int style = 0;
  if (!read_procedural_float_control(
          source, nodedef, "jitter", 1.0f, false, graph, node, depth, error_message) ||
      !core_read_uniform_procedural_control(
          source, nodedef, "style", pxr::SdfValueTypeNames->Int, 0, &style, error_message))
  {
    return false;
  }
  const auto jitter = node->inputs.find("jitter");
  if ((jitter != node->inputs.end() && (jitter->second < 0.0f || jitter->second > 1.0f)) ||
      (style != 0 && style != 1))
  {
    core_set_error(error_message,
                   nodedef + " requires jitter in [0,1] and style 0 (distance) or 1 (solid)");
    return false;
  }
  node->int_inputs["style"] = style;
  return read_procedural_coordinate_operand(source,
                                            nodedef,
                                            spec.input_name,
                                            spec.input_type == Type::Vector3,
                                            graph,
                                            node,
                                            depth,
                                            error_message);
}

/* Vector4 chain branch: the Float4-producing noise/fractal variants. The
 * vector4 chain records the produced node at its dispatch position, so the
 * hook-wired ctx.emitted_shaders carries the chain's memo. */
bool read_vector4_noise_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node noise;
  noise.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  noise.nodedef = nodedef;
  if (!read_native_noise_or_fractal_node(source, graph, &noise, ctx.depth + 1, error_message)) {
    return false;
  }
  noise.outputs["out"] = Type::Vector4;
  *result = {noise.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, noise.name);
  graph->nodes.push_back(std::move(noise));
  return true;
}

/* Color4 chain branch (the color4 chain also records at the dispatch
 * position). */
bool read_color4_noise_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node noise;
  noise.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  noise.nodedef = nodedef;
  if (!read_native_noise_or_fractal_node(source, graph, &noise, ctx.depth + 1, error_message)) {
    return false;
  }
  noise.outputs["out"] = Type::Color4;
  *result = {noise.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, noise.name);
  graph->nodes.push_back(std::move(noise));
  return true;
}

/* Color3 chain branch (that chain keeps no memo at the dispatch position). */
bool read_color3_noise_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node noise;
  noise.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  noise.nodedef = nodedef;
  if (!read_native_noise_or_fractal_node(source, graph, &noise, ctx.depth + 1, error_message)) {
    return false;
  }
  noise.outputs["out"] = Type::Color3;
  *result = {noise.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(noise));
  return true;
}

/* Vector2 chain branches: the vector2 noise/fractal variants and the
 * vector2-producing worleynoise, ending in the chain's shared result tail. */
bool read_vector2_noise_shader(const pxr::UsdShadeShader &source,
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
  if (!read_native_noise_or_fractal_node(source, graph, &node, ctx.depth + 1, error_message)) {
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector2_worleynoise_shader(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const WorleyNoiseSpec &spec,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  if (!read_worleynoise_node(source, nodedef, spec, graph, &node, ctx.depth + 1, error_message)) {
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Vector3 chain branches: the vector3-producing worleynoise and the
 * noise/fractal variants the chain admitted through its
 * "not float, not color3, not vector2" arm. */
bool read_vector3_worleynoise_shader(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const WorleyNoiseSpec &spec,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (!read_worleynoise_node(source, nodedef, spec, graph, &node, ctx.depth + 1, error_message)) {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector3_noise_shader(const pxr::UsdShadeShader &source,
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
  if (!read_native_noise_or_fractal_node(source, graph, &node, ctx.depth + 1, error_message)) {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Float chain branches. These replace arms of the float chain's recorded
 * else-if section, which memoizes under shader_path + "." + output at its
 * shared tail: on success each handler emplaces through the hook-wired
 * ctx.float_emitted_shaders / ctx.float_emitted_key, exactly as the section
 * tail it replaces did. */
bool read_float_noise_shader(const pxr::UsdShadeShader &source,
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
  if (!read_native_noise_or_fractal_node(
          source,
          graph,
          &node,
          ctx.depth + 1,
          error_message,
          {ctx.active_shaders, ctx.float_emitted_shaders, ctx.emitted_color4_shaders}))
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

bool read_float_unifiednoise_shader(const pxr::UsdShadeShader &source,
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
  /* Every control may be a literal, driven by a constant node, or omitted
   * (stdlib_defs.mtlx default); the coordinate may also be a link or
   * default to UV0 / Pobject. freq, offset, outmin, outmax, lacunarity,
   * diminish and (Worley only) jitter may also be VARYING connections: each
   * has a socket (VectorMath, MapRange, Noise, Voronoi Randomness). type,
   * style, clampoutput and octaves select the lowered branch, so a varying
   * connection there is refused with a message naming the input. */
  if (!core_shader_inputs_within_signature(source,
                                           nodedef,
                                           {unifiednoise_coordinate_input(nodedef),
                                            "freq",
                                            "offset",
                                            "jitter",
                                            "outmin",
                                            "outmax",
                                            "clampoutput",
                                            "octaves",
                                            "lacunarity",
                                            "diminish",
                                            "type",
                                            "style"},
                                           {"out"},
                                           error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float)
  {
    core_set_error(error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  const bool is_3d = unifiednoise_is_3d(nodedef);
  if (!read_procedural_coordinate_operand(source,
                                          nodedef,
                                          unifiednoise_coordinate_input(nodedef),
                                          is_3d,
                                          graph,
                                          &node,
                                          ctx.depth + 1,
                                          error_message))
  {
    return false;
  }
  /* A connection that is not a folded constant node is read as a link. */
  const auto varying_connection = [&](const char *name) {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
    pxr::VtValue value;
    return input && core_procedural_control_state(input) == ProceduralControl::Connected &&
           !core_constant_source_value(input, &value);
  };
  for (const auto &[name, default_value] : {std::pair{"freq", 1.0f}, std::pair{"offset", 0.0f}})
  {
    if (varying_connection(name)) {
      const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
      if (is_3d ? !core_is_usd_vector3_type(input.GetTypeName()) :
                  input.GetTypeName() != pxr::SdfValueTypeNames->Float2)
      {
        core_set_error(error_message, nodedef + " does not match its exact MaterialX signature");
        return false;
      }
      std::unordered_set<string> active_shaders;
      Link link;
      if (!(is_3d ? core_read_vector3_output(
                        input, graph, &link, &active_shaders, ctx.depth + 1, error_message) :
                    core_read_vector2_output(
                        input, graph, &link, &active_shaders, ctx.depth + 1, error_message)))
      {
        return false;
      }
      node.links[name] = link;
      continue;
    }
    if (is_3d) {
      pxr::GfVec3f value;
      if (!core_read_uniform_procedural_control(source,
                                                nodedef,
                                                name,
                                                pxr::SdfValueTypeNames->Float3,
                                                pxr::GfVec3f(default_value),
                                                &value,
                                                error_message))
      {
        return false;
      }
      if (!std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2])) {
        core_set_error(error_message, nodedef + " requires finite vector3 input '" + name + "'");
        return false;
      }
      node.vector3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
    else {
      pxr::GfVec2f value;
      if (!core_read_uniform_procedural_control(source,
                                                nodedef,
                                                name,
                                                pxr::SdfValueTypeNames->Float2,
                                                pxr::GfVec2f(default_value),
                                                &value,
                                                error_message))
      {
        return false;
      }
      if (!std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(error_message, nodedef + " requires finite vector2 input '" + name + "'");
        return false;
      }
      node.vector2_inputs[name] = make_float2(value[0], value[1]);
    }
  }
  for (const auto &[name, default_value] : {std::pair{"jitter", 1.0f},
                                            std::pair{"outmin", 0.0f},
                                            std::pair{"outmax", 1.0f},
                                            std::pair{"lacunarity", 2.0f},
                                            std::pair{"diminish", 0.5f}})
  {
    if (varying_connection(name)) {
      if (!read_procedural_float_control(source,
                                         nodedef,
                                         name,
                                         default_value,
                                         false,
                                         graph,
                                         &node,
                                         ctx.depth + 1,
                                         error_message))
      {
        return false;
      }
      continue;
    }
    float value;
    if (!core_read_uniform_procedural_control(source,
                                              nodedef,
                                              name,
                                              pxr::SdfValueTypeNames->Float,
                                              default_value,
                                              &value,
                                              error_message))
    {
      return false;
    }
    if (!std::isfinite(value)) {
      core_set_error(error_message, nodedef + " requires finite float input '" + name + "'");
      return false;
    }
    node.inputs[name] = value;
  }
  const auto literal_float = [&](const char *name, const float fallback) {
    const auto value = node.inputs.find(name);
    return value == node.inputs.end() ? fallback : value->second;
  };
  if (literal_float("lacunarity", 1.0f) <= 0.0f) {
    core_set_error(error_message, nodedef + " requires lacunarity > 0");
    return false;
  }
  for (const auto &[name, default_value] :
       {std::pair{"octaves", 3}, std::pair{"type", 0}, std::pair{"style", 0}})
  {
    int value;
    if (!core_read_uniform_procedural_control(source,
                                              nodedef,
                                              name,
                                              pxr::SdfValueTypeNames->Int,
                                              default_value,
                                              &value,
                                              error_message))
    {
      return false;
    }
    node.int_inputs[name] = value;
  }
  bool clamp_value = true;
  if (!core_read_uniform_procedural_control(source,
                                            nodedef,
                                            "clampoutput",
                                            pxr::SdfValueTypeNames->Bool,
                                            true,
                                            &clamp_value,
                                            error_message))
  {
    return false;
  }
  node.int_inputs["clampoutput"] = clamp_value ? 1 : 0;
  /* The authored controls were inserted just above; the selector re-reads
   * below use find-based locals instead of map lookups that could throw. */
  const auto authored_float = [&](const char *name) { return node.inputs.find(name); };
  const auto authored_int = [&](const char *name) {
    const auto value = node.int_inputs.find(name);
    return value == node.int_inputs.end() ? 0 : value->second;
  };
  /* An inverted outmin > outmax is an exact linear remap when the output
   * is not clamped; clamp(x, lo, hi) with lo > hi is undefined in the
   * MaterialX GLSL/OSL range, so that combination stays refused. */
  if (clamp_value && node.inputs.contains("outmin") && node.inputs.contains("outmax") &&
      authored_float("outmin")->second > authored_float("outmax")->second)
  {
    core_set_error(error_message, nodedef + " requires outmin <= outmax when clampoutput is true");
    return false;
  }
  if (authored_int("octaves") < 1 || authored_int("type") < 0 || authored_int("type") > 3 ||
      (authored_int("type") == 2 && authored_int("style") != 0 && authored_int("style") != 1) ||
      (authored_int("type") != 2 &&
       (node.links.contains("jitter") || !node.inputs.contains("jitter") ||
        authored_float("jitter")->second != 1.0f)))
  {
    core_set_error(error_message,
                   nodedef +
                       " requires type 0..3, octaves >= 1, jitter 1.0 (literal) outside Worley, "
                       "and Worley style 0 or 1");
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

bool read_float_cellnoise_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const CellNoiseSpec &spec,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  /* The coordinate may be omitted (UV0 / Pobject), a literal or a link. */
  if (!core_shader_inputs_within_signature(
          source, nodedef, {spec.input_name}, {"out"}, error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float)
  {
    core_set_error(error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  if (!read_procedural_coordinate_operand(source,
                                          nodedef,
                                          spec.input_name,
                                          spec.input_type == Type::Vector3,
                                          graph,
                                          &node,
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

bool read_float_worleynoise_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const WorleyNoiseSpec &spec,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  string *error_message = ctx.error_message;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  if (!read_worleynoise_node(source, nodedef, spec, graph, &node, ctx.depth + 1, error_message)) {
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

/* The registry entry: each typed chain's noise branches, dispatched by the
 * calling chain's output type. A family id reaching a chain that had no
 * branch for it fell through to that chain's unsupported-node tail; the
 * per-type else arms reproduce those tails verbatim. */
bool read_noise(const pxr::UsdShadeShader &source,
                const string &nodedef,
                const string &shader_path,
                const Type output_type,
                const ReadContext &ctx,
                Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (is_native_noise_or_fractal_family(nodedef) &&
          native_noise_or_fractal_usd_output_type(nodedef) == pxr::SdfValueTypeNames->Float4)
      {
        return read_vector4_noise_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (is_native_noise_or_fractal_family(nodedef) &&
          native_noise_or_fractal_is_color4(nodedef))
      {
        return read_color4_noise_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (is_native_noise_or_fractal_family(nodedef) &&
          native_noise_or_fractal_is_color3(nodedef))
      {
        return read_color3_noise_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (is_native_noise_or_fractal_family(nodedef) &&
          native_noise_or_fractal_is_vector2(nodedef))
      {
        return read_vector2_noise_shader(source, nodedef, shader_path, ctx, result);
      }
      if (const WorleyNoiseSpec *spec = worleynoise_spec(nodedef);
          spec && spec->output_type == Type::Vector2)
      {
        return read_vector2_worleynoise_shader(source, nodedef, shader_path, *spec, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (is_native_noise_or_fractal_family(nodedef) &&
          native_noise_or_fractal_is_float(nodedef))
      {
        return read_float_noise_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_unifiednoise(nodedef)) {
        return read_float_unifiednoise_shader(source, nodedef, shader_path, ctx, result);
      }
      if (const CellNoiseSpec *spec = cellnoise_spec(nodedef)) {
        return read_float_cellnoise_shader(source, nodedef, shader_path, *spec, ctx, result);
      }
      if (const WorleyNoiseSpec *spec = worleynoise_spec(nodedef);
          spec && spec->output_type == Type::Float)
      {
        return read_float_worleynoise_shader(source, nodedef, shader_path, *spec, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (const WorleyNoiseSpec *spec = worleynoise_spec(nodedef);
          spec && spec->output_type == Type::Vector3)
      {
        return read_vector3_worleynoise_shader(source, nodedef, shader_path, *spec, ctx, result);
      }
      if (is_native_noise_or_fractal_family(nodedef) &&
          !native_noise_or_fractal_is_float(nodedef) &&
          !native_noise_or_fractal_is_color3(nodedef) &&
          !native_noise_or_fractal_is_vector2(nodedef))
      {
        return read_vector3_noise_shader(source, nodedef, shader_path, ctx, result);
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

void register_noise_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_noise};
  for (const char *id : {noise2d_float_id,       noise2d_color3_id,      noise2d_color3fa_id,
                         noise2d_vector2_id,     noise2d_vector2fa_id,   noise2d_vector3_id,
                         noise2d_vector3fa_id,   noise2d_color4_id,      noise2d_color4fa_id,
                         noise2d_vector4_id,     noise2d_vector4fa_id,   noise3d_float_id,
                         noise3d_color3_id,      noise3d_color3fa_id,    noise3d_vector2_id,
                         noise3d_vector2fa_id,   noise3d_vector3_id,     noise3d_vector3fa_id,
                         noise3d_color4_id,      noise3d_color4fa_id,    noise3d_vector4_id,
                         noise3d_vector4fa_id,   fractal2d_float_id,     fractal2d_color3_id,
                         fractal2d_color3fa_id,  fractal2d_vector2_id,   fractal2d_vector2fa_id,
                         fractal2d_vector3_id,   fractal2d_vector3fa_id, fractal2d_color4_id,
                         fractal2d_color4fa_id,  fractal2d_vector4_id,   fractal2d_vector4fa_id,
                         fractal3d_float_id,     fractal3d_color3_id,    fractal3d_color3fa_id,
                         fractal3d_vector2_id,   fractal3d_vector2fa_id, fractal3d_vector3_id,
                         fractal3d_vector3fa_id, fractal3d_color4_id,    fractal3d_color4fa_id,
                         fractal3d_vector4_id,   fractal3d_vector4fa_id, cellnoise2d_float_id,
                         cellnoise3d_float_id,   worleynoise2d_float_id, worleynoise2d_vector2_id,
                         worleynoise2d_vector3_id, worleynoise3d_float_id,
                         worleynoise3d_vector2_id, worleynoise3d_vector3_id,
                         unifiednoise2d_float_id, unifiednoise3d_float_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
