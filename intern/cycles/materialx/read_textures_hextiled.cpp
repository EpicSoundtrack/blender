/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

#include "util/math.h"
#include "util/path.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX hex-tiled texture-sampler readers (the plain image/tiledimage
 * siblings read in read_textures.cpp; the family's lowering is
 * lower_textures_hextiled.cpp): ND_hextiledimage_color3/_color4 (MaterialX
 * 1.39 genglsl mx_hextiledimage.glsl) and ND_hextilednormalmap_vector3
 * (stdlib_defs.mtlx; mx_hextilednormalmap.glsl). */
constexpr const char *hextiledimage_color3_id = "ND_hextiledimage_color3";
constexpr const char *hextiledimage_color4_id = "ND_hextiledimage_color4";
constexpr const char *hextilednormalmap_vector3_id = "ND_hextilednormalmap_vector3";
/* Non-family ids the basis-vector expansion synthesizes. */
constexpr const char *normal_vector3_id = "ND_normal_vector3";
constexpr const char *tangent_vector3_id = "ND_tangent_vector3";
constexpr const char *crossproduct_vector3_id = "ND_crossproduct_vector3";
constexpr const char *normalize_vector3_id = "ND_normalize_vector3";
constexpr const char *geompropvalue_float_id = "ND_geompropvalue_float";

/* ND_hextiledimage_color3/_color4 (MaterialX 1.39 genglsl
 * mx_hextiledimage.glsl + lib/mx_hextile.glsl, Mikkelsen 2022 hex tiling).
 * The reader admits literal controls (each defaulting to its NodeDef value)
 * and a literal, linked or defaultgeomprop UV0 texcoord;
 * lower_textures_hextiled.cpp lowers the hex-cell math, hash, per-tile
 * transforms, three image samples and the luminance/falloff blend onto
 * native math and ImageTextureNodes. */
bool read_hextiledimage_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               Graph *graph,
                               Link *result,
                               const int depth,
                               string *error_message)
{
  const bool color4 = nodedef == "ND_hextiledimage_color4";
  const pxr::SdfValueTypeName output_type = color4 ? pxr::SdfValueTypeNames->Color4f :
                                                     pxr::SdfValueTypeNames->Color3f;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != output_type || source.GetOutputs().size() != 1) {
    core_set_error(error_message, nodedef + " requires exactly one matching output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "file" && name != "default" && name != "texcoord" && name != "tiling" &&
        name != "rotation" && name != "rotationrange" && name != "scale" && name != "scalerange" &&
        name != "offset" && name != "offsetrange" && name != "falloff" &&
        name != "falloffcontrast" && name != "lumacoeffs")
    {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  string file_path;
  if (!source.GetInput(pxr::TfToken("file"))) {
    core_set_error(error_message, nodedef + " file asset is unavailable or invalid");
    return false;
  }
  if (!core_read_filename_value_input(
          source.GetInput(pxr::TfToken("file")), nodedef, "file", &file_path, error_message))
  {
    return false;
  }
  if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
      path_file_size(file_path) == 0)
  {
    core_set_error(error_message, nodedef + " file asset is unavailable or invalid");
    return false;
  }
  if (!output.GetAttr().GetColorSpace().IsEmpty()) {
    core_set_error(error_message, nodedef + " output colorspace transforms are unsupported");
    return false;
  }
  string colorspace;
  const pxr::TfToken authored_colorspace =
      source.GetInput(pxr::TfToken("file")).GetAttr().GetColorSpace();
  if (!authored_colorspace.IsEmpty()) {
    colorspace = authored_colorspace.GetString();
    if (colorspace != "raw" && colorspace != "srgb_texture" && colorspace != "lin_rec709") {
      core_set_error(error_message,
                     nodedef + " has unsupported authored colorspace '" + colorspace + "'");
      return false;
    }
  }

  Node tile;
  tile.nodedef = nodedef;
  tile.asset_inputs["file"] = file_path;
  tile.string_inputs["colorspace"] = colorspace;
  const auto authored = [&](const char *name, pxr::UsdShadeInput *input) {
    *input = source.GetInput(pxr::TfToken(name));
    return *input && (input->GetAttr().HasAuthoredValueOpinion() ||
                      core_composed_connection_count(input->GetAttr()) != 0);
  };
  const auto refuse = [&](const char *name, const char *what) {
    core_set_error(error_message,
                   nodedef + " requires literal finite " + what + " input '" + name +
                       "' or a single connected source (time samples are not lowered)");
    return false;
  };
  const std::pair<const char *, float> float_controls[] = {{"rotation", 1.0f},
                                                           {"scale", 1.0f},
                                                           {"offset", 1.0f},
                                                           {"falloff", 0.5f},
                                                           {"falloffcontrast", 0.5f}};
  /* A control may instead be connected (per-pixel operands in the hex-tiled
   * lowering network); the link is exclusive of the literal. */
  const auto connected =
      [&](const char *name, pxr::UsdShadeInput *input, const pxr::SdfValueTypeName &type) {
        *input = source.GetInput(pxr::TfToken(name));
        return *input && input->GetTypeName() == type && input->HasConnectedSource() &&
               input->GetAttr().GetNumTimeSamples() == 0 &&
               core_composed_connection_count(input->GetAttr()) == 1;
      };
  for (const auto &[name, fallback] : float_controls) {
    pxr::UsdShadeInput input;
    float value = fallback;
    if (connected(name, &input, pxr::SdfValueTypeNames->Float)) {
      std::unordered_set<string> active;
      std::unordered_map<string, string> emitted;
      /* The chain-local read_float_output overload the old service called
       * carries a function-local color4 memo; reproduced here. */
      std::unordered_map<string, string> emitted_color4;
      Link link;
      if (!core_read_float_output(
              input, graph, &link, &active, &emitted, &emitted_color4, depth + 1, error_message))
      {
        return false;
      }
      tile.links[name] = link;
      continue;
    }
    if (authored(name, &input) &&
        (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource() ||
         input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&value) || !std::isfinite(value)))
    {
      return refuse(name, "float");
    }
    tile.inputs[name] = value;
  }
  const std::pair<const char *, float2> vector2_controls[] = {
      {"tiling", make_float2(1.0f, 1.0f)},
      {"rotationrange", make_float2(0.0f, 360.0f)},
      {"scalerange", make_float2(0.5f, 2.0f)},
      {"offsetrange", make_float2(0.0f, 1.0f)}};
  for (const auto &[name, fallback] : vector2_controls) {
    pxr::UsdShadeInput input;
    float2 value = fallback;
    pxr::GfVec2f usd_value;
    if (connected(name, &input, pxr::SdfValueTypeNames->Float2)) {
      std::unordered_set<string> active;
      Link link;
      if (!core_read_vector2_output(input, graph, &link, &active, depth + 1, error_message)) {
        return false;
      }
      tile.links[name] = link;
      continue;
    }
    if (authored(name, &input)) {
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2 || input.HasConnectedSource() ||
          input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&usd_value) ||
          !std::isfinite(usd_value[0]) || !std::isfinite(usd_value[1]))
      {
        return refuse(name, "vector2");
      }
      value = make_float2(usd_value[0], usd_value[1]);
    }
    tile.vector2_inputs[name] = value;
  }
  {
    pxr::UsdShadeInput input;
    float3 value = make_float3(0.2722287f, 0.6740818f, 0.0536895f);
    pxr::GfVec3f usd_value;
    if (connected("lumacoeffs", &input, pxr::SdfValueTypeNames->Color3f)) {
      std::unordered_set<string> active;
      /* The chain-local read_color_output overload the old service called
       * carries a function-local color4 memo; reproduced here. */
      std::unordered_map<string, string> emitted_color4;
      Link link;
      if (!core_read_color_output(
              input, graph, &link, &active, &emitted_color4, depth + 1, error_message))
      {
        return false;
      }
      tile.links["lumacoeffs"] = link;
    }
    else if (authored("lumacoeffs", &input)) {
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f || input.HasConnectedSource() ||
          input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&usd_value) ||
          !std::isfinite(usd_value[0]) || !std::isfinite(usd_value[1]) ||
          !std::isfinite(usd_value[2]))
      {
        return refuse("lumacoeffs", "color3");
      }
      value = make_float3(usd_value[0], usd_value[1], usd_value[2]);
    }
    if (!tile.links.contains("lumacoeffs")) {
      tile.color3_inputs["lumacoeffs"] = value;
    }
  }

  Link texcoord;
  pxr::UsdShadeInput texcoord_input;
  if (!authored("texcoord", &texcoord_input)) {
    Node coordinate;
    coordinate.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".texcoord", shader_path + ".texcoord");
    coordinate.nodedef = "ND_geompropvalue_vector2";
    coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    coordinate.outputs["out"] = Type::Vector2;
    texcoord = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
  }
  else if (!core_read_image_vector_texcoord(
               source, nodedef, graph, &texcoord, depth + 1, error_message))
  {
    return false;
  }
  tile.links["texcoord"] = texcoord;
  tile.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  const Type tile_output_type = color4 ? Type::Color4 : Type::Color3;
  tile.outputs["out"] = tile_output_type;
  *result = {tile.name, "out", tile_output_type};
  graph->nodes.push_back(std::move(tile));
  return true;
}

/* ND_hextilednormalmap_vector3 (stdlib_defs.mtlx nodedef; MaterialX
 * 1.39 genglsl mx_hextilednormalmap.glsl + lib/mx_hextile.glsl +
 * lib/mx_geometry.glsl). The hex-cell coordinates, hash, per-tile UV
 * transforms and pow(w, 7)/Schlick-gain weights are the ones
 * ND_hextiledimage uses (no luminance weighting); each tile's sample is
 * decoded (flip_g, 2 nm - 1) into its own tangent frame, which is T/B rotated
 * about N by the tile rotation and scaled by strength, and the three normals
 * are combined with mx_gradient_blend_3_normals. lower_textures_hextiled.cpp
 * lowers it through the shared HextileNetworkBuilder. Controls are literal
 * (NodeDef default when unauthored) or one connected source; an empty file
 * samples 'default'. Unauthored normal/tangent/bitangent are the NodeDef's
 * Nworld/Tworld/Bworld: the world shading normal and Cycles' UV-map normal
 * basis (TangentNode and B = sign * normalize(cross(N, T)), the
 * ND_bitangent_vector3 expansion), the same frame the stock normal-map
 * lowering of ND_normalmap_float uses. */
bool read_hextilednormalmap_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   Graph *graph,
                                   Link *result,
                                   const int depth,
                                   string *error_message)
{
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || !core_is_usd_vector3_type(output.GetTypeName()) ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, nodedef + " requires exactly one vector3 output 'out'");
    return false;
  }
  if (!output.GetAttr().GetColorSpace().IsEmpty()) {
    core_set_error(error_message, nodedef + " output colorspace transforms are unsupported");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "file" && name != "default" && name != "texcoord" && name != "tiling" &&
        name != "rotation" && name != "rotationrange" && name != "scale" && name != "scalerange" &&
        name != "offset" && name != "offsetrange" && name != "falloff" && name != "strength" &&
        name != "flip_g" && name != "normal" && name != "tangent" && name != "bitangent")
    {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  const auto authored = [&](const char *name, pxr::UsdShadeInput *input) {
    *input = source.GetInput(pxr::TfToken(name));
    return *input && (input->GetAttr().HasAuthoredValueOpinion() ||
                      core_composed_connection_count(input->GetAttr()) != 0);
  };
  const auto refuse = [&](const char *name, const char *what) {
    core_set_error(error_message,
                   nodedef + " requires literal finite " + what + " input '" + name +
                       "' or a single connected source (time samples are not lowered)");
    return false;
  };
  const auto connected = [&](const char *name, pxr::UsdShadeInput *input, const bool vector3) {
    *input = source.GetInput(pxr::TfToken(name));
    return *input && input->HasConnectedSource() && input->GetAttr().GetNumTimeSamples() == 0 &&
           core_composed_connection_count(input->GetAttr()) == 1 &&
           (vector3 ? core_is_usd_vector3_type(input->GetTypeName()) : true);
  };

  Node tile;
  tile.nodedef = nodedef;
  string file_path;
  string colorspace;
  pxr::UsdShadeInput file_input;
  if (authored("file", &file_input)) {
    if (!core_read_filename_value_input(file_input, nodedef, "file", &file_path, error_message)) {
      if (error_message && error_message->empty()) {
        core_set_error(error_message, nodedef + " requires a uniform filename 'file'");
      }
      return false;
    }
    if (!file_path.empty() && (path_is_relative(file_path) || !path_is_file(file_path) ||
                               path_file_size(file_path) == 0))
    {
      core_set_error(error_message, nodedef + " file asset is unavailable or invalid");
      return false;
    }
    const pxr::TfToken authored_colorspace = file_input.GetAttr().GetColorSpace();
    if (!authored_colorspace.IsEmpty()) {
      colorspace = authored_colorspace.GetString();
      if (colorspace != "raw" && colorspace != "srgb_texture" && colorspace != "lin_rec709") {
        core_set_error(error_message,
                       nodedef + " has unsupported authored colorspace '" + colorspace + "'");
        return false;
      }
    }
  }
  /* The file holds vector (normal) data: MaterialX applies no color transform
   * to a non-color image without an authored colorspace. An empty colorspace
   * would lower to Cycles "auto", which decodes 8-bit files as sRGB, so an
   * unauthored colorspace is raw data (as read_image_vector_controls and the
   * latlongimage lowering already do). An authored colorspace is kept. */
  if (colorspace.empty()) {
    colorspace = "raw";
  }
  tile.asset_inputs["file"] = file_path;
  tile.string_inputs["colorspace"] = colorspace;

  const std::pair<const char *, float> float_controls[] = {{"rotation", 1.0f},
                                                           {"scale", 1.0f},
                                                           {"offset", 1.0f},
                                                           {"falloff", 0.5f},
                                                           {"strength", 1.0f}};
  for (const auto &[name, fallback] : float_controls) {
    pxr::UsdShadeInput input;
    float value = fallback;
    if (connected(name, &input, false) && input.GetTypeName() == pxr::SdfValueTypeNames->Float) {
      std::unordered_set<string> active;
      std::unordered_map<string, string> emitted;
      /* As above: the old overload's function-local color4 memo. */
      std::unordered_map<string, string> emitted_color4;
      Link link;
      if (!core_read_float_output(
              input, graph, &link, &active, &emitted, &emitted_color4, depth + 1, error_message))
      {
        return false;
      }
      tile.links[name] = link;
      continue;
    }
    if (authored(name, &input) &&
        (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource() ||
         input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&value) || !std::isfinite(value)))
    {
      return refuse(name, "float");
    }
    tile.inputs[name] = value;
  }
  const std::pair<const char *, float2> vector2_controls[] = {
      {"tiling", make_float2(1.0f, 1.0f)},
      {"rotationrange", make_float2(0.0f, 360.0f)},
      {"scalerange", make_float2(0.5f, 2.0f)},
      {"offsetrange", make_float2(0.0f, 1.0f)}};
  for (const auto &[name, fallback] : vector2_controls) {
    pxr::UsdShadeInput input;
    float2 value = fallback;
    pxr::GfVec2f usd_value;
    if (connected(name, &input, false) && input.GetTypeName() == pxr::SdfValueTypeNames->Float2) {
      std::unordered_set<string> active;
      Link link;
      if (!core_read_vector2_output(input, graph, &link, &active, depth + 1, error_message)) {
        return false;
      }
      tile.links[name] = link;
      continue;
    }
    if (authored(name, &input)) {
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2 || input.HasConnectedSource() ||
          input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&usd_value) ||
          !std::isfinite(usd_value[0]) || !std::isfinite(usd_value[1]))
      {
        return refuse(name, "vector2");
      }
      value = make_float2(usd_value[0], usd_value[1]);
    }
    tile.vector2_inputs[name] = value;
  }
  {
    /* 'default' is only sampled when the file is empty; it stays literal. */
    pxr::UsdShadeInput input;
    pxr::GfVec3f usd_value(0.5f, 0.5f, 1.0f);
    if (authored("default", &input) &&
        (!core_is_usd_vector3_type(input.GetTypeName()) || input.HasConnectedSource() ||
         core_composed_connection_count(input.GetAttr()) != 0 ||
         input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&usd_value) ||
         !std::isfinite(usd_value[0]) || !std::isfinite(usd_value[1]) ||
         !std::isfinite(usd_value[2])))
    {
      core_set_error(error_message, nodedef + " requires literal finite vector3 input 'default'");
      return false;
    }
    tile.vector3_inputs["default"] = make_float3(usd_value[0], usd_value[1], usd_value[2]);
  }
  {
    pxr::UsdShadeInput input;
    bool flip_g = false;
    if (authored("flip_g", &input) &&
        (input.GetTypeName() != pxr::SdfValueTypeNames->Bool || input.HasConnectedSource() ||
         core_composed_connection_count(input.GetAttr()) != 0 ||
         input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&flip_g)))
    {
      core_set_error(error_message, nodedef + " requires literal boolean input 'flip_g'");
      return false;
    }
    tile.int_inputs["flip_g"] = flip_g ? 1 : 0;
  }

  const string base_name = source.GetPrim().GetName().GetString();
  /* Default Nworld/Tworld/Bworld helpers, created on first use. */
  string world_normal, world_tangent;
  std::vector<Node> basis_nodes;
  const auto helper = [&](const char *suffix, const char *helper_nodedef, const Type type) {
    Node helper_node;
    helper_node.name = core_unique_node_name(*graph, base_name + suffix, shader_path + suffix);
    for (const Node &pending : basis_nodes) {
      if (pending.name == helper_node.name) {
        helper_node.name += "_";
      }
    }
    helper_node.nodedef = helper_nodedef;
    helper_node.outputs["out"] = type;
    return helper_node;
  };
  const auto ensure_normal = [&]() {
    if (world_normal.empty()) {
      Node normal = helper(".Nworld", normal_vector3_id, Type::Vector3);
      normal.string_inputs["space"] = "world";
      world_normal = normal.name;
      basis_nodes.push_back(std::move(normal));
    }
    return world_normal;
  };
  const auto ensure_tangent = [&]() {
    if (world_tangent.empty()) {
      Node tangent = helper(".Tworld", tangent_vector3_id, Type::Vector3);
      tangent.string_inputs["space"] = "__cycles_normal_basis";
      tangent.int_inputs["index"] = 0;
      world_tangent = tangent.name;
      basis_nodes.push_back(std::move(tangent));
    }
    return world_tangent;
  };
  for (const char *name : {"normal", "tangent", "bitangent"}) {
    pxr::UsdShadeInput input;
    if (connected(name, &input, true)) {
      std::unordered_set<string> active;
      Link link;
      if (!core_read_vector3_output(input, graph, &link, &active, depth + 1, error_message)) {
        return false;
      }
      tile.links[name] = link;
      continue;
    }
    if (authored(name, &input)) {
      pxr::GfVec3f usd_value;
      if (!core_is_usd_vector3_type(input.GetTypeName()) || input.HasConnectedSource() ||
          core_composed_connection_count(input.GetAttr()) != 0 ||
          input.GetAttr().GetNumTimeSamples() != 0 || !input.Get(&usd_value) ||
          !std::isfinite(usd_value[0]) || !std::isfinite(usd_value[1]) ||
          !std::isfinite(usd_value[2]))
      {
        return refuse(name, "vector3");
      }
      tile.vector3_inputs[name] = make_float3(usd_value[0], usd_value[1], usd_value[2]);
      continue;
    }
    if (string(name) == "normal") {
      tile.links[name] = {ensure_normal(), "out", Type::Vector3};
    }
    else if (string(name) == "tangent") {
      tile.links[name] = {ensure_tangent(), "out", Type::Vector3};
    }
    else {
      /* Bworld = sign * normalize(cross(N, T)) (ND_bitangent_vector3 world). */
      const string n = ensure_normal();
      const string t = ensure_tangent();
      Node cross = helper(".Bworld.cross", crossproduct_vector3_id, Type::Vector3);
      cross.links["in1"] = {n, "out", Type::Vector3};
      cross.links["in2"] = {t, "out", Type::Vector3};
      Node unit = helper(".Bworld.unit", normalize_vector3_id, Type::Vector3);
      unit.links["in"] = {cross.name, "out", Type::Vector3};
      Node sign = helper(".Bworld.sign", geompropvalue_float_id, Type::Float);
      sign.string_inputs["geomprop"] = "tangent_sign";
      Node bitangent = helper(".Bworld", "ND_multiply_vector3FA", Type::Vector3);
      bitangent.links["in1"] = {unit.name, "out", Type::Vector3};
      bitangent.links["in2"] = {sign.name, "out", Type::Float};
      tile.links[name] = {bitangent.name, "out", Type::Vector3};
      for (Node *created : {&cross, &unit, &sign, &bitangent}) {
        basis_nodes.push_back(std::move(*created));
      }
    }
  }

  Link texcoord;
  pxr::UsdShadeInput texcoord_input;
  if (!authored("texcoord", &texcoord_input)) {
    Node coordinate;
    coordinate.name = core_unique_node_name(
        *graph, base_name + ".texcoord", shader_path + ".texcoord");
    coordinate.nodedef = "ND_geompropvalue_vector2";
    coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    coordinate.outputs["out"] = Type::Vector2;
    texcoord = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
  }
  else if (!core_read_image_vector_texcoord(
               source, nodedef, graph, &texcoord, depth + 1, error_message))
  {
    return false;
  }
  for (Node &created : basis_nodes) {
    graph->nodes.push_back(std::move(created));
  }
  tile.links["texcoord"] = texcoord;
  tile.name = core_unique_node_name(*graph, base_name, shader_path);
  tile.outputs["out"] = Type::Vector3;
  *result = {tile.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(tile));
  return true;
}

/* Replaces the family's read_vector3_output() else-if arm, reproducing the
 * chain's node preamble and its shared commit tail. An empty file with all
 * 16 inputs authored as unconnected literals folds to a constant
 * (lower_textures_hextiled.cpp's hextilednormalmap_constant_value);
 * everything else (a texture file, unauthored NodeDef defaults, the default
 * Nworld/Tworld/Bworld basis, linked controls) takes the hex-tiled sampling
 * network (read_hextilednormalmap_shader). */
bool read_vector3_hextilednormalmap_shader(const pxr::UsdShadeShader &source,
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

  bool literal_subset = source.GetInputs().size() == 16;
  for (const char *name : {"file",
                           "default",
                           "texcoord",
                           "tiling",
                           "rotation",
                           "rotationrange",
                           "scale",
                           "scalerange",
                           "offset",
                           "offsetrange",
                           "falloff",
                           "strength",
                           "flip_g",
                           "normal",
                           "tangent",
                           "bitangent"})
  {
    const pxr::UsdShadeInput literal = source.GetInput(pxr::TfToken(name));
    literal_subset = literal_subset && literal && literal.GetAttr().HasAuthoredValueOpinion() &&
                     core_composed_connection_count(literal.GetAttr()) == 0;
  }
  if (literal_subset) {
    string literal_file;
    literal_subset = core_read_filename_value_input(source.GetInput(pxr::TfToken("file")),
                                                    nodedef,
                                                    "file",
                                                    &literal_file,
                                                    nullptr) &&
                     literal_file.empty();
  }
  if (!literal_subset) {
    return read_hextilednormalmap_shader(
        source, nodedef, path, graph, result, ctx.depth, ctx.error_message);
  }
  if (!core_shader_has_exact_signature(source,
                                       {"file",
                                        "default",
                                        "texcoord",
                                        "tiling",
                                        "rotation",
                                        "rotationrange",
                                        "scale",
                                        "scalerange",
                                        "offset",
                                        "offsetrange",
                                        "falloff",
                                        "strength",
                                        "flip_g",
                                        "normal",
                                        "tangent",
                                        "bitangent"},
                                       {"out"},
                                       ctx.error_message) ||
      !core_is_usd_vector3_type(source.GetOutput(pxr::TfToken("out")).GetTypeName()))
  {
    return false;
  }
  string file_path;
  if (!core_read_filename_value_input(source.GetInput(pxr::TfToken("file")),
                                      nodedef,
                                      "file",
                                      &file_path,
                                      ctx.error_message) ||
      !file_path.empty() ||
      /* Any finite default; graph validate() admits a non-flat one only with
       * a shared tile rotation. */
      !core_read_literal_vector3_input(source, nodedef, "default", &node, ctx.error_message) ||
      !core_read_literal_vector2_input(source, nodedef, "texcoord", &node, ctx.error_message) ||
      !core_read_literal_vector2_input(source, nodedef, "tiling", &node, ctx.error_message) ||
      !core_read_literal_vector2_input(
          source, nodedef, "rotationrange", &node, ctx.error_message) ||
      !core_read_literal_vector2_input(source, nodedef, "scalerange", &node, ctx.error_message) ||
      !core_read_literal_vector2_input(
          source, nodedef, "offsetrange", &node, ctx.error_message) ||
      !core_read_literal_vector3_input(source, nodedef, "normal", &node, ctx.error_message) ||
      !core_read_literal_vector3_input(source, nodedef, "tangent", &node, ctx.error_message) ||
      !core_read_literal_vector3_input(source, nodedef, "bitangent", &node, ctx.error_message))
  {
    core_set_error(ctx.error_message,
                   nodedef + " is supported only for an empty file with literal controls");
    return false;
  }
  for (const char *name : {"rotation", "scale", "offset", "falloff", "strength"}) {
    const pxr::UsdShadeInput scalar = source.GetInput(pxr::TfToken(name));
    float &slot = node.inputs[name];
    if (!scalar || scalar.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        scalar.HasConnectedSource() || !scalar.Get(&slot) || !std::isfinite(slot))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite float input '" + name + "'");
      return false;
    }
  }
  const pxr::UsdShadeInput flip = source.GetInput(pxr::TfToken("flip_g"));
  bool flip_g = false;
  if (!flip || flip.GetTypeName() != pxr::SdfValueTypeNames->Bool || flip.HasConnectedSource() ||
      !flip.Get(&flip_g))
  {
    core_set_error(ctx.error_message, nodedef + " requires literal boolean input 'flip_g'");
    return false;
  }
  node.int_inputs["flip_g"] = flip_g ? 1 : 0;
  node.asset_inputs["file"] = file_path;
  /* The chain's shared commit tail. */
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The one dispatch entry for the family's 3 registered ids. Each chain arm
 * admits exactly the ids the old chain branch handled; a (nodedef,
 * output_type) combination with no old branch reproduces that chain's
 * unsupported-node tail verbatim (every registered id intercepts all eight
 * typed chains). */
bool read_textures_hextiled(const pxr::UsdShadeShader &source,
                            const string &nodedef,
                            const string &shader_path,
                            const Type output_type,
                            const ReadContext &ctx,
                            Link *result)
{
  switch (output_type) {
    case Type::Color4:
      if (nodedef == hextiledimage_color4_id) {
        /* Hex-tiled sampling lowered in lower_textures_hextiled.cpp. */
        if (!read_hextiledimage_shader(
                source, nodedef, shader_path, ctx.graph, result, ctx.depth, ctx.error_message))
        {
          return false;
        }
        ctx.emitted_shaders->emplace(shader_path, result->source_node);
        return true;
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == hextiledimage_color3_id) {
        /* Hex-tiled sampling lowered in lower_textures_hextiled.cpp. */
        return read_hextiledimage_shader(
            source, nodedef, shader_path, ctx.graph, result, ctx.depth, ctx.error_message);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == hextilednormalmap_vector3_id) {
        return read_vector3_hextilednormalmap_shader(source, nodedef, shader_path, ctx, result);
      }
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
    case Type::Vector2:
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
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

void register_textures_hextiled_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_textures_hextiled};
  for (const char *id :
       {hextiledimage_color3_id, hextiledimage_color4_id, hextilednormalmap_vector3_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
