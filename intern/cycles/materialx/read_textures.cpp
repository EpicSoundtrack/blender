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
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

#include "util/math.h"
#include "util/path.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX texture-sampler readers (see read_textures_hextiled.cpp for the
 * hex-tiled siblings and lower_textures.cpp for the family's lowering): the
 * stdlib image readers in every value type and the real-world-unit
 * tiledimage family. */
constexpr const char *image_float_id = "ND_image_float";
constexpr const char *image_color3_id = "ND_image_color3";
constexpr const char *image_color4_id = "ND_image_color4";
constexpr const char *image_vector2_id = "ND_image_vector2";
constexpr const char *image_vector3_id = "ND_image_vector3";
constexpr const char *image_vector4_id = "ND_image_vector4";
constexpr const char *tiledimage_float_id = "ND_tiledimage_float";
constexpr const char *tiledimage_color3_id = "ND_tiledimage_color3";
constexpr const char *tiledimage_color4_id = "ND_tiledimage_color4";
constexpr const char *tiledimage_vector2_id = "ND_tiledimage_vector2";
constexpr const char *tiledimage_vector3_id = "ND_tiledimage_vector3";
constexpr const char *tiledimage_vector4_id = "ND_tiledimage_vector4";
/* Non-family ids the moved readers synthesize or substitute. */
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_vector2_id = "ND_constant_vector2";
constexpr const char *constant_color3_id = "ND_constant_color3";
constexpr const char *dot_float_id = "ND_dot_float";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";

bool tiledimage_id_type(const string &nodedef, Type *type, pxr::SdfValueTypeName *usd_type)
{
  Type result;
  pxr::SdfValueTypeName result_usd_type;
  if (nodedef == tiledimage_float_id) {
    result = Type::Float;
    result_usd_type = pxr::SdfValueTypeNames->Float;
  }
  else if (nodedef == tiledimage_color3_id) {
    result = Type::Color3;
    result_usd_type = pxr::SdfValueTypeNames->Color3f;
  }
  else if (nodedef == tiledimage_color4_id) {
    result = Type::Color4;
    result_usd_type = pxr::SdfValueTypeNames->Color4f;
  }
  else if (nodedef == tiledimage_vector2_id) {
    result = Type::Vector2;
    result_usd_type = pxr::SdfValueTypeNames->Float2;
  }
  else if (nodedef == tiledimage_vector3_id) {
    result = Type::Vector3;
    result_usd_type = pxr::SdfValueTypeNames->Float3;
  }
  else if (nodedef == tiledimage_vector4_id) {
    result = Type::Vector4;
    result_usd_type = pxr::SdfValueTypeNames->Float4;
  }
  else {
    return false;
  }
  if (type) {
    *type = result;
  }
  if (usd_type) {
    *usd_type = result_usd_type;
  }
  return true;
}

bool read_tiledimage_shader(const pxr::UsdShadeShader &source,
                            const string &nodedef,
                            const Link &texcoord,
                            Node *node,
                            Link *result,
                            string *error_message)
{
  Type output_type;
  pxr::SdfValueTypeName usd_output_type;
  if (!tiledimage_id_type(nodedef, &output_type, &usd_output_type)) {
    return false;
  }
  if (!core_shader_has_exact_signature(source,
                                       {"file",
                                        "default",
                                        "texcoord",
                                        "uvtiling",
                                        "uvoffset",
                                        "realworldimagesize",
                                        "realworldtilesize",
                                        "filtertype",
                                        "framerange",
                                        "frameoffset",
                                        "frameendaction"},
                                       {"out"},
                                       error_message) ||
      (output_type == Type::Vector3 ?
           !core_is_usd_vector3_type(source.GetOutput(pxr::TfToken("out")).GetTypeName()) :
           source.GetOutput(pxr::TfToken("out")).GetTypeName() != usd_output_type))
  {
    return false;
  }
  string file_path;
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
  for (const char *input_name :
       {"uvtiling", "uvoffset", "realworldimagesize", "realworldtilesize"})
  {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    pxr::GfVec2f value;
    if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
        value_input.HasConnectedSource() || !value_input.Get(&value) || !std::isfinite(value[0]) ||
        !std::isfinite(value[1]) ||
        (string(input_name) == "realworldimagesize" && (value[0] == 0.0f || value[1] == 0.0f)))
    {
      core_set_error(error_message,
                     nodedef + " requires literal finite vector2 input '" + input_name + "'");
      return false;
    }
    node->vector2_inputs[input_name] = make_float2(value[0], value[1]);
  }
  const pxr::UsdShadeInput filter = source.GetInput(pxr::TfToken("filtertype"));
  string filter_value;
  if (!filter || filter.GetTypeName() != pxr::SdfValueTypeNames->String ||
      filter.HasConnectedSource() || !filter.Get(&filter_value) ||
      (filter_value != "closest" && filter_value != "linear" && filter_value != "cubic"))
  {
    core_set_error(error_message,
                   nodedef + " requires literal filtertype 'closest', 'linear', or 'cubic'");
    return false;
  }
  const pxr::UsdShadeInput framerange = source.GetInput(pxr::TfToken("framerange"));
  string framerange_value;
  if (!framerange || framerange.GetTypeName() != pxr::SdfValueTypeNames->String ||
      framerange.HasConnectedSource() || !framerange.Get(&framerange_value) ||
      !framerange_value.empty())
  {
    core_set_error(error_message, nodedef + " requires inert literal framerange ''");
    return false;
  }
  const pxr::UsdShadeInput frameendaction = source.GetInput(pxr::TfToken("frameendaction"));
  string frameendaction_value;
  if (!frameendaction || frameendaction.GetTypeName() != pxr::SdfValueTypeNames->String ||
      frameendaction.HasConnectedSource() || !frameendaction.Get(&frameendaction_value) ||
      frameendaction_value != "constant")
  {
    core_set_error(error_message, nodedef + " requires inert literal frameendaction 'constant'");
    return false;
  }
  const pxr::UsdShadeInput frameoffset = source.GetInput(pxr::TfToken("frameoffset"));
  int frameoffset_value = 0;
  if (!frameoffset || frameoffset.GetTypeName() != pxr::SdfValueTypeNames->Int ||
      frameoffset.HasConnectedSource() || !frameoffset.Get(&frameoffset_value) ||
      frameoffset_value != 0)
  {
    core_set_error(error_message, nodedef + " requires inert literal frameoffset 0");
    return false;
  }
  const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
  if (!default_input || default_input.HasConnectedSource() ||
      (output_type == Type::Vector3 ? !core_is_usd_vector3_type(default_input.GetTypeName()) :
                                      default_input.GetTypeName() != usd_output_type))
  {
    core_set_error(error_message,
                   nodedef + " requires a literal default input matching its output type");
    return false;
  }
  if (output_type == Type::Float) {
    float value;
    if (!default_input.Get(&value) || !std::isfinite(value)) {
      core_set_error(error_message, nodedef + " requires literal finite float default");
      return false;
    }
    node->inputs["default"] = value;
  }
  else if (output_type == Type::Color3 || output_type == Type::Vector3) {
    pxr::GfVec3f value;
    if (!default_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(error_message, nodedef + " requires literal finite default");
      return false;
    }
    if (output_type == Type::Color3) {
      node->color3_inputs["default"] = make_float3(value[0], value[1], value[2]);
    }
    else {
      node->vector3_inputs["default"] = make_float3(value[0], value[1], value[2]);
    }
  }
  else if (output_type == Type::Vector2) {
    pxr::GfVec2f value;
    if (!default_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(error_message, nodedef + " requires literal finite vector2 default");
      return false;
    }
    node->vector2_inputs["default"] = make_float2(value[0], value[1]);
  }
  else {
    pxr::GfVec4f value;
    if (!default_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(error_message, nodedef + " requires literal finite four-component default");
      return false;
    }
    if (output_type == Type::Color4) {
      node->float4_inputs["default"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    else {
      node->vector4_inputs["default"] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  node->asset_inputs["file"] = file_path;
  node->links["texcoord"] = texcoord;
  node->string_inputs["filtertype"] = filter_value;
  node->outputs["out"] = output_type;
  *result = {node->name, "out", output_type};
  return true;
}

bool read_tiledimage_float_dynamic(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const Link &texcoord,
                                   Graph *graph,
                                   std::unordered_set<string> *active_shaders,
                                   std::unordered_map<string, string> *emitted_shaders,
                                   std::unordered_map<string, string> *emitted_color4_shaders,
                                   int depth,
                                   Node *node,
                                   Link *result,
                                   string *error_message)
{
  Type output_type;
  pxr::SdfValueTypeName usd_output_type;
  if (!tiledimage_id_type(nodedef, &output_type, &usd_output_type)) {
    return false;
  }
  if (!core_shader_has_exact_signature(source,
                                       {"file",
                                        "default",
                                        "texcoord",
                                        "uvtiling",
                                        "uvoffset",
                                        "realworldimagesize",
                                        "realworldtilesize",
                                        "filtertype",
                                        "framerange",
                                        "frameoffset",
                                        "frameendaction"},
                                       {"out"},
                                       error_message) ||
      (output_type == Type::Vector3 ?
           !core_is_usd_vector3_type(source.GetOutput(pxr::TfToken("out")).GetTypeName()) :
           source.GetOutput(pxr::TfToken("out")).GetTypeName() != usd_output_type))
  {
    return false;
  }
  string file_path;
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
  string colorspace;
  if (!core_read_non_color_file_colorspace(
          source.GetInput(pxr::TfToken("file")), nodedef, "file", &colorspace, error_message))
  {
    return false;
  }
  node->string_inputs["colorspace"] = colorspace;
  std::unordered_set<string> active_vector2_shaders;
  for (const char *input_name :
       {"uvtiling", "uvoffset", "realworldimagesize", "realworldtilesize"})
  {
    const pxr::UsdShadeInput guarded = source.GetInput(pxr::TfToken(input_name));
    if (!guarded || core_composed_connection_count(guarded.GetAttr()) > 1 ||
        (core_composed_connection_count(guarded.GetAttr()) != 0 && !guarded.HasConnectedSource()))
    {
      return false;
    }
    if (!core_read_vector2_operand(source,
                                   nodedef,
                                   input_name,
                                   graph,
                                   node,
                                   &active_vector2_shaders,
                                   depth + 1,
                                   error_message))
    {
      return false;
    }
    const float2 *literal = [&]() -> const float2 * {
      const auto it = node->vector2_inputs.find(input_name);
      return it == node->vector2_inputs.end() ? nullptr : &it->second;
    }();
    if (string(input_name) == "realworldimagesize" && literal != nullptr &&
        (literal->x == 0.0f || literal->y == 0.0f))
    {
      return false;
    }
  }
  const pxr::UsdShadeInput filter = source.GetInput(pxr::TfToken("filtertype"));
  string filter_value;
  if (!filter || filter.GetTypeName() != pxr::SdfValueTypeNames->String ||
      filter.HasConnectedSource() || !filter.Get(&filter_value) ||
      (filter_value != "closest" && filter_value != "linear" && filter_value != "cubic"))
  {
    core_set_error(error_message,
                   nodedef + " requires literal filtertype 'closest', 'linear', or 'cubic'");
    return false;
  }
  const pxr::UsdShadeInput framerange = source.GetInput(pxr::TfToken("framerange"));
  string framerange_value;
  if (!framerange || framerange.GetTypeName() != pxr::SdfValueTypeNames->String ||
      framerange.HasConnectedSource() ||
      (framerange.GetAttr().HasAuthoredValueOpinion() && !framerange.Get(&framerange_value)) ||
      !framerange_value.empty())
  {
    core_set_error(error_message, nodedef + " requires inert literal framerange ''");
    return false;
  }
  const pxr::UsdShadeInput frameendaction = source.GetInput(pxr::TfToken("frameendaction"));
  string frameendaction_value;
  if (!frameendaction || frameendaction.GetTypeName() != pxr::SdfValueTypeNames->String ||
      frameendaction.HasConnectedSource() || !frameendaction.Get(&frameendaction_value) ||
      frameendaction_value != "constant")
  {
    core_set_error(error_message, nodedef + " requires inert literal frameendaction 'constant'");
    return false;
  }
  const pxr::UsdShadeInput frameoffset = source.GetInput(pxr::TfToken("frameoffset"));
  int frameoffset_value = 0;
  if (!frameoffset || frameoffset.GetTypeName() != pxr::SdfValueTypeNames->Int ||
      frameoffset.HasConnectedSource() || !frameoffset.Get(&frameoffset_value) ||
      frameoffset_value != 0)
  {
    core_set_error(error_message, nodedef + " requires inert literal frameoffset 0");
    return false;
  }
  const pxr::UsdShadeInput guarded_default = source.GetInput(pxr::TfToken("default"));
  if (!guarded_default || core_composed_connection_count(guarded_default.GetAttr()) > 1 ||
      (core_composed_connection_count(guarded_default.GetAttr()) != 0 &&
       !guarded_default.HasConnectedSource()))
  {
    return false;
  }
  if (!core_read_float_operand(source,
                               nodedef,
                               "default",
                               graph,
                               node,
                               active_shaders,
                               emitted_shaders,
                               emitted_color4_shaders,
                               depth + 1,
                               error_message))
  {
    return false;
  }
  node->asset_inputs["file"] = file_path;
  node->links["texcoord"] = texcoord;
  node->string_inputs["filtertype"] = filter_value;
  node->outputs["out"] = output_type;
  *result = {node->name, "out", output_type};
  return true;
}

bool image_color3_has_supported_signature(const pxr::UsdShadeShader &source,
                                          string *error_message)
{
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(error_message, "ND_image_color3 requires exactly one color3 output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "file" && name != "layer" && name != "default" && name != "texcoord" &&
        name != "uaddressmode" && name != "vaddressmode" && name != "filtertype" &&
        name != "framerange" && name != "frameoffset" && name != "frameendaction")
    {
      core_set_error(error_message, "ND_image_color3 has unsupported input '" + name + "'");
      return false;
    }
  }
  return true;
}

bool read_image_color3_string_control(const pxr::UsdShadeShader &source,
                                      const char *input_name,
                                      const char *default_value,
                                      string *value,
                                      string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(input_name));
  *value = default_value;
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->String || input.HasConnectedSource()) {
    core_set_error(error_message,
                   string("ND_image_color3 requires literal string input '") + input_name + "'");
    return false;
  }
  if (input.GetAttr().HasAuthoredValueOpinion() && !input.Get(value)) {
    core_set_error(error_message,
                   string("ND_image_color3 requires literal string input '") + input_name + "'");
    return false;
  }
  return true;
}

bool read_image_color3_int_control(const pxr::UsdShadeShader &source,
                                   const char *input_name,
                                   const int default_value,
                                   int *value,
                                   string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(input_name));
  *value = default_value;
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Int || input.HasConnectedSource()) {
    core_set_error(error_message,
                   string("ND_image_color3 requires literal integer input '") + input_name + "'");
    return false;
  }
  if (input.GetAttr().HasAuthoredValueOpinion() && !input.Get(value)) {
    core_set_error(error_message,
                   string("ND_image_color3 requires literal integer input '") + input_name + "'");
    return false;
  }
  return true;
}

/* Noise2D Vector2 retains image's linked-coordinate IR contract. The SDK
 * defaultgeomprop=UV0 form is a private coordinate producer, never literal
 * zero; authored literals use the existing exact image Float2 transport.
 * Despite the name this is a texture-family texcoord service (its only
 * caller is the tiledimage float route); the procedural-noise family itself
 * reads through read_noise.cpp. */
bool read_noise2d_vector_texcoord(const pxr::UsdShadeShader &source,
                                  const string &nodedef,
                                  Graph *graph,
                                  Link *result,
                                  const int depth,
                                  string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("texcoord"));
  if (input && input.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
      input.GetAttr().GetNumTimeSamples() == 0 && !input.GetAttr().HasAuthoredValueOpinion() &&
      !input.GetAttr().HasAuthoredConnections() &&
      core_composed_connection_count(input.GetAttr()) == 0 &&
      input.GetSdrMetadataByKey(pxr::TfToken("defaultgeomprop")) == "UV0")
  {
    Node coordinate;
    coordinate.name = core_unique_node_name(*graph,
                                            source.GetPrim().GetName().GetString() + ".texcoord",
                                            source.GetPrim().GetPath().GetString() + ".texcoord");
    coordinate.nodedef = geompropvalue_vector2_id;
    coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    coordinate.outputs["out"] = Type::Vector2;
    *result = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
    return true;
  }
  return core_read_image_vector_texcoord(source, nodedef, graph, result, depth, error_message);
}

bool read_image_vector_controls(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                Node *node,
                                string *error_message)
{
  if (source.GetOutputs().size() != 1 || !source.GetOutput(pxr::TfToken("out"))) {
    core_set_error(error_message, nodedef + " requires exactly one output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "file" && name != "layer" && name != "default" && name != "texcoord" &&
        name != "uaddressmode" && name != "vaddressmode" && name != "filtertype" &&
        name != "framerange" && name != "frameoffset" && name != "frameendaction")
    {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  string layer, uaddress, vaddress, filter, frames, end;
  int offset = 0;
  if (!read_image_color3_string_control(source, "layer", "", &layer, error_message) ||
      !read_image_color3_string_control(
          source, "uaddressmode", "periodic", &uaddress, error_message) ||
      !read_image_color3_string_control(
          source, "vaddressmode", "periodic", &vaddress, error_message) ||
      !read_image_color3_string_control(source, "filtertype", "linear", &filter, error_message) ||
      !read_image_color3_string_control(source, "framerange", "", &frames, error_message) ||
      !read_image_color3_int_control(source, "frameoffset", 0, &offset, error_message) ||
      !read_image_color3_string_control(
          source, "frameendaction", "constant", &end, error_message) ||
      !layer.empty() || uaddress != vaddress ||
      /* "constant" is admitted here; graph validate() requires a zero
       * default for it (Cycles CLIP). */
      (uaddress != "periodic" && uaddress != "clamp" && uaddress != "constant") ||
      (filter != "closest" && filter != "linear") || !frames.empty() || offset != 0 ||
      end != "constant")
  {
    core_set_error(error_message, nodedef + " has unsupported sampler, layer or frame controls");
    return false;
  }
  const pxr::TfToken colorspace = source.GetInput(pxr::TfToken("file")).GetAttr().GetColorSpace();
  if ((!colorspace.IsEmpty() && colorspace != pxr::TfToken("raw")) ||
      !source.GetOutput(pxr::TfToken("out")).GetAttr().GetColorSpace().IsEmpty())
  {
    core_set_error(error_message,
                   nodedef + " requires raw vector data without colorspace transforms");
    return false;
  }
  node->string_inputs["filtertype"] = filter;
  node->string_inputs["addressmode"] = uaddress;
  node->string_inputs["colorspace"] = "raw";
  return true;
}

/* The SDK default of an empty-filename image as a literal constant.
 * Deliberately narrow: a connected default is refused here rather than
 * routed through an identity dot. */
bool read_image_sdk_literal_default(const pxr::UsdShadeShader &source,
                                    const string &nodedef,
                                    const Type type,
                                    Node *node,
                                    string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("default"));
  const pxr::SdfValueTypeName expected = type == Type::Vector2 ? pxr::SdfValueTypeNames->Float2 :
                                                                 pxr::SdfValueTypeNames->Color3f;
  if (input && (!core_usd_value_types_match(input.GetTypeName(), expected) ||
                input.GetAttr().GetNumTimeSamples() != 0 ||
                core_composed_connection_count(input.GetAttr()) != 0 ||
                input.HasConnectedSource()))
  {
    core_set_error(error_message,
                   nodedef + " empty filename requires a static literal typed default");
    return false;
  }
  const bool authored = input && input.GetAttr().HasAuthoredValueOpinion();
  if (type == Type::Vector2) {
    pxr::GfVec2f value(0.0f);
    if (authored && (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]))) {
      core_set_error(error_message, nodedef + " empty filename requires a finite default");
      return false;
    }
    node->nodedef = constant_vector2_id;
    node->vector2_inputs["value"] = make_float2(value[0], value[1]);
  }
  else {
    pxr::GfVec3f value(0.0f);
    if (authored && (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
                     !std::isfinite(value[2])))
    {
      core_set_error(error_message, nodedef + " empty filename requires a finite default");
      return false;
    }
    node->nodedef = constant_color3_id;
    node->color3_inputs["value"] = make_float3(value[0], value[1], value[2]);
  }
  node->outputs["out"] = type;
  return true;
}

/* Replaces the family's read_vector4_output() branches. Both branches record
 * the produced node in the chain's emitted-shaders memo, exactly as the old
 * dispatch positions did. */
bool read_vector4_textures_shader(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;

  if (nodedef == tiledimage_vector4_id) {
    Link texcoord;
    if (!core_read_image_vector_texcoord(
            source_shader, nodedef, graph, &texcoord, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    Node tiled;
    tiled.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    tiled.nodedef = nodedef;
    if (!read_tiledimage_shader(
            source_shader, nodedef, texcoord, &tiled, result, ctx.error_message))
    {
      return false;
    }
    ctx.emitted_shaders->emplace(shader_path, tiled.name);
    graph->nodes.push_back(std::move(tiled));
    return true;
  }

  /* nodedef == image_vector4_id */
  string file_path;
  if (!core_read_filename_value_input(source_shader.GetInput(pxr::TfToken("file")),
                                      "ND_image_vector4",
                                      "file",
                                      &file_path,
                                      ctx.error_message))
  {
    return false;
  }
  if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
      path_file_size(file_path) == 0)
  {
    core_set_error(ctx.error_message, "ND_image_vector4 file asset is unavailable or invalid");
    return false;
  }

  Link texcoord;
  if (!core_read_image_vector_texcoord(
          source_shader, nodedef, graph, &texcoord, ctx.depth + 1, ctx.error_message))
  {
    return false;
  }

  Node image;
  image.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  image.nodedef = image_vector4_id;
  if (source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Float4 ||
      !read_image_vector_controls(source_shader, nodedef, &image, ctx.error_message))
  {
    return false;
  }
  image.asset_inputs["file"] = file_path;
  image.links["texcoord"] = texcoord;
  const pxr::UsdShadeInput default_input = source_shader.GetInput(pxr::TfToken("default"));
  if (default_input) {
    pxr::GfVec4f value;
    if (default_input.GetTypeName() != pxr::SdfValueTypeNames->Float4 ||
        default_input.HasConnectedSource() || !default_input.Get(&value) ||
        !core_color4_is_finite(value))
    {
      core_set_error(ctx.error_message,
                     "ND_image_vector4 requires a literal finite vector4 'default' input");
      return false;
    }
    image.vector4_inputs["default"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  image.outputs["out"] = Type::Vector4;
  *result = {image.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, image.name);
  graph->nodes.push_back(std::move(image));
  return true;
}

/* Replaces the family's read_color4_output() branches: the tiledimage branch
 * and the chain's trailing ND_image_color4 body. Both record the produced
 * node in the chain's emitted-shaders memo. */
bool read_color4_textures_shader(const pxr::UsdShadeShader &source_shader,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;

  if (nodedef == tiledimage_color4_id) {
    Link texcoord;
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_output(source_shader.GetInput(pxr::TfToken("texcoord")),
                                  graph,
                                  &texcoord,
                                  &active_vector2_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    Node tiled;
    tiled.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    tiled.nodedef = nodedef;
    if (!read_tiledimage_shader(
            source_shader, nodedef, texcoord, &tiled, result, ctx.error_message))
    {
      return false;
    }
    ctx.emitted_shaders->emplace(shader_path, tiled.name);
    graph->nodes.push_back(std::move(tiled));
    return true;
  }

  /* nodedef == image_color4_id: the chain's trailing body. */
  for (const pxr::UsdShadeInput &image_input : source_shader.GetInputs()) {
    const string name = image_input.GetBaseName().GetString();
    if (name != "file" && name != "texcoord") {
      core_set_error(ctx.error_message,
                     string("ND_image_color4 has no supported Cycles control: ") + name);
      return false;
    }
  }

  string file_path;
  if (!core_read_filename_value_input(source_shader.GetInput(pxr::TfToken("file")),
                                      "ND_image_color4",
                                      "file",
                                      &file_path,
                                      ctx.error_message))
  {
    return false;
  }
  if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
      path_file_size(file_path) == 0)
  {
    core_set_error(ctx.error_message, "ND_image_color4 file asset is unavailable or invalid");
    return false;
  }

  Link texcoord;
  std::unordered_set<string> active_vector2_shaders;
  if (!core_read_vector2_output(source_shader.GetInput(pxr::TfToken("texcoord")),
                                graph,
                                &texcoord,
                                &active_vector2_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
  {
    return false;
  }

  Node image;
  image.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  image.nodedef = image_color4_id;
  image.asset_inputs["file"] = file_path;
  image.links["texcoord"] = texcoord;
  image.outputs["out"] = Type::Color4;
  *result = {image.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, image.name);
  graph->nodes.push_back(std::move(image));
  return true;
}

/* Replaces the family's read_color_output() branches: both are
 * self-committing and record nothing in the chain's memo maps at these
 * positions (the color3 chain keeps none there). */
bool read_color3_textures_shader(const pxr::UsdShadeShader &source_shader,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;

  if (nodedef == tiledimage_color3_id) {
    Link texcoord;
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_output(source_shader.GetInput(pxr::TfToken("texcoord")),
                                  graph,
                                  &texcoord,
                                  &active_vector2_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    Node tiled;
    tiled.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    tiled.nodedef = nodedef;
    if (!read_tiledimage_shader(
            source_shader, nodedef, texcoord, &tiled, result, ctx.error_message))
    {
      return false;
    }
    graph->nodes.push_back(std::move(tiled));
    return true;
  }

  /* nodedef == image_color3_id */
  bool sdk_empty = false;
  if (!core_read_image_sdk_empty_filename(source_shader, nodedef, &sdk_empty, ctx.error_message))
  {
    return false;
  }
  if (sdk_empty) {
    Node fallback;
    fallback.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    if (!read_image_sdk_literal_default(
            source_shader, nodedef, Type::Color3, &fallback, ctx.error_message))
    {
      return false;
    }
    *result = {fallback.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(fallback));
    return true;
  }
  if (!image_color3_has_supported_signature(source_shader, ctx.error_message)) {
    return false;
  }
  string file_path;
  if (!core_read_filename_value_input(source_shader.GetInput(pxr::TfToken("file")),
                                      "ND_image_color3",
                                      "file",
                                      &file_path,
                                      ctx.error_message))
  {
    return false;
  }
  if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
      path_file_size(file_path) == 0)
  {
    core_set_error(ctx.error_message, "ND_image_color3 file asset is unavailable or invalid");
    return false;
  }

  const pxr::UsdShadeInput layer = source_shader.GetInput(pxr::TfToken("layer"));
  string layer_value = "";
  if (layer &&
      (layer.GetTypeName() != pxr::SdfValueTypeNames->String || layer.HasConnectedSource() ||
       (layer.GetAttr().HasAuthoredValueOpinion() && !layer.Get(&layer_value)) ||
       !layer_value.empty()))
  {
    core_set_error(ctx.error_message,
                   "ND_image_color3 has unsupported layer input; only empty layer is inert");
    return false;
  }

  const pxr::UsdShadeInput default_input = source_shader.GetInput(pxr::TfToken("default"));
  pxr::GfVec3f default_value(0.0f, 0.0f, 0.0f);
  if (default_input && (default_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
                        default_input.HasConnectedSource() ||
                        (default_input.GetAttr().HasAuthoredValueOpinion() &&
                         !default_input.Get(&default_value)) ||
                        !std::isfinite(default_value[0]) || !std::isfinite(default_value[1]) ||
                        !std::isfinite(default_value[2])))
  {
    core_set_error(ctx.error_message,
                   "ND_image_color3 requires literal finite color3 zero default input");
    return false;
  }
  if (default_value[0] != 0.0f || default_value[1] != 0.0f || default_value[2] != 0.0f) {
    core_set_error(ctx.error_message, "ND_image_color3 supports only zero default fallback");
    return false;
  }

  string uaddressmode;
  string vaddressmode;
  if (!read_image_color3_string_control(
          source_shader, "uaddressmode", "periodic", &uaddressmode, ctx.error_message) ||
      !read_image_color3_string_control(
          source_shader, "vaddressmode", "periodic", &vaddressmode, ctx.error_message))
  {
    return false;
  }
  if (uaddressmode != vaddressmode) {
    core_set_error(ctx.error_message, "ND_image_color3 requires matching u/v address modes");
    return false;
  }
  /* "constant" with the (enforced) zero default is Cycles CLIP. */
  if (uaddressmode != "periodic" && uaddressmode != "clamp" && uaddressmode != "constant") {
    core_set_error(ctx.error_message,
                   "ND_image_color3 supports only symmetric literal periodic, clamp or constant "
                   "address mode");
    return false;
  }

  string filter_value;
  if (!read_image_color3_string_control(
          source_shader, "filtertype", "linear", &filter_value, ctx.error_message) ||
      (filter_value != "closest" && filter_value != "linear"))
  {
    core_set_error(ctx.error_message,
                   "ND_image_color3 requires literal filtertype 'closest' or 'linear'");
    return false;
  }

  string framerange_value;
  if (!read_image_color3_string_control(
          source_shader, "framerange", "", &framerange_value, ctx.error_message) ||
      !framerange_value.empty())
  {
    core_set_error(ctx.error_message, "ND_image_color3 requires inert literal framerange ''");
    return false;
  }
  int frameoffset_value = 0;
  if (!read_image_color3_int_control(
          source_shader, "frameoffset", 0, &frameoffset_value, ctx.error_message) ||
      frameoffset_value != 0)
  {
    core_set_error(ctx.error_message, "ND_image_color3 requires inert literal frameoffset 0");
    return false;
  }
  string frameendaction_value;
  if (!read_image_color3_string_control(
          source_shader, "frameendaction", "constant", &frameendaction_value,
          ctx.error_message) ||
      frameendaction_value != "constant")
  {
    core_set_error(ctx.error_message,
                   "ND_image_color3 requires inert literal frameendaction 'constant'");
    return false;
  }

  // USDShade image interpretation belongs to the filename input. Output
  // color-space transforms are a distinct contract and are not implemented.
  if (!source_shader.GetOutput(pxr::TfToken("out")).GetAttr().GetColorSpace().IsEmpty()) {
    core_set_error(ctx.error_message,
                   "ND_image_color3 output colorspace transforms are unsupported");
    return false;
  }
  const pxr::TfToken authored_colorspace =
      source_shader.GetInput(pxr::TfToken("file")).GetAttr().GetColorSpace();
  string colorspace_value;
  if (!authored_colorspace.IsEmpty()) {
    const string colorspace = authored_colorspace.GetString();
    if (colorspace == "raw") {
      colorspace_value = "raw";
    }
    else if (colorspace == "srgb_texture") {
      colorspace_value = "srgb_texture";
    }
    else if (colorspace == "lin_rec709") {
      colorspace_value = "lin_rec709";
    }
    else {
      core_set_error(ctx.error_message,
                     "ND_image_color3 has unsupported authored colorspace '" + colorspace + "'");
      return false;
    }
  }

  Link texcoord;
  const pxr::UsdShadeInput texcoord_input = source_shader.GetInput(pxr::TfToken("texcoord"));
  if (texcoord_input && texcoord_input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
    core_set_error(ctx.error_message, "ND_image_color3 texcoord must have vector2 type");
    return false;
  }
  if (texcoord_input && texcoord_input.GetAttr().GetNumTimeSamples() != 0) {
    core_set_error(ctx.error_message, "ND_image_color3 time-sampled texcoord is unsupported");
    return false;
  }
  if (texcoord_input && texcoord_input.GetAttr().HasAuthoredConnections()) {
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_output(texcoord_input,
                                  graph,
                                  &texcoord,
                                  &active_vector2_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  else {
    Node coordinate;
    coordinate.name = core_unique_node_name(*graph,
                                            source_shader.GetPrim().GetName().GetString() +
                                                ".texcoord",
                                            shader_path + ".texcoord");
    coordinate.outputs["out"] = Type::Vector2;
    if (!texcoord_input || !texcoord_input.GetAttr().HasAuthoredValueOpinion()) {
      // MaterialX image's defaultgeomprop UV0 uses the same renderer default
      // UV set as an explicit ND_texcoord_vector2(index=0).
      coordinate.nodedef = geompropvalue_vector2_id;
      coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    }
    else {
      pxr::GfVec2f value;
      if (!texcoord_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(ctx.error_message,
                       "ND_image_color3 texcoord must be a finite literal vector2");
        return false;
      }
      coordinate.nodedef = constant_vector2_id;
      coordinate.vector2_inputs["value"] = make_float2(value[0], value[1]);
    }
    texcoord = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
  }
  Node image;
  image.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  image.nodedef = image_color3_id;
  image.asset_inputs["file"] = file_path;
  image.links["texcoord"] = texcoord;
  image.color3_inputs["default"] = zero_float3();
  image.string_inputs["filtertype"] = filter_value;
  image.string_inputs["addressmode"] = uaddressmode;
  image.string_inputs["colorspace"] = colorspace_value;
  image.outputs["out"] = Type::Color3;

  *result = {image.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(image));
  return true;
}

/* Replaces the family's read_vector2_output() else-if arms, reproducing the
 * chain's node preamble (name/nodedef/"out" output) and its shared commit
 * tail. The chain records nothing in memo maps. */
bool read_vector2_textures_shader(const pxr::UsdShadeShader &source,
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

  if (nodedef == tiledimage_vector2_id) {
    const pxr::TfToken colorspace =
        source.GetInput(pxr::TfToken("file")).GetAttr().GetColorSpace();
    if ((!colorspace.IsEmpty() && colorspace != pxr::TfToken("raw")) ||
        !source.GetOutput(pxr::TfToken("out")).GetAttr().GetColorSpace().IsEmpty())
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires raw vector data without colorspace transforms");
      return false;
    }
    Link texcoord;
    if (!core_read_image_vector_texcoord(
            source, nodedef, graph, &texcoord, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    if (!read_tiledimage_shader(source, nodedef, texcoord, &node, result, ctx.error_message)) {
      return false;
    }
  }
  else {
    /* nodedef == image_vector2_id */
    bool sdk_empty = false;
    if (!core_read_image_sdk_empty_filename(source, nodedef, &sdk_empty, ctx.error_message)) {
      return false;
    }
    if (sdk_empty) {
      Node fallback;
      fallback.name = core_unique_node_name(
          *graph, source.GetPrim().GetName().GetString(), path);
      if (!read_image_sdk_literal_default(
              source, nodedef, Type::Vector2, &fallback, ctx.error_message))
      {
        return false;
      }
      *result = {fallback.name, "out", Type::Vector2};
      graph->nodes.push_back(std::move(fallback));
      return true;
    }
    string file_path;
    if (source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
        !core_read_filename_value_input(source.GetInput(pxr::TfToken("file")),
                                        nodedef,
                                        "file",
                                        &file_path,
                                        ctx.error_message) ||
        file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
        path_file_size(file_path) == 0 ||
        !read_image_vector_controls(source, nodedef, &node, ctx.error_message))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires a valid vector2 output, file and controls");
      return false;
    }
    if (source.GetInput(pxr::TfToken("default"))) {
      Node literal;
      if (!core_read_literal_vector2_input(source, nodedef, "default", &literal,
                                           ctx.error_message))
      {
        core_set_error(ctx.error_message,
                       nodedef + " supports only literal finite zero default fallback");
        return false;
      }
      const auto default_value = literal.vector2_inputs.find("default");
      if (default_value == literal.vector2_inputs.end() || default_value->second.x != 0.0f ||
          default_value->second.y != 0.0f)
      {
        core_set_error(ctx.error_message,
                       nodedef + " supports only literal finite zero default fallback");
        return false;
      }
    }
    Link texcoord;
    if (!core_read_image_vector_texcoord(
            source, nodedef, graph, &texcoord, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.asset_inputs["file"] = file_path;
    node.links["texcoord"] = texcoord;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Replaces the family's read_float_output() else-if arms, which live in the
 * chain's recorded section: the handler reproduces the section's node
 * preamble (name/nodedef) and its shared tail, memoizing the produced node
 * under the chain's emitted key through the P2 float members. */
bool read_float_textures_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;

  if (nodedef == tiledimage_float_id) {
    const pxr::UsdShadeOutput declared_output = source.GetOutput(pxr::TfToken("out"));
    if (!declared_output || declared_output.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      return false;
    }
    const pxr::UsdShadeInput file = source.GetInput(pxr::TfToken("file"));
    bool sdk_empty = !file;
    if (file) {
      if (file.GetTypeName() != pxr::SdfValueTypeNames->Asset ||
          file.GetAttr().GetNumTimeSamples() != 0 ||
          core_composed_connection_count(file.GetAttr()) > 1 ||
          (core_composed_connection_count(file.GetAttr()) != 0 && !file.HasConnectedSource()))
      {
        return false;
      }
      if (file.HasConnectedSource()) {
        string resolved_file;
        if (!core_read_filename_value_input(
                file, nodedef, "file", &resolved_file, ctx.error_message, true))
        {
          return false;
        }
        sdk_empty = resolved_file.empty();
      }
      else if (!file.GetAttr().HasAuthoredValueOpinion()) {
        sdk_empty = true;
      }
      else {
        pxr::SdfAssetPath authored;
        if (!file.Get(&authored)) {
          return false;
        }
        sdk_empty = authored.GetAssetPath().empty();
      }
    }
    if (sdk_empty) {
      const pxr::UsdShadeInput value = source.GetInput(pxr::TfToken("default"));
      if (value &&
          (value.GetTypeName() != pxr::SdfValueTypeNames->Float ||
           core_composed_connection_count(value.GetAttr()) > 1 ||
           (core_composed_connection_count(value.GetAttr()) != 0 && !value.HasConnectedSource())))
      {
        return false;
      }
      if (value && value.HasConnectedSource()) {
        node.nodedef = dot_float_id;
        if (!core_read_float_operand(source,
                                     nodedef,
                                     "default",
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
        if (node.links.contains("default")) {
          node.links["in"] = node.links.find("default")->second;
          node.links.erase("default");
        }
        else {
          const auto literal_default = node.inputs.find("default");
          if (literal_default == node.inputs.end()) {
            return false;
          }
          node.inputs["in"] = literal_default->second;
          node.inputs.erase("default");
        }
      }
      else {
        float fallback = 0.0f;
        if (value && ((value.GetAttr().HasAuthoredValueOpinion() && !value.Get(&fallback)) ||
                      !std::isfinite(fallback)))
        {
          return false;
        }
        node.nodedef = constant_float_id;
        node.inputs["value"] = fallback;
      }
    }
    else {
      Link texcoord;
      if (!read_noise2d_vector_texcoord(
              source, nodedef, graph, &texcoord, ctx.depth + 1, ctx.error_message) ||
          !read_tiledimage_float_dynamic(source,
                                         nodedef,
                                         texcoord,
                                         graph,
                                         ctx.active_shaders,
                                         ctx.float_emitted_shaders,
                                         ctx.emitted_color4_shaders,
                                         ctx.depth + 1,
                                         &node,
                                         result,
                                         ctx.error_message))
      {
        return false;
      }
    }
  }
  else {
    /* nodedef == image_float_id. The SDK form uses its default value when
     * the filename is omitted; keep this narrow: authored, connected, or
     * malformed file inputs retain the existing filename admission path
     * below. */
    const pxr::UsdShadeInput file_input = source.GetInput(pxr::TfToken("file"));
    if (file_input &&
        (file_input.GetAttr().GetNumTimeSamples() != 0 ||
         core_composed_connection_count(file_input.GetAttr()) > 1 ||
         (file_input.GetAttr().HasAuthoredConnections() && !file_input.HasConnectedSource()) ||
         (file_input.HasConnectedSource() && file_input.GetAttr().HasAuthoredValueOpinion())))
    {
      core_set_error(ctx.error_message, "ND_image_float has malformed filename input");
      return false;
    }
    bool sdk_empty_file = !file_input;
    if (file_input && file_input.GetTypeName() == pxr::SdfValueTypeNames->Asset &&
        !file_input.HasConnectedSource() && !file_input.GetAttr().HasAuthoredConnections() &&
        file_input.GetAttr().GetNumTimeSamples() == 0)
    {
      if (!file_input.GetAttr().HasAuthoredValueOpinion()) {
        sdk_empty_file = true;
      }
      else {
        pxr::SdfAssetPath authored_file;
        sdk_empty_file = file_input.Get(&authored_file) && authored_file.GetAssetPath().empty();
      }
    }
    string file_path;
    if (!sdk_empty_file) {
      if (!core_read_filename_value_input(
              file_input, "ND_image_float", "file", &file_path, ctx.error_message, true))
      {
        return false;
      }
      sdk_empty_file = file_path.empty();
    }
    if (sdk_empty_file) {
      const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
      if (default_input && (default_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                            default_input.GetAttr().GetNumTimeSamples() != 0 ||
                            core_composed_connection_count(default_input.GetAttr()) > 1 ||
                            (default_input.GetAttr().HasAuthoredConnections() &&
                             !default_input.HasConnectedSource()) ||
                            (default_input.HasConnectedSource() &&
                             default_input.GetAttr().HasAuthoredValueOpinion())))
      {
        core_set_error(ctx.error_message,
                       "ND_image_float omitted file requires a valid static float default");
        return false;
      }
      if (default_input && default_input.HasConnectedSource()) {
        node.nodedef = dot_float_id;
        if (!core_read_float_operand(source,
                                     nodedef,
                                     "default",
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
        if (node.links.contains("default")) {
          node.links["in"] = node.links.find("default")->second;
          node.links.erase("default");
        }
        else {
          const auto literal_default = node.inputs.find("default");
          if (literal_default == node.inputs.end()) {
            return false;
          }
          node.inputs["in"] = literal_default->second;
          node.inputs.erase("default");
        }
      }
      else {
        float fallback = 0.0f;
        if (default_input && ((default_input.GetAttr().HasAuthoredValueOpinion() &&
                               !default_input.Get(&fallback)) ||
                              !std::isfinite(fallback)))
        {
          core_set_error(ctx.error_message, "ND_image_float omitted file requires finite default");
          return false;
        }
        node.nodedef = constant_float_id;
        node.inputs["value"] = fallback;
      }
    }
    else {
      if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
          path_file_size(file_path) == 0)
      {
        core_set_error(ctx.error_message, "ND_image_float file asset is unavailable or invalid");
        return false;
      }
      /* Sampler, layer, frame and colorspace controls, as image_vector2/4. */
      if (source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float ||
          !read_image_vector_controls(source, nodedef, &node, ctx.error_message))
      {
        return false;
      }
      Link texcoord;
      const pxr::UsdShadeInput texcoord_input = source.GetInput(pxr::TfToken("texcoord"));
      if (texcoord_input && texcoord_input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
        core_set_error(ctx.error_message, "ND_image_float texcoord must have vector2 type");
        return false;
      }
      if (texcoord_input && texcoord_input.GetAttr().GetNumTimeSamples() != 0) {
        core_set_error(ctx.error_message, "ND_image_float time-sampled texcoord is unsupported");
        return false;
      }
      if (texcoord_input && texcoord_input.GetAttr().HasAuthoredConnections()) {
        std::unordered_set<string> active_vector2_shaders;
        if (!core_read_vector2_output(texcoord_input,
                                      graph,
                                      &texcoord,
                                      &active_vector2_shaders,
                                      ctx.depth + 1,
                                      ctx.error_message))
        {
          return false;
        }
      }
      else {
        Node coordinate;
        coordinate.name = core_unique_node_name(*graph,
                                                source.GetPrim().GetName().GetString() +
                                                    ".texcoord",
                                                shader_path + ".texcoord");
        coordinate.outputs["out"] = Type::Vector2;
        if (!texcoord_input || !texcoord_input.GetAttr().HasAuthoredValueOpinion()) {
          coordinate.nodedef = geompropvalue_vector2_id;
          coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
        }
        else {
          pxr::GfVec2f value;
          if (!texcoord_input.Get(&value) || !std::isfinite(value[0]) ||
              !std::isfinite(value[1]))
          {
            core_set_error(ctx.error_message,
                           "ND_image_float texcoord must be a finite literal vector2");
            return false;
          }
          coordinate.nodedef = constant_vector2_id;
          coordinate.vector2_inputs["value"] = make_float2(value[0], value[1]);
        }
        texcoord = {coordinate.name, "out", Type::Vector2};
        graph->nodes.push_back(std::move(coordinate));
      }
      node.asset_inputs["file"] = file_path;
      node.links["texcoord"] = texcoord;
    }
  }
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Replaces the family's read_vector3_output() else-if arms, reproducing the
 * chain's node preamble and its shared commit tail. */
bool read_vector3_textures_shader(const pxr::UsdShadeShader &source,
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

  if (nodedef == image_vector3_id) {
    string file_path;
    if (!core_is_usd_vector3_type(source.GetOutput(pxr::TfToken("out")).GetTypeName()) ||
        !core_read_filename_value_input(source.GetInput(pxr::TfToken("file")),
                                        nodedef,
                                        "file",
                                        &file_path,
                                        ctx.error_message) ||
        file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
        path_file_size(file_path) == 0 ||
        !read_image_vector_controls(source, nodedef, &node, ctx.error_message))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires a valid vector3 output, file and controls");
      return false;
    }
    const pxr::UsdShadeInput fallback = source.GetInput(pxr::TfToken("default"));
    if (fallback) {
      Node literal;
      if (!core_read_literal_vector3_input(source, nodedef, "default", &literal,
                                           ctx.error_message))
      {
        core_set_error(ctx.error_message,
                       nodedef + " supports only literal finite zero default fallback");
        return false;
      }
      const auto default_value = literal.vector3_inputs.find("default");
      if (default_value == literal.vector3_inputs.end() ||
          default_value->second != zero_float3())
      {
        core_set_error(ctx.error_message,
                       nodedef + " supports only literal finite zero default fallback");
        return false;
      }
    }
    Link texcoord;
    if (!core_read_image_vector_texcoord(
            source, nodedef, graph, &texcoord, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.asset_inputs["file"] = file_path;
    node.links["texcoord"] = texcoord;
  }
  else {
    /* nodedef == tiledimage_vector3_id */
    const pxr::TfToken colorspace =
        source.GetInput(pxr::TfToken("file")).GetAttr().GetColorSpace();
    if ((!colorspace.IsEmpty() && colorspace != pxr::TfToken("raw")) ||
        !source.GetOutput(pxr::TfToken("out")).GetAttr().GetColorSpace().IsEmpty())
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires raw vector data without colorspace transforms");
      return false;
    }
    Link texcoord;
    if (!core_read_image_vector_texcoord(
            source, nodedef, graph, &texcoord, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    if (!read_tiledimage_shader(source, nodedef, texcoord, &node, result, ctx.error_message)) {
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The one dispatch entry for the family's 12 registered ids. Each chain arm
 * admits exactly the ids the old chain branch handled; a (nodedef,
 * output_type) combination with no old branch reproduces that chain's
 * unsupported-node tail verbatim (every registered id intercepts all eight
 * typed chains). */
bool read_textures(const pxr::UsdShadeShader &source,
                   const string &nodedef,
                   const string &shader_path,
                   const Type output_type,
                   const ReadContext &ctx,
                   Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (nodedef == tiledimage_vector4_id || nodedef == image_vector4_id) {
        return read_vector4_textures_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (nodedef == tiledimage_color4_id || nodedef == image_color4_id) {
        return read_color4_textures_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == tiledimage_color3_id || nodedef == image_color3_id) {
        return read_color3_textures_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == tiledimage_vector2_id || nodedef == image_vector2_id) {
        return read_vector2_textures_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (nodedef == tiledimage_float_id || nodedef == image_float_id) {
        return read_float_textures_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == image_vector3_id || nodedef == tiledimage_vector3_id) {
        return read_vector3_textures_shader(source, nodedef, shader_path, ctx, result);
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

void register_textures_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_textures};
  for (const char *id : {image_float_id,
                         image_color3_id,
                         image_color4_id,
                         image_vector2_id,
                         image_vector3_id,
                         image_vector4_id,
                         tiledimage_float_id,
                         tiledimage_color3_id,
                         tiledimage_color4_id,
                         tiledimage_vector2_id,
                         tiledimage_vector3_id,
                         tiledimage_vector4_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
