/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/input.h>
#include <pxr/usd/usdShade/output.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdShade/utils.h>

#include "materialx/graph.h"

#include "util/path.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* The glTF texture-composition family (NG_gltf_* texture bundle nodedefs):
 * image samplers with factor/texcoord composition, the packed colorimage,
 * the glTF normal map, and the iridescence-thickness / anisotropy-image
 * bundles. Registered by step 15 (the SPLIT-PLAN's plan-owner placement of
 * phase3n's unassigned reader branches). The composers below synthesize
 * nodes of OTHER families' ids (the image/extract/math/normalmap operands);
 * those families own their branches, and this TU carries per-TU copies of
 * the constants. */
constexpr const char *add_float_id = "ND_add_float";
constexpr const char *atan2_float_id = "ND_atan2_float";
constexpr const char *constant_color3_id = "ND_constant_color3";
constexpr const char *constant_color4_id = "ND_constant_color4";
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_vector2_id = "ND_constant_vector2";
constexpr const char *constant_vector3_id = "ND_constant_vector3";
constexpr const char *convert_color4_color3_id = "ND_convert_color4_color3";
constexpr const char *extract_color4_id = "ND_extract_color4";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
constexpr const char *gltf_anisotropy_image_id = "ND_gltf_anisotropy_image";
constexpr const char *gltf_colorimage_id = "ND_gltf_colorimage";
constexpr const char *gltf_image_color3_id = "ND_gltf_image_color3_color3_1_0";
constexpr const char *gltf_image_color4_id = "ND_gltf_image_color4_color4_1_0";
constexpr const char *gltf_image_float_id = "ND_gltf_image_float_float_1_0";
constexpr const char *gltf_image_vector3_id = "ND_gltf_image_vector3_vector3_1_0";
constexpr const char *gltf_iridescence_thickness_float_id =
    "ND_gltf_iridescence_thickness_float_1_0";
constexpr const char *gltf_normalmap_vector3_id = "ND_gltf_normalmap_vector3_1_0";
constexpr const char *image_color3_id = "ND_image_color3";
constexpr const char *image_color4_id = "ND_image_color4";
constexpr const char *image_float_id = "ND_image_float";
constexpr const char *image_vector3_id = "ND_image_vector3";
constexpr const char *mix_float_id = "ND_mix_float";
constexpr const char *multiply_color3_id = "ND_multiply_color3";
constexpr const char *multiply_color4_id = "ND_multiply_color4";
constexpr const char *multiply_float_id = "ND_multiply_float";
constexpr const char *normalmap_vector2_id = "ND_normalmap_vector2";
constexpr const char *place2d_vector2_id = "ND_place2d_vector2";
constexpr const char *separate3_vector3_id = "ND_separate3_vector3";
constexpr const char *subtract_float_id = "ND_subtract_float";

bool read_gltf_texture_texcoord(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                Graph *graph,
                                Link *result,
                                const int depth,
                                string *error_message)
{
  Node texcoord_node;
  std::unordered_set<string> active_vector2_shaders;
  const pxr::UsdShadeInput texcoord_input = source.GetInput(pxr::TfToken("texcoord"));
  if (!texcoord_input || (!texcoord_input.GetAttr().HasAuthoredValueOpinion() &&
                          core_composed_connection_count(texcoord_input.GetAttr()) == 0))
  {
    /* the NodeDef's defaultgeomprop="UV0" texcoord. */
    Node coordinate;
    coordinate.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".uv0", shader_path + ".uv0");
    coordinate.nodedef = geompropvalue_vector2_id;
    coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    coordinate.outputs["out"] = Type::Vector2;
    texcoord_node.links["texcoord"] = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
  }
  else if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &texcoord_node,
                                 &active_vector2_shaders,
                                 depth + 1,
                                 error_message))
  {
    return false;
  }

  const auto read_vector2 = [&](const char *name, float2 *value) {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
    pxr::GfVec2f usd_value;
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
        input.HasConnectedSource() || !input.Get(&usd_value) || !std::isfinite(usd_value[0]) ||
        !std::isfinite(usd_value[1]))
    {
      core_set_error(error_message, nodedef + " requires literal finite vector2 input '" + name + "'");
      return false;
    }
    *value = make_float2(usd_value[0], usd_value[1]);
    return true;
  };

  float2 pivot;
  float2 scale;
  float2 offset = make_float2(0.0f, 0.0f);
  /* a single untimed connected offset. The NG
   * feeds place2d `offset * (-1, 1)`, and NG_place2d_vector2 subtracts that
   * last (operationorder 0, SRT) or first, before the pivot (operationorder
   * 1, TRS). Both equal a zero-offset place2d with d = (offset.x, -offset.y)
   * added to its output (0) or to its texcoord (1). */
  Link offset_link;
  {
    const pxr::UsdShadeInput offset_input = source.GetInput(pxr::TfToken("offset"));
    if (offset_input && offset_input.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
        offset_input.HasConnectedSource())
    {
      if (offset_input.GetAttr().GetNumTimeSamples() != 0 ||
          core_composed_connection_count(offset_input.GetAttr()) != 1)
      {
        core_set_error(error_message,
                  nodedef + " requires a literal or single untimed connected 'offset'");
        return false;
      }
      std::unordered_set<string> active_offset_shaders;
      if (!core_read_vector2_output(
              offset_input, graph, &offset_link, &active_offset_shaders, depth + 1, error_message))
      {
        return false;
      }
    }
  }
  if (!read_vector2("pivot", &pivot) || !read_vector2("scale", &scale) ||
      (offset_link.source_node.empty() && !read_vector2("offset", &offset)))
  {
    return false;
  }
  if (scale.x == 0.0f || scale.y == 0.0f) {
    core_set_error(error_message, nodedef + " requires nonzero literal scale");
    return false;
  }

  const pxr::UsdShadeInput rotate = source.GetInput(pxr::TfToken("rotate"));
  float rotate_value = 0.0f;
  if (!rotate || rotate.GetTypeName() != pxr::SdfValueTypeNames->Float ||
      rotate.HasConnectedSource() || !rotate.Get(&rotate_value) || !std::isfinite(rotate_value))
  {
    core_set_error(error_message, nodedef + " requires literal finite float input 'rotate'");
    return false;
  }

  int operation_value = 0;
  if (const pxr::UsdShadeInput operation = source.GetInput(pxr::TfToken("operationorder"))) {
    if (operation.GetTypeName() != pxr::SdfValueTypeNames->Int || operation.HasConnectedSource() ||
        !operation.Get(&operation_value) || (operation_value != 0 && operation_value != 1))
    {
      core_set_error(error_message, nodedef + " requires literal operationorder 0 or 1");
      return false;
    }
  }

  /* d = offset * (1, -1) for a connected offset; see above. */
  Link offset_delta;
  const auto add_offset_delta = [&](const Link &base, const char *suffix) {
    if (offset_delta.source_node.empty()) {
      Node sign;
      sign.name = core_unique_node_name(*graph,
                                   source.GetPrim().GetName().GetString() + ".offset_sign",
                                   shader_path + ".offset_sign");
      sign.nodedef = "ND_multiply_vector2";
      sign.links["in1"] = offset_link;
      sign.vector2_inputs["in2"] = make_float2(1.0f, -1.0f);
      sign.outputs["out"] = Type::Vector2;
      offset_delta = {sign.name, "out", Type::Vector2};
      graph->nodes.push_back(std::move(sign));
    }
    Node add;
    add.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + suffix, shader_path + suffix);
    add.nodedef = "ND_add_vector2";
    add.links["in1"] = base;
    add.links["in2"] = offset_delta;
    add.outputs["out"] = Type::Vector2;
    const Link added = {add.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(add));
    return added;
  };
  const auto texcoord_link = [&]() {
    if (const auto texcoord = texcoord_node.links.find("texcoord");
        texcoord != texcoord_node.links.end())
    {
      return texcoord->second;
    }
    Node literal;
    literal.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".texcoord", shader_path + ".texcoord");
    literal.nodedef = constant_vector2_id;
    const auto texcoord_literal = texcoord_node.vector2_inputs.find("texcoord");
    literal.vector2_inputs["value"] = texcoord_literal != texcoord_node.vector2_inputs.end() ?
                                          texcoord_literal->second :
                                          make_float2(0.0f, 0.0f);
    literal.outputs["out"] = Type::Vector2;
    const Link link = {literal.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(literal));
    return link;
  };
  const bool connected_offset = !offset_link.source_node.empty();
  if (connected_offset && operation_value == 1) {
    texcoord_node.links["texcoord"] = add_offset_delta(texcoord_link(), ".offset_texcoord");
    texcoord_node.vector2_inputs.erase("texcoord");
  }

  if (pivot.x == 0.0f && (pivot.y == 0.0f || pivot.y == 1.0f) && scale.x == 1.0f &&
      scale.y == 1.0f && rotate_value == 0.0f && offset.x == 0.0f && offset.y == 0.0f)
  {
    *result = texcoord_link();
    if (connected_offset && operation_value == 0) {
      *result = add_offset_delta(*result, ".offset_place");
    }
    return true;
  }

  Node place;
  place.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString() + ".place2d", shader_path + ".place2d");
  place.nodedef = place2d_vector2_id;
  if (const auto texcoord = texcoord_node.links.find("texcoord");
      texcoord != texcoord_node.links.end())
  {
    place.links["texcoord"] = texcoord->second;
  }
  else {
    const auto texcoord_literal = texcoord_node.vector2_inputs.find("texcoord");
    place.vector2_inputs["texcoord"] = texcoord_literal != texcoord_node.vector2_inputs.end() ?
                                           texcoord_literal->second :
                                           make_float2(0.0f, 0.0f);
  }
  place.vector2_inputs["pivot"] = pivot;
  place.vector2_inputs["scale"] = make_float2(1.0f / scale.x, 1.0f / scale.y);
  place.vector2_inputs["offset"] = make_float2(-offset.x, offset.y);
  place.inputs["rotate"] = -rotate_value;
  place.inputs["operationorder"] = float(operation_value);
  place.outputs["out"] = Type::Vector2;
  *result = {place.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(place));
  if (connected_offset && operation_value == 0) {
    *result = add_offset_delta(*result, ".offset_place");
  }
  return true;
}

/* NG_gltf_image's image address modes map onto Cycles' image
 * extension exactly when u == v: periodic -> REPEAT, clamp -> EXTEND,
 * mirror -> MIRROR. "constant" (border = default) and mixed u/v modes have no
 * native single-sampler equivalent and stay refused. */
bool read_periodic_gltf_texture_options(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        string *filter_value,
                                        string *error_message,
                                        string *address_value = nullptr)
{
  string modes[2];
  int index = 0;
  for (const char *input_name : {"uaddressmode", "vaddressmode"}) {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(input_name));
    string value;
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->String ||
        input.HasConnectedSource() || !input.Get(&value) ||
        (value != "periodic" &&
         (address_value == nullptr || (value != "clamp" && value != "mirror"))))
    {
      core_set_error(error_message,
                nodedef + (address_value ? " requires literal matching periodic, clamp or mirror "
                                           "address modes" :
                                           " requires literal periodic address modes"));
      return false;
    }
    modes[index++] = value;
  }
  if (modes[0] != modes[1]) {
    core_set_error(error_message, nodedef + " requires matching u/v address modes");
    return false;
  }
  if (address_value) {
    *address_value = modes[0];
  }
  const pxr::UsdShadeInput filter = source.GetInput(pxr::TfToken("filtertype"));
  if (!filter || filter.GetTypeName() != pxr::SdfValueTypeNames->String ||
      filter.HasConnectedSource() || !filter.Get(filter_value) ||
      (*filter_value != "closest" && *filter_value != "linear" && *filter_value != "cubic"))
  {
    core_set_error(error_message,
              nodedef + " requires literal filtertype 'closest', 'linear', or 'cubic'");
    return false;
  }
  return true;
}

bool read_gltf_texture_asset(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             string *file_path,
                             string *error_message)
{
  if (!core_read_filename_value_input(
          source.GetInput(pxr::TfToken("file")), nodedef, "file", file_path, error_message))
  {
    return false;
  }
  if (file_path->empty() || path_is_relative(*file_path) || !path_is_file(*file_path) ||
      path_file_size(*file_path) == 0)
  {
    core_set_error(error_message, nodedef + " file asset is unavailable or invalid");
    return false;
  }
  return true;
}



bool compose_gltf_colorimage_color4(const pxr::UsdShadeShader &source,
                                    const string &shader_path,
                                    Graph *graph,
                                    Link *result,
                                    const int depth,
                                    string *error_message)
{
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "file" && name != "default" && name != "texcoord" && name != "pivot" &&
        name != "scale" && name != "rotate" && name != "offset" && name != "operationorder" &&
        name != "uaddressmode" && name != "vaddressmode" && name != "filtertype" &&
        name != "color" && name != "geomcolor")
    {
      core_set_error(error_message,
                string(gltf_colorimage_id) + " has unsupported input '" + name + "'");
      return false;
    }
  }

  string file_path;
  string filter;
  string address;
  bool empty_file = false;
  if (!core_read_image_sdk_empty_filename(source, gltf_colorimage_id, &empty_file, error_message)) {
    return false;
  }
  if (!empty_file) {
    if (!read_gltf_texture_asset(source, gltf_colorimage_id, &file_path, error_message) ||
        !read_periodic_gltf_texture_options(
            source, gltf_colorimage_id, &filter, error_message, &address))
    {
      return false;
    }
    if (filter != "linear" && filter != "closest") {
      core_set_error(error_message,
                string(gltf_colorimage_id) + " supports literal linear or closest filtertype");
      return false;
    }
  }

  const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
  pxr::GfVec4f default_value;
  if (!default_input || default_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
      default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
      !core_color4_is_finite(default_value))
  {
    core_set_error(error_message,
              string(gltf_colorimage_id) + " requires literal finite color4 default input");
    return false;
  }

  /* a modulator may also be a single untimed connected color4
   *; NG_gltf_colorimage multiplies
   * the sample by `color`, then by `geomcolor`. */
  const auto read_modulator = [&](const char *input_name, float4 *value, Link *link) {
    const pxr::UsdShadeInput modulate = source.GetInput(pxr::TfToken(input_name));
    if (modulate && modulate.GetTypeName() == pxr::SdfValueTypeNames->Color4f &&
        modulate.HasConnectedSource() && modulate.GetAttr().GetNumTimeSamples() == 0 &&
        core_composed_connection_count(modulate.GetAttr()) == 1)
    {
      std::unordered_set<string> active;
      std::unordered_map<string, string> emitted;
      return core_read_color4_output(
          modulate, graph, link, &active, &emitted, depth + 1, error_message);
    }
    pxr::GfVec4f modulate_value;
    if (!modulate || modulate.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
        modulate.HasConnectedSource() || !modulate.Get(&modulate_value) ||
        !core_color4_is_finite(modulate_value))
    {
      core_set_error(error_message,
                string(gltf_colorimage_id) + " requires literal finite color4 input '" +
                    input_name + "'");
      return false;
    }
    *value = make_float4(
        modulate_value[0], modulate_value[1], modulate_value[2], modulate_value[3]);
    return true;
  };
  float4 color = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  float4 geomcolor = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  Link color_link;
  Link geomcolor_link;
  if (!read_modulator("color", &color, &color_link) ||
      !read_modulator("geomcolor", &geomcolor, &geomcolor_link))
  {
    return false;
  }

  Node image;
  image.name = core_unique_node_name(
      *graph, source.GetPrim().GetName().GetString() + ".image", shader_path + ".image");
  if (empty_file) {
    /* the NG image returns its default. */
    image.nodedef = constant_color4_id;
    image.float4_inputs["value"] = make_float4(
        default_value[0], default_value[1], default_value[2], default_value[3]);
  }
  else {
    Link texcoord;
    if (!read_gltf_texture_texcoord(
            source, gltf_colorimage_id, shader_path, graph, &texcoord, depth, error_message))
    {
      return false;
    }
    image.nodedef = image_color4_id;
    image.asset_inputs["file"] = file_path;
    image.float4_inputs["default"] = make_float4(
        default_value[0], default_value[1], default_value[2], default_value[3]);
    image.links["texcoord"] = texcoord;
    if (filter != "linear") {
      image.string_inputs["filtertype"] = filter;
    }
    if (address != "periodic") {
      image.string_inputs["addressmode"] = address;
    }
  }
  image.outputs["out"] = Type::Color4;
  Link chain = {image.name, "out", Type::Color4};
  graph->nodes.push_back(std::move(image));

  for (const auto &[input_name, value, link] :
       {std::tuple{"color", color, color_link},
        std::tuple{"geomcolor", geomcolor, geomcolor_link}})
  {
    if (link.source_node.empty() && value.x == 1.0f && value.y == 1.0f && value.z == 1.0f &&
        value.w == 1.0f)
    {
      continue;
    }
    Node multiply;
    multiply.name = core_unique_node_name(*graph,
                                     source.GetPrim().GetName().GetString() + "." + input_name,
                                     shader_path + "." + input_name);
    multiply.nodedef = multiply_color4_id;
    multiply.links["in1"] = chain;
    if (!link.source_node.empty()) {
      multiply.links["in2"] = link;
    }
    else {
      multiply.float4_inputs["in2"] = value;
    }
    multiply.outputs["out"] = Type::Color4;
    chain = {multiply.name, "out", Type::Color4};
    graph->nodes.push_back(std::move(multiply));
  }

  *result = chain;
  return true;
}

bool gltf_texture_input_allowed(const string &nodedef, const string &name)
{
  if (name == "file" || name == "default" || name == "texcoord" || name == "pivot" ||
      name == "scale" || name == "rotate" || name == "offset" || name == "uaddressmode" ||
      name == "vaddressmode" || name == "filtertype")
  {
    return true;
  }
  if (name == "operationorder") {
    return true;
  }
  return nodedef != gltf_image_vector3_id && name == "factor";
}

bool read_gltf_texture_common(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const pxr::SdfValueTypeName &output_type,
                              const Link &texcoord,
                              Node *image,
                              Link *result,
                              string *error_message)
{
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  /* a MaterialX vector3 output is transported as either float3 or
   * vector3f (the add-on's native transport authors vector3f). */
  const bool output_type_ok = output && (output.GetTypeName() == output_type ||
                                         (output_type == pxr::SdfValueTypeNames->Float3 &&
                                          core_is_usd_vector3_type(output.GetTypeName())));
  if (!output_type_ok || source.GetOutputs().size() != 1) {
    core_set_error(error_message, nodedef + " requires exactly one matching output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (!gltf_texture_input_allowed(nodedef, name)) {
      core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  string file_path;
  string filter;
  string address;
  /* an unvalued or empty file samples nothing;
   * the NG image returns its literal default, lowered as a constant. */
  bool empty_file = false;
  if (!core_read_image_sdk_empty_filename(source, nodedef, &empty_file, error_message)) {
    return false;
  }
  if (!empty_file) {
    if (!read_gltf_texture_asset(source, nodedef, &file_path, error_message) ||
        !read_periodic_gltf_texture_options(source, nodedef, &filter, error_message, &address))
    {
      return false;
    }
    if (filter != "linear" && filter != "closest") {
      core_set_error(error_message, nodedef + " supports literal linear or closest filtertype");
      return false;
    }
    /* non-default sampler controls ride on the image node. */
    if (filter != "linear") {
      image->string_inputs["filtertype"] = filter;
    }
    if (address != "periodic") {
      image->string_inputs["addressmode"] = address;
    }
  }
  const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
  const bool default_type_ok = default_input &&
                               (default_input.GetTypeName() == output_type ||
                                (output_type == pxr::SdfValueTypeNames->Float3 &&
                                 core_is_usd_vector3_type(default_input.GetTypeName())));
  if (!default_type_ok || default_input.HasConnectedSource()) {
    core_set_error(error_message, nodedef + " requires literal matching default input");
    return false;
  }
  if (output_type == pxr::SdfValueTypeNames->Float) {
    float value = 0.0f;
    if (!default_input.Get(&value) || !std::isfinite(value)) {
      core_set_error(error_message, nodedef + " requires finite float default");
      return false;
    }
    if (empty_file) {
      image->nodedef = constant_float_id;
      image->inputs["value"] = value;
    }
  }
  else if (output_type == pxr::SdfValueTypeNames->Color4f) {
    pxr::GfVec4f value;
    if (!default_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(error_message, nodedef + " requires finite color4 default");
      return false;
    }
    if (empty_file) {
      image->nodedef = constant_color4_id;
      image->float4_inputs["value"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    else {
      image->float4_inputs["default"] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  else if (output_type == pxr::SdfValueTypeNames->Color3f ||
           output_type == pxr::SdfValueTypeNames->Float3)
  {
    pxr::GfVec3f value;
    if (!default_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(error_message, nodedef + " requires finite vector/color3 default");
      return false;
    }
    if (empty_file && output_type == pxr::SdfValueTypeNames->Color3f) {
      image->nodedef = constant_color3_id;
      image->color3_inputs["value"] = make_float3(value[0], value[1], value[2]);
    }
    else if (empty_file) {
      image->nodedef = constant_vector3_id;
      image->vector3_inputs["value"] = make_float3(value[0], value[1], value[2]);
    }
  }
  const auto image_out = image->outputs.find("out");
  if (image_out == image->outputs.end()) {
    core_set_error(error_message, nodedef + " image node is missing its output type");
    return false;
  }
  if (empty_file) {
    *result = {image->name, "out", image_out->second};
    return true;
  }
  image->asset_inputs["file"] = file_path;
  image->links["texcoord"] = texcoord;
  *result = {image->name, "out", image_out->second};
  return true;
}

bool read_gltf_normalmap_image(const pxr::UsdShadeShader &source,
                               const Link &texcoord,
                               Node *image,
                               float2 *normalmap_scale,
                               string *error_message)
{
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || !core_is_usd_vector3_type(output.GetTypeName()) || source.GetOutputs().size() != 1) {
    core_set_error(error_message,
              string(gltf_normalmap_vector3_id) + " requires exactly one vector3 output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (!gltf_texture_input_allowed(gltf_normalmap_vector3_id, name)) {
      core_set_error(error_message,
                string(gltf_normalmap_vector3_id) + " has unsupported input '" + name + "'");
      return false;
    }
  }
  string file_path;
  string filter;
  string address;
  bool empty_file = false;
  if (!core_read_image_sdk_empty_filename(
          source, gltf_normalmap_vector3_id, &empty_file, error_message))
  {
    return false;
  }
  if (!empty_file) {
    if (!read_gltf_texture_asset(source, gltf_normalmap_vector3_id, &file_path, error_message) ||
        !read_periodic_gltf_texture_options(
            source, gltf_normalmap_vector3_id, &filter, error_message, &address))
    {
      return false;
    }
    if (filter != "linear" && filter != "closest") {
      core_set_error(error_message,
                string(gltf_normalmap_vector3_id) +
                    " supports literal linear or closest filtertype");
      return false;
    }
    if (filter != "linear") {
      image->string_inputs["filtertype"] = filter;
    }
    if (address != "periodic") {
      image->string_inputs["addressmode"] = address;
    }
  }
  const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
  pxr::GfVec3f default_value;
  if (!default_input || !core_is_usd_vector3_type(default_input.GetTypeName()) ||
      default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
      !std::isfinite(default_value[0]) || !std::isfinite(default_value[1]) ||
      !std::isfinite(default_value[2]))
  {
    core_set_error(error_message,
              string(gltf_normalmap_vector3_id) +
                  " requires literal finite vector3 default input");
    return false;
  }
  const pxr::UsdShadeInput scale_input = source.GetInput(pxr::TfToken("scale"));
  pxr::GfVec2f scale;
  if (!scale_input || scale_input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
      scale_input.HasConnectedSource() || !scale_input.Get(&scale) || !std::isfinite(scale[0]) ||
      !std::isfinite(scale[1]))
  {
    core_set_error(error_message,
              string(gltf_normalmap_vector3_id) + " scale must be a finite literal vector2");
    return false;
  }
  image->outputs["out"] = Type::Vector3;
  *normalmap_scale = make_float2(scale[0], scale[1]);
  if (empty_file) {
    /* the NG image returns its default. */
    image->nodedef = constant_vector3_id;
    image->vector3_inputs["value"] = make_float3(
        default_value[0], default_value[1], default_value[2]);
    return true;
  }
  image->nodedef = image_vector3_id;
  image->asset_inputs["file"] = file_path;
  image->links["texcoord"] = texcoord;
  return true;
}

/* NG_gltf_image_{color3,color4,float} ends in
 * `multiply(in1 = factor, in2 = image)`. The factor may be an unauthored
 * declaration (NodeDef default 1), a finite literal, or a single connected,
 * untimed source. Identity (absent, unvalued or literal 1) elides the multiply
 * so the image node keeps the shader's name; anything else is lowered as the
 * NodeDef's own multiply after the image sample. */
struct GltfImageFactor {
  bool identity = true;
  Link link;
  float4 literal = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
};

bool read_gltf_image_factor(const pxr::UsdShadeShader &source,
                            const string &nodedef,
                            const pxr::SdfValueTypeName &type,
                            Graph *graph,
                            const int depth,
                            GltfImageFactor *factor_out,
                            string *error_message)
{
  *factor_out = GltfImageFactor();
  const pxr::UsdShadeInput factor = source.GetInput(pxr::TfToken("factor"));
  if (!factor) {
    return true;
  }
  const pxr::UsdAttribute attr = factor.GetAttr();
  const size_t connections = core_composed_connection_count(attr);
  if (factor.GetTypeName() != type || attr.GetNumTimeSamples() != 0 || connections > 1 ||
      (connections == 1 && !factor.HasConnectedSource()))
  {
    core_set_error(error_message,
              nodedef +
                  " requires a finite literal or single connected factor of its output type");
    return false;
  }
  if (factor.HasConnectedSource()) {
    std::unordered_set<string> active;
    std::unordered_map<string, string> emitted;
    bool ok = false;
    if (type == pxr::SdfValueTypeNames->Float) {
      ok = core_read_float_output(
          factor, graph, &factor_out->link, &active, &emitted, depth + 1, error_message);
    }
    else if (type == pxr::SdfValueTypeNames->Color4f) {
      ok = core_read_color4_output(
          factor, graph, &factor_out->link, &active, &emitted, depth + 1, error_message);
    }
    else {
      ok = core_read_color_output(factor, graph, &factor_out->link, &active, depth + 1, error_message);
    }
    if (!ok) {
      return false;
    }
    factor_out->identity = false;
    return true;
  }
  if (!attr.HasAuthoredValueOpinion()) {
    return true;
  }
  float4 value = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  bool read = false;
  if (type == pxr::SdfValueTypeNames->Float) {
    float scalar = 0.0f;
    read = factor.Get(&scalar);
    value = make_float4(scalar, scalar, scalar, 1.0f);
  }
  else if (type == pxr::SdfValueTypeNames->Color4f) {
    pxr::GfVec4f color;
    read = factor.Get(&color);
    value = make_float4(color[0], color[1], color[2], color[3]);
  }
  else {
    pxr::GfVec3f color;
    read = factor.Get(&color);
    value = make_float4(color[0], color[1], color[2], 1.0f);
  }
  if (!read || !std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z) ||
      !std::isfinite(value.w))
  {
    core_set_error(error_message,
              nodedef +
                  " requires a finite literal or single connected factor of its output type");
    return false;
  }
  factor_out->literal = value;
  factor_out->identity = value.x == 1.0f && value.y == 1.0f && value.z == 1.0f && value.w == 1.0f;
  return true;
}

/* Fills `multiply` as the NG_gltf_image scale_image multiply of `image` by the
 * non-identity factor. The caller names, outputs and pushes the node. */
void make_gltf_image_factor_multiply(const Type type,
                                     const Link &image,
                                     const GltfImageFactor &factor,
                                     Node *multiply)
{
  multiply->nodedef = type == Type::Float  ? multiply_float_id :
                      type == Type::Color4 ? multiply_color4_id :
                                             multiply_color3_id;
  multiply->links["in1"] = image;
  if (!factor.link.source_node.empty()) {
    multiply->links["in2"] = factor.link;
  }
  else if (type == Type::Float) {
    multiply->inputs["in2"] = factor.literal.x;
  }
  else if (type == Type::Color4) {
    multiply->float4_inputs["in2"] = factor.literal;
  }
  else {
    multiply->color3_inputs["in2"] = make_float3(
        factor.literal.x, factor.literal.y, factor.literal.z);
  }
  multiply->outputs["out"] = type;
}


/* Per-chain handlers: the god chains' branch bodies, relocated; each
 * reproduces its chain's prologue/tail scaffolding exactly where the branch
 * relied on it (the established family-handler pattern), and the chain-local
 * finish() wrapping became plain returns (the dispatching hook applies the
 * chain's finish). */

bool read_color4_gltf_shader(const pxr::UsdShadeShader &source_shader,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  const int depth = ctx.depth;
  string *error_message = ctx.error_message;
  std::unordered_map<string, string> *emitted_shaders = ctx.emitted_shaders;
  {
  if (nodedef == gltf_colorimage_id) {
    const string &source_output = *ctx.source_output;
    if (source_output != "outa") {
      core_set_error(error_message,
                string(gltf_colorimage_id) + " selected unsupported Color4 output '" +
                    source_output + "'");
      return false;
    }
    Link colorimage;
    if (!compose_gltf_colorimage_color4(
            source_shader, shader_path, graph, &colorimage, depth, error_message))
    {
      return false;
    }
    *result = colorimage;
    emitted_shaders->emplace(shader_path, colorimage.source_node);
    return true;
  }
  }
  {
  if (nodedef == gltf_image_color4_id) {
    GltfImageFactor factor;
    if (!read_gltf_image_factor(source_shader,
                                nodedef,
                                pxr::SdfValueTypeNames->Color4f,
                                graph,
                                depth,
                                &factor,
                                error_message))
    {
      return false;
    }
    Link texcoord;
    if (!read_gltf_texture_texcoord(
            source_shader, nodedef, shader_path, graph, &texcoord, depth, error_message))
    {
      return false;
    }
    Node image;
    image.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    image.nodedef = image_color4_id;
    image.outputs["out"] = Type::Color4;
    if (!read_gltf_texture_common(source_shader,
                                  nodedef,
                                  pxr::SdfValueTypeNames->Color4f,
                                  texcoord,
                                  &image,
                                  result,
                                  error_message))
    {
      return false;
    }
    graph->nodes.push_back(std::move(image));
    if (!factor.identity) {
      Node multiply;
      multiply.name = core_unique_node_name(*graph,
                                       source_shader.GetPrim().GetName().GetString() + ".factor",
                                       shader_path + ".factor");
      make_gltf_image_factor_multiply(Type::Color4, *result, factor, &multiply);
      *result = {multiply.name, "out", Type::Color4};
      graph->nodes.push_back(std::move(multiply));
    }
    emitted_shaders->emplace(shader_path, result->source_node);
    return true;
  }
  }
  core_set_error(ctx.error_message,
                 string("MaterialX Color4 input requires ND_image_color4 or a supported "
                        "color4 operation, got ") +
                     nodedef);
  return false;
}

bool read_color3_gltf_shader(const pxr::UsdShadeShader &source_shader,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  const int depth = ctx.depth;
  string *error_message = ctx.error_message;
  const string &source_output = *ctx.source_output;
  {
  if (nodedef == gltf_colorimage_id) {
    if (source_output != "outcolor") {
      core_set_error(error_message,
                string(gltf_colorimage_id) + " selected unsupported color3 output '" +
                    source_output + "'");
      return false;
    }
    Link colorimage;
    if (!compose_gltf_colorimage_color4(
            source_shader, shader_path, graph, &colorimage, depth, error_message))
    {
      return false;
    }
    Node convert;
    convert.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    convert.nodedef = convert_color4_color3_id;
    convert.links["in"] = colorimage;
    convert.outputs["out"] = Type::Color3;
    *result = {convert.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(convert));
    return true;
  }
  }
  {
  if (nodedef == gltf_image_color3_id) {
    GltfImageFactor factor;
    if (!read_gltf_image_factor(source_shader,
                                nodedef,
                                pxr::SdfValueTypeNames->Color3f,
                                graph,
                                depth,
                                &factor,
                                error_message))
    {
      return false;
    }
    Link texcoord;
    if (!read_gltf_texture_texcoord(
            source_shader, nodedef, shader_path, graph, &texcoord, depth, error_message))
    {
      return false;
    }
    Node image;
    image.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    image.nodedef = image_color3_id;
    image.outputs["out"] = Type::Color3;
    if (!read_gltf_texture_common(source_shader,
                                  nodedef,
                                  pxr::SdfValueTypeNames->Color3f,
                                  texcoord,
                                  &image,
                                  result,
                                  error_message))
    {
      return false;
    }
    graph->nodes.push_back(std::move(image));
    if (!factor.identity) {
      Node multiply;
      multiply.name = core_unique_node_name(*graph,
                                       source_shader.GetPrim().GetName().GetString() + ".factor",
                                       shader_path + ".factor");
      make_gltf_image_factor_multiply(Type::Color3, *result, factor, &multiply);
      *result = {multiply.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(multiply));
    }
    return true;
  }
  }
  core_set_error(ctx.error_message,
                 string("MaterialX color input requires a supported color3 node, got ") +
                     nodedef);
  return false;
}

bool read_float_gltf_shader(const pxr::UsdShadeShader &source,
                            const string &nodedef,
                            const string &shader_path,
                            const ReadContext &ctx,
                            Link *result)
{
  Graph *graph = ctx.graph;
  const int depth = ctx.depth;
  string *error_message = ctx.error_message;
  std::unordered_set<string> *active_shaders = ctx.active_shaders;
  std::unordered_map<string, string> *emitted_shaders = ctx.float_emitted_shaders;
  std::unordered_map<string, string> *emitted_color4_shaders = ctx.emitted_color4_shaders;
  const string &emitted_key = *ctx.float_emitted_key;
  const string &source_output = *ctx.source_output;
  /* The chain prologue's node, rebuilt exactly (the hook dispatches directly
   * after the prologue, so the unique name is identical). */
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  {
  if (nodedef == gltf_colorimage_id) {
    if (source_output != "outa") {
      core_set_error(error_message,
                string(gltf_colorimage_id) + " selected unsupported float output '" +
                    source_output + "'");
      return false;
    }
    Link colorimage;
    if (!compose_gltf_colorimage_color4(
            source, shader_path, graph, &colorimage, depth, error_message))
    {
      return false;
    }
    Node alpha;
    alpha.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".alpha", shader_path + ".alpha");
    alpha.nodedef = extract_color4_id;
    alpha.links["in"] = colorimage;
    alpha.int_inputs["index"] = 3;
    alpha.outputs["out"] = Type::Float;
    *result = {alpha.name, "out", Type::Float};
    emitted_shaders->emplace(emitted_key, alpha.name);
    graph->nodes.push_back(std::move(alpha));
    return true;
  }
  }
  {
  if (nodedef == gltf_iridescence_thickness_float_id || nodedef == gltf_anisotropy_image_id) {
    const string path = shader_path;
    const bool is_iridescence = nodedef == gltf_iridescence_thickness_float_id;
    const bool valid_output_name = is_iridescence ? source_output == "out" :
                                                    (source_output == "anisotropy_strength_out" ||
                                                     source_output == "anisotropy_rotation_out");
    if (!valid_output_name) {
      core_set_error(error_message,
                nodedef + " selected unsupported float output '" + source_output + "'");
      return false;
    }
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(source_output));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message,
                nodedef + " requires selected float output '" + source_output + "'");
      return false;
    }
    for (const pxr::UsdShadeInput &shader_input : source.GetInputs()) {
      const string name = shader_input.GetBaseName().GetString();
      const bool allowed = gltf_texture_input_allowed(gltf_image_vector3_id, name) ||
                           (is_iridescence &&
                            (name == "thicknessMin" || name == "thicknessMax")) ||
                           (!is_iridescence &&
                            (name == "anisotropy_strength" || name == "anisotropy_rotation"));
      if (!allowed) {
        core_set_error(error_message, nodedef + " has unsupported input '" + name + "'");
        return false;
      }
    }

    Link texcoord;
    if (!read_gltf_texture_texcoord(source, nodedef, path, graph, &texcoord, depth, error_message))
    {
      return false;
    }

    string file_path;
    string filter;
    string address;
    /* an empty/unauthored file is MaterialX's missing-texture
     * case: the inner image returns its literal 'default' everywhere. */
    bool empty_file = false;
    {
      string ignored;
      const pxr::UsdShadeInput file_input = source.GetInput(pxr::TfToken("file"));
      empty_file = !file_input ||
                   (!file_input.HasConnectedSource() &&
                    core_read_filename_value_input(file_input, nodedef, "file", &file_path, &ignored) &&
                    file_path.empty());
    }
    if ((!empty_file && !read_gltf_texture_asset(source, nodedef, &file_path, error_message)) ||
        !read_periodic_gltf_texture_options(source, nodedef, &filter, error_message, &address))
    {
      return false;
    }
    if (filter != "linear" && filter != "closest") {
      core_set_error(error_message, nodedef + " supports literal linear or closest filtertype");
      return false;
    }

    const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
    pxr::GfVec3f default_value;
    /* the NodeDef's vector3 default may be authored as any USD
     * vector3 role (float3/vector3f/...), as OVRTX exports do. */
    if (!default_input || !core_is_usd_vector3_type(default_input.GetTypeName()) ||
        default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
        !std::isfinite(default_value[0]) || !std::isfinite(default_value[1]) ||
        !std::isfinite(default_value[2]))
    {
      core_set_error(error_message, nodedef + " requires literal finite vector3 default input");
      return false;
    }

    Node image;
    image.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".image", shader_path + ".image");
    if (empty_file) {
      image.nodedef = "ND_constant_vector3";
      image.vector3_inputs["value"] = make_float3(
          default_value[0], default_value[1], default_value[2]);
    }
    else {
      image.nodedef = image_vector3_id;
      image.asset_inputs["file"] = file_path;
      image.links["texcoord"] = texcoord;
      if (filter != "linear") {
        image.string_inputs["filtertype"] = filter;
      }
      if (address != "periodic") {
        image.string_inputs["addressmode"] = address;
      }
    }
    image.outputs["out"] = Type::Vector3;
    const Link image_link = {image.name, "out", Type::Vector3};
    graph->nodes.push_back(std::move(image));

    Node separate;
    separate.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".separate3", shader_path + ".separate3");
    separate.nodedef = separate3_vector3_id;
    separate.links["in"] = image_link;
    separate.outputs = {{"outx", Type::Float}, {"outy", Type::Float}, {"outz", Type::Float}};
    const Link x_link = {separate.name, "outx", Type::Float};
    const Link y_link = {separate.name, "outy", Type::Float};
    const Link z_link = {separate.name, "outz", Type::Float};
    graph->nodes.push_back(std::move(separate));

    const auto read_float_to =
        [&](const char *source_input, Node *target, const char *target_input) {
          const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(source_input));
          if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
            core_set_error(error_message, nodedef + " requires float input '" + source_input + "'");
            return false;
          }
          if (value_input.HasConnectedSource()) {
            Link link;
            if (!core_read_float_output(value_input,
                                   graph,
                                   &link,
                                   active_shaders,
                                   emitted_shaders,
                                   emitted_color4_shaders,
                                   depth + 1,
                                   error_message))
            {
              return false;
            }
            target->links[target_input] = link;
            return true;
          }
          float value = 0.0f;
          if (!value_input.Get(&value) || !std::isfinite(value)) {
            core_set_error(error_message,
                      nodedef + " requires finite literal float input '" + source_input + "'");
            return false;
          }
          target->inputs[target_input] = value;
          return true;
        };

    if (is_iridescence) {
      Node mix;
      mix.name = node.name;
      mix.nodedef = mix_float_id;
      if (!read_float_to("thicknessMax", &mix, "bg") || !read_float_to("thicknessMin", &mix, "fg"))
      {
        return false;
      }
      mix.links["mix"] = y_link;
      mix.outputs["out"] = Type::Float;
      *result = {mix.name, "out", Type::Float};
      emitted_shaders->emplace(emitted_key, mix.name);
      graph->nodes.push_back(std::move(mix));
      return true;
    }

    if (source_output == "anisotropy_strength_out") {
      Node strength;
      strength.name = node.name;
      strength.nodedef = multiply_float_id;
      if (!read_float_to("anisotropy_strength", &strength, "in1")) {
        return false;
      }
      strength.links["in2"] = z_link;
      strength.outputs["out"] = Type::Float;
      *result = {strength.name, "out", Type::Float};
      emitted_shaders->emplace(emitted_key, strength.name);
      graph->nodes.push_back(std::move(strength));
      return true;
    }

    const auto add_scalar_math = [&](const char *suffix,
                                     const char *math_nodedef,
                                     const Link &input_link,
                                     const float literal,
                                     const bool literal_is_second) {
      Node math;
      math.name = core_unique_node_name(
          *graph, source.GetPrim().GetName().GetString() + suffix, shader_path + suffix);
      math.nodedef = math_nodedef;
      if (literal_is_second) {
        math.links["in1"] = input_link;
        math.inputs["in2"] = literal;
      }
      else {
        math.inputs["in1"] = literal;
        math.links["in2"] = input_link;
      }
      math.outputs["out"] = Type::Float;
      const Link link = {math.name, "out", Type::Float};
      graph->nodes.push_back(std::move(math));
      return link;
    };
    const Link multiply_x = add_scalar_math(".multiply_x", multiply_float_id, x_link, 2.0f, true);
    const Link subtract_x = add_scalar_math(
        ".subtract_x", subtract_float_id, multiply_x, 1.0f, true);
    const Link multiply_y = add_scalar_math(".multiply_y", multiply_float_id, y_link, 2.0f, true);
    const Link subtract_y = add_scalar_math(
        ".subtract_y", subtract_float_id, multiply_y, 1.0f, true);

    Node atan2_node;
    atan2_node.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".atan2", shader_path + ".atan2");
    atan2_node.nodedef = atan2_float_id;
    atan2_node.links["iny"] = subtract_y;
    atan2_node.links["inx"] = subtract_x;
    atan2_node.outputs["out"] = Type::Float;
    const Link atan2_link = {atan2_node.name, "out", Type::Float};
    graph->nodes.push_back(std::move(atan2_node));

    Node rotation;
    rotation.name = node.name;
    rotation.nodedef = add_float_id;
    if (!read_float_to("anisotropy_rotation", &rotation, "in1")) {
      return false;
    }
    rotation.links["in2"] = atan2_link;
    rotation.outputs["out"] = Type::Float;
    *result = {rotation.name, "out", Type::Float};
    emitted_shaders->emplace(emitted_key, rotation.name);
    graph->nodes.push_back(std::move(rotation));
    return true;
  }
  }
  if (nodedef == gltf_image_float_id) {
    const string path = shader_path;
    GltfImageFactor factor;
    if (!read_gltf_image_factor(
            source, nodedef, pxr::SdfValueTypeNames->Float, graph, depth, &factor, error_message))
    {
      return false;
    }
    Link texcoord;
    if (!read_gltf_texture_texcoord(source, nodedef, path, graph, &texcoord, depth, error_message))
    {
      return false;
    }
    if (factor.identity) {
      node.nodedef = image_float_id;
      node.outputs["out"] = Type::Float;
      if (!read_gltf_texture_common(source,
                                    nodedef,
                                    pxr::SdfValueTypeNames->Float,
                                    texcoord,
                                    &node,
                                    result,
                                    error_message))
      {
        return false;
      }
    }
    else {
      /* The shader's node becomes the NG scale_image multiply; the sample is
       * its own image node. */
      Node image;
      image.name = core_unique_node_name(
          *graph, source.GetPrim().GetName().GetString() + ".image", path + ".image");
      image.nodedef = image_float_id;
      image.outputs["out"] = Type::Float;
      Link image_link;
      if (!read_gltf_texture_common(source,
                                    nodedef,
                                    pxr::SdfValueTypeNames->Float,
                                    texcoord,
                                    &image,
                                    &image_link,
                                    error_message))
      {
        return false;
      }
      graph->nodes.push_back(std::move(image));
      make_gltf_image_factor_multiply(Type::Float, image_link, factor, &node);
    }
  }
  if (nodedef == gltf_image_float_id) {
    /* The chain's recorded-section tail the branch fell through to. */
    node.outputs["out"] = Type::Float;

    *result = {node.name, "out", Type::Float};
    emitted_shaders->emplace(emitted_key, node.name);
    graph->nodes.push_back(std::move(node));
    return true;
  }
  core_set_error(ctx.error_message,
                 string("MaterialX float input requires a supported float node, got ") + nodedef);
  return false;
}

bool read_vector3_gltf_shader(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const string &path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  const int depth = ctx.depth;
  string *error_message = ctx.error_message;
  /* The chain prologue's node, rebuilt exactly. */
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (nodedef == gltf_image_vector3_id || nodedef == gltf_normalmap_vector3_id) {
    Link texcoord;
    if (!read_gltf_texture_texcoord(source, nodedef, path, graph, &texcoord, depth, error_message))
    {
      return false;
    }
    if (nodedef == gltf_image_vector3_id) {
      node.nodedef = image_vector3_id;
      node.outputs["out"] = Type::Vector3;
      if (!read_gltf_texture_common(source,
                                    nodedef,
                                    pxr::SdfValueTypeNames->Float3,
                                    texcoord,
                                    &node,
                                    result,
                                    error_message))
      {
        return false;
      }
    }
    else {
      if (*ctx.source_output != "out")
      {
        core_set_error(error_message, string(gltf_normalmap_vector3_id) + " requires output 'out'");
        return false;
      }
      Node image;
      image.name = core_unique_node_name(
          *graph, source.GetPrim().GetName().GetString() + ".image", path + ".image");
      float2 normalmap_scale;
      if (!read_gltf_normalmap_image(source, texcoord, &image, &normalmap_scale, error_message)) {
        return false;
      }
      const string image_name = image.name;
      node.nodedef = normalmap_vector2_id;
      node.links["in"] = {image_name, "out", Type::Vector3};
      /* NG_gltf_normalmap_vector3_1_0's 'scale' is the place2d
       * texture scale (scale = 1 / scale, already applied by
       * read_gltf_texture_texcoord); its <normalmap> has the NodeDef's unit
       * scale. Passing it on as the normal-map scale applied it twice
       *). */
      (void)normalmap_scale;
      graph->nodes.push_back(std::move(image));
    }
  }
  else {
    core_set_error(error_message,
                   string("MaterialX vector input requires a supported vector3 node, got ") +
                       nodedef);
    return false;
  }
  /* The chain's shared tail for the ids above (its hair-absorption output
   * ternary is unreachable for this family and is reduced to "out"). */
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_gltf_textures(const pxr::UsdShadeShader &source,
                        const string &nodedef,
                        const string &shader_path,
                        const Type output_type,
                        const ReadContext &ctx,
                        Link *result)
{
  switch (output_type) {
    case Type::Color4:
      return read_color4_gltf_shader(source, nodedef, shader_path, ctx, result);
    case Type::Color3:
      return read_color3_gltf_shader(source, nodedef, shader_path, ctx, result);
    case Type::Float:
      return read_float_gltf_shader(source, nodedef, shader_path, ctx, result);
    case Type::Vector3:
      return read_vector3_gltf_shader(source, nodedef, shader_path, ctx, result);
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

void register_gltf_textures_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_gltf_textures};
  for (const char *id : {gltf_image_color3_id,
                         gltf_image_color4_id,
                         gltf_image_float_id,
                         gltf_image_vector3_id,
                         gltf_colorimage_id,
                         gltf_normalmap_vector3_id,
                         gltf_anisotropy_image_id,
                         gltf_iridescence_thickness_float_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
