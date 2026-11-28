/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

#include "util/path.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* Miscellaneous texture readers (see lower_textures_misc.cpp for the
 * latlongimage lowering): the stdlib equirectangular latlongimage sampler and
 * the usd_preview_surface.mtlx ND_UsdUVTexture(_23) bundle, which this reader
 * expands into the existing ND_image_color4 lowering plus optional
 * scale/bias arithmetic. The usd_uv_texture id constants also stay in
 * usdshade_reader.cpp: its shared is_multi_output_source_nodedef() gate and
 * the shared vector2-operand UV0-default service name these ids for nodes of
 * any nodedef. */
constexpr const char *latlongimage_id = "ND_latlongimage";
constexpr const char *usd_uv_texture_id = "ND_UsdUVTexture";
constexpr const char *usd_uv_texture_23_id = "ND_UsdUVTexture_23";

/* Synthesized-id constants: the composer below authors nodes of these
 * NodeDefs into the IR graph. */
constexpr const char *constant_color4_id = "ND_constant_color4";
constexpr const char *image_color4_id = "ND_image_color4";
constexpr const char *multiply_color4_id = "ND_multiply_color4";
constexpr const char *add_color4_id = "ND_add_color4";
constexpr const char *convert_color4_color3_id = "ND_convert_color4_color3";
constexpr const char *extract_color4_id = "ND_extract_color4";

/* Builds the real ND_UsdUVTexture(_23) -> Cycles graph shared by the color4 ("rgba")
 * and color3 ("rgb") readers below: an ND_image_color4 node (file/st/fallback wired to
 * file/texcoord/default, exactly like the existing ND_image_color4 lowerer) optionally
 * followed by an ND_multiply_color4 (for a non-identity 'scale') and an ND_add_color4
 * (for a non-zero 'bias') -- see the usd_uv_texture_id / usd_uv_texture_23_id comment
 * in usdshade_reader.cpp for the real nodedef/nodegraph this mirrors. Fails closed for
 * anything this delivery phase does not faithfully reproduce: any input this nodedef
 * does not declare, a non-literal (connected) fallback/scale/bias (all three read as
 * literal uniform-frequency values here, matching this reader's other image_*
 * conventions), or a non-default wrapS/wrapT addressing mode (the existing
 * ND_image_color4 Cycles lowering has no addressing-mode control to wire one to) --
 * rather than silently substituting a wrong or constant value. In particular 'st' is
 * always read through read_vector2_output(), the same real per-fragment UV path
 * ND_image_color4 already uses, so a wired place2d (or any other) UV source is
 * genuinely honored instead of being dropped in favor of a constant UV -- the failure
 * mode root-caused in docs/findings/materialx/place2d-cycles-ovrtx-disagreement.md. */
bool compose_usd_uv_texture_color4(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   Graph *graph,
                                   Link *result,
                                   const int depth,
                                   string *error_message)
{
  for (const pxr::UsdShadeInput &texture_input : source_shader.GetInputs()) {
    const string name = texture_input.GetBaseName().GetString();
    if (name != "file" && name != "st" && name != "wrapS" && name != "wrapT" &&
        name != "fallback" && name != "scale" && name != "bias")
    {
      core_set_error(error_message, nodedef + " has no supported Cycles control: " + name);
      return false;
    }
  }

  /* An unvalued or empty file is the NG image's empty filename, which returns
   * its default (the fallback); scale and bias still apply. */
  bool empty_file = false;
  if (!core_read_image_sdk_empty_filename(source_shader, nodedef, &empty_file, error_message)) {
    return false;
  }
  string file_path;
  if (!empty_file) {
    if (!core_read_filename_value_input(source_shader.GetInput(pxr::TfToken("file")),
                                        nodedef,
                                        "file",
                                        &file_path,
                                        error_message))
    {
      return false;
    }
    if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
        path_file_size(file_path) == 0)
    {
      core_set_error(error_message, nodedef + " file asset is unavailable or invalid");
      return false;
    }
  }

  /* The NG passes wrapS/wrapT to the image's u/vaddressmode. periodic, clamp
   * and mirror are Cycles REPEAT, EXTEND and MIRROR; Cycles has one extension
   * per image, so the two must match. "black" (a border colour) stays
   * refused. */
  string wrap_mode = "periodic";
  for (const char *wrap_name : {"wrapS", "wrapT"}) {
    const pxr::UsdShadeInput wrap_input = source_shader.GetInput(pxr::TfToken(wrap_name));
    string wrap_value = "periodic";
    if (wrap_input &&
        (wrap_input.GetTypeName() != pxr::SdfValueTypeNames->String ||
         wrap_input.HasConnectedSource() || wrap_input.GetAttr().GetNumTimeSamples() != 0 ||
         (wrap_input.GetAttr().HasAuthoredValueOpinion() && !wrap_input.Get(&wrap_value)) ||
         (wrap_value != "periodic" && wrap_value != "clamp" && wrap_value != "mirror")))
    {
      core_set_error(error_message,
                     nodedef + " supports only a literal periodic, clamp or mirror " +
                         string(wrap_name) + " addressing mode");
      return false;
    }
    if (string(wrap_name) == "wrapT" && wrap_value != wrap_mode) {
      core_set_error(error_message, nodedef + " requires matching wrapS/wrapT addressing modes");
      return false;
    }
    wrap_mode = wrap_value;
  }

  float4 fallback = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  bool has_fallback = false;
  const pxr::UsdShadeInput fallback_input = source_shader.GetInput(pxr::TfToken("fallback"));
  if (fallback_input) {
    pxr::GfVec4f value;
    if (fallback_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
        fallback_input.HasConnectedSource() || !fallback_input.Get(&value) ||
        !core_color4_is_finite(value))
    {
      core_set_error(error_message, nodedef + " requires a literal finite color4 'fallback' input");
      return false;
    }
    fallback = make_float4(value[0], value[1], value[2], value[3]);
    has_fallback = true;
  }

  /* scale/bias are uniform in the NodeDef but may be connected to a uniform
   * producer (e.g. ND_constant_color4); the NG multiplies/adds them either
   * way, so a connection feeds in2 directly. */
  const auto read_scale_or_bias = [&](const char *name,
                                      const float4 identity,
                                      float4 *literal,
                                      Link *link,
                                      bool *linked) -> bool {
    *literal = identity;
    *linked = false;
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken(name));
    if (!input) {
      return true;
    }
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(error_message, nodedef + " requires a color4 '" + string(name) + "' input");
      return false;
    }
    if (input.HasConnectedSource()) {
      std::unordered_set<string> active_color4_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      if (!core_read_color4_output(input,
                                   graph,
                                   link,
                                   &active_color4_shaders,
                                   &emitted_color4_shaders,
                                   depth + 1,
                                   error_message))
      {
        return false;
      }
      *linked = true;
      return true;
    }
    pxr::GfVec4f value;
    if (!input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(error_message,
                     nodedef + " requires a literal finite color4 '" + string(name) + "' input");
      return false;
    }
    *literal = make_float4(value[0], value[1], value[2], value[3]);
    return true;
  };

  float4 scale;
  Link scale_link;
  bool scale_linked = false;
  float4 bias;
  Link bias_link;
  bool bias_linked = false;
  if (!read_scale_or_bias(
          "scale", make_float4(1.0f, 1.0f, 1.0f, 1.0f), &scale, &scale_link, &scale_linked) ||
      !read_scale_or_bias(
          "bias", make_float4(0.0f, 0.0f, 0.0f, 0.0f), &bias, &bias_link, &bias_linked))
  {
    return false;
  }

  Node image;
  image.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString() + ".image", shader_path + ".image");
  if (empty_file) {
    image.nodedef = constant_color4_id;
    image.float4_inputs["value"] = fallback;
  }
  else {
    image.nodedef = image_color4_id;
    image.asset_inputs["file"] = file_path;
    if (has_fallback) {
      image.float4_inputs["default"] = fallback;
    }
    if (wrap_mode != "periodic") {
      image.string_inputs["addressmode"] = wrap_mode;
    }
  }
  image.outputs["out"] = Type::Color4;
  if (!empty_file) {
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_operand(source_shader,
                                   nodedef,
                                   "st",
                                   graph,
                                   &image,
                                   &active_vector2_shaders,
                                   depth + 1,
                                   error_message))
    {
      return false;
    }
    if (const auto st = image.links.find("st"); st != image.links.end()) {
      image.links["texcoord"] = st->second;
      image.links.erase(st);
    }
    if (const auto st = image.vector2_inputs.find("st"); st != image.vector2_inputs.end()) {
      image.vector2_inputs["texcoord"] = st->second;
      image.vector2_inputs.erase(st);
    }
  }
  Link chain = {image.name, "out", Type::Color4};
  graph->nodes.push_back(std::move(image));

  if (scale_linked || scale.x != 1.0f || scale.y != 1.0f || scale.z != 1.0f || scale.w != 1.0f) {
    Node multiply;
    multiply.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString() + ".scale", shader_path + ".scale");
    multiply.nodedef = multiply_color4_id;
    multiply.links["in1"] = chain;
    if (scale_linked) {
      multiply.links["in2"] = scale_link;
    }
    else {
      multiply.float4_inputs["in2"] = scale;
    }
    multiply.outputs["out"] = Type::Color4;
    chain = {multiply.name, "out", Type::Color4};
    graph->nodes.push_back(std::move(multiply));
  }

  if (bias_linked || bias.x != 0.0f || bias.y != 0.0f || bias.z != 0.0f || bias.w != 0.0f) {
    Node add;
    add.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString() + ".bias", shader_path + ".bias");
    add.nodedef = add_color4_id;
    add.links["in1"] = chain;
    if (bias_linked) {
      add.links["in2"] = bias_link;
    }
    else {
      add.float4_inputs["in2"] = bias;
    }
    add.outputs["out"] = Type::Color4;
    chain = {add.name, "out", Type::Color4};
    graph->nodes.push_back(std::move(add));
  }

  *result = chain;
  return true;
}

/* --- Color4 chain (verbatim from read_color4_output()'s usd_uv branch; the
 * selected-output name rides ReadContext::source_output, hoisted at the
 * hook). --- */

bool read_color4_usd_uv_texture_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  /* ND_UsdUVTexture_23 (the default-version nodedef) does not declare an 'rgba'
   * output at all -- only ND_UsdUVTexture (v2.2) does -- so a v2.3 node reaching
   * here (Color4-typed connection) or any output name other than 'rgba' falls
   * through to the generic error below rather than being silently accepted. */
  if (nodedef == usd_uv_texture_id && *ctx.source_output == "rgba") {
    Link texture;
    if (!compose_usd_uv_texture_color4(
            source_shader, nodedef, shader_path, ctx.graph, &texture, ctx.depth,
            ctx.error_message))
    {
      return false;
    }
    *result = texture;
    ctx.emitted_shaders->emplace(shader_path, texture.source_node);
    return true;
  }
  core_set_error(ctx.error_message,
                 string("MaterialX Color4 input requires ND_image_color4 or a supported color4 "
                        "operation, got ") +
                     nodedef);
  return false;
}

/* --- Color3 chain (verbatim from read_color_output()'s usd_uv branch). --- */

bool read_color3_usd_uv_texture_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  if (*ctx.source_output == "rgb") {
    Link texture;
    if (!compose_usd_uv_texture_color4(
            source_shader, nodedef, shader_path, graph, &texture, ctx.depth, ctx.error_message))
    {
      return false;
    }
    Node convert;
    convert.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString() + ".rgb", shader_path + ".rgb");
    convert.nodedef = convert_color4_color3_id;
    convert.links["in"] = texture;
    convert.outputs["out"] = Type::Color3;
    *result = {convert.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(convert));
    return true;
  }
  /* Every other output ('r'/'g'/'b'/'a'/'rgba') is not a color3 output of this
   * nodedef at all (r/g/b/a are float, rgba is color4) -- reject with the
   * chain's generic error rather than silently accepting a mismatched
   * connection. */
  core_set_error(ctx.error_message,
                 string("MaterialX color input requires a supported color3 node, got ") +
                     nodedef);
  return false;
}

/* --- Float chain (verbatim from read_float_output()'s usd_uv branch; the
 * branch recorded its extract node under the chain's memo key, which rides
 * the ReadContext float_emitted members). --- */

bool read_float_usd_uv_texture_shader(const pxr::UsdShadeShader &source,
                                      const string &nodedef,
                                      const string &shader_path,
                                      const ReadContext &ctx,
                                      Link *result)
{
  Graph *graph = ctx.graph;
  const string &source_output = *ctx.source_output;
  if (source_output != "r" && source_output != "g" && source_output != "b" &&
      source_output != "a")
  {
    core_set_error(ctx.error_message,
                   nodedef + " selected unsupported float output '" + source_output + "'");
    return false;
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(source_output));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(ctx.error_message,
                   nodedef + " requires selected float output '" + source_output + "'");
    return false;
  }
  Link texture;
  if (!compose_usd_uv_texture_color4(
          source, nodedef, shader_path, graph, &texture, ctx.depth, ctx.error_message))
  {
    return false;
  }
  Node extract;
  extract.name = core_unique_node_name(*graph,
                                       source.GetPrim().GetName().GetString() + "." + source_output,
                                       shader_path + "." + source_output);
  extract.nodedef = extract_color4_id;
  extract.links["in"] = texture;
  extract.int_inputs["index"] = source_output == "r" ? 0 :
                                source_output == "g" ? 1 :
                                source_output == "b" ? 2 :
                                                       3;
  extract.outputs["out"] = Type::Float;
  *result = {extract.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, extract.name);
  graph->nodes.push_back(std::move(extract));
  return true;
}

/* --- Color3 chain (verbatim from read_color_output()'s latlongimage branch;
 * the branch was self-contained: it builds and appends its own node). --- */

bool read_color3_latlongimage_shader(const pxr::UsdShadeShader &source_shader,
                                     const string & /*nodedef*/,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  if (!core_shader_has_exact_signature(
          source_shader, {"file", "default", "viewdir", "rotation"}, {"out"}, ctx.error_message) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Color3f)
  {
    return false;
  }
  string file_path;
  if (!core_read_filename_value_input(source_shader.GetInput(pxr::TfToken("file")),
                                      latlongimage_id,
                                      "file",
                                      &file_path,
                                      ctx.error_message))
  {
    return false;
  }
  if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
      path_file_size(file_path) == 0)
  {
    core_set_error(ctx.error_message,
                   string(latlongimage_id) + " file asset is unavailable or invalid");
    return false;
  }
  /* The file input's authored colorSpace is the image interpretation, exactly
   * as for ND_image_color3. Unauthored is carried as absent; graph.cpp then
   * applies no transform (MaterialX). */
  if (!source_shader.GetOutput(pxr::TfToken("out")).GetAttr().GetColorSpace().IsEmpty()) {
    core_set_error(ctx.error_message,
                   string(latlongimage_id) + " output colorspace transforms are unsupported");
    return false;
  }
  const pxr::TfToken latlong_colorspace =
      source_shader.GetInput(pxr::TfToken("file")).GetAttr().GetColorSpace();
  if (!latlong_colorspace.IsEmpty() && latlong_colorspace != "raw" &&
      latlong_colorspace != "srgb_texture" && latlong_colorspace != "lin_rec709")
  {
    core_set_error(ctx.error_message,
                   string(latlongimage_id) + " has unsupported authored colorspace '" +
                       latlong_colorspace.GetString() + "'");
    return false;
  }
  Node image;
  image.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  image.nodedef = latlongimage_id;
  image.asset_inputs["file"] = file_path;
  if (!latlong_colorspace.IsEmpty()) {
    image.string_inputs["colorspace"] = latlong_colorspace.GetString();
  }
  const pxr::UsdShadeInput default_input = source_shader.GetInput(pxr::TfToken("default"));
  pxr::GfVec3f default_value;
  if (!default_input || default_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
      default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
      !std::isfinite(default_value[0]) || !std::isfinite(default_value[1]) ||
      !std::isfinite(default_value[2]))
  {
    core_set_error(ctx.error_message,
                   string(latlongimage_id) + " requires literal finite color3 input 'default'");
    return false;
  }
  image.color3_inputs["default"] = make_float3(
      default_value[0], default_value[1], default_value[2]);
  std::unordered_set<string> active_vector3_shaders;
  if (!core_read_vector3_operand(source_shader,
                                 latlongimage_id,
                                 "viewdir",
                                 graph,
                                 &image,
                                 &active_vector3_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
  {
    return false;
  }
  const pxr::UsdShadeInput rotation = source_shader.GetInput(pxr::TfToken("rotation"));
  if (rotation && rotation.GetTypeName() == pxr::SdfValueTypeNames->Float &&
      rotation.HasConnectedSource() && rotation.GetAttr().GetNumTimeSamples() == 0 &&
      core_composed_connection_count(rotation.GetAttr()) == 1)
  {
    /* A single untimed connected rotation (degrees), wired into the longitude
     * offset in lower(). */
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    Link link;
    if (!core_read_float_output(rotation,
                                graph,
                                &link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    image.links["rotation"] = link;
  }
  else if (!rotation || rotation.GetTypeName() != pxr::SdfValueTypeNames->Float ||
           rotation.HasConnectedSource() || !rotation.Get(&image.inputs["rotation"]) ||
           !std::isfinite(image.inputs["rotation"]))
  {
    core_set_error(ctx.error_message,
                   string(latlongimage_id) +
                       " requires literal finite or single connected float input 'rotation'");
    return false;
  }
  image.outputs["out"] = Type::Color3;
  *result = {image.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(image));
  return true;
}

/* The registry entry: the color4/color3/float chains' usd_uv branches and the
 * color3 latlongimage branch, dispatched by the calling chain's output type.
 * A family id reaching a chain that had no branch for it fell through to that
 * chain's unsupported-node tail; the per-type else arms reproduce those tails
 * verbatim. */
bool read_textures_misc(const pxr::UsdShadeShader &source,
                        const string &nodedef,
                        const string &shader_path,
                        const Type output_type,
                        const ReadContext &ctx,
                        Link *result)
{
  switch (output_type) {
    case Type::Color4:
      if (nodedef == usd_uv_texture_id) {
        return read_color4_usd_uv_texture_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == latlongimage_id) {
        return read_color3_latlongimage_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == usd_uv_texture_id || nodedef == usd_uv_texture_23_id) {
        return read_color3_usd_uv_texture_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (nodedef == usd_uv_texture_id || nodedef == usd_uv_texture_23_id) {
        return read_float_usd_uv_texture_shader(source, nodedef, shader_path, ctx, result);
      }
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

void register_textures_misc_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_textures_misc};
  for (const char *id : {latlongimage_id, usd_uv_texture_id, usd_uv_texture_23_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
