/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/colorspace.h"
#include "util/path.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX texture samplers (see lower_textures_hextiled.cpp for the
 * hex-tiled siblings): the stdlib image readers in every value type and the
 * real-world-unit tiledimage family that wraps the same ImageTextureNode
 * sampling behind a uv tile/offset transform. */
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

bool tiledimage_type(const string &nodedef, Type *type)
{
  Type result;
  if (nodedef == tiledimage_float_id) {
    result = Type::Float;
  }
  else if (nodedef == tiledimage_color3_id) {
    result = Type::Color3;
  }
  else if (nodedef == tiledimage_color4_id) {
    result = Type::Color4;
  }
  else if (nodedef == tiledimage_vector2_id) {
    result = Type::Vector2;
  }
  else if (nodedef == tiledimage_vector3_id) {
    result = Type::Vector3;
  }
  else if (nodedef == tiledimage_vector4_id) {
    result = Type::Vector4;
  }
  else {
    return false;
  }
  if (type) {
    *type = result;
  }
  return true;
}

bool tiledimage_is_four_component(const string &nodedef)
{
  return nodedef == tiledimage_color4_id || nodedef == tiledimage_vector4_id;
}

const char *tiledimage_component_suffix(const Type type)
{
  return type == Type::Color4 ? ".Alpha" : ".W";
}

ExtensionType image_address_mode(const string &addressmode)
{
  if (addressmode == "mirror") {
    /* MaterialX mirror == GL_MIRRORED_REPEAT == Cycles MIRROR. */
    return EXTENSION_MIRROR;
  }
  if (addressmode == "constant") {
    /* MaterialX "constant" returns the border (default) value outside [0, 1]
     * (genglsl: CLAMP_TO_BORDER with the default as border colour; genosl:
     * wrap "black"). Cycles CLIP returns zero outside and filters against
     * zero at the edge, so validate() admits it only for an all-zero
     * default, where both references agree with CLIP. */
    return EXTENSION_CLIP;
  }
  return addressmode == "clamp" ? EXTENSION_EXTEND : EXTENSION_REPEAT;
}

/* Family-local copy: graph.cpp keeps its own (image_color3_controls_error and
 * the latlongimage lowering, which stay behind, read string controls through
 * it for nodes of any nodedef). */
string image_color3_string_control(const Node &node,
                                   const string &name,
                                   const string &default_value)
{
  const auto value = node.string_inputs.find(name);
  return value == node.string_inputs.end() ? default_value : value->second;
}

/* Family-local copy: graph.cpp keeps its own for the shared literal-payload
 * admission lists, which inspect nodes of any nodedef. */
bool color4_has_finite_components(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

/* graph.cpp keeps image_color3_controls_error (its non-family users: the
 * non_color_image_colorspace_valid probe and lower_nodes' rejected-image
 * diagnostic), so the moved copy reaches it through the context forwarder. */
bool image_vector_controls_valid(const Node &node, const ValidateContext &ctx)
{
  const string colorspace = image_color3_string_control(node, "colorspace", "");
  return ctx.image_controls_error(node).empty() && (colorspace.empty() || colorspace == "raw");
}

/* Replaces this family's validate() chain branches, in the chain's own
 * dispatch order (tiledimage_float precedes the grouped image/tiledimage
 * branch, which also matches it). */
bool validate_textures(const Node &node, const ValidateContext &ctx)
{
  if (node.nodedef == image_color3_id) {
    const auto file = node.asset_inputs.find("file");
    const auto texcoord = node.links.find("texcoord");
    const auto output = node.outputs.find("out");
    const bool valid_controls = ctx.image_controls_error(node).empty();
    if (file == node.asset_inputs.end() || file->second.empty() ||
        path_is_relative(file->second) || !path_is_file(file->second) ||
        path_file_size(file->second) == 0 || texcoord == node.links.end() ||
        !ctx.valid_link(texcoord->second, Type::Vector2) ||
        output == node.outputs.end() || output->second != Type::Color3 || !valid_controls ||
        node.asset_inputs.size() != 1 || node.links.size() != 1 || node.outputs.size() != 1 ||
        node.color3_inputs.size() > 1 || node.string_inputs.size() > 3 || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty())
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == image_color4_id) {
    const auto file = node.asset_inputs.find("file");
    const auto texcoord = node.links.find("texcoord");
    const bool texcoord_literal = node.vector2_inputs.contains("texcoord");
    const auto output = node.outputs.find("out");
    const auto default_value = node.float4_inputs.find("default");
    const float2 *texcoord_value = ctx.find(node.vector2_inputs, "texcoord");
    if (file == node.asset_inputs.end() || file->second.empty() ||
        path_is_relative(file->second) || !path_is_file(file->second) ||
        path_file_size(file->second) == 0 ||
        (texcoord != node.links.end()) == texcoord_literal ||
        (texcoord != node.links.end() &&
         !ctx.valid_link(texcoord->second, Type::Vector2)) ||
        (texcoord_literal && (texcoord_value == nullptr || !ctx.finite(*texcoord_value))) ||
        output == node.outputs.end() || output->second != Type::Color4 ||
        (default_value != node.float4_inputs.end() &&
         (!std::isfinite(default_value->second.x) || !std::isfinite(default_value->second.y) ||
          !std::isfinite(default_value->second.z) || !std::isfinite(default_value->second.w))) ||
        node.asset_inputs.size() != 1 ||
        node.links.size() != size_t(texcoord != node.links.end()) || node.outputs.size() != 1 ||
        node.float4_inputs.size() > 1 ||
        (default_value == node.float4_inputs.end() && !node.float4_inputs.empty()) ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        node.vector2_inputs.size() != size_t(texcoord_literal) || !node.vector3_inputs.empty() ||
        /* Optional filtertype/addressmode sampler controls. */
        (!node.string_inputs.empty() && (node.string_inputs.contains("colorspace") ||
                                         !ctx.image_controls_error(node).empty())))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == tiledimage_float_id) {
    const auto file = node.asset_inputs.find("file");
    const auto uv = node.links.find("texcoord");
    const auto output = node.outputs.find("out");
    const string *colorspace = ctx.find(node.string_inputs, "colorspace");
    const string *filtertype = ctx.find(node.string_inputs, "filtertype");
    if (file == node.asset_inputs.end() || file->second.empty() ||
        path_is_relative(file->second) || !path_is_file(file->second) ||
        path_file_size(file->second) == 0 || uv == node.links.end() ||
        !ctx.valid_link(uv->second, Type::Vector2) ||
        output == node.outputs.end() || output->second != Type::Float ||
        node.outputs.size() != 1 || node.asset_inputs.size() != 1 ||
        node.string_inputs.size() != 1 + size_t(colorspace != nullptr) ||
        (colorspace != nullptr && !ctx.valid_non_color_colorspace(*colorspace)) ||
        filtertype == nullptr ||
        (*filtertype != "closest" && *filtertype != "linear" && *filtertype != "cubic") ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty())
    {
      return false;
    }
    size_t link_count = 1, literal_count = 0;
    for (const char *name : {"uvtiling", "uvoffset", "realworldimagesize", "realworldtilesize"}) {
      const Link *link = ctx.find(node.links, name);
      const float2 *value = ctx.find(node.vector2_inputs, name);
      const bool l = link != nullptr, v = value != nullptr;
      if (l == v || (l && !ctx.valid_link(*link, Type::Vector2)) || (v && !ctx.finite(*value))) {
        return false;
      }
      if (v && string(name) == "realworldimagesize" && (value->x == 0.0f || value->y == 0.0f)) {
        return false;
      }
      link_count += size_t(l);
      literal_count += size_t(v);
    }
    const Link *default_link = ctx.find(node.links, "default");
    const float *default_value = ctx.find(node.inputs, "default");
    const bool dl = default_link != nullptr, dv = default_value != nullptr;
    if (dl == dv || (dl && !ctx.valid_link(*default_link, Type::Float)) ||
        (dv && !std::isfinite(*default_value)) ||
        node.links.size() != link_count + size_t(dl) ||
        node.vector2_inputs.size() != literal_count || node.inputs.size() != size_t(dv))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == image_float_id || node.nodedef == image_vector2_id ||
      node.nodedef == image_vector4_id || tiledimage_type(node.nodedef, nullptr))
  {
    const auto file = node.asset_inputs.find("file");
    const auto texcoord = node.links.find("texcoord");
    const auto output = node.outputs.find("out");
    Type output_type = Type::Float;
    if (!tiledimage_type(node.nodedef, &output_type)) {
      output_type = node.nodedef == image_float_id   ? Type::Float :
                    node.nodedef == image_vector2_id ? Type::Vector2 :
                                                       Type::Vector4;
    }
    const auto default_value = node.vector4_inputs.find("default");
    const auto default_color4 = node.float4_inputs.find("default");
    const bool tiled = tiledimage_type(node.nodedef, nullptr);
    const bool tiled_color3 = node.nodedef == tiledimage_color3_id;
    const bool tiled_color4 = node.nodedef == tiledimage_color4_id;
    const bool tiled_vector2 = node.nodedef == tiledimage_vector2_id;
    const bool tiled_vector3 = node.nodedef == tiledimage_vector3_id;
    const bool tiled_vector4 = node.nodedef == tiledimage_vector4_id;
    /* Checked reads of the tiled literal-control keys the admission
     * expression below consumes after proving them present. */
    const string *filtertype = ctx.find(node.string_inputs, "filtertype");
    const float2 *uvtiling = ctx.find(node.vector2_inputs, "uvtiling");
    const float2 *uvoffset = ctx.find(node.vector2_inputs, "uvoffset");
    const float2 *image_size = ctx.find(node.vector2_inputs, "realworldimagesize");
    const float2 *tile_size = ctx.find(node.vector2_inputs, "realworldtilesize");
    if (file == node.asset_inputs.end() || file->second.empty() ||
        path_is_relative(file->second) || !path_is_file(file->second) ||
        path_file_size(file->second) == 0 || texcoord == node.links.end() ||
        !ctx.valid_link(texcoord->second, Type::Vector2) ||
        output == node.outputs.end() || output->second != output_type ||
        ((node.nodedef == image_vector4_id || tiled_vector4) &&
         default_value != node.vector4_inputs.end() &&
         !color4_has_finite_components(default_value->second)) ||
        (tiled_color4 && default_color4 != node.float4_inputs.end() &&
         !color4_has_finite_components(default_color4->second)) ||
        ((tiled && (filtertype == nullptr ||
                    (*filtertype != "closest" && *filtertype != "linear" &&
                     *filtertype != "cubic") ||
                    uvtiling == nullptr || uvoffset == nullptr || image_size == nullptr ||
                    tile_size == nullptr || !ctx.finite(*uvtiling) || !ctx.finite(*uvoffset) ||
                    !ctx.finite(*image_size) || !ctx.finite(*tile_size) ||
                    image_size->x == 0.0f || image_size->y == 0.0f)) ||
         node.asset_inputs.size() != 1 || node.links.size() != 1 || node.outputs.size() != 1 ||
         node.inputs.size() != size_t(tiled && node.nodedef == tiledimage_float_id &&
                                      node.inputs.contains("default")) ||
         !node.int_inputs.empty() ||
         node.color3_inputs.size() !=
             size_t(tiled_color3 && node.color3_inputs.contains("default")) ||
         node.float4_inputs.size() !=
             size_t(tiled_color4 && node.float4_inputs.contains("default")) ||
         node.vector2_inputs.size() !=
             (tiled ? 4 + size_t(tiled_vector2 && node.vector2_inputs.contains("default")) : 0) ||
         node.vector3_inputs.size() !=
             size_t(tiled_vector3 && node.vector3_inputs.contains("default")) ||
         ((node.nodedef == image_vector4_id || tiled_vector4) ? node.vector4_inputs.size() > 1 :
                                                                !node.vector4_inputs.empty()) ||
         ((node.nodedef == image_float_id || node.nodedef == image_vector2_id ||
           node.nodedef == image_vector4_id) ?
              !image_vector_controls_valid(node, ctx) :
              node.string_inputs.size() != size_t(tiled))))
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == image_vector3_id) {
    const auto file = node.asset_inputs.find("file");
    const auto texcoord = node.links.find("texcoord");
    const auto output = node.outputs.find("out");
    if (file == node.asset_inputs.end() || file->second.empty() ||
        path_is_relative(file->second) || !path_is_file(file->second) ||
        path_file_size(file->second) == 0 || texcoord == node.links.end() ||
        !ctx.valid_link(texcoord->second, Type::Vector2) ||
        output == node.outputs.end() || output->second != Type::Vector3 ||
        node.asset_inputs.size() != 1 || node.links.size() != 1 || node.outputs.size() != 1 ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !image_vector_controls_valid(node, ctx))
    {
      return false;
    }
    return true;
  }

  /* Every registered id is handled above. */
  return false;
}

/* Replaces this family's lower_nodes() creation-pass branches: the tiledimage
 * uv-transform network from the hoisted chain segment, then the per-type
 * image branches in their chain order. Each arm reproduces the pass's shared
 * name-and-register tail (no family branch sets preserve_lowered_name). */
bool lower_create_textures(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;

  if (Type tiled_type; tiledimage_type(node.nodedef, &tiled_type)) {
    const string *file = ctx.require(node.asset_inputs, "file", node, "input");
    const string *filtertype = ctx.require(node.string_inputs, "filtertype", node, "input");
    if (file == nullptr || filtertype == nullptr) {
      return false;
    }
    VectorMathNode *tile = graph->create_node<VectorMathNode>();
    tile->name = node.name + ".tile";
    tile->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
    if (const float2 *uvtiling = ctx.find(node.vector2_inputs, "uvtiling")) {
      tile->set_vector2(make_float3(*uvtiling, 0.0f));
    }
    VectorMathNode *offset = graph->create_node<VectorMathNode>();
    offset->name = node.name + ".offset";
    offset->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    if (const float2 *uvoffset = ctx.find(node.vector2_inputs, "uvoffset")) {
      offset->set_vector2(make_float3(*uvoffset, 0.0f));
    }
    VectorMathNode *image_size = graph->create_node<VectorMathNode>();
    image_size->name = node.name + ".image_size";
    image_size->set_math_type(NODE_VECTOR_MATH_DIVIDE);
    if (const float2 *size = ctx.find(node.vector2_inputs, "realworldimagesize")) {
      image_size->set_vector2(make_float3(*size, 1.0f));
    }
    VectorMathNode *tile_size = graph->create_node<VectorMathNode>();
    tile_size->name = node.name + ".tile_size";
    tile_size->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
    if (const float2 *size = ctx.find(node.vector2_inputs, "realworldtilesize")) {
      tile_size->set_vector2(make_float3(*size, 1.0f));
    }
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();
    image->set_filename(ustring(*file));
    image->set_interpolation(ctx.image_interpolation(*filtertype));
    if (tiled_type == Type::Vector2 || tiled_type == Type::Vector3 ||
        tiled_type == Type::Vector4)
    {
      image->set_colorspace(u_colorspace_data);
    }
    else if (tiled_type == Type::Float) {
      image->set_colorspace(ctx.non_color_colorspace(node, "colorspace"));
    }
    lowered_nodes.emplace(tile->name, tile);
    lowered_nodes.emplace(offset->name, offset);
    lowered_nodes.emplace(image_size->name, image_size);
    lowered_nodes.emplace(tile_size->name, tile_size);
    if (tiled_type == Type::Float) {
      image->name = node.name + ".image";
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(image->name, image);
      lowered = separate;
    }
    else if (tiled_type == Type::Vector2) {
      image->name = node.name + ".image";
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + ".separate";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
      lowered_nodes.emplace(image->name, image);
      lowered_nodes.emplace(separate->name, separate);
      lowered = combine;
    }
    else {
      if (tiledimage_is_four_component(node.nodedef) && tiled_type == Type::Vector4) {
        MathNode *w = graph->create_node<MathNode>();
        w->name = node.name + tiledimage_component_suffix(tiled_type);
        w->set_math_type(NODE_MATH_ADD);
        w->set_value2(0.0f);
        lowered_nodes.emplace(w->name, w);
      }
      lowered = image;
    }
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  if (node.nodedef == image_color3_id) {
    /* The chain shared this branch head with latlongimage (which stays in
     * graph.cpp): both create the ImageTextureNode and set the filename; only
     * the image_color3 control arm moves. */
    const string *file = ctx.require(node.asset_inputs, "file", node, "input");
    if (file == nullptr) {
      return false;
    }
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();
    image->set_filename(ustring(*file));
    image->set_interpolation(
        ctx.image_interpolation(image_color3_string_control(node, "filtertype", "linear")));
    image->set_extension(
        image_address_mode(image_color3_string_control(node, "addressmode", "periodic")));
    image->set_colorspace(
        ctx.image_colorspace(image_color3_string_control(node, "colorspace", "")));
    lowered = image;
  }
  else if (node.nodedef == image_color4_id) {
    const string *file = ctx.require(node.asset_inputs, "file", node, "input");
    if (file == nullptr) {
      return false;
    }
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();
    image->set_filename(ustring(*file));
    image->set_interpolation(
        ctx.image_interpolation(image_color3_string_control(node, "filtertype", "linear")));
    image->set_extension(
        image_address_mode(image_color3_string_control(node, "addressmode", "periodic")));
    if (const auto texcoord = node.vector2_inputs.find("texcoord");
        texcoord != node.vector2_inputs.end())
    {
      /* ImageTextureNode's Vector socket carries LINK_TEXTURE_UV, so
       * ShaderGraph::default_inputs() wires the mesh UV into any UNLINKED
       * Vector and a set_vector() literal is silently discarded. Feed the
       * literal st/texcoord through a constant CombineXYZ instead so it is
       * sampled as a constant texture coordinate (constant folding later
       * collapses it back into the socket value). */
      CombineXYZNode *constant_uv = graph->create_node<CombineXYZNode>();
      constant_uv->name = node.name + ".texcoord";
      constant_uv->set_x(texcoord->second.x);
      constant_uv->set_y(texcoord->second.y);
      constant_uv->set_z(0.0f);
      image->set_vector(make_float3(texcoord->second, 0.0f));
      graph->connect(constant_uv->output("Vector"), image->input("Vector"));
      lowered_nodes.emplace(constant_uv->name, constant_uv);
    }
    lowered = image;
  }
  else if (node.nodedef == image_float_id) {
    /* Raw data sampled with the authored filter/address controls, as
     * image_vector2/4 (measured: a closest-filtered literal-texcoord texel
     * read linearly interpolated, region 0 -> 0 instead of 1). */
    const string *file = ctx.require(node.asset_inputs, "file", node, "input");
    if (file == nullptr) {
      return false;
    }
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();
    image->name = node.name + ".image";
    image->set_filename(ustring(*file));
    image->set_colorspace(u_colorspace_data);
    image->set_interpolation(
        ctx.image_interpolation(image_color3_string_control(node, "filtertype", "linear")));
    image->set_extension(
        image_address_mode(image_color3_string_control(node, "addressmode", "periodic")));
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(image->name, image);
    lowered = separate;
  }
  else if (node.nodedef == image_vector2_id) {
    const string *file = ctx.require(node.asset_inputs, "file", node, "input");
    if (file == nullptr) {
      return false;
    }
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();
    image->name = node.name + ".image";
    image->set_filename(ustring(*file));
    image->set_colorspace(u_colorspace_data);
    image->set_interpolation(
        ctx.image_interpolation(image_color3_string_control(node, "filtertype", "linear")));
    image->set_extension(
        image_address_mode(image_color3_string_control(node, "addressmode", "periodic")));
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(image->name, image);
    lowered_nodes.emplace(separate->name, separate);
    lowered = combine;
  }
  else if (node.nodedef == image_vector4_id) {
    const string *file = ctx.require(node.asset_inputs, "file", node, "input");
    if (file == nullptr) {
      return false;
    }
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();
    image->name = node.name;
    image->set_filename(ustring(*file));
    image->set_colorspace(u_colorspace_data);
    image->set_interpolation(
        ctx.image_interpolation(image_color3_string_control(node, "filtertype", "linear")));
    image->set_extension(
        image_address_mode(image_color3_string_control(node, "addressmode", "periodic")));
    MathNode *w = graph->create_node<MathNode>();
    w->name = node.name + ".W";
    w->set_math_type(NODE_MATH_ADD);
    w->set_value2(0.0f);
    lowered_nodes.emplace(w->name, w);
    lowered = image;
  }
  else if (node.nodedef == image_vector3_id) {
    const string *file = ctx.require(node.asset_inputs, "file", node, "input");
    if (file == nullptr) {
      return false;
    }
    ImageTextureNode *image = graph->create_node<ImageTextureNode>();
    image->set_filename(ustring(*file));
    image->set_colorspace(u_colorspace_data);
    image->set_interpolation(
        ctx.image_interpolation(image_color3_string_control(node, "filtertype", "linear")));
    image->set_extension(
        image_address_mode(image_color3_string_control(node, "addressmode", "periodic")));
    lowered = image;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") has no textures creation handler");
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* Replaces this family's lower_nodes() connection-pass branches: the shared
 * image/tiledimage texcoord branch, then the image_float and image_vector2
 * network wiring. */
bool lower_connect_textures(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (node.nodedef == image_color3_id || node.nodedef == image_color4_id ||
      node.nodedef == image_vector3_id || node.nodedef == image_vector4_id ||
      tiledimage_type(node.nodedef, nullptr))
  {
    ShaderNode *image_node = tiledimage_type(node.nodedef, nullptr) &&
                                     (node.nodedef == tiledimage_float_id ||
                                      node.nodedef == tiledimage_vector2_id) ?
                                 ctx.require_lowered(node.name + ".image", node) :
                                 ctx.require_lowered(node.name, node);
    if (image_node == nullptr) {
      return false;
    }
    if (tiledimage_type(node.nodedef, nullptr)) {
      ShaderNode *tile = ctx.require_lowered(node.name + ".tile", node);
      ShaderNode *offset = ctx.require_lowered(node.name + ".offset", node);
      ShaderNode *image_size = ctx.require_lowered(node.name + ".image_size", node);
      ShaderNode *tile_size = ctx.require_lowered(node.name + ".tile_size", node);
      const Link *texcoord = ctx.require(node.links, "texcoord", node, "input");
      if (tile == nullptr || offset == nullptr || image_size == nullptr ||
          tile_size == nullptr || texcoord == nullptr)
      {
        return false;
      }
      graph->connect(ctx.resolve_output(*texcoord), tile->input("Vector1"));
      graph->connect(tile->output("Vector"), offset->input("Vector1"));
      graph->connect(offset->output("Vector"), image_size->input("Vector1"));
      graph->connect(image_size->output("Vector"), tile_size->input("Vector1"));
      graph->connect(tile_size->output("Vector"), image_node->input("Vector"));
      for (const auto &[name, consumer] : {std::pair{"uvtiling", tile},
                                           std::pair{"uvoffset", offset},
                                           std::pair{"realworldimagesize", image_size},
                                           std::pair{"realworldtilesize", tile_size}})
      {
        if (const auto linked = node.links.find(name); linked != node.links.end()) {
          graph->connect(ctx.resolve_output(linked->second), consumer->input("Vector2"));
        }
      }
    }
    else {
      if (const auto texcoord = node.links.find("texcoord"); texcoord != node.links.end()) {
        graph->connect(ctx.resolve_output(texcoord->second), image_node->input("Vector"));
      }
    }
    if (node.nodedef == image_vector4_id) {
      ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
      if (w == nullptr) {
        return false;
      }
      graph->connect(image_node->output("Alpha"), w->input("Value1"));
    }
    if (node.nodedef == tiledimage_vector4_id) {
      ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
      if (w == nullptr) {
        return false;
      }
      graph->connect(image_node->output("Alpha"), w->input("Value1"));
    }
    if (node.nodedef == tiledimage_float_id) {
      ShaderNode *float_separate = ctx.require_lowered(node.name, node);
      if (float_separate == nullptr) {
        return false;
      }
      graph->connect(image_node->output("Color"), float_separate->input("Color"));
    }
    if (node.nodedef == tiledimage_vector2_id) {
      ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
      ShaderNode *combine = ctx.require_lowered(node.name, node);
      if (separate == nullptr || combine == nullptr) {
        return false;
      }
      graph->connect(image_node->output("Color"), separate->input("Color"));
      graph->connect(separate->output("Red"), combine->input("X"));
      graph->connect(separate->output("Green"), combine->input("Y"));
    }
    return true;
  }

  if (node.nodedef == image_float_id) {
    ShaderNode *image = ctx.require_lowered(node.name + ".image", node);
    ShaderNode *separate = ctx.require_lowered(node.name, node);
    const Link *texcoord = ctx.require(node.links, "texcoord", node, "input");
    if (image == nullptr || separate == nullptr || texcoord == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*texcoord), image->input("Vector"));
    graph->connect(image->output("Color"), separate->input("Color"));
    return true;
  }

  if (node.nodedef == image_vector2_id) {
    ShaderNode *image = ctx.require_lowered(node.name + ".image", node);
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    const Link *texcoord = ctx.require(node.links, "texcoord", node, "input");
    if (image == nullptr || separate == nullptr || combine == nullptr || texcoord == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*texcoord), image->input("Vector"));
    graph->connect(image->output("Color"), separate->input("Color"));
    graph->connect(separate->output("Red"), combine->input("X"));
    graph->connect(separate->output("Green"), combine->input("Y"));
    return true;
  }

  /* Every registered id is handled above. */
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") has no textures connection handler");
}

/* Replaces this family's lowered_output() branches, reproducing per
 * (id, link.type) exactly what the chain returned, INCLUDING the generic
 * section tails its ids relied on: the Float tail "Value", the Color3 tail
 * "Color" (image/tiledimage_color3 had no explicit Color3 branch) and the
 * Vector2 tail "Vector" (image_vector2 likewise). Vector3/Color4/Vector4
 * combinations without an old branch fell through every later type gate to
 * the chain's trailing nullptr and keep doing so. */
ShaderOutput *resolve_textures_output(const Link &link,
                                      const Node &source,
                                      const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  switch (link.type) {
    case Type::Float:
      if (source.nodedef == image_float_id) {
        return lowered->output("Red");
      }
      if (source.nodedef == tiledimage_float_id) {
        return lowered->output("Red");
      }
      return lowered->output("Value");
    case Type::Color3:
      return lowered->output("Color");
    case Type::Vector2:
      if (source.nodedef == tiledimage_vector2_id) {
        return lowered->output("Vector");
      }
      return lowered->output("Vector");
    case Type::Vector3:
      if (source.nodedef == image_vector3_id) {
        return lowered->output("Color");
      }
      if (source.nodedef == tiledimage_vector3_id) {
        return lowered->output("Color");
      }
      return nullptr;
    case Type::Color4:
      if (source.nodedef == image_color4_id || source.nodedef == tiledimage_color4_id) {
        return lowered->output("Color");
      }
      return nullptr;
    case Type::Vector4:
      if (source.nodedef == tiledimage_vector4_id) {
        return lowered->output("Color");
      }
      if (source.nodedef == image_vector4_id) {
        return lowered->output("Color");
      }
      return nullptr;
    default:
      return nullptr;
  }
}

/* Replaces the image_color4/tiledimage_color4 branches of graph.cpp's
 * lowered_color4_alpha_output() chain: both lower to a single
 * ImageTextureNode whose alpha is the "Alpha" output socket ON THE LOWERED
 * NODE ITSELF (graph.cpp's color4_alpha_is_on_lowered_node set, which still
 * names both ids for the staying ND_extract_color4 agreement check). */
ShaderOutput *lowered_textures_color4_alpha(const Link &link,
                                            const Node & /*source*/,
                                            const ResolveContext &ctx)
{
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  return lowered == nullptr ? nullptr : (*lowered)->output("Alpha");
}

/* Replaces the image_vector4/tiledimage_vector4 membership terms of
 * graph.cpp's lowered_vector4_w_output() chain: both emit a ".W" MathNode
 * companion fed by the sampler's "Alpha" in the connection pass. */
ShaderOutput *lowered_textures_vector4_w(const Link &link,
                                         const Node & /*source*/,
                                         const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_textures_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_textures,
                           lower_create_textures,
                           lower_connect_textures,
                           resolve_textures_output};
  /* The eight ids without a four-component sidecar. */
  for (const char *id : {image_float_id,
                         image_color3_id,
                         image_vector2_id,
                         image_vector3_id,
                         tiledimage_float_id,
                         tiledimage_color3_id,
                         tiledimage_vector2_id,
                         tiledimage_vector3_id})
  {
    registry.add(id, handlers);
  }
  /* The color4 samplers own their alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_textures_color4_alpha;
  for (const char *id : {image_color4_id, tiledimage_color4_id}) {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach the previous group's hook. */
  handlers.lowered_color4_alpha = nullptr;
  /* The vector4 samplers own their W sidecar. */
  handlers.lowered_vector4_w = lowered_textures_vector4_w;
  for (const char *id : {image_vector4_id, tiledimage_vector4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
