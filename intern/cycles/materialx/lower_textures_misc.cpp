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

/* MaterialX stdlib_defs.mtlx/stdlib_ng.mtlx ND_latlongimage maps a vector3
 * view direction to equirectangular UVs (atan2/asin plus degree rotation) and
 * samples a color3 image with periodic U / mirror V addressing. The computed V
 * is always in [0, 1], so Cycles' repeat extension preserves the only wrapping
 * that can occur while the native math graph mirrors the reference nodegraph.
 * (See read_textures_misc.cpp for the family's reader.) */
constexpr const char *latlongimage_id = "ND_latlongimage";

/* --- Validation (verbatim from validate()'s chain branch) --- */

bool validate_latlongimage(const Node &node, const ValidateContext &ctx)
{
  const auto file = node.asset_inputs.find("file");
  const auto viewdir = node.links.find("viewdir");
  const bool viewdir_literal = node.vector3_inputs.contains("viewdir");
  const auto rotation = node.inputs.find("rotation");
  /* rotation is a finite literal XOR a float link. */
  const auto rotation_link = node.links.find("rotation");
  const bool rotation_linked = rotation_link != node.links.end();
  const auto default_color = node.color3_inputs.find("default");
  const auto output = node.outputs.find("out");
  if (file == node.asset_inputs.end() || file->second.empty() ||
      path_is_relative(file->second) || !path_is_file(file->second) ||
      path_file_size(file->second) == 0 || (viewdir != node.links.end()) == viewdir_literal ||
      (viewdir != node.links.end() && !ctx.valid_link(viewdir->second, Type::Vector3)) ||
      (rotation == node.inputs.end()) == !rotation_linked ||
      (rotation != node.inputs.end() && !std::isfinite(rotation->second)) ||
      (rotation_linked && !ctx.valid_link(rotation_link->second, Type::Float)) ||
      default_color == node.color3_inputs.end() || !ctx.finite(default_color->second) ||
      output == node.outputs.end() || output->second != Type::Color3 ||
      node.asset_inputs.size() != 1 || node.inputs.size() != size_t(!rotation_linked) ||
      node.color3_inputs.size() != 1 ||
      node.vector3_inputs.size() != size_t(viewdir_literal) ||
      node.links.size() != size_t(viewdir != node.links.end()) + size_t(rotation_linked) ||
      node.outputs.size() != 1 || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      node.string_inputs.size() > 1)
  {
    return false;
  }
  /* Optional authored file colorspace; nothing else. */
  if (const auto colorspace = node.string_inputs.find("colorspace");
      node.string_inputs.size() == 1 &&
      (colorspace == node.string_inputs.end() ||
       (colorspace->second != "raw" && colorspace->second != "srgb_texture" &&
        colorspace->second != "lin_rec709")))
  {
    return false;
  }
  return true;
}

/* --- Creation (verbatim from the creation pass's hoisted segment-2 branch;
 * the raw asset `.at()` read is converted to the checked accessor, and the
 * branch reproduces the chain's shared name/registration tail it used to
 * fall through to). --- */

bool lower_create_latlongimage(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ImageTextureNode *image = graph->create_node<ImageTextureNode>();
  const string *file = ctx.require(node.asset_inputs, "file", node, "input");
  if (file == nullptr) {
    return false;
  }
  image->set_filename(ustring(*file));
  if (node.nodedef == latlongimage_id) {
    SeparateXYZNode *viewdir = graph->create_node<SeparateXYZNode>();
    viewdir->name = node.name + ".viewdir";
    if (const auto literal = node.vector3_inputs.find("viewdir");
        literal != node.vector3_inputs.end())
    {
      viewdir->set_vector(literal->second);
    }
    MathNode *angle_xz = graph->create_node<MathNode>();
    angle_xz->name = node.name + ".angle_xz";
    angle_xz->set_math_type(NODE_MATH_ARCTAN2);
    MathNode *scale_xz = graph->create_node<MathNode>();
    scale_xz->name = node.name + ".scale_xz";
    scale_xz->set_math_type(NODE_MATH_MULTIPLY);
    scale_xz->set_value2(-0.15915494f);
    MathNode *longitude = graph->create_node<MathNode>();
    longitude->name = node.name + ".longitude";
    longitude->set_math_type(NODE_MATH_ADD);
    longitude->set_value2(0.5f);
    MathNode *rotation = graph->create_node<MathNode>();
    rotation->name = node.name + ".rotation";
    rotation->set_math_type(NODE_MATH_MULTIPLY);
    /* The literal seed; a linked rotation is wired in the connect pass. */
    if (const auto literal = node.inputs.find("rotation"); literal != node.inputs.end()) {
      rotation->set_value1(literal->second);
    }
    rotation->set_value2(0.00277778f);
    MathNode *offset_longitude = graph->create_node<MathNode>();
    offset_longitude->name = node.name + ".offset_longitude";
    offset_longitude->set_math_type(NODE_MATH_ADD);
    MathNode *angle_y = graph->create_node<MathNode>();
    angle_y->name = node.name + ".angle_y";
    angle_y->set_math_type(NODE_MATH_ARCSINE);
    MathNode *scale_y = graph->create_node<MathNode>();
    scale_y->name = node.name + ".scale_y";
    scale_y->set_math_type(NODE_MATH_MULTIPLY);
    scale_y->set_value2(0.31830989f);
    MathNode *latitude = graph->create_node<MathNode>();
    latitude->name = node.name + ".latitude";
    latitude->set_math_type(NODE_MATH_ADD);
    latitude->set_value2(0.5f);
    CombineXYZNode *map_uvs = graph->create_node<CombineXYZNode>();
    map_uvs->name = node.name + ".map_uvs";
    map_uvs->set_z(0.0f);
    image->set_extension(EXTENSION_REPEAT);
    /* MaterialX applies no color transform to a filename input without a
     * colorspace (NG_latlongimage's envImage authors none). Cycles' default
     * "auto" treats 8-bit files as sRGB and decodes AFTER bilinear filtering,
     * so a texel-corner sample of 0/1 texels read srgb_to_linear(0.5) instead
     * of 0.5 (measured on the texel-corner fixtures). Unauthored is therefore
     * data/raw. */
    const auto colorspace = node.string_inputs.find("colorspace");
    image->set_colorspace(colorspace == node.string_inputs.end() ?
                              u_colorspace_data :
                              ctx.image_colorspace(colorspace->second));
    for (ShaderNode *created : {static_cast<ShaderNode *>(viewdir),
                                static_cast<ShaderNode *>(angle_xz),
                                static_cast<ShaderNode *>(scale_xz),
                                static_cast<ShaderNode *>(longitude),
                                static_cast<ShaderNode *>(rotation),
                                static_cast<ShaderNode *>(offset_longitude),
                                static_cast<ShaderNode *>(angle_y),
                                static_cast<ShaderNode *>(scale_y),
                                static_cast<ShaderNode *>(latitude),
                                static_cast<ShaderNode *>(map_uvs)})
    {
      ctx.lowered_nodes.emplace(created->name, created);
    }
  }
  ShaderNode *lowered = image;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection (verbatim from the connection pass; the raw
 * `lowered_nodes.at()` reads are converted to the checked accessor). --- */

bool lower_connect_latlongimage(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *viewdir = ctx.require_lowered(node.name + ".viewdir", node);
  ShaderNode *angle_xz = ctx.require_lowered(node.name + ".angle_xz", node);
  ShaderNode *scale_xz = ctx.require_lowered(node.name + ".scale_xz", node);
  ShaderNode *longitude = ctx.require_lowered(node.name + ".longitude", node);
  ShaderNode *rotation = ctx.require_lowered(node.name + ".rotation", node);
  ShaderNode *offset_longitude = ctx.require_lowered(node.name + ".offset_longitude", node);
  ShaderNode *angle_y = ctx.require_lowered(node.name + ".angle_y", node);
  ShaderNode *scale_y = ctx.require_lowered(node.name + ".scale_y", node);
  ShaderNode *latitude = ctx.require_lowered(node.name + ".latitude", node);
  ShaderNode *map_uvs = ctx.require_lowered(node.name + ".map_uvs", node);
  ShaderNode *image = ctx.require_lowered(node.name, node);
  if (viewdir == nullptr || angle_xz == nullptr || scale_xz == nullptr || longitude == nullptr ||
      rotation == nullptr || offset_longitude == nullptr || angle_y == nullptr ||
      scale_y == nullptr || latitude == nullptr || map_uvs == nullptr || image == nullptr)
  {
    return false;
  }
  if (const auto link = node.links.find("viewdir"); link != node.links.end()) {
    graph->connect(ctx.resolve_output(link->second), viewdir->input("Vector"));
  }
  if (const auto link = node.links.find("rotation"); link != node.links.end()) {
    graph->connect(ctx.resolve_output(link->second), rotation->input("Value1"));
  }
  graph->connect(viewdir->output("X"), angle_xz->input("Value1"));
  graph->connect(viewdir->output("Z"), angle_xz->input("Value2"));
  graph->connect(angle_xz->output("Value"), scale_xz->input("Value1"));
  graph->connect(scale_xz->output("Value"), longitude->input("Value1"));
  graph->connect(rotation->output("Value"), offset_longitude->input("Value1"));
  graph->connect(longitude->output("Value"), offset_longitude->input("Value2"));
  graph->connect(viewdir->output("Y"), angle_y->input("Value1"));
  graph->connect(angle_y->output("Value"), scale_y->input("Value1"));
  graph->connect(scale_y->output("Value"), latitude->input("Value1"));
  graph->connect(offset_longitude->output("Value"), map_uvs->input("X"));
  graph->connect(latitude->output("Value"), map_uvs->input("Y"));
  graph->connect(map_uvs->output("Vector"), image->input("Vector"));
  return true;
}

/* --- Output resolution: latlongimage resolved through lowered_output()'s
 * generic Color3 section tail ("Color" on the lowered ImageTextureNode).
 * Off-type links fail closed: validate_link() admits a link only when its
 * type equals the producer's declared 'out' type (Color3 here), so no other
 * link type survives validate(). --- */

ShaderOutput *resolve_latlongimage_output(const Link &link,
                                          const Node & /*source*/,
                                          const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  if (link.type == Type::Color3) {
    return (*lowered_entry)->output("Color");
  }
  return nullptr;
}

}  // namespace

void register_textures_misc_nodedefs(NodeDefRegistry &registry)
{
  const NodeDefHandlers handlers{validate_latlongimage,
                                 lower_create_latlongimage,
                                 lower_connect_latlongimage,
                                 resolve_latlongimage_output};
  registry.add(latlongimage_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
