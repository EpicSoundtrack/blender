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

/* MaterialX stdlib_defs.mtlx texture3d triplanarprojection nodes are not
 * volume/NanoVDB samplers: stdlib_ng.mtlx implements them as three ordinary
 * 2D <image> samples using UVs projected from the input position (YZ, XZ,
 * XY for the default Z up-axis), then blends those samples by normalized
 * abs(normal) weights raised to 1/max(blend, 0.03). Cycles has no native
 * three-file triplanar node (ImageTextureNode::NODE_IMAGE_PROJ_BOX samples one
 * file for all axes and uses Cycles' different box-projection orientation and
 * blend law), so these are lowered by composing the exact stdlib_ng image and
 * arithmetic graph for the honest subset below. */
constexpr const char *triplanarprojection_float_id = "ND_triplanarprojection_float";
constexpr const char *triplanarprojection_color3_id = "ND_triplanarprojection_color3";
constexpr const char *triplanarprojection_color4_id = "ND_triplanarprojection_color4";
constexpr const char *triplanarprojection_vector2_id = "ND_triplanarprojection_vector2";
constexpr const char *triplanarprojection_vector3_id = "ND_triplanarprojection_vector3";
constexpr const char *triplanarprojection_vector4_id = "ND_triplanarprojection_vector4";

bool triplanarprojection_type(const string &nodedef, Type *type)
{
  Type result;
  if (nodedef == triplanarprojection_float_id) {
    result = Type::Float;
  }
  else if (nodedef == triplanarprojection_color3_id) {
    result = Type::Color3;
  }
  else if (nodedef == triplanarprojection_color4_id) {
    result = Type::Color4;
  }
  else if (nodedef == triplanarprojection_vector2_id) {
    result = Type::Vector2;
  }
  else if (nodedef == triplanarprojection_vector3_id) {
    result = Type::Vector3;
  }
  else if (nodedef == triplanarprojection_vector4_id) {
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

bool triplanarprojection_is_four_component(const string &nodedef)
{
  return nodedef == triplanarprojection_color4_id || nodedef == triplanarprojection_vector4_id;
}

const char *triplanarprojection_component_suffix(const Type type)
{
  return type == Type::Color4 ? ".Alpha" : ".W";
}

/* Replaces this family's validate() chain branch in graph.cpp. The guarded
 * raw at("default") reads of the original became the checked ctx.find()
 * pointers below; everything else is the branch body unchanged. */
bool validate_triplanarprojection(const Node &node, const ValidateContext &ctx)
{
  Type triplanar_type;
  if (!triplanarprojection_type(node.nodedef, &triplanar_type)) {
    return false;
  }
  const auto output = node.outputs.find("out");
  const auto position = node.links.find("position");
  const auto normal = node.links.find("normal");
  const auto blend_link = node.links.find("blend");
  const auto blend = node.inputs.find("blend");
  const auto upaxis = node.int_inputs.find("upaxis");
  const auto filtertype = node.string_inputs.find("filtertype");
  const bool is_vector = triplanar_type == Type::Vector2 || triplanar_type == Type::Vector3 ||
                         triplanar_type == Type::Vector4;
  const float *default_float = ctx.find(node.inputs, "default");
  const float3 *default_color3 = ctx.find(node.color3_inputs, "default");
  const float4 *default_color4 = ctx.find(node.float4_inputs, "default");
  const float2 *default_vector2 = ctx.find(node.vector2_inputs, "default");
  const float3 *default_vector3 = ctx.find(node.vector3_inputs, "default");
  const float4 *default_vector4 = ctx.find(node.vector4_inputs, "default");
  const bool valid_default =
      triplanar_type == Type::Float ?
          (default_float == nullptr || std::isfinite(*default_float)) :
      triplanar_type == Type::Color3  ? (default_color3 == nullptr ||
                                        ctx.finite(*default_color3)) :
      triplanar_type == Type::Color4  ? (default_color4 == nullptr ||
                                        ctx.finite(*default_color4)) :
      triplanar_type == Type::Vector2 ? (default_vector2 == nullptr ||
                                         ctx.finite(*default_vector2)) :
      triplanar_type == Type::Vector3 ? (default_vector3 == nullptr ||
                                         ctx.finite(*default_vector3)) :
                                        (default_vector4 == nullptr ||
                                         ctx.finite(*default_vector4));
  /* An empty filename is legal MaterialX: stdlib_ng's per-axis <image>
   * then returns the triplanar `default` for that axis. A non-empty
   * filename must still be a readable absolute file. */
  for (const char *file_input : {"filex", "filey", "filez"}) {
    const auto file = node.asset_inputs.find(file_input);
    if (file == node.asset_inputs.end() ||
        (!file->second.empty() &&
         (path_is_relative(file->second) || !path_is_file(file->second) ||
          path_file_size(file->second) == 0)))
    {
      return false;
    }
  }
  /* `default` may be connected (exclusive with a literal default); it is
   * only consumed by empty-file axes. */
  const auto default_link = node.links.find("default");
  const bool has_literal_default = node.inputs.contains("default") ||
                                   node.color3_inputs.contains("default") ||
                                   node.float4_inputs.contains("default") ||
                                   node.vector2_inputs.contains("default") ||
                                   node.vector3_inputs.contains("default") ||
                                   node.vector4_inputs.contains("default");
  if (default_link != node.links.end() &&
      (has_literal_default || !ctx.valid_link(default_link->second, triplanar_type)))
  {
    return false;
  }
  /* Optional per-axis file colorspace, float only (non_color_image_colorspace). */
  size_t colorspace_count = 0;
  bool colorspaces_valid = true;
  for (const char *key : {"colorspacex", "colorspacey", "colorspacez"}) {
    if (const auto colorspace = node.string_inputs.find(key);
        colorspace != node.string_inputs.end())
    {
      ++colorspace_count;
      colorspaces_valid = colorspaces_valid && triplanar_type == Type::Float &&
                          ctx.valid_non_color_colorspace(colorspace->second);
    }
  }
  const bool ok =
      colorspaces_valid && position != node.links.end() &&
      ctx.valid_link(position->second, Type::Vector3) && normal != node.links.end() &&
      ctx.valid_link(normal->second, Type::Vector3) &&
      ((blend == node.inputs.end()) != (blend_link == node.links.end())) &&
      (blend != node.inputs.end() ? std::isfinite(blend->second) :
                                    ctx.valid_link(blend_link->second, Type::Float)) &&
      upaxis != node.int_inputs.end() && upaxis->second >= 0 && upaxis->second <= 2 &&
      filtertype != node.string_inputs.end() &&
      (filtertype->second == "closest" || filtertype->second == "linear" ||
       filtertype->second == "cubic") &&
      output != node.outputs.end() && output->second == triplanar_type &&
      node.outputs.size() == 1 && valid_default && node.asset_inputs.size() == 3 &&
      node.links.size() == 2 + size_t(blend_link != node.links.end()) +
                               size_t(default_link != node.links.end()) &&
      node.inputs.size() ==
          size_t(blend != node.inputs.end()) +
              size_t(triplanar_type == Type::Float && node.inputs.contains("default")) &&
      node.int_inputs.size() == 1 && node.string_inputs.size() == 1 + colorspace_count &&
      node.color3_inputs.size() <= 1 && node.float4_inputs.size() <= 1 &&
      node.vector2_inputs.size() <= 1 && node.vector3_inputs.size() <= 1 &&
      node.vector4_inputs.size() <= 1 &&
      (!node.color3_inputs.contains("default") || triplanar_type == Type::Color3) &&
      (!node.float4_inputs.contains("default") || triplanar_type == Type::Color4) &&
      (!node.vector2_inputs.contains("default") || triplanar_type == Type::Vector2) &&
      (!node.vector3_inputs.contains("default") || triplanar_type == Type::Vector3) &&
      (!node.vector4_inputs.contains("default") || triplanar_type == Type::Vector4);
  if (!ok || (!is_vector && (!node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
                             !node.vector4_inputs.empty())))
  {
    return false;
  }
  return true;
}

/* Replaces this family's lower_nodes() creation-pass branch in graph.cpp.
 * The raw at() reads of upaxis/filtertype/file* became the checked
 * ctx.require() pointers; triplanarprojection_filter() became
 * ctx.image_interpolation(); the body is otherwise the branch unchanged. */
bool lower_create_triplanarprojection(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  Type triplanar_type;
  if (!triplanarprojection_type(node.nodedef, &triplanar_type)) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") is not a triplanarprojection");
  }
  const int *upaxis = ctx.require(node.int_inputs, "upaxis", node, "input");
  const string *filtertype = ctx.require(node.string_inputs, "filtertype", node, "input");
  if (upaxis == nullptr || filtertype == nullptr) {
    return false;
  }
  ShaderNode *lowered = nullptr;

  SeparateXYZNode *position = graph->create_node<SeparateXYZNode>();
  position->name = node.name + ".position";
  CombineXYZNode *uv_x = graph->create_node<CombineXYZNode>();
  uv_x->name = node.name + ".uv_x";
  uv_x->set_z(0.0f);
  CombineXYZNode *uv_y = graph->create_node<CombineXYZNode>();
  uv_y->name = node.name + ".uv_y";
  uv_y->set_z(0.0f);
  CombineXYZNode *uv_z = graph->create_node<CombineXYZNode>();
  uv_z->name = node.name + ".uv_z";
  uv_z->set_z(0.0f);
  if (*upaxis == 0) {
    /* stdlib_ng N_vecXY_xUp: (-Y, X) for the X up-axis. */
    MathNode *negate_y = graph->create_node<MathNode>();
    negate_y->name = node.name + ".negate_y";
    negate_y->set_math_type(NODE_MATH_MULTIPLY);
    negate_y->set_value2(-1.0f);
    lowered_nodes.emplace(negate_y->name, negate_y);
  }
  /* One ".image_<axis>" sampler per non-empty file. An empty file axis
   * returns `default` (stdlib_ng <image> semantics): a literal default is
   * seeded as a ColorNode (plus a ".alpha" ValueNode for four-component
   * outputs) under the same name; a connected default is wired directly
   * by the connect pass, so nothing is created for it here. */
  const bool default_linked = node.links.contains("default");
  float4 default_value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (const auto v = node.inputs.find("default"); v != node.inputs.end()) {
    default_value = make_float4(v->second, v->second, v->second, 0.0f);
  }
  else if (const auto v = node.color3_inputs.find("default"); v != node.color3_inputs.end()) {
    default_value = make_float4(v->second.x, v->second.y, v->second.z, 0.0f);
  }
  else if (const auto v = node.vector3_inputs.find("default"); v != node.vector3_inputs.end()) {
    default_value = make_float4(v->second.x, v->second.y, v->second.z, 0.0f);
  }
  else if (const auto v = node.vector2_inputs.find("default"); v != node.vector2_inputs.end()) {
    default_value = make_float4(v->second.x, v->second.y, 0.0f, 0.0f);
  }
  else if (const auto v = node.float4_inputs.find("default"); v != node.float4_inputs.end()) {
    default_value = v->second;
  }
  else if (const auto v = node.vector4_inputs.find("default"); v != node.vector4_inputs.end()) {
    default_value = v->second;
  }
  for (const char *axis : {"x", "y", "z"}) {
    const string *file = ctx.require(node.asset_inputs, string("file") + axis, node, "input");
    if (file == nullptr) {
      return false;
    }
    const string image_name = node.name + ".image_" + axis;
    if (!file->empty()) {
      ImageTextureNode *image = graph->create_node<ImageTextureNode>();
      image->name = image_name;
      image->set_filename(ustring(*file));
      image->set_interpolation(ctx.image_interpolation(*filtertype));
      if (triplanar_type == Type::Vector2 || triplanar_type == Type::Vector3 ||
          triplanar_type == Type::Vector4)
      {
        image->set_colorspace(u_colorspace_data);
      }
      else if (triplanar_type == Type::Float) {
        image->set_colorspace(ctx.non_color_colorspace(node, string("colorspace") + axis));
      }
      lowered_nodes.emplace(image->name, image);
    }
    else if (!default_linked) {
      ColorNode *color = graph->create_node<ColorNode>();
      color->name = image_name;
      color->set_value(make_float3(default_value.x, default_value.y, default_value.z));
      lowered_nodes.emplace(color->name, color);
      if (triplanarprojection_is_four_component(node.nodedef)) {
        ValueNode *alpha = graph->create_node<ValueNode>();
        alpha->name = image_name + ".alpha";
        alpha->set_value(default_value.w);
        lowered_nodes.emplace(alpha->name, alpha);
      }
    }
  }

  VectorMathNode *normal_normalize = graph->create_node<VectorMathNode>();
  normal_normalize->name = node.name + ".normal.normalize";
  normal_normalize->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
  VectorMathNode *normal_abs = graph->create_node<VectorMathNode>();
  normal_abs->name = node.name + ".normal.abs";
  normal_abs->set_math_type(NODE_VECTOR_MATH_ABSOLUTE);
  VectorMathNode *normal_dot = graph->create_node<VectorMathNode>();
  normal_dot->name = node.name + ".normal.dot";
  normal_dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  normal_dot->set_vector2(make_float3(1.0f, 1.0f, 1.0f));
  MathNode *normal_dot_inverse = graph->create_node<MathNode>();
  normal_dot_inverse->name = node.name + ".normal.inverse";
  normal_dot_inverse->set_math_type(NODE_MATH_DIVIDE);
  normal_dot_inverse->set_value1(1.0f);
  VectorMathNode *normal_weights = graph->create_node<VectorMathNode>();
  normal_weights->name = node.name + ".weights";
  normal_weights->set_math_type(NODE_VECTOR_MATH_SCALE);
  ClampNode *blend_clamp = graph->create_node<ClampNode>();
  blend_clamp->name = node.name + ".blend.clamp";
  blend_clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  /* stdlib_ng N_clampForPrecision: clamp(blend, low=0.03) with the
   * ND_clamp_float default high=1.0, so blend > 1 behaves as 1. */
  blend_clamp->set_min(0.03f);
  blend_clamp->set_max(1.0f);
  if (const auto blend = node.inputs.find("blend"); blend != node.inputs.end()) {
    blend_clamp->set_value(blend->second);
  }
  MathNode *one_over_blend = graph->create_node<MathNode>();
  one_over_blend->name = node.name + ".blend.inverse";
  one_over_blend->set_math_type(NODE_MATH_DIVIDE);
  one_over_blend->set_value1(1.0f);
  VectorMathNode *blend_power = graph->create_node<VectorMathNode>();
  blend_power->name = node.name + ".blend.power";
  blend_power->set_math_type(NODE_VECTOR_MATH_POWER);
  CombineXYZNode *blend_exponent = graph->create_node<CombineXYZNode>();
  blend_exponent->name = node.name + ".blend.exponent";
  VectorMathNode *blend_dot = graph->create_node<VectorMathNode>();
  blend_dot->name = node.name + ".blend.dot";
  blend_dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  blend_dot->set_vector2(make_float3(1.0f, 1.0f, 1.0f));
  MathNode *blend_dot_inverse = graph->create_node<MathNode>();
  blend_dot_inverse->name = node.name + ".blend.weight_inverse";
  blend_dot_inverse->set_math_type(NODE_MATH_DIVIDE);
  blend_dot_inverse->set_value1(1.0f);
  VectorMathNode *blend_weights = graph->create_node<VectorMathNode>();
  blend_weights->name = node.name + ".blend.weights";
  blend_weights->set_math_type(NODE_VECTOR_MATH_SCALE);
  SeparateXYZNode *separate_weights = graph->create_node<SeparateXYZNode>();
  separate_weights->name = node.name + ".separate_weights";

  lowered_nodes.emplace(position->name, position);
  lowered_nodes.emplace(uv_x->name, uv_x);
  lowered_nodes.emplace(uv_y->name, uv_y);
  lowered_nodes.emplace(uv_z->name, uv_z);
  lowered_nodes.emplace(normal_normalize->name, normal_normalize);
  lowered_nodes.emplace(normal_abs->name, normal_abs);
  lowered_nodes.emplace(normal_dot->name, normal_dot);
  lowered_nodes.emplace(normal_dot_inverse->name, normal_dot_inverse);
  lowered_nodes.emplace(normal_weights->name, normal_weights);
  lowered_nodes.emplace(blend_clamp->name, blend_clamp);
  lowered_nodes.emplace(one_over_blend->name, one_over_blend);
  lowered_nodes.emplace(blend_power->name, blend_power);
  lowered_nodes.emplace(blend_exponent->name, blend_exponent);
  lowered_nodes.emplace(blend_dot->name, blend_dot);
  lowered_nodes.emplace(blend_dot_inverse->name, blend_dot_inverse);
  lowered_nodes.emplace(blend_weights->name, blend_weights);
  lowered_nodes.emplace(separate_weights->name, separate_weights);

  const char *axis_names[] = {"x", "y", "z"};
  if (triplanar_type == Type::Float) {
    for (const char *axis : axis_names) {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + "." + axis + ".separate";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      MathNode *multiply = graph->create_node<MathNode>();
      multiply->name = node.name + "." + axis + ".weighted";
      multiply->set_math_type(NODE_MATH_MULTIPLY);
      lowered_nodes.emplace(separate->name, separate);
      lowered_nodes.emplace(multiply->name, multiply);
    }
    MathNode *sum_xy = graph->create_node<MathNode>();
    sum_xy->name = node.name + ".sum_xy";
    sum_xy->set_math_type(NODE_MATH_ADD);
    lowered_nodes.emplace(sum_xy->name, sum_xy);
    lowered = graph->create_node<MathNode>();
    static_cast<MathNode *>(lowered)->set_math_type(NODE_MATH_ADD);
  }
  else if (triplanar_type == Type::Color3 || triplanar_type == Type::Color4 ||
           triplanar_type == Type::Vector3 || triplanar_type == Type::Vector4)
  {
    for (const char *axis : axis_names) {
      CombineColorNode *weight = graph->create_node<CombineColorNode>();
      weight->name = node.name + "." + axis + ".weight";
      weight->set_color_type(NODE_COMBSEP_COLOR_RGB);
      MixNode *multiply = graph->create_node<MixNode>();
      multiply->name = node.name + "." + axis + ".weighted";
      multiply->set_mix_type(NODE_MIX_MUL);
      multiply->set_fac(1.0f);
      lowered_nodes.emplace(weight->name, weight);
      lowered_nodes.emplace(multiply->name, multiply);
    }
    MixNode *sum_xy = graph->create_node<MixNode>();
    sum_xy->name = node.name + ".sum_xy";
    sum_xy->set_mix_type(NODE_MIX_ADD);
    sum_xy->set_fac(1.0f);
    lowered_nodes.emplace(sum_xy->name, sum_xy);
    lowered = graph->create_node<MixNode>();
    static_cast<MixNode *>(lowered)->set_mix_type(NODE_MIX_ADD);
    static_cast<MixNode *>(lowered)->set_fac(1.0f);
    if (triplanarprojection_is_four_component(node.nodedef)) {
      for (const char *axis : axis_names) {
        MathNode *multiply = graph->create_node<MathNode>();
        multiply->name = node.name + "." + axis +
                         triplanarprojection_component_suffix(triplanar_type) + ".weighted";
        multiply->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(multiply->name, multiply);
      }
      MathNode *sum_xy_w = graph->create_node<MathNode>();
      sum_xy_w->name = node.name + triplanarprojection_component_suffix(triplanar_type) +
                       ".sum_xy";
      sum_xy_w->set_math_type(NODE_MATH_ADD);
      MathNode *sum_w = graph->create_node<MathNode>();
      sum_w->name = node.name + triplanarprojection_component_suffix(triplanar_type);
      sum_w->set_math_type(NODE_MATH_ADD);
      lowered_nodes.emplace(sum_xy_w->name, sum_xy_w);
      lowered_nodes.emplace(sum_w->name, sum_w);
    }
  }
  else {
    for (const char *axis : axis_names) {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + "." + axis + ".separate";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      MathNode *x = graph->create_node<MathNode>();
      x->name = node.name + "." + axis + ".x.weighted";
      x->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *y = graph->create_node<MathNode>();
      y->name = node.name + "." + axis + ".y.weighted";
      y->set_math_type(NODE_MATH_MULTIPLY);
      lowered_nodes.emplace(separate->name, separate);
      lowered_nodes.emplace(x->name, x);
      lowered_nodes.emplace(y->name, y);
    }
    MathNode *sum_x_xy = graph->create_node<MathNode>();
    sum_x_xy->name = node.name + ".x.sum_xy";
    sum_x_xy->set_math_type(NODE_MATH_ADD);
    MathNode *sum_y_xy = graph->create_node<MathNode>();
    sum_y_xy->name = node.name + ".y.sum_xy";
    sum_y_xy->set_math_type(NODE_MATH_ADD);
    MathNode *sum_x = graph->create_node<MathNode>();
    sum_x->name = node.name + ".x.sum";
    sum_x->set_math_type(NODE_MATH_ADD);
    MathNode *sum_y = graph->create_node<MathNode>();
    sum_y->name = node.name + ".y.sum";
    sum_y->set_math_type(NODE_MATH_ADD);
    lowered_nodes.emplace(sum_x_xy->name, sum_x_xy);
    lowered_nodes.emplace(sum_y_xy->name, sum_y_xy);
    lowered_nodes.emplace(sum_x->name, sum_x);
    lowered_nodes.emplace(sum_y->name, sum_y);
    lowered = graph->create_node<CombineXYZNode>();
    static_cast<CombineXYZNode *>(lowered)->set_z(0.0f);
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* Replaces this family's lower_nodes() connection-pass branch in graph.cpp.
 * Every raw lowered_nodes at() lookup of the original became a checked
 * ctx.require_lowered() with an explicit bail-out, the raw link/input
 * at()s became ctx.require(), and the direct lowered_output()/
 * lowered_*_output() calls became the ctx.resolve_*() forwarders; the wiring
 * is otherwise the branch unchanged. */
bool lower_connect_triplanarprojection(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  Type triplanar_type;
  if (!triplanarprojection_type(node.nodedef, &triplanar_type)) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") is not a triplanarprojection");
  }
  ShaderNode *position = ctx.require_lowered(node.name + ".position", node);
  ShaderNode *uv_x = ctx.require_lowered(node.name + ".uv_x", node);
  ShaderNode *uv_y = ctx.require_lowered(node.name + ".uv_y", node);
  ShaderNode *uv_z = ctx.require_lowered(node.name + ".uv_z", node);
  if (!position || !uv_x || !uv_y || !uv_z) {
    return false;
  }
  /* Per-axis sample: the image when its file is non-empty, otherwise
   * the seeded literal default (ColorNode/".alpha") or the linked default.
   * Guarded finds: an empty-file axis has no ImageTextureNode. */
  const auto default_link = node.links.find("default");
  const auto axis_color = [&](const char *axis) -> ShaderOutput * {
    const auto sample = lowered_nodes.find(node.name + ".image_" + axis);
    if (sample != lowered_nodes.end()) {
      return sample->second->output("Color");
    }
    return ctx.resolve_output(default_link->second);
  };
  const auto axis_alpha = [&](const char *axis) -> ShaderOutput * {
    const string name = node.name + ".image_" + axis;
    const string *file = ctx.find(node.asset_inputs, string("file") + axis);
    if (file != nullptr && !file->empty()) {
      ShaderNode *image = ctx.require_lowered(name, node);
      return image ? image->output("Alpha") : nullptr;
    }
    if (const auto alpha = lowered_nodes.find(name + ".alpha"); alpha != lowered_nodes.end()) {
      return alpha->second->output("Value");
    }
    return triplanar_type == Type::Color4 ?
               ctx.resolve_color4_alpha(default_link->second) :
               ctx.resolve_vector4_w(default_link->second);
  };
  ShaderNode *normal_normalize = ctx.require_lowered(node.name + ".normal.normalize", node);
  ShaderNode *normal_abs = ctx.require_lowered(node.name + ".normal.abs", node);
  ShaderNode *normal_dot = ctx.require_lowered(node.name + ".normal.dot", node);
  ShaderNode *normal_dot_inverse = ctx.require_lowered(node.name + ".normal.inverse", node);
  ShaderNode *normal_weights = ctx.require_lowered(node.name + ".weights", node);
  ShaderNode *blend_clamp = ctx.require_lowered(node.name + ".blend.clamp", node);
  ShaderNode *one_over_blend = ctx.require_lowered(node.name + ".blend.inverse", node);
  ShaderNode *blend_power = ctx.require_lowered(node.name + ".blend.power", node);
  ShaderNode *blend_exponent = ctx.require_lowered(node.name + ".blend.exponent", node);
  ShaderNode *blend_dot = ctx.require_lowered(node.name + ".blend.dot", node);
  ShaderNode *blend_dot_inverse = ctx.require_lowered(node.name + ".blend.weight_inverse", node);
  ShaderNode *blend_weights = ctx.require_lowered(node.name + ".blend.weights", node);
  ShaderNode *separate_weights = ctx.require_lowered(node.name + ".separate_weights", node);
  if (!normal_normalize || !normal_abs || !normal_dot || !normal_dot_inverse ||
      !normal_weights || !blend_clamp || !one_over_blend || !blend_power || !blend_exponent ||
      !blend_dot || !blend_dot_inverse || !blend_weights || !separate_weights)
  {
    return false;
  }

  const Link *position_link = ctx.require(node.links, "position", node, "link");
  const Link *normal_link = ctx.require(node.links, "normal", node, "link");
  const int *upaxis_input = ctx.require(node.int_inputs, "upaxis", node, "input");
  if (!position_link || !normal_link || !upaxis_input) {
    return false;
  }
  graph->connect(ctx.resolve_output(*position_link), position->input("Vector"));
  /* stdlib_ng N_upDirSwitch{YZ,XZ,XY} (switch which=upaxis, 0-based):
   *   upaxis 0 (X): x=(Z,Y)  y=(Z,X)  z=(-Y,X)
   *   upaxis 1 (Y): x=(Z,Y)  y=(X,Z)  z=(X,Y)
   *   upaxis 2 (Z): x=(Y,Z)  y=(X,Z)  z=(X,Y) */
  const int upaxis = *upaxis_input;
  graph->connect(position->output(upaxis == 2 ? "Y" : "Z"), uv_x->input("X"));
  graph->connect(position->output(upaxis == 2 ? "Z" : "Y"), uv_x->input("Y"));
  graph->connect(position->output(upaxis == 0 ? "Z" : "X"), uv_y->input("X"));
  graph->connect(position->output(upaxis == 0 ? "X" : "Z"), uv_y->input("Y"));
  if (upaxis == 0) {
    ShaderNode *negate_y = ctx.require_lowered(node.name + ".negate_y", node);
    if (!negate_y) {
      return false;
    }
    graph->connect(position->output("Y"), negate_y->input("Value1"));
    graph->connect(negate_y->output("Value"), uv_z->input("X"));
    graph->connect(position->output("X"), uv_z->input("Y"));
  }
  else {
    graph->connect(position->output("X"), uv_z->input("X"));
    graph->connect(position->output("Y"), uv_z->input("Y"));
  }
  for (const auto &[axis, uv] : {std::pair<const char *, ShaderNode *>{"x", uv_x},
                                 std::pair<const char *, ShaderNode *>{"y", uv_y},
                                 std::pair<const char *, ShaderNode *>{"z", uv_z}})
  {
    const string *file = ctx.require(node.asset_inputs, string("file") + axis, node, "input");
    if (file == nullptr) {
      return false;
    }
    if (!file->empty()) {
      ShaderNode *image = ctx.require_lowered(node.name + ".image_" + axis, node);
      if (!image) {
        return false;
      }
      graph->connect(uv->output("Vector"), image->input("Vector"));
    }
  }

  graph->connect(ctx.resolve_output(*normal_link), normal_normalize->input("Vector1"));
  graph->connect(normal_normalize->output("Vector"), normal_abs->input("Vector1"));
  graph->connect(normal_abs->output("Vector"), normal_dot->input("Vector1"));
  graph->connect(normal_dot->output("Value"), normal_dot_inverse->input("Value2"));
  graph->connect(normal_abs->output("Vector"), normal_weights->input("Vector1"));
  graph->connect(normal_dot_inverse->output("Value"), normal_weights->input("Scale"));
  if (const auto blend = node.links.find("blend"); blend != node.links.end()) {
    graph->connect(ctx.resolve_output(blend->second), blend_clamp->input("Value"));
  }
  graph->connect(blend_clamp->output("Result"), one_over_blend->input("Value2"));
  graph->connect(normal_weights->output("Vector"), blend_power->input("Vector1"));
  graph->connect(one_over_blend->output("Value"), blend_exponent->input("X"));
  graph->connect(one_over_blend->output("Value"), blend_exponent->input("Y"));
  graph->connect(one_over_blend->output("Value"), blend_exponent->input("Z"));
  graph->connect(blend_exponent->output("Vector"), blend_power->input("Vector2"));
  graph->connect(blend_power->output("Vector"), blend_dot->input("Vector1"));
  graph->connect(blend_dot->output("Value"), blend_dot_inverse->input("Value2"));
  graph->connect(blend_power->output("Vector"), blend_weights->input("Vector1"));
  graph->connect(blend_dot_inverse->output("Value"), blend_weights->input("Scale"));
  graph->connect(blend_weights->output("Vector"), separate_weights->input("Vector"));

  const std::pair<const char *, const char *> axes[] = {{"x", "X"}, {"y", "Y"}, {"z", "Z"}};
  if (triplanar_type == Type::Float) {
    for (const auto &[axis, weight_channel] : axes) {
      ShaderNode *separate = ctx.require_lowered(node.name + "." + axis + ".separate", node);
      ShaderNode *weighted = ctx.require_lowered(node.name + "." + axis + ".weighted", node);
      if (!separate || !weighted) {
        return false;
      }
      graph->connect(axis_color(axis), separate->input("Color"));
      graph->connect(separate->output("Red"), weighted->input("Value1"));
      graph->connect(separate_weights->output(weight_channel), weighted->input("Value2"));
    }
    ShaderNode *sum_xy = ctx.require_lowered(node.name + ".sum_xy", node);
    ShaderNode *sum = ctx.require_lowered(node.name, node);
    ShaderNode *x_weighted = ctx.require_lowered(node.name + ".x.weighted", node);
    ShaderNode *y_weighted = ctx.require_lowered(node.name + ".y.weighted", node);
    ShaderNode *z_weighted = ctx.require_lowered(node.name + ".z.weighted", node);
    if (!sum_xy || !sum || !x_weighted || !y_weighted || !z_weighted) {
      return false;
    }
    graph->connect(x_weighted->output("Value"), sum_xy->input("Value1"));
    graph->connect(y_weighted->output("Value"), sum_xy->input("Value2"));
    graph->connect(sum_xy->output("Value"), sum->input("Value1"));
    graph->connect(z_weighted->output("Value"), sum->input("Value2"));
  }
  else if (triplanar_type == Type::Vector2) {
    for (const auto &[axis, weight_channel] : axes) {
      ShaderNode *separate = ctx.require_lowered(node.name + "." + axis + ".separate", node);
      ShaderNode *weighted_x = ctx.require_lowered(node.name + "." + axis + ".x.weighted", node);
      ShaderNode *weighted_y = ctx.require_lowered(node.name + "." + axis + ".y.weighted", node);
      if (!separate || !weighted_x || !weighted_y) {
        return false;
      }
      graph->connect(axis_color(axis), separate->input("Color"));
      graph->connect(separate->output("Red"), weighted_x->input("Value1"));
      graph->connect(separate->output("Green"), weighted_y->input("Value1"));
      graph->connect(separate_weights->output(weight_channel), weighted_x->input("Value2"));
      graph->connect(separate_weights->output(weight_channel), weighted_y->input("Value2"));
    }
    ShaderNode *sum_x_xy = ctx.require_lowered(node.name + ".x.sum_xy", node);
    ShaderNode *sum_y_xy = ctx.require_lowered(node.name + ".y.sum_xy", node);
    ShaderNode *sum_x = ctx.require_lowered(node.name + ".x.sum", node);
    ShaderNode *sum_y = ctx.require_lowered(node.name + ".y.sum", node);
    ShaderNode *sum = ctx.require_lowered(node.name, node);
    ShaderNode *x_x_weighted = ctx.require_lowered(node.name + ".x.x.weighted", node);
    ShaderNode *y_x_weighted = ctx.require_lowered(node.name + ".y.x.weighted", node);
    ShaderNode *x_y_weighted = ctx.require_lowered(node.name + ".x.y.weighted", node);
    ShaderNode *y_y_weighted = ctx.require_lowered(node.name + ".y.y.weighted", node);
    ShaderNode *z_x_weighted = ctx.require_lowered(node.name + ".z.x.weighted", node);
    ShaderNode *z_y_weighted = ctx.require_lowered(node.name + ".z.y.weighted", node);
    if (!sum_x_xy || !sum_y_xy || !sum_x || !sum_y || !sum || !x_x_weighted || !y_x_weighted ||
        !x_y_weighted || !y_y_weighted || !z_x_weighted || !z_y_weighted)
    {
      return false;
    }
    graph->connect(x_x_weighted->output("Value"), sum_x_xy->input("Value1"));
    graph->connect(y_x_weighted->output("Value"), sum_x_xy->input("Value2"));
    graph->connect(x_y_weighted->output("Value"), sum_y_xy->input("Value1"));
    graph->connect(y_y_weighted->output("Value"), sum_y_xy->input("Value2"));
    graph->connect(sum_x_xy->output("Value"), sum_x->input("Value1"));
    graph->connect(sum_y_xy->output("Value"), sum_y->input("Value1"));
    graph->connect(z_x_weighted->output("Value"), sum_x->input("Value2"));
    graph->connect(z_y_weighted->output("Value"), sum_y->input("Value2"));
    graph->connect(sum_x->output("Value"), sum->input("X"));
    graph->connect(sum_y->output("Value"), sum->input("Y"));
  }
  else {
    for (const auto &[axis, weight_channel] : axes) {
      ShaderNode *weight = ctx.require_lowered(node.name + "." + axis + ".weight", node);
      if (!weight) {
        return false;
      }
      graph->connect(separate_weights->output(weight_channel), weight->input("Red"));
      graph->connect(separate_weights->output(weight_channel), weight->input("Green"));
      graph->connect(separate_weights->output(weight_channel), weight->input("Blue"));
      ShaderNode *weighted = ctx.require_lowered(node.name + "." + axis + ".weighted", node);
      if (!weighted) {
        return false;
      }
      graph->connect(axis_color(axis), weighted->input("Color1"));
      graph->connect(weight->output("Color"), weighted->input("Color2"));
      if (triplanarprojection_is_four_component(node.nodedef)) {
        ShaderNode *weighted_w = ctx.require_lowered(
            node.name + "." + axis + triplanarprojection_component_suffix(triplanar_type) +
                ".weighted",
            node);
        if (!weighted_w) {
          return false;
        }
        graph->connect(axis_alpha(axis), weighted_w->input("Value1"));
        graph->connect(separate_weights->output(weight_channel), weighted_w->input("Value2"));
      }
    }
    ShaderNode *sum_xy = ctx.require_lowered(node.name + ".sum_xy", node);
    ShaderNode *sum = ctx.require_lowered(node.name, node);
    ShaderNode *x_weighted = ctx.require_lowered(node.name + ".x.weighted", node);
    ShaderNode *y_weighted = ctx.require_lowered(node.name + ".y.weighted", node);
    ShaderNode *z_weighted = ctx.require_lowered(node.name + ".z.weighted", node);
    if (!sum_xy || !sum || !x_weighted || !y_weighted || !z_weighted) {
      return false;
    }
    graph->connect(x_weighted->output("Color"), sum_xy->input("Color1"));
    graph->connect(y_weighted->output("Color"), sum_xy->input("Color2"));
    graph->connect(sum_xy->output("Color"), sum->input("Color1"));
    graph->connect(z_weighted->output("Color"), sum->input("Color2"));
    if (triplanarprojection_is_four_component(node.nodedef)) {
      const char *suffix = triplanarprojection_component_suffix(triplanar_type);
      ShaderNode *sum_xy_w = ctx.require_lowered(node.name + suffix + ".sum_xy", node);
      ShaderNode *sum_w = ctx.require_lowered(node.name + suffix, node);
      ShaderNode *x_weighted_w = ctx.require_lowered(node.name + ".x" + suffix + ".weighted",
                                                     node);
      ShaderNode *y_weighted_w = ctx.require_lowered(node.name + ".y" + suffix + ".weighted",
                                                     node);
      ShaderNode *z_weighted_w = ctx.require_lowered(node.name + ".z" + suffix + ".weighted",
                                                     node);
      if (!sum_xy_w || !sum_w || !x_weighted_w || !y_weighted_w || !z_weighted_w) {
        return false;
      }
      graph->connect(x_weighted_w->output("Value"), sum_xy_w->input("Value1"));
      graph->connect(y_weighted_w->output("Value"), sum_xy_w->input("Value2"));
      graph->connect(sum_xy_w->output("Value"), sum_w->input("Value1"));
      graph->connect(z_weighted_w->output("Value"), sum_w->input("Value2"));
    }
  }
  return true;
}

/* Replaces this family's lowered_output() branches in graph.cpp: the
 * dedicated Float ("Value"), Vector3/Color4/Vector4 ("Color") branches, plus
 * the Color3 section's generic "Color" tail and the Vector2 section's
 * generic "Vector" tail that resolved the two remaining types. Other link
 * types were unreachable past validate() and keep the chain's trailing
 * nullptr. The family's alpha/W sidecars are the lowered_color4_alpha /
 * lowered_vector4_w hooks below. */
ShaderOutput *resolve_triplanarprojection_output(const Link &link,
                                                 const Node & /*source*/,
                                                 const ResolveContext &ctx)
{
  ShaderNode *const *lowered = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered == nullptr) {
    return nullptr;
  }
  switch (link.type) {
    case Type::Float:
      return (*lowered)->output("Value");
    case Type::Color3:
    case Type::Vector3:
    case Type::Color4:
    case Type::Vector4:
      return (*lowered)->output("Color");
    case Type::Vector2:
      return (*lowered)->output("Vector");
    default:
      return nullptr;
  }
}

/* Replaces this family's lowered_color4_alpha_output() branch in graph.cpp:
 * lower_create registered the alpha blend network's final MathNode under
 * "<name>.Alpha" (triplanarprojection_component_suffix). A missing entry is
 * unreachable past this family's lower_create and fails closed through the
 * sidecar chain's trailing-nullptr convention. */
ShaderOutput *lowered_triplanarprojection_color4_alpha(const Link &link,
                                                       const Node & /*source*/,
                                                       const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

/* Replaces this family's lowered_vector4_w_output() membership term in
 * graph.cpp, the same shape as the alpha hook with the ".W" companion. */
ShaderOutput *lowered_triplanarprojection_vector4_w(const Link &link,
                                                    const Node & /*source*/,
                                                    const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_triplanar_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_triplanarprojection,
                           lower_create_triplanarprojection,
                           lower_connect_triplanarprojection,
                           resolve_triplanarprojection_output};
  for (const char *id : {triplanarprojection_float_id,
                         triplanarprojection_color3_id,
                         triplanarprojection_vector2_id,
                         triplanarprojection_vector3_id})
  {
    registry.add(id, handlers);
  }
  /* The four-component ids also own their alpha/W sidecar resolution. */
  handlers.lowered_color4_alpha = lowered_triplanarprojection_color4_alpha;
  registry.add(triplanarprojection_color4_id, handlers);
  handlers.lowered_color4_alpha = nullptr;
  handlers.lowered_vector4_w = lowered_triplanarprojection_vector4_w;
  registry.add(triplanarprojection_vector4_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
