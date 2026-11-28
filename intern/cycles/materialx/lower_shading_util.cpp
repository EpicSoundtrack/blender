/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX shading-utility helpers (see read_shading_util.cpp for the
 * family's readers): the NPR facingratio and gooch_shade graphs, the pbrlib
 * blackbody and artistic_ior parameterizations, the roughness_anisotropy /
 * glossiness_anisotropy / roughness_dual roughness encoders, and the
 * chiang/deon hair parameterization helpers. */
constexpr const char *facingratio_float_id = "ND_facingratio_float";
constexpr const char *gooch_shade_id = "ND_gooch_shade";
constexpr const char *blackbody_id = "ND_blackbody";
constexpr const char *roughness_anisotropy_id = "ND_roughness_anisotropy";
constexpr const char *glossiness_anisotropy_id = "ND_glossiness_anisotropy";
constexpr const char *roughness_dual_id = "ND_roughness_dual";
constexpr const char *chiang_hair_absorption_from_color_id =
    "ND_chiang_hair_absorption_from_color";
constexpr const char *chiang_hair_roughness_id = "ND_chiang_hair_roughness";
constexpr const char *artistic_ior_id = "ND_artistic_ior";
constexpr const char *deon_hair_absorption_from_melanin_id =
    "ND_deon_hair_absorption_from_melanin";

bool is_chiang_hair_roughness_output(const string &output)
{
  return output == "roughness_R" || output == "roughness_TT" || output == "roughness_TRT";
}

float chiang_hair_roughness_scale_for_output(const string &output, const Node &node)
{
  if (output == "roughness_TT") {
    const float *scale = LowerContext::find(node.inputs, "scale_TT");
    return scale != nullptr ? *scale : 0.5f;
  }
  if (output == "roughness_TRT") {
    const float *scale = LowerContext::find(node.inputs, "scale_TRT");
    return scale != nullptr ? *scale : 2.0f;
  }
  return 1.0f;
}

/* --- Validation (verbatim from validate()'s chain branches; raw `.at()`
 * reads converted to checked finds) --- */

bool validate_roughness_anisotropy(const Node &node, const ValidateContext &ctx)
{
  /* See roughness_anisotropy_id's declaration comment above for the real
   * nodedefs/reference implementations this validates against. */
  const char *first_name = node.nodedef == glossiness_anisotropy_id ? "glossiness" :
                                                                      "roughness";
  bool ok = true;
  for (const char *name : {first_name, "anisotropy"}) {
    const float *value = ValidateContext::find(node.inputs, name);
    const Link *link = ValidateContext::find(node.links, name);
    const bool has_value = value != nullptr;
    const bool has_link = link != nullptr;
    if (has_value == has_link || (has_value && !std::isfinite(*value)) ||
        (has_link && !ctx.valid_link(*link, Type::Float)))
    {
      ok = false;
      break;
    }
  }
  const Type *out = ValidateContext::find(node.outputs, "out");
  if (!ok || node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
      node.links.size() + node.inputs.size() != 2 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
    return false;
  return true;
}

bool validate_blackbody(const Node &node, const ValidateContext &ctx)
{
  const float *value = ValidateContext::find(node.inputs, "temperature");
  const Link *link = ValidateContext::find(node.links, "temperature");
  const bool has_value = value != nullptr;
  const bool has_link = link != nullptr;
  const Type *out = ValidateContext::find(node.outputs, "out");
  if (has_value == has_link || (has_value && !std::isfinite(*value)) ||
      (has_link && !ctx.valid_link(*link, Type::Float)) ||
      node.outputs.size() != 1 || out == nullptr || *out != Type::Color3 ||
      node.links.size() + node.inputs.size() != 1 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_roughness_dual(const Node &node, const ValidateContext &ctx)
{
  /* See roughness_dual_id's declaration comment above for the real
   * nodedef/reference implementation this validates against. */
  const float2 *value = ValidateContext::find(node.vector2_inputs, "roughness");
  const Link *link = ValidateContext::find(node.links, "roughness");
  const bool has_value = value != nullptr;
  const bool has_link = link != nullptr;
  if (has_value == has_link ||
      (has_value && (!std::isfinite(value->x) || !std::isfinite(value->y))) ||
      (has_link && !ctx.valid_link(*link, Type::Vector2)))
  {
    return false;
  }
  const Type *out = ValidateContext::find(node.outputs, "out");
  if (node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
      node.links.size() + node.vector2_inputs.size() != 1 || !node.inputs.empty() ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
    return false;
  return true;
}

bool validate_chiang_hair_absorption(const Node &node, const ValidateContext &ctx)
{
  const float3 *color_literal = ValidateContext::find(node.color3_inputs, "color");
  const Link *color_linked = ValidateContext::find(node.links, "color");
  const float *beta_literal = ValidateContext::find(node.inputs, "azimuthal_roughness");
  const Link *beta_linked = ValidateContext::find(node.links, "azimuthal_roughness");
  const bool color_value = color_literal != nullptr;
  const bool color_link = color_linked != nullptr;
  const bool beta_value = beta_literal != nullptr;
  const bool beta_link = beta_linked != nullptr;
  const Type *absorption = ValidateContext::find(node.outputs, "absorption");
  if (color_value == color_link || beta_value == beta_link ||
      (color_value && !ctx.finite(*color_literal)) ||
      (beta_value && !std::isfinite(*beta_literal)) ||
      (color_link && !ctx.valid_link(*color_linked, Type::Color3)) ||
      (beta_link && !ctx.valid_link(*beta_linked, Type::Float)) ||
      node.outputs.size() != 1 || absorption == nullptr || *absorption != Type::Vector3 ||
      node.links.size() + node.color3_inputs.size() + node.inputs.size() != 2 ||
      !node.int_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_artistic_ior(const Node &node, const ValidateContext &ctx)
{
  const float3 *reflectivity_literal = ValidateContext::find(node.color3_inputs, "reflectivity");
  const Link *reflectivity_linked = ValidateContext::find(node.links, "reflectivity");
  const float3 *edge_literal = ValidateContext::find(node.color3_inputs, "edge_color");
  const Link *edge_linked = ValidateContext::find(node.links, "edge_color");
  const bool reflectivity_value = reflectivity_literal != nullptr;
  const bool reflectivity_link = reflectivity_linked != nullptr;
  const bool edge_value = edge_literal != nullptr;
  const bool edge_link = edge_linked != nullptr;
  const Type *ior = ValidateContext::find(node.outputs, "ior");
  const Type *extinction = ValidateContext::find(node.outputs, "extinction");
  if (reflectivity_value == reflectivity_link || edge_value == edge_link ||
      (reflectivity_value && !ctx.finite(*reflectivity_literal)) ||
      (edge_value && !ctx.finite(*edge_literal)) ||
      (reflectivity_link && !ctx.valid_link(*reflectivity_linked, Type::Color3)) ||
      (edge_link && !ctx.valid_link(*edge_linked, Type::Color3)) ||
      node.outputs.size() != 2 || ior == nullptr || extinction == nullptr ||
      *ior != Type::Color3 || *extinction != Type::Color3 ||
      node.links.size() + node.color3_inputs.size() != 2 || !node.inputs.empty() ||
      !node.int_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_deon_hair_absorption(const Node &node, const ValidateContext &ctx)
{
  const auto valid_float = [&](const char *name) {
    const float *value = ValidateContext::find(node.inputs, name);
    const Link *link = ValidateContext::find(node.links, name);
    const bool has_value = value != nullptr;
    const bool has_link = link != nullptr;
    return has_value != has_link &&
           (has_value ? std::isfinite(*value) : ctx.valid_link(*link, Type::Float));
  };
  const auto valid_color = [&](const char *name) {
    const float3 *value = ValidateContext::find(node.color3_inputs, name);
    const Link *link = ValidateContext::find(node.links, name);
    const bool has_value = value != nullptr;
    const bool has_link = link != nullptr;
    return has_value != has_link &&
           (has_value ? ctx.finite(*value) : ctx.valid_link(*link, Type::Color3));
  };
  const Type *absorption = ValidateContext::find(node.outputs, "absorption");
  if (!valid_float("melanin_concentration") || !valid_float("melanin_redness") ||
      !valid_color("eumelanin_color") || !valid_color("pheomelanin_color") ||
      node.outputs.size() != 1 || absorption == nullptr || *absorption != Type::Vector3 ||
      node.links.size() + node.inputs.size() + node.color3_inputs.size() != 4 ||
      !node.int_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_chiang_hair_roughness(const Node &node, const ValidateContext &ctx)
{
  const auto valid_float = [&](const char *name) {
    const float *value = ValidateContext::find(node.inputs, name);
    const Link *link = ValidateContext::find(node.links, name);
    const bool has_value = value != nullptr;
    const bool has_link = link != nullptr;
    return has_value != has_link &&
           (has_value ? std::isfinite(*value) : ctx.valid_link(*link, Type::Float));
  };
  const Type *roughness_r = ValidateContext::find(node.outputs, "roughness_R");
  const Type *roughness_tt = ValidateContext::find(node.outputs, "roughness_TT");
  const Type *roughness_trt = ValidateContext::find(node.outputs, "roughness_TRT");
  if (!valid_float("longitudinal") || !valid_float("azimuthal") || !valid_float("scale_TT") ||
      !valid_float("scale_TRT") || node.outputs.size() != 3 || roughness_r == nullptr ||
      roughness_tt == nullptr || roughness_trt == nullptr || *roughness_r != Type::Vector2 ||
      *roughness_tt != Type::Vector2 || *roughness_trt != Type::Vector2 ||
      node.links.size() + node.inputs.size() != 4 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_facingratio(const Node &node, const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  const auto view = node.links.find("viewdirection");
  const auto normal = node.links.find("normal");
  const auto view_value = node.vector3_inputs.find("viewdirection");
  const auto normal_value = node.vector3_inputs.find("normal");
  const auto faceforward = node.int_inputs.find("faceforward");
  const auto invert = node.int_inputs.find("invert");
  const auto faceforward_link = node.links.find("faceforward");
  const auto invert_link = node.links.find("invert");
  /* faceforward/invert: exact 0/1 literal XOR Boolean link. */
  const auto boolean_ok = [&](const auto literal, const auto link) {
    return (literal == node.int_inputs.end()) != (link == node.links.end()) &&
           (literal == node.int_inputs.end() || literal->second == 0 ||
            literal->second == 1) &&
           (link == node.links.end() || ctx.valid_link(link->second, Type::Boolean));
  };
  if (output == node.outputs.end() || output->second != Type::Float ||
      (view == node.links.end()) == (view_value == node.vector3_inputs.end()) ||
      (normal == node.links.end()) == (normal_value == node.vector3_inputs.end()) ||
      (view != node.links.end() && !ctx.valid_link(view->second, Type::Vector3)) ||
      (normal != node.links.end() && !ctx.valid_link(normal->second, Type::Vector3)) ||
      !boolean_ok(faceforward, faceforward_link) || !boolean_ok(invert, invert_link) ||
      node.vector3_inputs.size() != size_t(view_value != node.vector3_inputs.end()) +
                                        size_t(normal_value != node.vector3_inputs.end()) ||
      node.links.size() != size_t(view != node.links.end()) +
                               size_t(normal != node.links.end()) +
                               size_t(faceforward_link != node.links.end()) +
                               size_t(invert_link != node.links.end()) ||
      node.int_inputs.size() != size_t(faceforward != node.int_inputs.end()) +
                                    size_t(invert != node.int_inputs.end()) ||
      node.outputs.size() != 1 || !node.inputs.empty() || !node.color3_inputs.empty() ||
      !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_gooch_shade(const Node &node, const ValidateContext &ctx)
{
  const auto output = node.outputs.find("out");
  size_t colors = 0, vectors = 0, floats = 0, links = 0;
  for (const char *name :
       {"warm_color", "cool_color", "specular_intensity", "shininess", "light_direction"})
  {
    const string port(name);
    const bool color = port == "warm_color" || port == "cool_color";
    const bool vector = port == "light_direction";
    const Link *linked = ValidateContext::find(node.links, name);
    const float3 *color_literal = color ? ValidateContext::find(node.color3_inputs, name) :
                                          nullptr;
    const float3 *vector_literal = vector ? ValidateContext::find(node.vector3_inputs, name) :
                                            nullptr;
    const float *float_literal = !color && !vector ? ValidateContext::find(node.inputs, name) :
                                                     nullptr;
    const bool literal = color  ? color_literal != nullptr :
                         vector ? vector_literal != nullptr :
                                  float_literal != nullptr;
    if (literal == (linked != nullptr))
      return false;
    if (linked != nullptr) {
      if (!ctx.valid_link(*linked,
                          color  ? Type::Color3 :
                          vector ? Type::Vector3 :
                                   Type::Float))
        return false;
      links++;
    }
    else if (color) {
      if (!ctx.finite(*color_literal))
        return false;
      colors++;
    }
    else if (vector) {
      if (!ctx.finite(*vector_literal))
        return false;
      vectors++;
    }
    else {
      if (!std::isfinite(*float_literal))
        return false;
      floats++;
    }
  }
  if (output == node.outputs.end() || output->second != Type::Color3 ||
      node.outputs.size() != 1 || node.color3_inputs.size() != colors ||
      node.vector3_inputs.size() != vectors || node.inputs.size() != floats ||
      node.links.size() != links || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
    return false;
  return true;
}

/* --- Creation (verbatim from lower_nodes()'s creation pass; raw `.at()`
 * reads converted to checked finds). --- */

bool lower_create_facingratio(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  VectorMathNode *dot = graph->create_node<VectorMathNode>();
  dot->name = node.name + ".dot";
  dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  if (const auto value = node.vector3_inputs.find("viewdirection");
      value != node.vector3_inputs.end())
  {
    dot->set_vector1(value->second);
  }
  if (const auto value = node.vector3_inputs.find("normal");
      value != node.vector3_inputs.end())
  {
    dot->set_vector2(value->second);
  }
  ctx.lowered_nodes.emplace(dot->name, dot);

  ShaderNode *facing = dot;
  /* Exact boolean select for a linked flag b in {0, 1}:
   * a * b + c * (1 - b) (the unselected term is finite and scaled by 0). */
  const auto boolean_select = [&](const string &prefix, const float one_value) {
    MathNode *selected = graph->create_node<MathNode>();
    selected->name = prefix + ".sel_true";
    selected->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *not_b = graph->create_node<MathNode>();
    not_b->name = prefix + ".not_b";
    not_b->set_math_type(NODE_MATH_SUBTRACT);
    not_b->set_value1(one_value);
    MathNode *other = graph->create_node<MathNode>();
    other->name = prefix + ".sel_false";
    other->set_math_type(NODE_MATH_MULTIPLY);
    for (MathNode *created : {selected, not_b, other}) {
      ctx.lowered_nodes.emplace(created->name, created);
    }
    MathNode *sum = graph->create_node<MathNode>();
    sum->set_math_type(NODE_MATH_ADD);
    return sum;
  };
  const int *faceforward_literal = ctx.find(node.int_inputs, "faceforward");
  const int *invert_literal = ctx.find(node.int_inputs, "invert");
  if (node.links.contains("faceforward")) {
    MathNode *absolute = graph->create_node<MathNode>();
    absolute->name = node.name + ".faceforward.abs";
    absolute->set_math_type(NODE_MATH_ABSOLUTE);
    MathNode *scale = graph->create_node<MathNode>();
    scale->name = node.name + ".faceforward.neg";
    scale->set_math_type(NODE_MATH_MULTIPLY);
    scale->set_value2(-1.0f);
    ctx.lowered_nodes.emplace(absolute->name, absolute);
    ctx.lowered_nodes.emplace(scale->name, scale);
    MathNode *sum = boolean_select(node.name + ".faceforward", 1.0f);
    sum->name = node.name + ".faceforward";
    ctx.lowered_nodes.emplace(sum->name, sum);
    facing = sum;
  }
  else if (faceforward_literal != nullptr && *faceforward_literal != 0) {
    MathNode *absolute = graph->create_node<MathNode>();
    absolute->name = node.name + ".faceforward";
    absolute->set_math_type(NODE_MATH_ABSOLUTE);
    ctx.lowered_nodes.emplace(absolute->name, absolute);
    facing = absolute;
  }
  else {
    MathNode *scale = graph->create_node<MathNode>();
    scale->name = node.name + ".faceforward";
    scale->set_math_type(NODE_MATH_MULTIPLY);
    scale->set_value2(-1.0f);
    ctx.lowered_nodes.emplace(scale->name, scale);
    facing = scale;
  }
  if (node.links.contains("invert")) {
    MathNode *invert = graph->create_node<MathNode>();
    invert->name = node.name + ".invert.value";
    invert->set_math_type(NODE_MATH_SUBTRACT);
    invert->set_value1(1.0f);
    ctx.lowered_nodes.emplace(invert->name, invert);
    lowered = boolean_select(node.name + ".invert", 1.0f);
  }
  else if (invert_literal != nullptr && *invert_literal != 0) {
    MathNode *invert = graph->create_node<MathNode>();
    invert->set_math_type(NODE_MATH_SUBTRACT);
    invert->set_value1(1.0f);
    lowered = invert;
  }
  else {
    lowered = facing;
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_gooch_shade(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  GeometryNode *geometry = graph->create_node<GeometryNode>();
  geometry->name = node.name + ".geometry";
  VectorMathNode *unit_normal = graph->create_node<VectorMathNode>();
  unit_normal->name = node.name + ".unit_normal";
  unit_normal->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
  /* NG_gooch_shade reads <viewdirection space="world">, which points FROM
   * the camera TO the shading point. GeometryNode "Incoming" is sd->wi and
   * points the other way, so V = -Incoming, exactly as the
   * ND_viewdirection_vector3 lowering. Without the negation reflect(V, N)
   * mirrors the wrong way and the specular term is lost. */
  VectorMathNode *view = graph->create_node<VectorMathNode>();
  view->name = node.name + ".viewdir";
  view->set_math_type(NODE_VECTOR_MATH_SCALE);
  view->set_scale(-1.0f);
  VectorMathNode *unit_view = graph->create_node<VectorMathNode>();
  unit_view->name = node.name + ".unit_viewdir";
  unit_view->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
  VectorMathNode *unit_light = graph->create_node<VectorMathNode>();
  unit_light->name = node.name + ".unit_lightdir";
  unit_light->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
  if (const auto value = node.vector3_inputs.find("light_direction");
      value != node.vector3_inputs.end())
  {
    unit_light->set_vector1(value->second);
  }
  VectorMathNode *ndotl = graph->create_node<VectorMathNode>();
  ndotl->name = node.name + ".NdotL";
  ndotl->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  MathNode *one_plus_ndotl = graph->create_node<MathNode>();
  one_plus_ndotl->name = node.name + ".one_plus_NdotL";
  one_plus_ndotl->set_math_type(NODE_MATH_ADD);
  one_plus_ndotl->set_value1(1.0f);
  MathNode *cool_intensity = graph->create_node<MathNode>();
  cool_intensity->name = node.name + ".cool_intensity";
  cool_intensity->set_math_type(NODE_MATH_DIVIDE);
  cool_intensity->set_value2(2.0f);
  MixNode *diffuse = graph->create_node<MixNode>();
  diffuse->name = node.name + ".diffuse";
  diffuse->set_mix_type(NODE_MIX_BLEND);
  if (const auto value = node.color3_inputs.find("warm_color");
      value != node.color3_inputs.end())
  {
    diffuse->set_color1(value->second);
  }
  if (const auto value = node.color3_inputs.find("cool_color");
      value != node.color3_inputs.end())
  {
    diffuse->set_color2(value->second);
  }
  VectorMathNode *reflect = graph->create_node<VectorMathNode>();
  reflect->name = node.name + ".view_reflect";
  reflect->set_math_type(NODE_VECTOR_MATH_REFLECT);
  VectorMathNode *invert_light = graph->create_node<VectorMathNode>();
  invert_light->name = node.name + ".invert_lightdir";
  invert_light->set_math_type(NODE_VECTOR_MATH_SCALE);
  invert_light->set_scale(-1.0f);
  VectorMathNode *vdotr = graph->create_node<VectorMathNode>();
  vdotr->name = node.name + ".VdotR";
  vdotr->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  MathNode *vdotr_nonnegative = graph->create_node<MathNode>();
  vdotr_nonnegative->name = node.name + ".VdotR_nonnegative";
  vdotr_nonnegative->set_math_type(NODE_MATH_MAXIMUM);
  vdotr_nonnegative->set_value2(0.0f);
  MathNode *specular_highlight = graph->create_node<MathNode>();
  specular_highlight->name = node.name + ".specular_highlight";
  specular_highlight->set_math_type(NODE_MATH_POWER);
  if (const auto value = node.inputs.find("shininess"); value != node.inputs.end()) {
    specular_highlight->set_value2(value->second);
  }
  MathNode *specular = graph->create_node<MathNode>();
  specular->name = node.name + ".specular";
  specular->set_math_type(NODE_MATH_MULTIPLY);
  if (const auto value = node.inputs.find("specular_intensity"); value != node.inputs.end()) {
    specular->set_value2(value->second);
  }
  CombineColorNode *specular_color = graph->create_node<CombineColorNode>();
  specular_color->name = node.name + ".specular_color";
  specular_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  MixNode *sum = graph->create_node<MixNode>();
  sum->set_mix_type(NODE_MIX_ADD);
  sum->set_fac(1.0f);
  for (ShaderNode *created : {static_cast<ShaderNode *>(geometry),
                              static_cast<ShaderNode *>(unit_normal),
                              static_cast<ShaderNode *>(view),
                              static_cast<ShaderNode *>(unit_view),
                              static_cast<ShaderNode *>(unit_light),
                              static_cast<ShaderNode *>(ndotl),
                              static_cast<ShaderNode *>(one_plus_ndotl),
                              static_cast<ShaderNode *>(cool_intensity),
                              static_cast<ShaderNode *>(diffuse),
                              static_cast<ShaderNode *>(reflect),
                              static_cast<ShaderNode *>(invert_light),
                              static_cast<ShaderNode *>(vdotr),
                              static_cast<ShaderNode *>(vdotr_nonnegative),
                              static_cast<ShaderNode *>(specular_highlight),
                              static_cast<ShaderNode *>(specular),
                              static_cast<ShaderNode *>(specular_color)})
  {
    ctx.lowered_nodes.emplace(created->name, created);
  }
  ShaderNode *lowered = sum;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_chiang_hair_absorption(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  SeparateColorNode *color = graph->create_node<SeparateColorNode>();
  color->name = node.name + ".color";
  color->set_color_type(NODE_COMBSEP_COLOR_RGB);

  const auto create_math = [&](const string &name, const NodeMathType math_type) {
    MathNode *math = graph->create_node<MathNode>();
    math->name = name;
    math->set_math_type(math_type);
    ctx.lowered_nodes.emplace(math->name, math);
    return math;
  };

  MathNode *beta_sq = create_math(node.name + ".beta_sq", NODE_MATH_MULTIPLY);
  create_math(node.name + ".beta_fourth", NODE_MATH_MULTIPLY);
  MathNode *term_linear = create_math(node.name + ".term_linear", NODE_MATH_MULTIPLY);
  term_linear->set_value2(0.215f);
  MathNode *term_quadratic = create_math(node.name + ".term_quadratic", NODE_MATH_MULTIPLY);
  term_quadratic->set_value2(2.532f);
  MathNode *term_cubic = create_math(node.name + ".term_cubic", NODE_MATH_MULTIPLY);
  term_cubic->set_value2(10.73f);
  MathNode *term_cubic_beta = create_math(node.name + ".term_cubic_beta", NODE_MATH_MULTIPLY);
  MathNode *term_fourth = create_math(node.name + ".term_fourth", NODE_MATH_MULTIPLY);
  term_fourth->set_value2(5.574f);
  MathNode *term_fifth = create_math(node.name + ".term_fifth", NODE_MATH_MULTIPLY);
  term_fifth->set_value2(0.245f);
  MathNode *term_fifth_beta = create_math(node.name + ".term_fifth_beta", NODE_MATH_MULTIPLY);
  MathNode *sum_a = create_math(node.name + ".sum_a", NODE_MATH_SUBTRACT);
  sum_a->set_value1(5.969f);
  create_math(node.name + ".sum_b", NODE_MATH_ADD);
  create_math(node.name + ".sum_c", NODE_MATH_SUBTRACT);
  create_math(node.name + ".sum_d", NODE_MATH_ADD);
  MathNode *b_fac = create_math(node.name + ".b_fac", NODE_MATH_ADD);

  if (const auto beta = node.inputs.find("azimuthal_roughness"); beta != node.inputs.end()) {
    beta_sq->set_value1(beta->second);
    beta_sq->set_value2(beta->second);
    term_linear->set_value1(beta->second);
    term_cubic_beta->set_value2(beta->second);
    term_fifth_beta->set_value2(beta->second);
  }

  ctx.lowered_nodes.emplace(color->name, color);
  CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
  for (const char *channel : {"Red", "Green", "Blue"}) {
    const auto component = [channel](const float3 &value) {
      return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
    };
    MathNode *maximum = create_math(node.name + "." + channel + ".maximum", NODE_MATH_MAXIMUM);
    maximum->set_value2(0.001f);
    MathNode *minimum = create_math(node.name + "." + channel + ".minimum", NODE_MATH_MINIMUM);
    minimum->set_value2(1.0f);
    MathNode *log = create_math(node.name + "." + channel + ".log", NODE_MATH_LOGARITHM);
    /* MaterialX log() is natural; Cycles LOGARITHM is log(Value1)/log(Value2)
     * with a 0.5 default base, which scaled every non-white absorption by
     * 1 / ln(0.5)^2 (measured: all non-default tiles failed, only the white
     * default passed). */
    log->set_value2(M_E);
    MathNode *divide = create_math(node.name + "." + channel + ".divide", NODE_MATH_DIVIDE);
    MathNode *square = create_math(node.name + "." + channel + ".square", NODE_MATH_MULTIPLY);
    if (const auto color_input = node.color3_inputs.find("color");
        color_input != node.color3_inputs.end())
    {
      maximum->set_value1(component(color_input->second));
    }
    graph->connect(maximum->output("Value"), minimum->input("Value1"));
    graph->connect(minimum->output("Value"), log->input("Value1"));
    graph->connect(log->output("Value"), divide->input("Value1"));
    graph->connect(b_fac->output("Value"), divide->input("Value2"));
    graph->connect(divide->output("Value"), square->input("Value1"));
    graph->connect(divide->output("Value"), square->input("Value2"));
    graph->connect(square->output("Value"),
                   combine->input(channel[0] == 'R' ? "X" :
                                  channel[0] == 'G' ? "Y" :
                                                      "Z"));
  }
  ShaderNode *lowered = combine;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_artistic_ior(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  SeparateColorNode *reflectivity = graph->create_node<SeparateColorNode>();
  reflectivity->name = node.name + ".reflectivity";
  reflectivity->set_color_type(NODE_COMBSEP_COLOR_RGB);
  SeparateColorNode *edge_color = graph->create_node<SeparateColorNode>();
  edge_color->name = node.name + ".edge_color";
  edge_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  CombineColorNode *ior = graph->create_node<CombineColorNode>();
  ior->name = node.name + ".ior";
  ior->set_color_type(NODE_COMBSEP_COLOR_RGB);
  CombineColorNode *extinction = graph->create_node<CombineColorNode>();
  extinction->name = node.name + ".extinction";
  extinction->set_color_type(NODE_COMBSEP_COLOR_RGB);
  ctx.lowered_nodes.emplace(reflectivity->name, reflectivity);
  ctx.lowered_nodes.emplace(edge_color->name, edge_color);
  ctx.lowered_nodes.emplace(ior->name, ior);
  ctx.lowered_nodes.emplace(extinction->name, extinction);
  const auto create_math = [&](const string &name, const NodeMathType math_type) {
    MathNode *math = graph->create_node<MathNode>();
    math->name = name;
    math->set_math_type(math_type);
    ctx.lowered_nodes.emplace(math->name, math);
    return math;
  };
  const auto component = [](const float3 &value, const char *channel) {
    return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
  };
  const float3 *reflectivity_literal = ctx.find(node.color3_inputs, "reflectivity");
  const float3 *edge_literal = ctx.find(node.color3_inputs, "edge_color");
  for (const char *channel : {"Red", "Green", "Blue"}) {
    const string prefix = node.name + "." + channel;
    ClampNode *r = graph->create_node<ClampNode>();
    r->name = prefix + ".reflectivity_clamp";
    r->set_clamp_type(NODE_CLAMP_MINMAX);
    r->set_min(0.0f);
    r->set_max(0.99f);
    if (reflectivity_literal != nullptr) {
      r->set_value(component(*reflectivity_literal, channel));
    }
    MathNode *r_sqrt = create_math(prefix + ".reflectivity_sqrt", NODE_MATH_SQRT);
    MathNode *one_minus_r = create_math(prefix + ".one_minus_reflectivity",
                                        NODE_MATH_SUBTRACT);
    one_minus_r->set_value1(1.0f);
    MathNode *one_plus_r = create_math(prefix + ".one_plus_reflectivity", NODE_MATH_ADD);
    one_plus_r->set_value1(1.0f);
    MathNode *n_min = create_math(prefix + ".n_min", NODE_MATH_DIVIDE);
    MathNode *one_plus_sqrt = create_math(prefix + ".one_plus_sqrt", NODE_MATH_ADD);
    one_plus_sqrt->set_value1(1.0f);
    MathNode *one_minus_sqrt = create_math(prefix + ".one_minus_sqrt", NODE_MATH_SUBTRACT);
    one_minus_sqrt->set_value1(1.0f);
    MathNode *n_max = create_math(prefix + ".n_max", NODE_MATH_DIVIDE);
    MathNode *ior_delta = create_math(prefix + ".ior_delta", NODE_MATH_SUBTRACT);
    MathNode *ior_product = create_math(prefix + ".ior_product", NODE_MATH_MULTIPLY);
    if (edge_literal != nullptr) {
      ior_product->set_value2(component(*edge_literal, channel));
    }
    MathNode *ior_sum = create_math(prefix + ".ior", NODE_MATH_ADD);
    MathNode *ior_plus_one = create_math(prefix + ".ior_plus_one", NODE_MATH_ADD);
    ior_plus_one->set_value2(1.0f);
    MathNode *ior_plus_one_sq = create_math(prefix + ".ior_plus_one_sq", NODE_MATH_MULTIPLY);
    MathNode *ior_plus_one_sq_r = create_math(prefix + ".ior_plus_one_sq_reflectivity",
                                              NODE_MATH_MULTIPLY);
    MathNode *ior_minus_one = create_math(prefix + ".ior_minus_one", NODE_MATH_SUBTRACT);
    ior_minus_one->set_value2(1.0f);
    MathNode *ior_minus_one_sq = create_math(prefix + ".ior_minus_one_sq", NODE_MATH_MULTIPLY);
    MathNode *k2_numerator = create_math(prefix + ".k2_numerator", NODE_MATH_SUBTRACT);
    MathNode *k2 = create_math(prefix + ".k2", NODE_MATH_DIVIDE);
    MathNode *k2_max = create_math(prefix + ".k2_max", NODE_MATH_MAXIMUM);
    k2_max->set_value2(0.0f);
    MathNode *extinction_sqrt = create_math(prefix + ".extinction", NODE_MATH_SQRT);
    ctx.lowered_nodes.emplace(r->name, r);

    graph->connect(r->output("Result"), r_sqrt->input("Value1"));
    graph->connect(r->output("Result"), one_minus_r->input("Value2"));
    graph->connect(r->output("Result"), one_plus_r->input("Value2"));
    graph->connect(one_minus_r->output("Value"), n_min->input("Value1"));
    graph->connect(one_plus_r->output("Value"), n_min->input("Value2"));
    graph->connect(r_sqrt->output("Value"), one_plus_sqrt->input("Value2"));
    graph->connect(r_sqrt->output("Value"), one_minus_sqrt->input("Value2"));
    graph->connect(one_plus_sqrt->output("Value"), n_max->input("Value1"));
    graph->connect(one_minus_sqrt->output("Value"), n_max->input("Value2"));
    graph->connect(n_min->output("Value"), ior_delta->input("Value1"));
    graph->connect(n_max->output("Value"), ior_delta->input("Value2"));
    graph->connect(ior_delta->output("Value"), ior_product->input("Value1"));
    graph->connect(n_max->output("Value"), ior_sum->input("Value1"));
    graph->connect(ior_product->output("Value"), ior_sum->input("Value2"));
    graph->connect(ior_sum->output("Value"), ior->input(channel));
    graph->connect(ior_sum->output("Value"), ior_plus_one->input("Value1"));
    graph->connect(ior_plus_one->output("Value"), ior_plus_one_sq->input("Value1"));
    graph->connect(ior_plus_one->output("Value"), ior_plus_one_sq->input("Value2"));
    graph->connect(ior_plus_one_sq->output("Value"), ior_plus_one_sq_r->input("Value1"));
    graph->connect(r->output("Result"), ior_plus_one_sq_r->input("Value2"));
    graph->connect(ior_sum->output("Value"), ior_minus_one->input("Value1"));
    graph->connect(ior_minus_one->output("Value"), ior_minus_one_sq->input("Value1"));
    graph->connect(ior_minus_one->output("Value"), ior_minus_one_sq->input("Value2"));
    graph->connect(ior_plus_one_sq_r->output("Value"), k2_numerator->input("Value1"));
    graph->connect(ior_minus_one_sq->output("Value"), k2_numerator->input("Value2"));
    graph->connect(k2_numerator->output("Value"), k2->input("Value1"));
    graph->connect(one_minus_r->output("Value"), k2->input("Value2"));
    graph->connect(k2->output("Value"), k2_max->input("Value1"));
    graph->connect(k2_max->output("Value"), extinction_sqrt->input("Value1"));
    graph->connect(extinction_sqrt->output("Value"), extinction->input(channel));
  }
  /* preserve_lowered_name: the primary registration keeps the ".ior" node's
   * own name (the chain tail behavior for this branch). */
  ctx.lowered_nodes.emplace(node.name, ior);
  return true;
}

bool lower_create_deon_hair_absorption(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const auto create_math = [&](const string &name, const NodeMathType math_type) {
    MathNode *math = graph->create_node<MathNode>();
    math->name = name;
    math->set_math_type(math_type);
    if (math_type == NODE_MATH_LOGARITHM) {
      math->set_value2(M_E);
    }
    ctx.lowered_nodes.emplace(math->name, math);
    return math;
  };
  const float *melanin_concentration = ctx.find(node.inputs, "melanin_concentration");
  const float *melanin_redness = ctx.find(node.inputs, "melanin_redness");
  MathNode *one_minus_melanin = create_math(node.name + ".one_minus_melanin",
                                            NODE_MATH_SUBTRACT);
  one_minus_melanin->set_value1(1.0f);
  if (melanin_concentration != nullptr) {
    one_minus_melanin->set_value2(*melanin_concentration);
  }
  MathNode *melanin_max = create_math(node.name + ".melanin_max", NODE_MATH_MAXIMUM);
  melanin_max->set_value2(0.0001f);
  MathNode *melanin_log = create_math(node.name + ".melanin_log", NODE_MATH_LOGARITHM);
  MathNode *melanin = create_math(node.name + ".melanin", NODE_MATH_MULTIPLY);
  melanin->set_value2(-1.0f);
  MathNode *one_minus_redness = create_math(node.name + ".one_minus_redness",
                                            NODE_MATH_SUBTRACT);
  one_minus_redness->set_value1(1.0f);
  if (melanin_redness != nullptr) {
    one_minus_redness->set_value2(*melanin_redness);
  }
  MathNode *eumelanin = create_math(node.name + ".eumelanin", NODE_MATH_MULTIPLY);
  MathNode *pheomelanin = create_math(node.name + ".pheomelanin", NODE_MATH_MULTIPLY);
  if (melanin_redness != nullptr) {
    pheomelanin->set_value2(*melanin_redness);
  }
  SeparateColorNode *eumelanin_color = graph->create_node<SeparateColorNode>();
  eumelanin_color->name = node.name + ".eumelanin_color";
  eumelanin_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  SeparateColorNode *pheomelanin_color = graph->create_node<SeparateColorNode>();
  pheomelanin_color->name = node.name + ".pheomelanin_color";
  pheomelanin_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
  ctx.lowered_nodes.emplace(eumelanin_color->name, eumelanin_color);
  ctx.lowered_nodes.emplace(pheomelanin_color->name, pheomelanin_color);
  CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
  const auto component = [](const float3 &value, const char *channel) {
    return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
  };
  const float3 *eumelanin_literal = ctx.find(node.color3_inputs, "eumelanin_color");
  const float3 *pheomelanin_literal = ctx.find(node.color3_inputs, "pheomelanin_color");
  for (const char *channel : {"Red", "Green", "Blue"}) {
    const string prefix = node.name + "." + channel;
    MathNode *e_log = create_math(prefix + ".eumelanin_log", NODE_MATH_LOGARITHM);
    MathNode *e_abs = create_math(prefix + ".eumelanin_absorption", NODE_MATH_MULTIPLY);
    e_abs->set_value2(-1.0f);
    MathNode *e_term = create_math(prefix + ".eumelanin_term", NODE_MATH_MULTIPLY);
    MathNode *p_log = create_math(prefix + ".pheomelanin_log", NODE_MATH_LOGARITHM);
    MathNode *p_abs = create_math(prefix + ".pheomelanin_absorption", NODE_MATH_MULTIPLY);
    p_abs->set_value2(-1.0f);
    MathNode *p_term = create_math(prefix + ".pheomelanin_term", NODE_MATH_MULTIPLY);
    MathNode *sum = create_math(prefix + ".sum", NODE_MATH_ADD);
    MathNode *maximum = create_math(prefix + ".maximum", NODE_MATH_MAXIMUM);
    maximum->set_value2(0.0f);
    if (eumelanin_literal != nullptr) {
      e_log->set_value1(component(*eumelanin_literal, channel));
    }
    if (pheomelanin_literal != nullptr) {
      p_log->set_value1(component(*pheomelanin_literal, channel));
    }
    graph->connect(e_log->output("Value"), e_abs->input("Value1"));
    graph->connect(eumelanin->output("Value"), e_term->input("Value1"));
    graph->connect(e_abs->output("Value"), e_term->input("Value2"));
    graph->connect(p_log->output("Value"), p_abs->input("Value1"));
    graph->connect(pheomelanin->output("Value"), p_term->input("Value1"));
    graph->connect(p_abs->output("Value"), p_term->input("Value2"));
    graph->connect(e_term->output("Value"), sum->input("Value1"));
    graph->connect(p_term->output("Value"), sum->input("Value2"));
    graph->connect(sum->output("Value"), maximum->input("Value1"));
    graph->connect(maximum->output("Value"),
                   combine->input(channel[0] == 'R' ? "X" :
                                  channel[0] == 'G' ? "Y" :
                                                      "Z"));
  }
  graph->connect(one_minus_melanin->output("Value"), melanin_max->input("Value1"));
  graph->connect(melanin_max->output("Value"), melanin_log->input("Value1"));
  graph->connect(melanin_log->output("Value"), melanin->input("Value1"));
  graph->connect(melanin->output("Value"), eumelanin->input("Value1"));
  graph->connect(one_minus_redness->output("Value"), eumelanin->input("Value2"));
  graph->connect(melanin->output("Value"), pheomelanin->input("Value1"));
  ShaderNode *lowered = combine;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_chiang_hair_roughness(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const auto create_math = [&](const string &name, const NodeMathType math_type) {
    MathNode *math = graph->create_node<MathNode>();
    math->name = name;
    math->set_math_type(math_type);
    ctx.lowered_nodes.emplace(math->name, math);
    return math;
  };

  ClampNode *longitudinal = graph->create_node<ClampNode>();
  longitudinal->name = node.name + ".longitudinal";
  longitudinal->set_clamp_type(NODE_CLAMP_MINMAX);
  longitudinal->set_min(0.001f);
  longitudinal->set_max(1.0f);
  if (const auto value = node.inputs.find("longitudinal"); value != node.inputs.end()) {
    longitudinal->set_value(value->second);
  }
  ClampNode *azimuthal = graph->create_node<ClampNode>();
  azimuthal->name = node.name + ".azimuthal";
  azimuthal->set_clamp_type(NODE_CLAMP_MINMAX);
  azimuthal->set_min(0.001f);
  azimuthal->set_max(1.0f);
  if (const auto value = node.inputs.find("azimuthal"); value != node.inputs.end()) {
    azimuthal->set_value(value->second);
  }
  ctx.lowered_nodes.emplace(longitudinal->name, longitudinal);
  ctx.lowered_nodes.emplace(azimuthal->name, azimuthal);

  create_math(node.name + ".lr_sq", NODE_MATH_MULTIPLY);
  MathNode *lr_pow = create_math(node.name + ".lr_pow20", NODE_MATH_POWER);
  lr_pow->set_value2(20.0f);
  MathNode *lr_linear = create_math(node.name + ".lr_linear", NODE_MATH_MULTIPLY);
  lr_linear->set_value2(0.726f);
  MathNode *lr_quadratic = create_math(node.name + ".lr_quadratic", NODE_MATH_MULTIPLY);
  lr_quadratic->set_value2(0.812f);
  MathNode *lr_high = create_math(node.name + ".lr_high", NODE_MATH_MULTIPLY);
  lr_high->set_value2(3.7f);
  create_math(node.name + ".lr_sum_a", NODE_MATH_ADD);
  create_math(node.name + ".lr_sum_b", NODE_MATH_ADD);
  create_math(node.name + ".v", NODE_MATH_MULTIPLY);

  create_math(node.name + ".ar_sq", NODE_MATH_MULTIPLY);
  MathNode *ar_pow = create_math(node.name + ".ar_pow22", NODE_MATH_POWER);
  ar_pow->set_value2(22.0f);
  MathNode *ar_linear = create_math(node.name + ".ar_linear", NODE_MATH_MULTIPLY);
  ar_linear->set_value2(0.265f);
  MathNode *ar_quadratic = create_math(node.name + ".ar_quadratic", NODE_MATH_MULTIPLY);
  ar_quadratic->set_value2(1.194f);
  MathNode *ar_high = create_math(node.name + ".ar_high", NODE_MATH_MULTIPLY);
  ar_high->set_value2(5.372f);
  create_math(node.name + ".ar_sum_a", NODE_MATH_ADD);
  create_math(node.name + ".s", NODE_MATH_ADD);

  for (const char *output : {"roughness_R", "roughness_TT", "roughness_TRT"}) {
    const float scale = chiang_hair_roughness_scale_for_output(output, node);
    MathNode *scale_sq = create_math(node.name + "." + output + ".scale_sq",
                                     NODE_MATH_MULTIPLY);
    scale_sq->set_value1(scale);
    scale_sq->set_value2(scale);
    create_math(node.name + "." + output + ".x", NODE_MATH_MULTIPLY);
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->name = node.name + "." + output;
    combine->set_z(0.0f);
    ctx.lowered_nodes.emplace(combine->name, combine);
  }
  /* preserve_lowered_name: the primary registration keeps the ".roughness_R"
   * node's own name (the chain tail behavior for this branch). */
  ShaderNode *lowered = ctx.require_lowered(node.name + ".roughness_R", node);
  if (lowered == nullptr) {
    return false;
  }
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_roughness_anisotropy(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  /* See roughness_anisotropy_id's declaration comment above for the real
   * formula (mx_roughness_anisotropy.osl) this builds, and why the
   * "if (anisotropy > 0.0)" branch collapses into one unconditional
   * expression via clamp(anisotropy, 0.0, 0.98). glossiness_anisotropy
   * (pbrlib_ng.mtlx IMP_glossiness_anisotropy) prepends invert(glossiness)
   * = 1.0 - glossiness feeding the identical roughness_anisotropy chain. */
  const bool is_glossiness = node.nodedef == glossiness_anisotropy_id;
  const char *first_name = is_glossiness ? "glossiness" : "roughness";
  if (is_glossiness) {
    MathNode *invert = graph->create_node<MathNode>();
    invert->name = node.name + ".invert1";
    invert->set_math_type(NODE_MATH_SUBTRACT);
    invert->set_value1(1.0f);
    if (const auto v = node.inputs.find(first_name); v != node.inputs.end())
      invert->set_value2(v->second);
    ctx.lowered_nodes.emplace(invert->name, invert);
  }
  MathNode *roughness_sqr_mul = graph->create_node<MathNode>();
  roughness_sqr_mul->name = node.name + ".roughness_sqr.multiply";
  roughness_sqr_mul->set_math_type(NODE_MATH_MULTIPLY);
  if (!is_glossiness) {
    if (const auto v = node.inputs.find(first_name); v != node.inputs.end()) {
      roughness_sqr_mul->set_value1(v->second);
      roughness_sqr_mul->set_value2(v->second);
    }
  }
  ctx.lowered_nodes.emplace(roughness_sqr_mul->name, roughness_sqr_mul);

  ClampNode *roughness_sqr = graph->create_node<ClampNode>();
  roughness_sqr->name = node.name + ".roughness_sqr";
  roughness_sqr->set_clamp_type(NODE_CLAMP_MINMAX);
  roughness_sqr->set_min(1e-8f); /* MaterialX shadergen's M_FLOAT_EPS. */
  roughness_sqr->set_max(1.0f);
  ctx.lowered_nodes.emplace(roughness_sqr->name, roughness_sqr);

  ClampNode *anisotropy_clamped = graph->create_node<ClampNode>();
  anisotropy_clamped->name = node.name + ".anisotropy_clamped";
  anisotropy_clamped->set_clamp_type(NODE_CLAMP_MINMAX);
  anisotropy_clamped->set_min(0.0f);
  anisotropy_clamped->set_max(0.98f);
  if (const auto v = node.inputs.find("anisotropy"); v != node.inputs.end()) {
    anisotropy_clamped->set_value(v->second);
  }
  ctx.lowered_nodes.emplace(anisotropy_clamped->name, anisotropy_clamped);

  MathNode *one_minus_anisotropy = graph->create_node<MathNode>();
  one_minus_anisotropy->name = node.name + ".one_minus_anisotropy";
  one_minus_anisotropy->set_math_type(NODE_MATH_SUBTRACT);
  one_minus_anisotropy->set_value1(1.0f);
  ctx.lowered_nodes.emplace(one_minus_anisotropy->name, one_minus_anisotropy);

  MathNode *aspect = graph->create_node<MathNode>();
  aspect->name = node.name + ".aspect";
  aspect->set_math_type(NODE_MATH_SQRT);
  ctx.lowered_nodes.emplace(aspect->name, aspect);

  MathNode *x_divide = graph->create_node<MathNode>();
  x_divide->name = node.name + ".x.divide";
  x_divide->set_math_type(NODE_MATH_DIVIDE);
  ctx.lowered_nodes.emplace(x_divide->name, x_divide);

  MathNode *x_min = graph->create_node<MathNode>();
  x_min->name = node.name + ".x";
  x_min->set_math_type(NODE_MATH_MINIMUM);
  x_min->set_value2(1.0f);
  ctx.lowered_nodes.emplace(x_min->name, x_min);

  MathNode *y_multiply = graph->create_node<MathNode>();
  y_multiply->name = node.name + ".y";
  y_multiply->set_math_type(NODE_MATH_MULTIPLY);
  ctx.lowered_nodes.emplace(y_multiply->name, y_multiply);

  CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
  combine->set_z(0.0f);
  ShaderNode *lowered = combine;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_blackbody(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  /* MaterialX's mx_blackbody spline, not Blender's. */
  MaterialXBlackbodyNode *blackbody = graph->create_node<MaterialXBlackbodyNode>();
  if (const auto temperature = node.inputs.find("temperature");
      temperature != node.inputs.end())
  {
    blackbody->set_temperature(temperature->second);
  }
  ShaderNode *lowered = blackbody;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_roughness_dual(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  /* See roughness_dual_id's declaration comment above for the real
   * formula/citation and why the select needs a real runtime compare,
   * unlike roughness_anisotropy's collapsible branch. */
  SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
  separate->name = node.name + ".separate";
  ctx.lowered_nodes.emplace(separate->name, separate);

  const auto default_it = node.vector2_inputs.find("roughness");
  const float2 default_roughness = default_it != node.vector2_inputs.end() ?
                                       default_it->second :
                                       make_float2(0.0f, 0.0f);

  MathNode *x_sqr = graph->create_node<MathNode>();
  x_sqr->name = node.name + ".x.multiply";
  x_sqr->set_math_type(NODE_MATH_MULTIPLY);
  x_sqr->set_value1(default_roughness.x);
  x_sqr->set_value2(default_roughness.x);
  ctx.lowered_nodes.emplace(x_sqr->name, x_sqr);

  ClampNode *x_clamp = graph->create_node<ClampNode>();
  x_clamp->name = node.name + ".x";
  x_clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  x_clamp->set_min(1e-8f); /* MaterialX shadergen's M_FLOAT_EPS. */
  x_clamp->set_max(1.0f);
  ctx.lowered_nodes.emplace(x_clamp->name, x_clamp);

  MathNode *y_sqr = graph->create_node<MathNode>();
  y_sqr->name = node.name + ".y.multiply";
  y_sqr->set_math_type(NODE_MATH_MULTIPLY);
  y_sqr->set_value1(default_roughness.y);
  y_sqr->set_value2(default_roughness.y);
  ctx.lowered_nodes.emplace(y_sqr->name, y_sqr);

  ClampNode *y_clamp = graph->create_node<ClampNode>();
  y_clamp->name = node.name + ".y_clamp";
  y_clamp->set_clamp_type(NODE_CLAMP_MINMAX);
  y_clamp->set_min(1e-8f);
  y_clamp->set_max(1.0f);
  ctx.lowered_nodes.emplace(y_clamp->name, y_clamp);

  MathNode *condition = graph->create_node<MathNode>();
  condition->name = node.name + ".condition";
  condition->set_math_type(NODE_MATH_LESS_THAN);
  condition->set_value1(default_roughness.y);
  condition->set_value2(0.0f);
  ctx.lowered_nodes.emplace(condition->name, condition);

  MathNode *delta = graph->create_node<MathNode>();
  delta->name = node.name + ".y.delta";
  delta->set_math_type(NODE_MATH_SUBTRACT);
  ctx.lowered_nodes.emplace(delta->name, delta);

  MathNode *product = graph->create_node<MathNode>();
  product->name = node.name + ".y.product";
  product->set_math_type(NODE_MATH_MULTIPLY);
  ctx.lowered_nodes.emplace(product->name, product);

  MathNode *y_select = graph->create_node<MathNode>();
  y_select->name = node.name + ".y";
  y_select->set_math_type(NODE_MATH_ADD);
  ctx.lowered_nodes.emplace(y_select->name, y_select);

  CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
  combine->set_z(0.0f);
  ShaderNode *lowered = combine;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection (verbatim from lower_nodes()'s connection pass; raw
 * `lowered_nodes.at()` / `links.at()` reads converted to the checked
 * accessors). --- */

bool lower_connect_facingratio(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  VectorMathNode *dot = static_cast<VectorMathNode *>(
      ctx.require_lowered(node.name + ".dot", node));
  ShaderNode *facing = ctx.require_lowered(node.name + ".faceforward", node);
  if (dot == nullptr || facing == nullptr) {
    return false;
  }
  if (const auto link = node.links.find("viewdirection"); link != node.links.end()) {
    graph->connect(ctx.resolve_output(link->second), dot->input("Vector1"));
  }
  if (const auto link = node.links.find("normal"); link != node.links.end()) {
    graph->connect(ctx.resolve_output(link->second), dot->input("Vector2"));
  }
  /* sum = true_value * b + false_value * (1 - b) */
  bool wired = true;
  const auto wire_select = [&](const string &prefix,
                               ShaderOutput *true_value,
                               ShaderOutput *false_value,
                               ShaderOutput *flag,
                               ShaderNode *sum) {
    ShaderNode *selected = ctx.require_lowered(prefix + ".sel_true", node);
    ShaderNode *not_b = ctx.require_lowered(prefix + ".not_b", node);
    ShaderNode *other = ctx.require_lowered(prefix + ".sel_false", node);
    if (selected == nullptr || not_b == nullptr || other == nullptr) {
      wired = false;
      return;
    }
    graph->connect(true_value, selected->input("Value1"));
    graph->connect(flag, selected->input("Value2"));
    graph->connect(flag, not_b->input("Value2"));
    graph->connect(false_value, other->input("Value1"));
    graph->connect(not_b->output("Value"), other->input("Value2"));
    graph->connect(selected->output("Value"), sum->input("Value1"));
    graph->connect(other->output("Value"), sum->input("Value2"));
  };
  if (const auto link = node.links.find("faceforward"); link != node.links.end()) {
    ShaderNode *absolute = ctx.require_lowered(node.name + ".faceforward.abs", node);
    ShaderNode *negated = ctx.require_lowered(node.name + ".faceforward.neg", node);
    if (absolute == nullptr || negated == nullptr) {
      return false;
    }
    graph->connect(dot->output("Value"), absolute->input("Value1"));
    graph->connect(dot->output("Value"), negated->input("Value1"));
    wire_select(node.name + ".faceforward",
                absolute->output("Value"),
                negated->output("Value"),
                ctx.resolve_output(link->second),
                facing);
  }
  else {
    graph->connect(dot->output("Value"), facing->input("Value1"));
  }
  const int *invert_literal = ctx.find(node.int_inputs, "invert");
  if (const auto link = node.links.find("invert"); link != node.links.end()) {
    ShaderNode *invert = ctx.require_lowered(node.name + ".invert.value", node);
    ShaderNode *sum = ctx.require_lowered(node.name, node);
    if (invert == nullptr || sum == nullptr) {
      return false;
    }
    graph->connect(facing->output("Value"), invert->input("Value2"));
    wire_select(node.name + ".invert",
                invert->output("Value"),
                facing->output("Value"),
                ctx.resolve_output(link->second),
                sum);
  }
  else if (invert_literal != nullptr && *invert_literal != 0) {
    ShaderNode *invert = ctx.require_lowered(node.name, node);
    if (invert == nullptr) {
      return false;
    }
    graph->connect(facing->output("Value"), invert->input("Value2"));
  }
  return wired;
}

bool lower_connect_gooch_shade(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *geometry = ctx.require_lowered(node.name + ".geometry", node);
  ShaderNode *unit_normal = ctx.require_lowered(node.name + ".unit_normal", node);
  ShaderNode *view = ctx.require_lowered(node.name + ".viewdir", node);
  ShaderNode *unit_view = ctx.require_lowered(node.name + ".unit_viewdir", node);
  ShaderNode *unit_light = ctx.require_lowered(node.name + ".unit_lightdir", node);
  ShaderNode *ndotl = ctx.require_lowered(node.name + ".NdotL", node);
  ShaderNode *one_plus_ndotl = ctx.require_lowered(node.name + ".one_plus_NdotL", node);
  ShaderNode *cool_intensity = ctx.require_lowered(node.name + ".cool_intensity", node);
  ShaderNode *diffuse = ctx.require_lowered(node.name + ".diffuse", node);
  ShaderNode *reflect = ctx.require_lowered(node.name + ".view_reflect", node);
  ShaderNode *invert_light = ctx.require_lowered(node.name + ".invert_lightdir", node);
  ShaderNode *vdotr = ctx.require_lowered(node.name + ".VdotR", node);
  ShaderNode *vdotr_nonnegative = ctx.require_lowered(node.name + ".VdotR_nonnegative", node);
  ShaderNode *specular_highlight = ctx.require_lowered(node.name + ".specular_highlight", node);
  ShaderNode *specular = ctx.require_lowered(node.name + ".specular", node);
  ShaderNode *specular_color = ctx.require_lowered(node.name + ".specular_color", node);
  ShaderNode *sum = ctx.require_lowered(node.name, node);
  if (geometry == nullptr || unit_normal == nullptr || view == nullptr ||
      unit_view == nullptr || unit_light == nullptr || ndotl == nullptr ||
      one_plus_ndotl == nullptr || cool_intensity == nullptr || diffuse == nullptr ||
      reflect == nullptr || invert_light == nullptr || vdotr == nullptr ||
      vdotr_nonnegative == nullptr || specular_highlight == nullptr || specular == nullptr ||
      specular_color == nullptr || sum == nullptr)
  {
    return false;
  }
  graph->connect(geometry->output("Normal"), unit_normal->input("Vector1"));
  /* V = -Incoming (camera -> shading point); see the creation above. */
  graph->connect(geometry->output("Incoming"), view->input("Vector1"));
  graph->connect(view->output("Vector"), unit_view->input("Vector1"));
  graph->connect(unit_normal->output("Vector"), ndotl->input("Vector1"));
  graph->connect(unit_light->output("Vector"), ndotl->input("Vector2"));
  graph->connect(ndotl->output("Value"), one_plus_ndotl->input("Value2"));
  graph->connect(one_plus_ndotl->output("Value"), cool_intensity->input("Value1"));
  graph->connect(cool_intensity->output("Value"), diffuse->input("Fac"));
  graph->connect(unit_view->output("Vector"), reflect->input("Vector1"));
  graph->connect(unit_normal->output("Vector"), reflect->input("Vector2"));
  graph->connect(unit_light->output("Vector"), invert_light->input("Vector1"));
  graph->connect(invert_light->output("Vector"), vdotr->input("Vector1"));
  graph->connect(reflect->output("Vector"), vdotr->input("Vector2"));
  graph->connect(vdotr->output("Value"), vdotr_nonnegative->input("Value1"));
  graph->connect(vdotr_nonnegative->output("Value"), specular_highlight->input("Value1"));
  graph->connect(specular_highlight->output("Value"), specular->input("Value1"));
  for (const char *channel : {"Red", "Green", "Blue"}) {
    graph->connect(specular->output("Value"), specular_color->input(channel));
  }
  graph->connect(diffuse->output("Color"), sum->input("Color1"));
  graph->connect(specular_color->output("Color"), sum->input("Color2"));
  /* Linked controls. All producer outputs exist in phase 2; never depend on
   * IR insertion order. */
  for (const auto &[name, link] : node.links) {
    ShaderOutput *source_output = ctx.resolve_output(link);
    if (!source_output) {
      return false;
    }
    ShaderInput *socket = name == "warm_color"      ? diffuse->input("Color1") :
                          name == "cool_color"      ? diffuse->input("Color2") :
                          name == "light_direction" ? unit_light->input("Vector1") :
                          name == "shininess"       ? specular_highlight->input("Value2") :
                                                      specular->input("Value2");
    graph->connect(source_output, socket);
  }
  return true;
}

bool lower_connect_chiang_hair_absorption(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *color = ctx.require_lowered(node.name + ".color", node);
  ShaderNode *beta_sq = ctx.require_lowered(node.name + ".beta_sq", node);
  ShaderNode *beta_fourth = ctx.require_lowered(node.name + ".beta_fourth", node);
  ShaderNode *term_linear = ctx.require_lowered(node.name + ".term_linear", node);
  ShaderNode *term_quadratic = ctx.require_lowered(node.name + ".term_quadratic", node);
  ShaderNode *term_cubic = ctx.require_lowered(node.name + ".term_cubic", node);
  ShaderNode *term_cubic_beta = ctx.require_lowered(node.name + ".term_cubic_beta", node);
  ShaderNode *term_fourth = ctx.require_lowered(node.name + ".term_fourth", node);
  ShaderNode *term_fifth = ctx.require_lowered(node.name + ".term_fifth", node);
  ShaderNode *term_fifth_beta = ctx.require_lowered(node.name + ".term_fifth_beta", node);
  ShaderNode *sum_a = ctx.require_lowered(node.name + ".sum_a", node);
  ShaderNode *sum_b = ctx.require_lowered(node.name + ".sum_b", node);
  ShaderNode *sum_c = ctx.require_lowered(node.name + ".sum_c", node);
  ShaderNode *sum_d = ctx.require_lowered(node.name + ".sum_d", node);
  ShaderNode *b_fac = ctx.require_lowered(node.name + ".b_fac", node);
  if (color == nullptr || beta_sq == nullptr || beta_fourth == nullptr ||
      term_linear == nullptr || term_quadratic == nullptr || term_cubic == nullptr ||
      term_cubic_beta == nullptr || term_fourth == nullptr || term_fifth == nullptr ||
      term_fifth_beta == nullptr || sum_a == nullptr || sum_b == nullptr || sum_c == nullptr ||
      sum_d == nullptr || b_fac == nullptr)
  {
    return false;
  }

  if (const auto beta = node.links.find("azimuthal_roughness"); beta != node.links.end()) {
    ShaderOutput *beta_output = ctx.resolve_output(beta->second);
    graph->connect(beta_output, beta_sq->input("Value1"));
    graph->connect(beta_output, beta_sq->input("Value2"));
    graph->connect(beta_output, term_linear->input("Value1"));
    graph->connect(beta_output, term_cubic_beta->input("Value2"));
    graph->connect(beta_output, term_fifth_beta->input("Value2"));
  }
  if (const auto color_input = node.links.find("color"); color_input != node.links.end()) {
    graph->connect(ctx.resolve_output(color_input->second), color->input("Color"));
  }
  graph->connect(beta_sq->output("Value"), beta_fourth->input("Value1"));
  graph->connect(beta_sq->output("Value"), beta_fourth->input("Value2"));
  graph->connect(beta_sq->output("Value"), term_quadratic->input("Value1"));
  graph->connect(beta_sq->output("Value"), term_cubic_beta->input("Value1"));
  graph->connect(term_cubic_beta->output("Value"), term_cubic->input("Value1"));
  graph->connect(beta_fourth->output("Value"), term_fourth->input("Value1"));
  graph->connect(beta_fourth->output("Value"), term_fifth_beta->input("Value1"));
  graph->connect(term_fifth_beta->output("Value"), term_fifth->input("Value1"));
  graph->connect(term_linear->output("Value"), sum_a->input("Value2"));
  graph->connect(sum_a->output("Value"), sum_b->input("Value1"));
  graph->connect(term_quadratic->output("Value"), sum_b->input("Value2"));
  graph->connect(sum_b->output("Value"), sum_c->input("Value1"));
  graph->connect(term_cubic->output("Value"), sum_c->input("Value2"));
  graph->connect(sum_c->output("Value"), sum_d->input("Value1"));
  graph->connect(term_fourth->output("Value"), sum_d->input("Value2"));
  graph->connect(sum_d->output("Value"), b_fac->input("Value1"));
  graph->connect(term_fifth->output("Value"), b_fac->input("Value2"));
  for (const char *channel : {"Red", "Green", "Blue"}) {
    ShaderNode *maximum = ctx.require_lowered(node.name + "." + channel + ".maximum", node);
    if (maximum == nullptr) {
      return false;
    }
    if (node.links.contains("color")) {
      graph->connect(color->output(channel), maximum->input("Value1"));
    }
  }
  return true;
}

bool lower_connect_artistic_ior(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *reflectivity = ctx.require_lowered(node.name + ".reflectivity", node);
  ShaderNode *edge_color = ctx.require_lowered(node.name + ".edge_color", node);
  if (reflectivity == nullptr || edge_color == nullptr) {
    return false;
  }
  const Link *reflectivity_link = ctx.find(node.links, "reflectivity");
  const Link *edge_link = ctx.find(node.links, "edge_color");
  if (reflectivity_link != nullptr) {
    graph->connect(ctx.resolve_output(*reflectivity_link), reflectivity->input("Color"));
  }
  if (edge_link != nullptr) {
    graph->connect(ctx.resolve_output(*edge_link), edge_color->input("Color"));
  }
  for (const char *channel : {"Red", "Green", "Blue"}) {
    if (reflectivity_link != nullptr) {
      ShaderNode *clamp = ctx.require_lowered(node.name + "." + channel + ".reflectivity_clamp",
                                              node);
      if (clamp == nullptr) {
        return false;
      }
      graph->connect(reflectivity->output(channel), clamp->input("Value"));
    }
    if (edge_link != nullptr) {
      ShaderNode *ior_product = ctx.require_lowered(node.name + "." + channel + ".ior_product",
                                                    node);
      if (ior_product == nullptr) {
        return false;
      }
      graph->connect(edge_color->output(channel), ior_product->input("Value2"));
    }
  }
  return true;
}

bool lower_connect_deon_hair_absorption(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const Link *melanin_concentration_link = ctx.find(node.links, "melanin_concentration");
  const Link *melanin_redness_link = ctx.find(node.links, "melanin_redness");
  const Link *eumelanin_link = ctx.find(node.links, "eumelanin_color");
  const Link *pheomelanin_link = ctx.find(node.links, "pheomelanin_color");
  if (melanin_concentration_link != nullptr) {
    ShaderNode *one_minus_melanin = ctx.require_lowered(node.name + ".one_minus_melanin", node);
    if (one_minus_melanin == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*melanin_concentration_link),
                   one_minus_melanin->input("Value2"));
  }
  if (melanin_redness_link != nullptr) {
    ShaderNode *one_minus_redness = ctx.require_lowered(node.name + ".one_minus_redness", node);
    ShaderNode *pheomelanin = ctx.require_lowered(node.name + ".pheomelanin", node);
    if (one_minus_redness == nullptr || pheomelanin == nullptr) {
      return false;
    }
    ShaderOutput *redness = ctx.resolve_output(*melanin_redness_link);
    graph->connect(redness, one_minus_redness->input("Value2"));
    graph->connect(redness, pheomelanin->input("Value2"));
  }
  if (eumelanin_link != nullptr) {
    ShaderNode *eumelanin_color = ctx.require_lowered(node.name + ".eumelanin_color", node);
    if (eumelanin_color == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*eumelanin_link), eumelanin_color->input("Color"));
  }
  if (pheomelanin_link != nullptr) {
    ShaderNode *pheomelanin_color = ctx.require_lowered(node.name + ".pheomelanin_color", node);
    if (pheomelanin_color == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*pheomelanin_link), pheomelanin_color->input("Color"));
  }
  for (const char *channel : {"Red", "Green", "Blue"}) {
    if (eumelanin_link != nullptr) {
      ShaderNode *eumelanin_color = ctx.require_lowered(node.name + ".eumelanin_color", node);
      ShaderNode *e_log = ctx.require_lowered(node.name + "." + channel + ".eumelanin_log", node);
      if (eumelanin_color == nullptr || e_log == nullptr) {
        return false;
      }
      graph->connect(eumelanin_color->output(channel), e_log->input("Value1"));
    }
    if (pheomelanin_link != nullptr) {
      ShaderNode *pheomelanin_color = ctx.require_lowered(node.name + ".pheomelanin_color", node);
      ShaderNode *p_log = ctx.require_lowered(node.name + "." + channel + ".pheomelanin_log",
                                              node);
      if (pheomelanin_color == nullptr || p_log == nullptr) {
        return false;
      }
      graph->connect(pheomelanin_color->output(channel), p_log->input("Value1"));
    }
  }
  return true;
}

bool lower_connect_chiang_hair_roughness(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ClampNode *longitudinal = static_cast<ClampNode *>(
      ctx.require_lowered(node.name + ".longitudinal", node));
  ClampNode *azimuthal = static_cast<ClampNode *>(
      ctx.require_lowered(node.name + ".azimuthal", node));
  MathNode *lr_sq = static_cast<MathNode *>(ctx.require_lowered(node.name + ".lr_sq", node));
  MathNode *lr_pow = static_cast<MathNode *>(ctx.require_lowered(node.name + ".lr_pow20", node));
  MathNode *lr_linear = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".lr_linear", node));
  MathNode *lr_quadratic = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".lr_quadratic", node));
  MathNode *lr_high = static_cast<MathNode *>(ctx.require_lowered(node.name + ".lr_high", node));
  MathNode *lr_sum_a = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".lr_sum_a", node));
  MathNode *lr_sum_b = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".lr_sum_b", node));
  MathNode *v = static_cast<MathNode *>(ctx.require_lowered(node.name + ".v", node));
  MathNode *ar_sq = static_cast<MathNode *>(ctx.require_lowered(node.name + ".ar_sq", node));
  MathNode *ar_pow = static_cast<MathNode *>(ctx.require_lowered(node.name + ".ar_pow22", node));
  MathNode *ar_linear = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".ar_linear", node));
  MathNode *ar_quadratic = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".ar_quadratic", node));
  MathNode *ar_high = static_cast<MathNode *>(ctx.require_lowered(node.name + ".ar_high", node));
  MathNode *ar_sum_a = static_cast<MathNode *>(
      ctx.require_lowered(node.name + ".ar_sum_a", node));
  MathNode *s = static_cast<MathNode *>(ctx.require_lowered(node.name + ".s", node));
  if (longitudinal == nullptr || azimuthal == nullptr || lr_sq == nullptr ||
      lr_pow == nullptr || lr_linear == nullptr || lr_quadratic == nullptr ||
      lr_high == nullptr || lr_sum_a == nullptr || lr_sum_b == nullptr || v == nullptr ||
      ar_sq == nullptr || ar_pow == nullptr || ar_linear == nullptr ||
      ar_quadratic == nullptr || ar_high == nullptr || ar_sum_a == nullptr || s == nullptr)
  {
    return false;
  }
  const Link *longitudinal_link = ctx.find(node.links, "longitudinal");
  const Link *azimuthal_link = ctx.find(node.links, "azimuthal");
  if (longitudinal_link != nullptr) {
    ShaderOutput *output = ctx.resolve_output(*longitudinal_link);
    graph->connect(output, longitudinal->input("Value"));
  }
  if (azimuthal_link != nullptr) {
    ShaderOutput *output = ctx.resolve_output(*azimuthal_link);
    graph->connect(output, azimuthal->input("Value"));
  }
  graph->connect(longitudinal->output("Result"), lr_sq->input("Value1"));
  graph->connect(longitudinal->output("Result"), lr_sq->input("Value2"));
  graph->connect(longitudinal->output("Result"), lr_pow->input("Value1"));
  graph->connect(longitudinal->output("Result"), lr_linear->input("Value1"));
  graph->connect(lr_sq->output("Value"), lr_quadratic->input("Value1"));
  graph->connect(lr_pow->output("Value"), lr_high->input("Value1"));
  graph->connect(lr_linear->output("Value"), lr_sum_a->input("Value1"));
  graph->connect(lr_quadratic->output("Value"), lr_sum_a->input("Value2"));
  graph->connect(lr_sum_a->output("Value"), lr_sum_b->input("Value1"));
  graph->connect(lr_high->output("Value"), lr_sum_b->input("Value2"));
  graph->connect(lr_sum_b->output("Value"), v->input("Value1"));
  graph->connect(lr_sum_b->output("Value"), v->input("Value2"));

  graph->connect(azimuthal->output("Result"), ar_sq->input("Value1"));
  graph->connect(azimuthal->output("Result"), ar_sq->input("Value2"));
  graph->connect(azimuthal->output("Result"), ar_pow->input("Value1"));
  graph->connect(azimuthal->output("Result"), ar_linear->input("Value1"));
  graph->connect(ar_sq->output("Value"), ar_quadratic->input("Value1"));
  graph->connect(ar_pow->output("Value"), ar_high->input("Value1"));
  graph->connect(ar_linear->output("Value"), ar_sum_a->input("Value1"));
  graph->connect(ar_quadratic->output("Value"), ar_sum_a->input("Value2"));
  graph->connect(ar_sum_a->output("Value"), s->input("Value1"));
  graph->connect(ar_high->output("Value"), s->input("Value2"));

  for (const char *output : {"roughness_R", "roughness_TT", "roughness_TRT"}) {
    MathNode *scale_sq = static_cast<MathNode *>(
        ctx.require_lowered(node.name + "." + output + ".scale_sq", node));
    MathNode *x = static_cast<MathNode *>(
        ctx.require_lowered(node.name + "." + output + ".x", node));
    CombineXYZNode *combine = static_cast<CombineXYZNode *>(
        ctx.require_lowered(node.name + "." + output, node));
    if (scale_sq == nullptr || x == nullptr || combine == nullptr) {
      return false;
    }
    const char *scale_input = string(output) == "roughness_TT"  ? "scale_TT" :
                              string(output) == "roughness_TRT" ? "scale_TRT" :
                                                                  nullptr;
    const Link *scale_link = scale_input ? ctx.find(node.links, scale_input) : nullptr;
    if (scale_link != nullptr) {
      ShaderOutput *scale = ctx.resolve_output(*scale_link);
      graph->connect(scale, scale_sq->input("Value1"));
      graph->connect(scale, scale_sq->input("Value2"));
    }
    graph->connect(v->output("Value"), x->input("Value1"));
    graph->connect(scale_sq->output("Value"), x->input("Value2"));
    graph->connect(x->output("Value"), combine->input("X"));
    graph->connect(s->output("Value"), combine->input("Y"));
  }
  return true;
}

bool lower_connect_roughness_anisotropy(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  /* Wires the chain built above -- see roughness_anisotropy_id's
   * declaration comment for the real formula/citation. */
  const bool is_glossiness = node.nodedef == glossiness_anisotropy_id;
  const char *first_name = is_glossiness ? "glossiness" : "roughness";
  ShaderNode *roughness_sqr_mul = ctx.require_lowered(node.name + ".roughness_sqr.multiply",
                                                      node);
  ShaderNode *roughness_sqr = ctx.require_lowered(node.name + ".roughness_sqr", node);
  ShaderNode *anisotropy_clamped = ctx.require_lowered(node.name + ".anisotropy_clamped", node);
  ShaderNode *one_minus_anisotropy = ctx.require_lowered(node.name + ".one_minus_anisotropy",
                                                         node);
  ShaderNode *aspect = ctx.require_lowered(node.name + ".aspect", node);
  ShaderNode *x_divide = ctx.require_lowered(node.name + ".x.divide", node);
  ShaderNode *x_min = ctx.require_lowered(node.name + ".x", node);
  ShaderNode *y_multiply = ctx.require_lowered(node.name + ".y", node);
  ShaderNode *combine = ctx.require_lowered(node.name, node);
  if (roughness_sqr_mul == nullptr || roughness_sqr == nullptr ||
      anisotropy_clamped == nullptr || one_minus_anisotropy == nullptr || aspect == nullptr ||
      x_divide == nullptr || x_min == nullptr || y_multiply == nullptr || combine == nullptr)
  {
    return false;
  }

  if (is_glossiness) {
    ShaderNode *invert = ctx.require_lowered(node.name + ".invert1", node);
    if (invert == nullptr) {
      return false;
    }
    if (const auto link = node.links.find(first_name); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), invert->input("Value2"));
    }
    graph->connect(invert->output("Value"), roughness_sqr_mul->input("Value1"));
    graph->connect(invert->output("Value"), roughness_sqr_mul->input("Value2"));
  }
  else if (const auto link = node.links.find(first_name); link != node.links.end()) {
    ShaderOutput *roughness = ctx.resolve_output(link->second);
    graph->connect(roughness, roughness_sqr_mul->input("Value1"));
    graph->connect(roughness, roughness_sqr_mul->input("Value2"));
  }
  graph->connect(roughness_sqr_mul->output("Value"), roughness_sqr->input("Value"));

  if (const auto link = node.links.find("anisotropy"); link != node.links.end()) {
    graph->connect(ctx.resolve_output(link->second), anisotropy_clamped->input("Value"));
  }
  graph->connect(anisotropy_clamped->output("Result"), one_minus_anisotropy->input("Value2"));
  graph->connect(one_minus_anisotropy->output("Value"), aspect->input("Value1"));
  graph->connect(roughness_sqr->output("Result"), x_divide->input("Value1"));
  graph->connect(aspect->output("Value"), x_divide->input("Value2"));
  graph->connect(x_divide->output("Value"), x_min->input("Value1"));
  graph->connect(roughness_sqr->output("Result"), y_multiply->input("Value1"));
  graph->connect(aspect->output("Value"), y_multiply->input("Value2"));
  graph->connect(x_min->output("Value"), combine->input("X"));
  graph->connect(y_multiply->output("Value"), combine->input("Y"));
  return true;
}

bool lower_connect_blackbody(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (const auto temperature = node.links.find("temperature"); temperature != node.links.end())
  {
    ShaderNode *blackbody = ctx.require_lowered(node.name, node);
    if (blackbody == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(temperature->second), blackbody->input("Temperature"));
  }
  return true;
}

bool lower_connect_roughness_dual(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  /* Wires the chain built above -- see roughness_dual_id's declaration
   * comment for the real formula/citation. */
  ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
  ShaderNode *x_sqr = ctx.require_lowered(node.name + ".x.multiply", node);
  ShaderNode *x_clamp = ctx.require_lowered(node.name + ".x", node);
  ShaderNode *y_sqr = ctx.require_lowered(node.name + ".y.multiply", node);
  ShaderNode *y_clamp = ctx.require_lowered(node.name + ".y_clamp", node);
  ShaderNode *condition = ctx.require_lowered(node.name + ".condition", node);
  ShaderNode *delta = ctx.require_lowered(node.name + ".y.delta", node);
  ShaderNode *product = ctx.require_lowered(node.name + ".y.product", node);
  ShaderNode *y_select = ctx.require_lowered(node.name + ".y", node);
  ShaderNode *combine = ctx.require_lowered(node.name, node);
  if (separate == nullptr || x_sqr == nullptr || x_clamp == nullptr || y_sqr == nullptr ||
      y_clamp == nullptr || condition == nullptr || delta == nullptr || product == nullptr ||
      y_select == nullptr || combine == nullptr)
  {
    return false;
  }

  if (const auto link = node.links.find("roughness"); link != node.links.end()) {
    ShaderOutput *roughness = ctx.resolve_output(link->second);
    graph->connect(roughness, separate->input("Vector"));
    graph->connect(separate->output("X"), x_sqr->input("Value1"));
    graph->connect(separate->output("X"), x_sqr->input("Value2"));
    graph->connect(separate->output("Y"), y_sqr->input("Value1"));
    graph->connect(separate->output("Y"), y_sqr->input("Value2"));
    graph->connect(separate->output("Y"), condition->input("Value1"));
  }

  graph->connect(x_sqr->output("Value"), x_clamp->input("Value"));
  graph->connect(y_sqr->output("Value"), y_clamp->input("Value"));
  graph->connect(x_clamp->output("Result"), delta->input("Value1"));
  graph->connect(y_clamp->output("Result"), delta->input("Value2"));
  graph->connect(condition->output("Value"), product->input("Value1"));
  graph->connect(delta->output("Value"), product->input("Value2"));
  graph->connect(product->output("Value"), y_select->input("Value1"));
  graph->connect(y_clamp->output("Result"), y_select->input("Value2"));
  graph->connect(x_clamp->output("Result"), combine->input("X"));
  graph->connect(y_select->output("Value"), combine->input("Y"));
  return true;
}

/* --- Output resolution (verbatim from lowered_output()'s family arms and the
 * generic section tails these ids resolved through: facingratio Float
 * "Value", gooch/blackbody Color3 "Color", the roughness encoders Vector2
 * "Vector", the hair absorptions Vector3 "Vector", and the multi-output
 * artistic_ior / chiang_hair_roughness companion-node lookups with their raw
 * `.at()` reads converted to checked finds. Off-type links fail closed:
 * validate_link() admits a link only when its type equals the producer's
 * declared output type). --- */

ShaderOutput *resolve_facingratio_output(const Link &link,
                                         const Node & /*source*/,
                                         const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  if (link.type == Type::Float) {
    return (*lowered_entry)->output("Value");
  }
  return nullptr;
}

ShaderOutput *resolve_color3_shading_util_output(const Link &link,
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

ShaderOutput *resolve_artistic_ior_output(const Link &link,
                                          const Node & /*source*/,
                                          const ResolveContext &ctx)
{
  if (link.type != Type::Color3) {
    return nullptr;
  }
  if (link.source_output != "ior" && link.source_output != "extinction") {
    return nullptr;
  }
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes,
                                              link.source_node + "." + link.source_output);
  return lowered_entry == nullptr ? nullptr : (*lowered_entry)->output("Color");
}

ShaderOutput *resolve_vector2_shading_util_output(const Link &link,
                                                  const Node & /*source*/,
                                                  const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  if (link.type == Type::Vector2) {
    return (*lowered_entry)->output("Vector");
  }
  return nullptr;
}

ShaderOutput *resolve_chiang_hair_roughness_output(const Link &link,
                                                   const Node & /*source*/,
                                                   const ResolveContext &ctx)
{
  if (link.type != Type::Vector2) {
    return nullptr;
  }
  if (!is_chiang_hair_roughness_output(link.source_output)) {
    return nullptr;
  }
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes,
                                              link.source_node + "." + link.source_output);
  return lowered_entry == nullptr ? nullptr : (*lowered_entry)->output("Vector");
}

ShaderOutput *resolve_vector3_shading_util_output(const Link &link,
                                                  const Node & /*source*/,
                                                  const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  if (link.type == Type::Vector3) {
    return (*lowered_entry)->output("Vector");
  }
  return nullptr;
}

}  // namespace

void register_shading_util_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_facingratio,
                           lower_create_facingratio,
                           lower_connect_facingratio,
                           resolve_facingratio_output};
  registry.add(facingratio_float_id, handlers);
  handlers.validate = validate_gooch_shade;
  handlers.lower_create = lower_create_gooch_shade;
  handlers.lower_connect = lower_connect_gooch_shade;
  handlers.resolve_output = resolve_color3_shading_util_output;
  registry.add(gooch_shade_id, handlers);
  handlers.validate = validate_blackbody;
  handlers.lower_create = lower_create_blackbody;
  handlers.lower_connect = lower_connect_blackbody;
  handlers.resolve_output = resolve_color3_shading_util_output;
  registry.add(blackbody_id, handlers);
  handlers.validate = validate_artistic_ior;
  handlers.lower_create = lower_create_artistic_ior;
  handlers.lower_connect = lower_connect_artistic_ior;
  handlers.resolve_output = resolve_artistic_ior_output;
  registry.add(artistic_ior_id, handlers);
  handlers.validate = validate_roughness_anisotropy;
  handlers.lower_create = lower_create_roughness_anisotropy;
  handlers.lower_connect = lower_connect_roughness_anisotropy;
  handlers.resolve_output = resolve_vector2_shading_util_output;
  for (const char *id : {roughness_anisotropy_id, glossiness_anisotropy_id}) {
    registry.add(id, handlers);
  }
  handlers.validate = validate_roughness_dual;
  handlers.lower_create = lower_create_roughness_dual;
  handlers.lower_connect = lower_connect_roughness_dual;
  handlers.resolve_output = resolve_vector2_shading_util_output;
  registry.add(roughness_dual_id, handlers);
  handlers.validate = validate_chiang_hair_roughness;
  handlers.lower_create = lower_create_chiang_hair_roughness;
  handlers.lower_connect = lower_connect_chiang_hair_roughness;
  handlers.resolve_output = resolve_chiang_hair_roughness_output;
  registry.add(chiang_hair_roughness_id, handlers);
  handlers.validate = validate_chiang_hair_absorption;
  handlers.lower_create = lower_create_chiang_hair_absorption;
  handlers.lower_connect = lower_connect_chiang_hair_absorption;
  handlers.resolve_output = resolve_vector3_shading_util_output;
  registry.add(chiang_hair_absorption_from_color_id, handlers);
  handlers.validate = validate_deon_hair_absorption;
  handlers.lower_create = lower_create_deon_hair_absorption;
  handlers.lower_connect = lower_connect_deon_hair_absorption;
  handlers.resolve_output = resolve_vector3_shading_util_output;
  registry.add(deon_hair_absorption_from_melanin_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
