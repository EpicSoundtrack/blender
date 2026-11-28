/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX per-channel transform networks (see lower_color.cpp for the
 * family's HSV/luminance/compositing color-operation siblings): the stdlib
 * colorspace-transform conversions to lin_rec709 in color3 and color4, and the
 * contrast linear pivot transforms in float, color3 and vector types. The
 * contrast color4 pair is color4-sidecar family and lowers in
 * lower_color4.cpp. */
constexpr const char *g18_rec709_to_lin_rec709_color3_id = "ND_g18_rec709_to_lin_rec709_color3";
constexpr const char *g18_rec709_to_lin_rec709_color4_id = "ND_g18_rec709_to_lin_rec709_color4";
constexpr const char *g22_rec709_to_lin_rec709_color3_id = "ND_g22_rec709_to_lin_rec709_color3";
constexpr const char *g22_rec709_to_lin_rec709_color4_id = "ND_g22_rec709_to_lin_rec709_color4";
constexpr const char *rec709_display_to_lin_rec709_color3_id =
    "ND_rec709_display_to_lin_rec709_color3";
constexpr const char *rec709_display_to_lin_rec709_color4_id =
    "ND_rec709_display_to_lin_rec709_color4";
constexpr const char *acescg_to_lin_rec709_color3_id = "ND_acescg_to_lin_rec709_color3";
constexpr const char *acescg_to_lin_rec709_color4_id = "ND_acescg_to_lin_rec709_color4";
constexpr const char *g22_ap1_to_lin_rec709_color3_id = "ND_g22_ap1_to_lin_rec709_color3";
constexpr const char *g22_ap1_to_lin_rec709_color4_id = "ND_g22_ap1_to_lin_rec709_color4";
constexpr const char *srgb_texture_to_lin_rec709_color3_id =
    "ND_srgb_texture_to_lin_rec709_color3";
constexpr const char *srgb_texture_to_lin_rec709_color4_id =
    "ND_srgb_texture_to_lin_rec709_color4";
constexpr const char *lin_adobergb_to_lin_rec709_color3_id =
    "ND_lin_adobergb_to_lin_rec709_color3";
constexpr const char *lin_adobergb_to_lin_rec709_color4_id =
    "ND_lin_adobergb_to_lin_rec709_color4";
constexpr const char *adobergb_to_lin_rec709_color3_id = "ND_adobergb_to_lin_rec709_color3";
constexpr const char *adobergb_to_lin_rec709_color4_id = "ND_adobergb_to_lin_rec709_color4";
constexpr const char *srgb_displayp3_to_lin_rec709_color3_id =
    "ND_srgb_displayp3_to_lin_rec709_color3";
constexpr const char *srgb_displayp3_to_lin_rec709_color4_id =
    "ND_srgb_displayp3_to_lin_rec709_color4";
constexpr const char *lin_displayp3_to_lin_rec709_color3_id =
    "ND_lin_displayp3_to_lin_rec709_color3";
constexpr const char *lin_displayp3_to_lin_rec709_color4_id =
    "ND_lin_displayp3_to_lin_rec709_color4";
constexpr const char *contrast_float_id = "ND_contrast_float";
constexpr const char *contrast_color3_id = "ND_contrast_color3";
constexpr const char *contrast_color3fa_id = "ND_contrast_color3FA";
constexpr const char *contrast_vector2_id = "ND_contrast_vector2";
constexpr const char *contrast_vector2fa_id = "ND_contrast_vector2FA";
constexpr const char *contrast_vector3_id = "ND_contrast_vector3";
constexpr const char *contrast_vector3fa_id = "ND_contrast_vector3FA";
constexpr const char *contrast_vector4_id = "ND_contrast_vector4";
constexpr const char *contrast_vector4fa_id = "ND_contrast_vector4FA";
/* Non-family id named only by the verbatim contrast_uses_scalar_parameters
 * copy below; its branches are color4-sidecar family and lower in
 * lower_color4.cpp. */
constexpr const char *contrast_color4fa_id = "ND_contrast_color4FA";
/* Non-family id the finite-float-link admission copy below inspects. */
constexpr const char *constant_float_id = "ND_constant_float";

/* Family-local copies: graph.cpp keeps its own is_contrast_vector3 (the
 * normalmap validate allowed-source list), is_contrast_vector4 (the
 * convert_vector4_color4 and extract_vector4 neighbor source checks and the
 * vector4 literal-payload admission list) and is_contrast_color4 (the color4
 * literal-payload admission list) for nodes of any nodedef. */
bool is_contrast_float(const string &nodedef)
{
  return nodedef == contrast_float_id;
}

bool is_contrast_color3(const string &nodedef)
{
  return nodedef == contrast_color3_id || nodedef == contrast_color3fa_id;
}

bool is_contrast_vector2(const string &nodedef)
{
  return nodedef == contrast_vector2_id || nodedef == contrast_vector2fa_id;
}

bool is_contrast_vector3(const string &nodedef)
{
  return nodedef == contrast_vector3_id || nodedef == contrast_vector3fa_id;
}

bool is_contrast_vector4(const string &nodedef)
{
  return nodedef == contrast_vector4_id || nodedef == contrast_vector4fa_id;
}

bool contrast_uses_scalar_parameters(const string &nodedef)
{
  return nodedef == contrast_color3fa_id || nodedef == contrast_vector2fa_id ||
         nodedef == contrast_vector3fa_id || nodedef == contrast_color4fa_id ||
         nodedef == contrast_vector4fa_id;
}

bool colortransform_is_color3(const string &nodedef)
{
  return nodedef == g18_rec709_to_lin_rec709_color3_id ||
         nodedef == g22_rec709_to_lin_rec709_color3_id ||
         nodedef == rec709_display_to_lin_rec709_color3_id ||
         nodedef == acescg_to_lin_rec709_color3_id || nodedef == g22_ap1_to_lin_rec709_color3_id ||
         nodedef == srgb_texture_to_lin_rec709_color3_id ||
         nodedef == lin_adobergb_to_lin_rec709_color3_id ||
         nodedef == adobergb_to_lin_rec709_color3_id ||
         nodedef == srgb_displayp3_to_lin_rec709_color3_id ||
         nodedef == lin_displayp3_to_lin_rec709_color3_id;
}

bool colortransform_is_color4(const string &nodedef)
{
  return nodedef == g18_rec709_to_lin_rec709_color4_id ||
         nodedef == g22_rec709_to_lin_rec709_color4_id ||
         nodedef == rec709_display_to_lin_rec709_color4_id ||
         nodedef == acescg_to_lin_rec709_color4_id || nodedef == g22_ap1_to_lin_rec709_color4_id ||
         nodedef == srgb_texture_to_lin_rec709_color4_id ||
         nodedef == lin_adobergb_to_lin_rec709_color4_id ||
         nodedef == adobergb_to_lin_rec709_color4_id ||
         nodedef == srgb_displayp3_to_lin_rec709_color4_id ||
         nodedef == lin_displayp3_to_lin_rec709_color4_id;
}

bool colortransform_gamma(const string &nodedef, float *gamma)
{
  if (nodedef == g18_rec709_to_lin_rec709_color3_id ||
      nodedef == g18_rec709_to_lin_rec709_color4_id)
  {
    *gamma = 1.8f;
    return true;
  }
  if (nodedef == g22_rec709_to_lin_rec709_color3_id ||
      nodedef == g22_rec709_to_lin_rec709_color4_id ||
      nodedef == g22_ap1_to_lin_rec709_color3_id || nodedef == g22_ap1_to_lin_rec709_color4_id)
  {
    *gamma = 2.2f;
    return true;
  }
  if (nodedef == rec709_display_to_lin_rec709_color3_id ||
      nodedef == rec709_display_to_lin_rec709_color4_id)
  {
    *gamma = 2.4f;
    return true;
  }
  if (nodedef == adobergb_to_lin_rec709_color3_id || nodedef == adobergb_to_lin_rec709_color4_id) {
    *gamma = 563.0f / 256.0f;
    return true;
  }
  return false;
}

bool colortransform_matrix(const string &nodedef, float3 *row0, float3 *row1, float3 *row2)
{
  if (nodedef == acescg_to_lin_rec709_color3_id || nodedef == acescg_to_lin_rec709_color4_id ||
      nodedef == g22_ap1_to_lin_rec709_color3_id || nodedef == g22_ap1_to_lin_rec709_color4_id)
  {
    *row0 = make_float3(1.705050992658f, -0.130256417507f, -0.024003356805f);
    *row1 = make_float3(-0.621792120657f, 1.140804736575f, -0.128968976065f);
    *row2 = make_float3(-0.083258872001f, -0.010548319068f, 1.15297233287f);
    return true;
  }
  if (nodedef == lin_adobergb_to_lin_rec709_color3_id ||
      nodedef == lin_adobergb_to_lin_rec709_color4_id ||
      nodedef == adobergb_to_lin_rec709_color3_id || nodedef == adobergb_to_lin_rec709_color4_id)
  {
    *row0 = make_float3(1.39835574e+00f, -2.50233861e-16f, 2.77555756e-17f);
    *row1 = make_float3(-3.98355744e-01f, 1.00000000e+00f, -4.29289893e-02f);
    *row2 = make_float3(0.00000000e+00f, 0.00000000e+00f, 1.04292899e+00f);
    return true;
  }
  if (nodedef == srgb_displayp3_to_lin_rec709_color3_id ||
      nodedef == srgb_displayp3_to_lin_rec709_color4_id ||
      nodedef == lin_displayp3_to_lin_rec709_color3_id ||
      nodedef == lin_displayp3_to_lin_rec709_color4_id)
  {
    *row0 = make_float3(1.22493029f, -0.04205868f, -0.01964128f);
    *row1 = make_float3(-0.22492968f, 1.04205894f, -0.07864794f);
    *row2 = make_float3(0.00000006f, -0.00000001f, 1.09828925f);
    return true;
  }
  return false;
}

bool colortransform_uses_srgb_eotf(const string &nodedef)
{
  return nodedef == srgb_texture_to_lin_rec709_color3_id ||
         nodedef == srgb_texture_to_lin_rec709_color4_id ||
         nodedef == srgb_displayp3_to_lin_rec709_color3_id ||
         nodedef == srgb_displayp3_to_lin_rec709_color4_id;
}

bool colortransform_applies_matrix_after_gamma_or_srgb(const string &nodedef)
{
  return nodedef == g22_ap1_to_lin_rec709_color3_id ||
         nodedef == g22_ap1_to_lin_rec709_color4_id ||
         nodedef == adobergb_to_lin_rec709_color3_id ||
         nodedef == adobergb_to_lin_rec709_color4_id ||
         nodedef == srgb_displayp3_to_lin_rec709_color3_id ||
         nodedef == srgb_displayp3_to_lin_rec709_color4_id;
}

/* Family-local copy: graph.cpp keeps its own validate_finite_float_link for
 * the staying safepower / linear-range / burn-dodge scalar-link admission
 * checks, which inspect nodes of any nodedef. */
bool valid_finite_float_link(const Link &link, const ValidateContext &ctx)
{
  if (!ctx.valid_link(link, Type::Float)) {
    return false;
  }
  const Node *const *source_entry = ctx.find(ctx.nodes_by_name, link.source_node);
  if (source_entry == nullptr) {
    return false;
  }
  const Node &source = **source_entry;
  if (source.nodedef != constant_float_id) {
    return true;
  }
  if (source.links.contains("value")) {
    return true;
  }
  const auto value = source.inputs.find("value");
  return value != source.inputs.end() && std::isfinite(value->second);
}

/* Family-local copy: graph.cpp keeps its own for the shared literal-payload
 * admission lists, which inspect nodes of any nodedef. */
bool color4_has_finite_components(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

/* Family-local copy: graph.cpp keeps its own for the staying linear-range4 /
 * smoothstep / mix per-channel literal folds. */
float vector4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'X') {
    return value.x;
  }
  if (channel[0] == 'Y') {
    return value.y;
  }
  if (channel[0] == 'Z') {
    return value.z;
  }
  return value.w;
}

/* Replaces this family's validate() chain branches, in the chain's own
 * dispatch order. */
bool validate_color_transform(const Node &node, const ValidateContext &ctx)
{
  if (colortransform_is_color3(node.nodedef) || colortransform_is_color4(node.nodedef)) {
    const bool color4 = colortransform_is_color4(node.nodedef);
    const auto input_link = node.links.find("in");
    const auto input_color3 = node.color3_inputs.find("in");
    const auto input_color4 = node.float4_inputs.find("in");
    const auto output = node.outputs.find("out");
    if ((input_link == node.links.end()) == (color4 ?
                                                 input_color4 == node.float4_inputs.end() :
                                                 input_color3 == node.color3_inputs.end()) ||
        (input_link != node.links.end() &&
         !ctx.valid_link(input_link->second, color4 ? Type::Color4 : Type::Color3)) ||
        (!color4 && input_color3 != node.color3_inputs.end() &&
         !ctx.finite(input_color3->second)) ||
        (color4 && input_color4 != node.float4_inputs.end() &&
         !color4_has_finite_components(input_color4->second)) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        node.color3_inputs.size() !=
            size_t(!color4 && input_color3 != node.color3_inputs.end()) ||
        node.float4_inputs.size() !=
            size_t(color4 && input_color4 != node.float4_inputs.end()) ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        output == node.outputs.end() ||
        output->second != (color4 ? Type::Color4 : Type::Color3) || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_contrast_float(node.nodedef)) {
    const auto output = node.outputs.find("out");
    const auto valid_operand = [&](const char *name) {
      const auto literal = node.inputs.find(name);
      const auto link = node.links.find(name);
      return (literal != node.inputs.end()) != (link != node.links.end()) &&
             (literal == node.inputs.end() || std::isfinite(literal->second)) &&
             (link == node.links.end() || valid_finite_float_link(link->second, ctx));
    };
    if (!valid_operand("in") || !valid_operand("pivot") || !valid_operand("amount") ||
        node.inputs.size() + node.links.size() != 3 || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Float || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_contrast_color3(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    const auto input = node.color3_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    const bool has_pivot = scalar_parameters ? node.inputs.contains("pivot") :
                                               node.color3_inputs.contains("pivot");
    const bool has_amount = scalar_parameters ? node.inputs.contains("amount") :
                                                node.color3_inputs.contains("amount");
    const auto finite_color = [](const float3 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    /* Checked reads of the parameter payloads the admission expression
     * consumes after proving them present. */
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float3 *pivot_color = ctx.find(node.color3_inputs, "pivot");
    const float3 *amount_color = ctx.find(node.color3_inputs, "amount");
    if ((input == node.color3_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.color3_inputs.end() && !finite_color(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Color3)) ||
        !has_pivot || !has_amount ||
        (scalar_parameters &&
         (pivot_scalar == nullptr || !std::isfinite(*pivot_scalar) ||
          amount_scalar == nullptr || !std::isfinite(*amount_scalar))) ||
        (!scalar_parameters &&
         (pivot_color == nullptr || !finite_color(*pivot_color) || amount_color == nullptr ||
          !finite_color(*amount_color))) ||
        node.inputs.size() != (scalar_parameters ? 2 : 0) ||
        node.color3_inputs.size() != (scalar_parameters ?
                                          (input == node.color3_inputs.end() ? 0 : 1) :
                                          (input == node.color3_inputs.end() ? 2 : 3)) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Color3 || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_contrast_vector4(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    const auto input = node.vector4_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    const bool has_pivot = scalar_parameters ? node.inputs.contains("pivot") :
                                               node.vector4_inputs.contains("pivot");
    const bool has_amount = scalar_parameters ? node.inputs.contains("amount") :
                                                node.vector4_inputs.contains("amount");
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float4 *pivot_vector = ctx.find(node.vector4_inputs, "pivot");
    const float4 *amount_vector = ctx.find(node.vector4_inputs, "amount");
    if ((input == node.vector4_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.vector4_inputs.end() && !ctx.finite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector4)) ||
        !has_pivot || !has_amount ||
        (scalar_parameters &&
         (pivot_scalar == nullptr || !std::isfinite(*pivot_scalar) ||
          amount_scalar == nullptr || !std::isfinite(*amount_scalar))) ||
        (!scalar_parameters &&
         (pivot_vector == nullptr || !ctx.finite(*pivot_vector) || amount_vector == nullptr ||
          !ctx.finite(*amount_vector))) ||
        node.inputs.size() != (scalar_parameters ? 2 : 0) ||
        node.vector4_inputs.size() != (scalar_parameters ?
                                           (input == node.vector4_inputs.end() ? 0 : 1) :
                                           (input == node.vector4_inputs.end() ? 2 : 3)) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        output == node.outputs.end() || output->second != Type::Vector4 ||
        node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_contrast_vector2(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    const auto input = node.vector2_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    const auto finite_vector2 = [](const float2 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y);
    };
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float2 *pivot_vector = ctx.find(node.vector2_inputs, "pivot");
    const float2 *amount_vector = ctx.find(node.vector2_inputs, "amount");
    if ((input == node.vector2_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.vector2_inputs.end() && !finite_vector2(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector2)) ||
        (scalar_parameters ?
             (pivot_scalar == nullptr || amount_scalar == nullptr ||
              !std::isfinite(*pivot_scalar) || !std::isfinite(*amount_scalar)) :
             (pivot_vector == nullptr || amount_vector == nullptr ||
              !finite_vector2(*pivot_vector) || !finite_vector2(*amount_vector))) ||
        node.inputs.size() != (scalar_parameters ? 2 : 0) ||
        node.vector2_inputs.size() != (scalar_parameters ?
                                           (input == node.vector2_inputs.end() ? 0 : 1) :
                                           (input == node.vector2_inputs.end() ? 2 : 3)) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Vector2 || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_contrast_vector3(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    const auto input = node.vector3_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    const auto finite_vector3 = [](const float3 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float3 *pivot_vector = ctx.find(node.vector3_inputs, "pivot");
    const float3 *amount_vector = ctx.find(node.vector3_inputs, "amount");
    if ((input == node.vector3_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.vector3_inputs.end() && !finite_vector3(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector3)) ||
        (scalar_parameters ?
             (pivot_scalar == nullptr || amount_scalar == nullptr ||
              !std::isfinite(*pivot_scalar) || !std::isfinite(*amount_scalar)) :
             (pivot_vector == nullptr || amount_vector == nullptr ||
              !finite_vector3(*pivot_vector) || !finite_vector3(*amount_vector))) ||
        node.inputs.size() != (scalar_parameters ? 2 : 0) ||
        node.vector3_inputs.size() != (scalar_parameters ?
                                           (input == node.vector3_inputs.end() ? 0 : 1) :
                                           (input == node.vector3_inputs.end() ? 2 : 3)) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Vector3 || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  /* Every registered id is handled above. */
  return false;
}

/* Replaces this family's lower_nodes() creation-pass branches; every one was a
 * self-tailed `continue` branch registering its own result node. */
bool lower_create_color_transform(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;

  if (colortransform_is_color3(node.nodedef) || colortransform_is_color4(node.nodedef)) {
    const bool color4 = colortransform_is_color4(node.nodedef);
    SeparateColorNode *input = graph->create_node<SeparateColorNode>();
    input->name = node.name + ".input";
    input->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (color4) {
      if (const auto value = node.float4_inputs.find("in"); value != node.float4_inputs.end()) {
        input->set_color(make_float3(value->second.x, value->second.y, value->second.z));
      }
      MathNode *alpha = graph->create_node<MathNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_math_type(NODE_MATH_ADD);
      alpha->set_value2(0.0f);
      if (const auto value = node.float4_inputs.find("in"); value != node.float4_inputs.end()) {
        alpha->set_value1(value->second.w);
      }
      lowered_nodes.emplace(alpha->name, alpha);
    }
    else if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end())
    {
      input->set_color(value->second);
    }
    lowered_nodes.emplace(input->name, input);

    const auto make_math = [&](const string &suffix, const NodeMathType type) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + suffix;
      math->set_math_type(type);
      lowered_nodes.emplace(math->name, math);
      return math;
    };

    float gamma = 1.0f;
    const bool has_gamma = colortransform_gamma(node.nodedef, &gamma);
    const bool has_srgb = colortransform_uses_srgb_eotf(node.nodedef);
    for (const char *channel : {"Red", "Green", "Blue"}) {
      const string prefix = string(".") + channel;
      if (has_srgb) {
        MathNode *condition = make_math(prefix + ".srgb.condition", NODE_MATH_GREATER_THAN);
        condition->set_value2(0.04045f);
        MathNode *lin = make_math(prefix + ".srgb.linear", NODE_MATH_DIVIDE);
        lin->set_value2(12.92f);
        MathNode *bias = make_math(prefix + ".srgb.bias", NODE_MATH_ADD);
        bias->set_value2(0.055f);
        MathNode *maximum = make_math(prefix + ".srgb.max", NODE_MATH_MAXIMUM);
        maximum->set_value2(0.0f);
        MathNode *scale = make_math(prefix + ".srgb.scale", NODE_MATH_DIVIDE);
        scale->set_value2(1.055f);
        MathNode *power = make_math(prefix + ".srgb.power", NODE_MATH_POWER);
        power->set_value2(2.4f);
        MathNode *delta = make_math(prefix + ".srgb.delta", NODE_MATH_SUBTRACT);
        MathNode *product = make_math(prefix + ".srgb.product", NODE_MATH_MULTIPLY);
        make_math(prefix + ".srgb", NODE_MATH_ADD);
        (void)condition;
        (void)lin;
        (void)bias;
        (void)maximum;
        (void)scale;
        (void)power;
        (void)delta;
        (void)product;
      }
      else if (has_gamma) {
        MathNode *maximum = make_math(prefix + ".gamma.max", NODE_MATH_MAXIMUM);
        maximum->set_value2(0.0f);
        MathNode *power = make_math(prefix + ".gamma", NODE_MATH_POWER);
        power->set_value2(gamma);
        (void)maximum;
        (void)power;
      }
    }

    float3 row0, row1, row2;
    if (colortransform_matrix(node.nodedef, &row0, &row1, &row2)) {
      const auto row_component = [](const float3 &row, const char *channel) {
        return channel[0] == 'R' ? row.x : channel[0] == 'G' ? row.y : row.z;
      };
      /* MaterialX transforms a ROW vector by a row-major matrix:
       *     out[col] = sum over row of v[row] * M[row][col]
       * so the coefficient pairing output channel c with input channel i is
       * M[i][c] -- a COLUMN of the stored triples -- not M[c][i]. Pairing it
       * with the row computed M*v, the transpose.
       *
       * Proven against the fixtures, not inferred. ND_lin_adobergb_to_lin_rec709_color3
       * sample 0 recovers input v = [-0.25, 0.04045, 0.5], and
       *   M*v = [-0.34959, 0.11857, 0.52146]   <- what we measured
       *   v*M = [-0.36570, 0.04045, 0.51972]   <- what MaterialX expects
       * matching expected on all three components.
       *
       * Same root cause as the transformmatrix family (12ad465a2b22) and the
       * affine gate (8e6adcc40892): one convention, three places. */
      const float3 matrix_rows[3] = {row0, row1, row2};
      const auto channel_index = [](const char *channel) {
        return channel[0] == 'R' ? 0 : channel[0] == 'G' ? 1 : 2;
      };
      for (const char *output_channel : {"Red", "Green", "Blue"}) {
        const string prefix = string(".matrix.") + output_channel;
        for (const char *input_channel : {"Red", "Green", "Blue"}) {
          MathNode *multiply = make_math(prefix + "." + input_channel, NODE_MATH_MULTIPLY);
          multiply->set_value2(
              row_component(matrix_rows[channel_index(input_channel)], output_channel));
        }
        make_math(prefix + ".add_rg", NODE_MATH_ADD);
        make_math(prefix, NODE_MATH_ADD);
      }
    }

    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered = combine;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  if (is_contrast_vector4(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    /* Checked reads of the parameter payloads validate() proved present. */
    const float4 *in_value = ctx.find(node.vector4_inputs, "in");
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float4 *pivot_vector = ctx.find(node.vector4_inputs, "pivot");
    const float4 *amount_vector = ctx.find(node.vector4_inputs, "amount");
    if (scalar_parameters ? (pivot_scalar == nullptr || amount_scalar == nullptr) :
                            (pivot_vector == nullptr || amount_vector == nullptr))
    {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing input 'pivot' or 'amount'");
    }
    SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
    input->name = node.name + ".input";
    if (in_value != nullptr) {
      input->set_vector(make_float3(in_value->x, in_value->y, in_value->z));
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    lowered_nodes.emplace(input->name, input);
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      const float literal_in = in_value != nullptr ? vector4_channel_value(*in_value, channel) :
                                                     0.0f;
      const float literal_pivot = scalar_parameters ?
                                      *pivot_scalar :
                                      vector4_channel_value(*pivot_vector, channel);
      const float literal_amount = scalar_parameters ?
                                       *amount_scalar :
                                       vector4_channel_value(*amount_vector, channel);
      MathNode *subtract = graph->create_node<MathNode>();
      subtract->name = node.name + "." + channel + ".subtract";
      subtract->set_math_type(NODE_MATH_SUBTRACT);
      subtract->set_value1(literal_in);
      subtract->set_value2(literal_pivot);
      MathNode *multiply = graph->create_node<MathNode>();
      multiply->name = node.name + "." + channel + ".multiply";
      multiply->set_math_type(NODE_MATH_MULTIPLY);
      multiply->set_value2(literal_amount);
      MathNode *add = graph->create_node<MathNode>();
      add->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
      add->set_math_type(NODE_MATH_ADD);
      add->set_value2(literal_pivot);
      lowered_nodes.emplace(subtract->name, subtract);
      lowered_nodes.emplace(multiply->name, multiply);
      lowered_nodes.emplace(add->name, add);
    }
    lowered = combine;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  if (is_contrast_color3(node.nodedef)) {
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float3 *pivot_color = ctx.find(node.color3_inputs, "pivot");
    const float3 *amount_color = ctx.find(node.color3_inputs, "amount");
    if (scalar_parameters ? (pivot_scalar == nullptr || amount_scalar == nullptr) :
                            (pivot_color == nullptr || amount_color == nullptr))
    {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing input 'pivot' or 'amount'");
    }
    SeparateColorNode *input = graph->create_node<SeparateColorNode>();
    input->name = node.name + ".input";
    input->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
      input->set_color(value->second);
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(input->name, input);
    for (const char *channel : {"Red", "Green", "Blue"}) {
      const auto component = [channel](const float3 &value) {
        return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
      };
      const float pivot = scalar_parameters ? *pivot_scalar : component(*pivot_color);
      const float amount = scalar_parameters ? *amount_scalar : component(*amount_color);
      MathNode *subtract = graph->create_node<MathNode>();
      subtract->name = node.name + "." + channel + ".subtract";
      subtract->set_math_type(NODE_MATH_SUBTRACT);
      subtract->set_value2(pivot);
      if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
        subtract->set_value1(component(value->second));
      }
      MathNode *multiply = graph->create_node<MathNode>();
      multiply->name = node.name + "." + channel + ".multiply";
      multiply->set_math_type(NODE_MATH_MULTIPLY);
      multiply->set_value2(amount);
      MathNode *add = graph->create_node<MathNode>();
      add->name = node.name + "." + channel;
      add->set_math_type(NODE_MATH_ADD);
      add->set_value2(pivot);
      lowered_nodes.emplace(subtract->name, subtract);
      lowered_nodes.emplace(multiply->name, multiply);
      lowered_nodes.emplace(add->name, add);
    }
    lowered = combine;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  if (is_contrast_vector2(node.nodedef) || is_contrast_vector3(node.nodedef)) {
    const bool vector2 = is_contrast_vector2(node.nodedef);
    const bool scalar_parameters = contrast_uses_scalar_parameters(node.nodedef);
    const float *pivot_scalar = ctx.find(node.inputs, "pivot");
    const float *amount_scalar = ctx.find(node.inputs, "amount");
    const float2 *pivot_vector2 = ctx.find(node.vector2_inputs, "pivot");
    const float2 *amount_vector2 = ctx.find(node.vector2_inputs, "amount");
    const float3 *pivot_vector3 = ctx.find(node.vector3_inputs, "pivot");
    const float3 *amount_vector3 = ctx.find(node.vector3_inputs, "amount");
    if (scalar_parameters ?
            (pivot_scalar == nullptr || amount_scalar == nullptr) :
            (vector2 ? (pivot_vector2 == nullptr || amount_vector2 == nullptr) :
                       (pivot_vector3 == nullptr || amount_vector3 == nullptr)))
    {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing input 'pivot' or 'amount'");
    }
    SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
    input->name = node.name + ".input";
    if (vector2) {
      if (const auto value = node.vector2_inputs.find("in"); value != node.vector2_inputs.end())
      {
        input->set_vector(make_float3(value->second.x, value->second.y, 0.0f));
      }
    }
    else if (const auto value = node.vector3_inputs.find("in");
             value != node.vector3_inputs.end())
    {
      input->set_vector(value->second);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    if (vector2) {
      combine->set_z(0.0f);
    }
    lowered_nodes.emplace(input->name, input);
    for (const char *channel : {"X", "Y", "Z"}) {
      if (vector2 && channel[0] == 'Z') {
        continue;
      }
      const auto component = [channel](const float3 &value) {
        return channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z;
      };
      const auto component2 = [channel](const float2 &value) {
        return channel[0] == 'X' ? value.x : value.y;
      };
      const float pivot = scalar_parameters ? *pivot_scalar :
                          vector2           ? component2(*pivot_vector2) :
                                              component(*pivot_vector3);
      const float amount = scalar_parameters ? *amount_scalar :
                           vector2           ? component2(*amount_vector2) :
                                               component(*amount_vector3);
      MathNode *subtract = graph->create_node<MathNode>();
      subtract->name = node.name + "." + channel + ".subtract";
      subtract->set_math_type(NODE_MATH_SUBTRACT);
      subtract->set_value2(pivot);
      if (vector2) {
        if (const auto value = node.vector2_inputs.find("in");
            value != node.vector2_inputs.end())
        {
          subtract->set_value1(component2(value->second));
        }
      }
      else if (const auto value = node.vector3_inputs.find("in");
               value != node.vector3_inputs.end())
      {
        subtract->set_value1(component(value->second));
      }
      MathNode *multiply = graph->create_node<MathNode>();
      multiply->name = node.name + "." + channel + ".multiply";
      multiply->set_math_type(NODE_MATH_MULTIPLY);
      multiply->set_value2(amount);
      MathNode *add = graph->create_node<MathNode>();
      add->name = node.name + "." + channel;
      add->set_math_type(NODE_MATH_ADD);
      add->set_value2(pivot);
      lowered_nodes.emplace(subtract->name, subtract);
      lowered_nodes.emplace(multiply->name, multiply);
      lowered_nodes.emplace(add->name, add);
    }
    lowered = combine;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  if (is_contrast_float(node.nodedef)) {
    MathNode *subtract = graph->create_node<MathNode>();
    subtract->name = node.name + ".subtract";
    subtract->set_math_type(NODE_MATH_SUBTRACT);
    MathNode *multiply = graph->create_node<MathNode>();
    multiply->name = node.name + ".multiply";
    multiply->set_math_type(NODE_MATH_MULTIPLY);
    if (const auto amount = node.inputs.find("amount"); amount != node.inputs.end()) {
      multiply->set_value2(amount->second);
    }
    MathNode *add = graph->create_node<MathNode>();
    add->set_math_type(NODE_MATH_ADD);
    if (const auto pivot = node.inputs.find("pivot"); pivot != node.inputs.end()) {
      add->set_value2(pivot->second);
      subtract->set_value2(pivot->second);
    }
    if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
      subtract->set_value1(input->second);
    }
    lowered_nodes.emplace(subtract->name, subtract);
    lowered_nodes.emplace(multiply->name, multiply);
    lowered = add;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  /* Every registered id is handled above. */
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") has no color-transform creation handler");
}

/* Replaces this family's lower_nodes() connection-pass branches, in the
 * chain's own dispatch order. The chain carried a second, unreachable
 * contrast_color3 branch below the staying contrast_color4 one (the branch
 * here always matched first and continued); the reachable body is the one
 * reproduced. */
bool lower_connect_color_transform(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (is_contrast_float(node.nodedef)) {
    ShaderNode *subtract = ctx.require_lowered(node.name + ".subtract", node);
    ShaderNode *multiply = ctx.require_lowered(node.name + ".multiply", node);
    ShaderNode *add = ctx.require_lowered(node.name, node);
    if (subtract == nullptr || multiply == nullptr || add == nullptr) {
      return false;
    }
    for (const char *input_name : {"in", "pivot", "amount"}) {
      if (const auto input = node.links.find(input_name); input != node.links.end()) {
        ShaderOutput *source = ctx.resolve_output(input->second);
        if (input_name == string("in")) {
          graph->connect(source, subtract->input("Value1"));
        }
        else if (input_name == string("pivot")) {
          graph->connect(source, subtract->input("Value2"));
          graph->connect(source, add->input("Value2"));
        }
        else {
          graph->connect(source, multiply->input("Value2"));
        }
      }
    }
    graph->connect(subtract->output("Value"), multiply->input("Value1"));
    graph->connect(multiply->output("Value"), add->input("Value1"));
    return true;
  }

  if (is_contrast_color3(node.nodedef)) {
    ShaderNode *input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr) {
      return false;
    }
    const bool has_input_link = node.links.contains("in");
    if (const auto source = node.links.find("in"); source != node.links.end()) {
      graph->connect(ctx.resolve_output(source->second), input->input("Color"));
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderNode *subtract = ctx.require_lowered(node.name + "." + channel + ".subtract", node);
      ShaderNode *multiply = ctx.require_lowered(node.name + "." + channel + ".multiply", node);
      ShaderNode *add = ctx.require_lowered(node.name + "." + channel, node);
      if (subtract == nullptr || multiply == nullptr || add == nullptr) {
        return false;
      }
      if (has_input_link) {
        graph->connect(input->output(channel), subtract->input("Value1"));
      }
      graph->connect(subtract->output("Value"), multiply->input("Value1"));
      graph->connect(multiply->output("Value"), add->input("Value1"));
      graph->connect(add->output("Value"), combine->input(channel));
    }
    return true;
  }

  if (colortransform_is_color3(node.nodedef) || colortransform_is_color4(node.nodedef)) {
    const bool color4 = colortransform_is_color4(node.nodedef);
    ShaderNode *input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), input->input("Color"));
      if (color4) {
        ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
        if (alpha == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_color4_alpha(link->second), alpha->input("Value1"));
      }
    }

    bool stage_missing = false;
    const auto channel_source = [&](const char *channel) -> ShaderOutput * {
      ShaderOutput *source = input->output(channel);
      if (colortransform_uses_srgb_eotf(node.nodedef)) {
        const string prefix = node.name + "." + channel + ".srgb";
        ShaderNode *condition = ctx.require_lowered(prefix + ".condition", node);
        ShaderNode *linear = ctx.require_lowered(prefix + ".linear", node);
        ShaderNode *bias = ctx.require_lowered(prefix + ".bias", node);
        ShaderNode *maximum = ctx.require_lowered(prefix + ".max", node);
        ShaderNode *scale = ctx.require_lowered(prefix + ".scale", node);
        ShaderNode *power = ctx.require_lowered(prefix + ".power", node);
        ShaderNode *delta = ctx.require_lowered(prefix + ".delta", node);
        ShaderNode *product = ctx.require_lowered(prefix + ".product", node);
        ShaderNode *sum = ctx.require_lowered(prefix, node);
        if (condition == nullptr || linear == nullptr || bias == nullptr || maximum == nullptr ||
            scale == nullptr || power == nullptr || delta == nullptr || product == nullptr ||
            sum == nullptr)
        {
          stage_missing = true;
          return nullptr;
        }
        graph->connect(source, condition->input("Value1"));
        graph->connect(source, linear->input("Value1"));
        graph->connect(source, bias->input("Value1"));
        graph->connect(bias->output("Value"), maximum->input("Value1"));
        graph->connect(maximum->output("Value"), scale->input("Value1"));
        graph->connect(scale->output("Value"), power->input("Value1"));
        graph->connect(power->output("Value"), delta->input("Value1"));
        graph->connect(linear->output("Value"), delta->input("Value2"));
        graph->connect(delta->output("Value"), product->input("Value1"));
        graph->connect(condition->output("Value"), product->input("Value2"));
        graph->connect(linear->output("Value"), sum->input("Value1"));
        graph->connect(product->output("Value"), sum->input("Value2"));
        return sum->output("Value");
      }
      float gamma;
      if (colortransform_gamma(node.nodedef, &gamma)) {
        const string prefix = node.name + "." + channel + ".gamma";
        ShaderNode *maximum = ctx.require_lowered(prefix + ".max", node);
        ShaderNode *power = ctx.require_lowered(prefix, node);
        if (maximum == nullptr || power == nullptr) {
          stage_missing = true;
          return nullptr;
        }
        graph->connect(source, maximum->input("Value1"));
        graph->connect(maximum->output("Value"), power->input("Value1"));
        return power->output("Value");
      }
      return source;
    };

    float3 row0, row1, row2;
    ShaderOutput *transformed_red = nullptr;
    ShaderOutput *transformed_green = nullptr;
    ShaderOutput *transformed_blue = nullptr;
    if (colortransform_applies_matrix_after_gamma_or_srgb(node.nodedef) ||
        !colortransform_matrix(node.nodedef, &row0, &row1, &row2))
    {
      transformed_red = channel_source("Red");
      transformed_green = channel_source("Green");
      transformed_blue = channel_source("Blue");
      if (stage_missing) {
        return false;
      }
    }
    const auto transformed = [&](const char *channel) {
      return channel[0] == 'R' ? transformed_red :
             channel[0] == 'G' ? transformed_green :
                                 transformed_blue;
    };

    if (colortransform_matrix(node.nodedef, &row0, &row1, &row2)) {
      for (const auto &[output_channel, combine_input] :
           {std::pair{"Red", "Red"}, std::pair{"Green", "Green"}, std::pair{"Blue", "Blue"}})
      {
        const string prefix = node.name + ".matrix." + output_channel;
        for (const char *input_channel : {"Red", "Green", "Blue"}) {
          ShaderNode *multiply = ctx.require_lowered(prefix + "." + input_channel, node);
          if (multiply == nullptr) {
            return false;
          }
          graph->connect(colortransform_applies_matrix_after_gamma_or_srgb(node.nodedef) ?
                             transformed(input_channel) :
                             input->output(input_channel),
                         multiply->input("Value1"));
        }
        ShaderNode *add_rg = ctx.require_lowered(prefix + ".add_rg", node);
        ShaderNode *sum = ctx.require_lowered(prefix, node);
        ShaderNode *red = ctx.require_lowered(prefix + ".Red", node);
        ShaderNode *green = ctx.require_lowered(prefix + ".Green", node);
        ShaderNode *blue = ctx.require_lowered(prefix + ".Blue", node);
        if (add_rg == nullptr || sum == nullptr || red == nullptr || green == nullptr ||
            blue == nullptr)
        {
          return false;
        }
        graph->connect(red->output("Value"), add_rg->input("Value1"));
        graph->connect(green->output("Value"), add_rg->input("Value2"));
        graph->connect(add_rg->output("Value"), sum->input("Value1"));
        graph->connect(blue->output("Value"), sum->input("Value2"));
        graph->connect(sum->output("Value"), combine->input(combine_input));
      }
    }
    else {
      graph->connect(transformed_red, combine->input("Red"));
      graph->connect(transformed_green, combine->input("Green"));
      graph->connect(transformed_blue, combine->input("Blue"));
    }
    return true;
  }

  if (is_contrast_vector2(node.nodedef) || is_contrast_vector3(node.nodedef)) {
    const bool vector2 = is_contrast_vector2(node.nodedef);
    ShaderNode *input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto source = node.links.find("in"); source != node.links.end()) {
      graph->connect(ctx.resolve_output(source->second), input->input("Vector"));
    }
    for (const char *channel : {"X", "Y", "Z"}) {
      if (vector2 && channel[0] == 'Z') {
        continue;
      }
      ShaderNode *subtract = ctx.require_lowered(node.name + "." + channel + ".subtract", node);
      ShaderNode *multiply = ctx.require_lowered(node.name + "." + channel + ".multiply", node);
      ShaderNode *add = ctx.require_lowered(node.name + "." + channel, node);
      if (subtract == nullptr || multiply == nullptr || add == nullptr) {
        return false;
      }
      graph->connect(input->output(channel), subtract->input("Value1"));
      graph->connect(subtract->output("Value"), multiply->input("Value1"));
      graph->connect(multiply->output("Value"), add->input("Value1"));
      graph->connect(add->output("Value"), combine->input(channel));
    }
    return true;
  }

  if (is_contrast_vector4(node.nodedef)) {
    ShaderNode *input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr) {
      return false;
    }
    ShaderOutput *linked_w = nullptr;
    if (const auto source = node.links.find("in"); source != node.links.end()) {
      graph->connect(ctx.resolve_output(source->second), input->input("Vector"));
      linked_w = ctx.resolve_vector4_w(source->second);
    }
    for (const char *channel : {"X", "Y", "Z", "W"}) {
      ShaderNode *subtract = ctx.require_lowered(node.name + "." + channel + ".subtract", node);
      ShaderNode *multiply = ctx.require_lowered(node.name + "." + channel + ".multiply", node);
      ShaderNode *add = ctx.require_lowered(
          node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)), node);
      if (subtract == nullptr || multiply == nullptr || add == nullptr) {
        return false;
      }
      if (channel[0] == 'W') {
        if (linked_w) {
          graph->connect(linked_w, subtract->input("Value1"));
        }
      }
      else if (node.links.contains("in")) {
        graph->connect(input->output(channel), subtract->input("Value1"));
      }
      graph->connect(subtract->output("Value"), multiply->input("Value1"));
      graph->connect(multiply->output("Value"), add->input("Value1"));
      if (channel[0] != 'W') {
        graph->connect(add->output("Value"), combine->input(channel));
      }
    }
    return true;
  }

  /* Every registered id is handled above. */
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") has no color-transform connection handler");
}

/* Replaces this family's lowered_output() branches, reproducing per
 * (id, link.type) exactly what the chain returned, INCLUDING the generic
 * section tails its ids relied on: the Float tail "Value" (contrast_float had
 * no explicit branch), the Color3 tail "Color" (contrast_color3 and the color3
 * transforms likewise) and the Vector2 tail "Vector". A Vector3 link resolved
 * only through the membership term for contrast_vector3; a Color4 link only
 * through the colortransform_is_color4 membership term; a Vector4 link only
 * through the is_contrast_vector4 membership term; every other combination
 * fell through to the chain's trailing nullptr and keeps doing so. */
ShaderOutput *resolve_color_transform_output(const Link &link,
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
      return lowered->output("Value");
    case Type::Color3:
      return lowered->output("Color");
    case Type::Vector2:
      return lowered->output("Vector");
    case Type::Vector3:
      if (is_contrast_vector3(source.nodedef)) {
        return lowered->output("Vector");
      }
      return nullptr;
    case Type::Color4:
      if (colortransform_is_color4(source.nodedef)) {
        return lowered->output("Color");
      }
      return nullptr;
    case Type::Vector4:
      if (is_contrast_vector4(source.nodedef)) {
        return lowered->output("Vector");
      }
      return nullptr;
    default:
      return nullptr;
  }
}

/* Replaces the color4 colorspace transforms' terms in graph.cpp's
 * lowered_color4_alpha_output() trailing membership branch: each emits a
 * ".Alpha" pass-through MathNode in the creation pass. */
ShaderOutput *lowered_color_transform_color4_alpha(const Link &link,
                                                   const Node & /*source*/,
                                                   const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

/* Replaces the is_contrast_vector4 membership term of graph.cpp's
 * lowered_vector4_w_output() chain: the creation pass builds the ".W"
 * contrast stage's trailing add node. */
ShaderOutput *lowered_color_transform_vector4_w(const Link &link,
                                                const Node & /*source*/,
                                                const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_color_transform_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_color_transform,
                           lower_create_color_transform,
                           lower_connect_color_transform,
                           resolve_color_transform_output};
  /* The contrast transforms without a four-component sidecar and the color3
   * colorspace transforms. */
  for (const char *id : {contrast_float_id,
                         contrast_color3_id,
                         contrast_color3fa_id,
                         contrast_vector2_id,
                         contrast_vector2fa_id,
                         contrast_vector3_id,
                         contrast_vector3fa_id,
                         g18_rec709_to_lin_rec709_color3_id,
                         g22_rec709_to_lin_rec709_color3_id,
                         rec709_display_to_lin_rec709_color3_id,
                         acescg_to_lin_rec709_color3_id,
                         g22_ap1_to_lin_rec709_color3_id,
                         srgb_texture_to_lin_rec709_color3_id,
                         lin_adobergb_to_lin_rec709_color3_id,
                         adobergb_to_lin_rec709_color3_id,
                         srgb_displayp3_to_lin_rec709_color3_id,
                         lin_displayp3_to_lin_rec709_color3_id})
  {
    registry.add(id, handlers);
  }
  /* The color4 colorspace transforms own their alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_color_transform_color4_alpha;
  for (const char *id : {g18_rec709_to_lin_rec709_color4_id,
                         g22_rec709_to_lin_rec709_color4_id,
                         rec709_display_to_lin_rec709_color4_id,
                         acescg_to_lin_rec709_color4_id,
                         g22_ap1_to_lin_rec709_color4_id,
                         srgb_texture_to_lin_rec709_color4_id,
                         lin_adobergb_to_lin_rec709_color4_id,
                         adobergb_to_lin_rec709_color4_id,
                         srgb_displayp3_to_lin_rec709_color4_id,
                         lin_displayp3_to_lin_rec709_color4_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook between id groups: a stale
   * member would silently attach the previous group's hook. */
  handlers.lowered_color4_alpha = nullptr;
  /* The vector4 contrast pair owns its W sidecar. */
  handlers.lowered_vector4_w = lowered_color_transform_vector4_w;
  for (const char *id : {contrast_vector4_id, contrast_vector4fa_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
