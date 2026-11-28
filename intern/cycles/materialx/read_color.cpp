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

#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX color-family readers (see lower_color.cpp and
 * lower_color_transform.cpp for the family's lowering): the HSV/luminance/
 * compositing color operations, the colorspace transforms to lin_rec709, and
 * the contrast linear pivot transforms. The contrast color4 pair is
 * color4-sidecar family and stays in usdshade_reader.cpp. */
constexpr const char *luminance_color3_id = "ND_luminance_color3";
constexpr const char *luminance_color4_id = "ND_luminance_color4";
constexpr const char *saturate_color3_id = "ND_saturate_color3";
constexpr const char *saturate_color4_id = "ND_saturate_color4";
constexpr const char *hsvadjust_color3_id = "ND_hsvadjust_color3";
constexpr const char *hsvadjust_color4_id = "ND_hsvadjust_color4";
constexpr const char *colorcorrect_color3_id = "ND_colorcorrect_color3";
constexpr const char *colorcorrect_color4_id = "ND_colorcorrect_color4";
constexpr const char *rgbtohsv_color3_id = "ND_rgbtohsv_color3";
constexpr const char *rgbtohsv_color4_id = "ND_rgbtohsv_color4";
constexpr const char *hsvtorgb_color3_id = "ND_hsvtorgb_color3";
constexpr const char *hsvtorgb_color4_id = "ND_hsvtorgb_color4";
constexpr const char *premult_color4_id = "ND_premult_color4";
constexpr const char *unpremult_color4_id = "ND_unpremult_color4";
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
 * copy below; its branches are color4-sidecar family and stay in
 * usdshade_reader.cpp. */
constexpr const char *contrast_color4fa_id = "ND_contrast_color4FA";

/* Family-local copies: usdshade_reader.cpp keeps its own is_contrast_color4
 * and contrast_uses_scalar_parameters for the staying sidecar contrast_color4
 * branch. */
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

bool is_premult_unpremult_color4(const string &nodedef)
{
  return nodedef == premult_color4_id || nodedef == unpremult_color4_id;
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

/* Moved with the family: both callers are the hsvadjust color3/color4 arms. */
bool read_hsvadjust_linked_amount(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  Graph *graph,
                                  Node *node,
                                  const int depth,
                                  string *error_message)
{
  const pxr::UsdShadeInput amount = source_shader.GetInput(pxr::TfToken("amount"));
  if (!amount || !amount.HasConnectedSource()) {
    return true;
  }
  if (!core_is_usd_vector3_type(amount.GetTypeName()) ||
      amount.GetAttr().GetNumTimeSamples() != 0 ||
      core_composed_connection_count(amount.GetAttr()) != 1)
  {
    core_set_error(error_message, nodedef + " requires a single connected vector3 'amount'");
    return false;
  }
  Link link;
  std::unordered_set<string> active_vector3_shaders;
  if (!core_read_vector3_output(
          amount, graph, &link, &active_vector3_shaders, depth + 1, error_message))
  {
    return false;
  }
  node->links["amount"] = link;
  return true;
}

/* Replaces the contrast_vector4 branch of the Vector4 chain (the chain's
 * finish() bookkeeping is applied by the dispatch hook; the chain recorded
 * the produced node in emitted_shaders at this position, reproduced here). */
bool read_vector4_color_shader(const pxr::UsdShadeShader &source_shader,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  const bool scalar_parameters = contrast_uses_scalar_parameters(nodedef);
  Node contrast;
  contrast.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  contrast.nodedef = nodedef;
  for (const char *input_name : {"pivot", "amount"}) {
    const pxr::UsdShadeInput parameter = source_shader.GetInput(pxr::TfToken(input_name));
    if (!parameter) {
      if (scalar_parameters) {
        contrast.inputs[input_name] = input_name[0] == 'p' ? 0.5f : 1.0f;
      }
      else {
        contrast.vector4_inputs[input_name] = make_float4(input_name[0] == 'p' ? 0.5f : 1.0f);
      }
      continue;
    }
    if (parameter.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal parameter inputs");
      return false;
    }
    if (scalar_parameters) {
      float value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float || !parameter.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
      contrast.inputs[input_name] = value;
    }
    else {
      pxr::GfVec4f value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float4 || !parameter.Get(&value) ||
          !core_color4_is_finite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector4 input '" + input_name + "'");
        return false;
      }
      contrast.vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
  if (!input) {
    contrast.vector4_inputs["in"] = zero_float4();
  }
  else if (input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
    core_set_error(ctx.error_message, nodedef + " requires vector4 input 'in'");
    return false;
  }
  else if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector4_output(input,
                                  graph,
                                  &link,
                                  ctx.active_shaders,
                                  ctx.emitted_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    contrast.links["in"] = link;
  }
  else {
    pxr::GfVec4f value;
    if (!input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected vector4 input 'in'");
      return false;
    }
    contrast.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Float4)
  {
    core_set_error(ctx.error_message, nodedef + " requires Float4 output 'out'");
    return false;
  }
  contrast.outputs["out"] = Type::Vector4;
  *result = {contrast.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, contrast.name);
  graph->nodes.push_back(std::move(contrast));
  return true;
}

/* Replaces this family's Color4 chain branches, in the chain's own dispatch
 * order; every branch recorded the produced node in emitted_shaders. */
bool read_color4_color_shader(const pxr::UsdShadeShader &source_shader,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;

  if (is_premult_unpremult_color4(nodedef)) {
    Node node;
    node.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    node.nodedef = nodedef;
    const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
    if (!value_input) {
      /* stdlib_defs.mtlx gives premult/unpremult a typed color4 default of
       * (0, 0, 0, 1). Canonical USD may omit the default-valued input entirely;
       * fold that literal here instead of rejecting an otherwise valid graph as
       * missing a connected source. */
      node.float4_inputs["in"] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    else if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
      return false;
    }
    else if (value_input.HasConnectedSource()) {
      Link link;
      if (!core_read_color4_output(value_input,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      node.links["in"] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!value_input.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color4 input 'in'");
        return false;
      }
      node.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    node.outputs["out"] = Type::Color4;
    *result = {node.name, "out", Type::Color4};
    ctx.emitted_shaders->emplace(shader_path, node.name);
    graph->nodes.push_back(std::move(node));
    return true;
  }

  if (nodedef == saturate_color4_id) {
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    Node saturate;
    saturate.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    saturate.nodedef = nodedef;
    if (!input) {
      saturate.float4_inputs["in"] = zero_float4();
    }
    else if (input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
      return false;
    }
    else if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_color4_output(input,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      saturate.links["in"] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!input.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color4 input 'in'");
        return false;
      }
      saturate.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    const pxr::UsdShadeInput amount = source_shader.GetInput(pxr::TfToken("amount"));
    float amount_value = 1.0f;
    if (amount &&
        (amount.GetTypeName() != pxr::SdfValueTypeNames->Float || amount.HasConnectedSource() ||
         !amount.Get(&amount_value) || !std::isfinite(amount_value)))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal finite float input 'amount'");
      return false;
    }
    const pxr::UsdShadeInput coefficients_input = source_shader.GetInput(
        pxr::TfToken("lumacoeffs"));
    pxr::GfVec3f coefficients(0.2722287f, 0.6740818f, 0.0536895f);
    if (coefficients_input &&
        (coefficients_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
         coefficients_input.HasConnectedSource() || !coefficients_input.Get(&coefficients) ||
         !std::isfinite(coefficients[0]) || !std::isfinite(coefficients[1]) ||
         !std::isfinite(coefficients[2]) ||
         !coefficients_input.GetAttr().GetColorSpace().IsEmpty()))
    {
      core_set_error(
          ctx.error_message,
          nodedef + " requires literal finite color-space-independent color3 'lumacoeffs'");
      return false;
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Color4f)
    {
      core_set_error(ctx.error_message, nodedef + " requires Color4f output 'out'");
      return false;
    }
    saturate.inputs["amount"] = amount_value;
    saturate.color3_inputs["lumacoeffs"] = make_float3(
        coefficients[0], coefficients[1], coefficients[2]);
    saturate.outputs["out"] = Type::Color4;
    *result = {saturate.name, "out", Type::Color4};
    ctx.emitted_shaders->emplace(shader_path, saturate.name);
    graph->nodes.push_back(std::move(saturate));
    return true;
  }

  if (nodedef == rgbtohsv_color4_id || nodedef == hsvtorgb_color4_id ||
      nodedef == hsvadjust_color4_id)
  {
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    if ((!input && nodedef != hsvadjust_color4_id) ||
        (input && input.GetTypeName() != pxr::SdfValueTypeNames->Color4f))
    {
      core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
      return false;
    }
    Node conversion;
    conversion.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    conversion.nodedef = nodedef;
    if (!input) {
      conversion.float4_inputs["in"] = zero_float4();
    }
    else if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_color4_output(input,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      conversion.links["in"] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!input.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color4 input 'in'");
        return false;
      }
      conversion.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    if (nodedef == hsvadjust_color4_id &&
        !read_hsvadjust_linked_amount(
            source_shader, nodedef, graph, &conversion, ctx.depth, ctx.error_message))
    {
      return false;
    }
    if (nodedef == hsvadjust_color4_id && !conversion.links.contains("amount")) {
      const pxr::UsdShadeInput amount = source_shader.GetInput(pxr::TfToken("amount"));
      pxr::GfVec3f value(0.0f, 1.0f, 1.0f);
      if (amount &&
          (!core_is_usd_vector3_type(amount.GetTypeName()) || amount.HasConnectedSource() ||
           !amount.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
           !std::isfinite(value[2])))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector3 input 'amount'");
        return false;
      }
      conversion.vector3_inputs["amount"] = make_float3(value[0], value[1], value[2]);
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Color4f)
    {
      core_set_error(ctx.error_message, nodedef + " requires Color4f output 'out'");
      return false;
    }
    conversion.outputs["out"] = Type::Color4;
    *result = {conversion.name, "out", Type::Color4};
    ctx.emitted_shaders->emplace(shader_path, conversion.name);
    graph->nodes.push_back(std::move(conversion));
    return true;
  }

  if (nodedef == colorcorrect_color4_id) {
    Node colorcorrect;
    colorcorrect.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    colorcorrect.nodedef = nodedef;
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    if (!input) {
      colorcorrect.float4_inputs["in"] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
    }
    else if (input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
      return false;
    }
    else if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_color4_output(input,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      colorcorrect.links["in"] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!input.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color4 input 'in'");
        return false;
      }
      colorcorrect.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    const auto parameter_default = [](const char *name) {
      return string(name) == "saturation" || string(name) == "gamma" || string(name) == "gain" ||
                     string(name) == "contrast" ?
                 1.0f :
             string(name) == "contrastpivot" ? 0.5f :
                                               0.0f;
    };
    for (const char *name :
         {"hue", "saturation", "gamma", "lift", "gain", "contrast", "contrastpivot", "exposure"})
    {
      const pxr::UsdShadeInput parameter = source_shader.GetInput(pxr::TfToken(name));
      float value = parameter_default(name);
      if (parameter &&
          (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float ||
           parameter.HasConnectedSource() || !parameter.Get(&value) || !std::isfinite(value)))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + name + "'");
        return false;
      }
      /* lower() already builds Cycles' GammaNode with set_gamma(1/gamma), the
       * reciprocal MaterialX's colorcorrect uses (its NG_colorcorrect_* graph
       * routes gamma through an internal `range` node). Arbitrary gamma has
       * therefore been supported all along and only this gate refused it.
       * Zero stays rejected -- the exponent is its reciprocal. */
      if (string(name) == "gamma" && (!std::isfinite(value) || value == 0.0f)) {
        core_set_error(ctx.error_message, nodedef + " requires a literal finite non-zero gamma");
        return false;
      }
      colorcorrect.inputs[name] = value;
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Color4f)
    {
      core_set_error(ctx.error_message, nodedef + " requires Color4f output 'out'");
      return false;
    }
    colorcorrect.outputs["out"] = Type::Color4;
    *result = {colorcorrect.name, "out", Type::Color4};
    ctx.emitted_shaders->emplace(shader_path, colorcorrect.name);
    graph->nodes.push_back(std::move(colorcorrect));
    return true;
  }

  if (nodedef == luminance_color4_id) {
    const pxr::UsdShadeInput coefficients_input = source_shader.GetInput(
        pxr::TfToken("lumacoeffs"));
    pxr::GfVec3f coefficients(0.2722287f, 0.6740818f, 0.0536895f);
    if (coefficients_input &&
        (coefficients_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
         coefficients_input.HasConnectedSource() || !coefficients_input.Get(&coefficients) ||
         !std::isfinite(coefficients[0]) || !std::isfinite(coefficients[1]) ||
         !std::isfinite(coefficients[2]) ||
         !coefficients_input.GetAttr().GetColorSpace().IsEmpty()))
    {
      core_set_error(ctx.error_message,
                     "ND_luminance_color4 requires literal finite color-space-independent color3 "
                     "'lumacoeffs'");
      return false;
    }
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    if (input && input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(ctx.error_message, "ND_luminance_color4 requires color4 input 'in'");
      return false;
    }
    Node luminance;
    luminance.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    luminance.nodedef = nodedef;
    if (!input) {
      luminance.float4_inputs["in"] = zero_float4();
    }
    else if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_color4_output(input,
                                   graph,
                                   &link,
                                   ctx.active_shaders,
                                   ctx.emitted_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      luminance.links["in"] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!input.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color4 input 'in'");
        return false;
      }
      luminance.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    luminance.color3_inputs["lumacoeffs"] = make_float3(
        coefficients[0], coefficients[1], coefficients[2]);
    luminance.outputs["out"] = Type::Color4;
    *result = {luminance.name, "out", Type::Color4};
    ctx.emitted_shaders->emplace(shader_path, luminance.name);
    graph->nodes.push_back(std::move(luminance));
    return true;
  }

  /* colortransform_is_color4(nodedef). */
  const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
    core_set_error(ctx.error_message, nodedef + " requires color4 input 'in'");
    return false;
  }
  Link color;
  if (input.HasConnectedSource()) {
    if (!core_read_color4_output(input,
                                 graph,
                                 result,
                                 ctx.active_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    color = *result;
  }
  Node transform;
  transform.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  transform.nodedef = nodedef;
  if (input.HasConnectedSource()) {
    transform.links["in"] = color;
  }
  else {
    pxr::GfVec4f value;
    if (!input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected color4 input 'in'");
      return false;
    }
    transform.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  transform.outputs["out"] = Type::Color4;
  *result = {transform.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, transform.name);
  graph->nodes.push_back(std::move(transform));
  return true;
}

/* Replaces this family's Color3 chain branches, in the chain's own dispatch
 * order. These branches commit their own node and do not record in an
 * emitted-shaders map at the dispatch position (the chain keeps none there). */
bool read_color3_color_shader(const pxr::UsdShadeShader &source_shader,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;

  if (nodedef == luminance_color3_id) {
    const pxr::UsdShadeInput coefficients_input = source_shader.GetInput(
        pxr::TfToken("lumacoeffs"));
    pxr::GfVec3f coefficients(0.2722287f, 0.6740818f, 0.0536895f);
    if (coefficients_input &&
        (coefficients_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
         coefficients_input.HasConnectedSource() || !coefficients_input.Get(&coefficients) ||
         !std::isfinite(coefficients[0]) || !std::isfinite(coefficients[1]) ||
         !std::isfinite(coefficients[2]) ||
         !coefficients_input.GetAttr().GetColorSpace().IsEmpty()))
    {
      core_set_error(ctx.error_message,
                     "ND_luminance_color3 requires literal finite color-space-independent color3 "
                     "'lumacoeffs'");
      return false;
    }
    Node luminance;
    luminance.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    luminance.nodedef = nodedef;
    if (!source_shader.GetInput(pxr::TfToken("in"))) {
      luminance.color3_inputs["in"] = zero_float3();
    }
    else if (!core_read_color3_operand(source_shader,
                                       nodedef,
                                       "in",
                                       graph,
                                       &luminance,
                                       ctx.active_shaders,
                                       ctx.emitted_color4_shaders,
                                       ctx.depth + 1,
                                       ctx.error_message))
    {
      return false;
    }
    luminance.color3_inputs["lumacoeffs"] = make_float3(
        coefficients[0], coefficients[1], coefficients[2]);
    luminance.outputs["out"] = Type::Color3;
    *result = {luminance.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(luminance));
    return true;
  }

  if (nodedef == saturate_color3_id) {
    Node saturate;
    saturate.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    saturate.nodedef = nodedef;
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    if (!input) {
      saturate.color3_inputs["in"] = zero_float3();
    }
    else if (!core_read_color3_operand(source_shader,
                                       nodedef,
                                       "in",
                                       graph,
                                       &saturate,
                                       ctx.active_shaders,
                                       ctx.emitted_color4_shaders,
                                       ctx.depth + 1,
                                       ctx.error_message))
    {
      return false;
    }
    const pxr::UsdShadeInput amount = source_shader.GetInput(pxr::TfToken("amount"));
    float amount_value = 1.0f;
    if (amount &&
        (amount.GetTypeName() != pxr::SdfValueTypeNames->Float || amount.HasConnectedSource() ||
         !amount.Get(&amount_value) || !std::isfinite(amount_value)))
    {
      core_set_error(ctx.error_message, nodedef + " requires literal finite float input 'amount'");
      return false;
    }
    const pxr::UsdShadeInput coefficients_input = source_shader.GetInput(
        pxr::TfToken("lumacoeffs"));
    pxr::GfVec3f coefficients(0.2722287f, 0.6740818f, 0.0536895f);
    if (coefficients_input &&
        (coefficients_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
         coefficients_input.HasConnectedSource() || !coefficients_input.Get(&coefficients) ||
         !std::isfinite(coefficients[0]) || !std::isfinite(coefficients[1]) ||
         !std::isfinite(coefficients[2]) ||
         !coefficients_input.GetAttr().GetColorSpace().IsEmpty()))
    {
      core_set_error(
          ctx.error_message,
          nodedef + " requires literal finite color-space-independent color3 'lumacoeffs'");
      return false;
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Color3f)
    {
      core_set_error(ctx.error_message, nodedef + " requires Color3f output 'out'");
      return false;
    }
    saturate.inputs["amount"] = amount_value;
    saturate.color3_inputs["lumacoeffs"] = make_float3(
        coefficients[0], coefficients[1], coefficients[2]);
    saturate.outputs["out"] = Type::Color3;
    *result = {saturate.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(saturate));
    return true;
  }

  if (nodedef == rgbtohsv_color3_id || nodedef == hsvtorgb_color3_id ||
      nodedef == hsvadjust_color3_id)
  {
    Node conversion;
    conversion.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    conversion.nodedef = nodedef;
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    if (!input && nodedef == hsvadjust_color3_id) {
      conversion.color3_inputs["in"] = zero_float3();
    }
    else if (!core_read_color3_operand(source_shader,
                                       nodedef,
                                       "in",
                                       graph,
                                       &conversion,
                                       ctx.active_shaders,
                                       ctx.emitted_color4_shaders,
                                       ctx.depth + 1,
                                       ctx.error_message))
    {
      return false;
    }
    if (nodedef == hsvadjust_color3_id &&
        !read_hsvadjust_linked_amount(
            source_shader, nodedef, graph, &conversion, ctx.depth, ctx.error_message))
    {
      return false;
    }
    if (nodedef == hsvadjust_color3_id && !conversion.links.contains("amount")) {
      const pxr::UsdShadeInput amount = source_shader.GetInput(pxr::TfToken("amount"));
      pxr::GfVec3f value(0.0f, 1.0f, 1.0f);
      if (amount &&
          (!core_is_usd_vector3_type(amount.GetTypeName()) || amount.HasConnectedSource() ||
           !amount.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
           !std::isfinite(value[2])))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector3 input 'amount'");
        return false;
      }
      conversion.vector3_inputs["amount"] = make_float3(value[0], value[1], value[2]);
    }
    conversion.outputs["out"] = Type::Color3;
    *result = {conversion.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(conversion));
    return true;
  }

  if (nodedef == colorcorrect_color3_id) {
    Node colorcorrect;
    colorcorrect.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    colorcorrect.nodedef = nodedef;
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
    if (!input) {
      colorcorrect.color3_inputs["in"] = make_float3(1.0f, 1.0f, 1.0f);
    }
    else if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      core_set_error(ctx.error_message, nodedef + " requires color3 input 'in'");
      return false;
    }
    else if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_color_output(input,
                                  graph,
                                  &link,
                                  ctx.active_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      colorcorrect.links["in"] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected color3 input 'in'");
        return false;
      }
      colorcorrect.color3_inputs["in"] = make_float3(value[0], value[1], value[2]);
    }
    const auto parameter_default = [](const char *name) {
      return string(name) == "saturation" || string(name) == "gamma" || string(name) == "gain" ||
                     string(name) == "contrast" ?
                 1.0f :
             string(name) == "contrastpivot" ? 0.5f :
                                               0.0f;
    };
    for (const char *name :
         {"hue", "saturation", "gamma", "lift", "gain", "contrast", "contrastpivot", "exposure"})
    {
      const pxr::UsdShadeInput parameter = source_shader.GetInput(pxr::TfToken(name));
      float value = parameter_default(name);
      if (parameter &&
          (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float ||
           parameter.HasConnectedSource() || !parameter.Get(&value) || !std::isfinite(value)))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + name + "'");
        return false;
      }
      /* lower() already builds Cycles' GammaNode with set_gamma(1/gamma), the
       * reciprocal MaterialX's colorcorrect uses (its NG_colorcorrect_* graph
       * routes gamma through an internal `range` node). Arbitrary gamma has
       * therefore been supported all along and only this gate refused it.
       * Zero stays rejected -- the exponent is its reciprocal. */
      if (string(name) == "gamma" && (!std::isfinite(value) || value == 0.0f)) {
        core_set_error(ctx.error_message, nodedef + " requires a literal finite non-zero gamma");
        return false;
      }
      colorcorrect.inputs[name] = value;
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Color3f)
    {
      core_set_error(ctx.error_message, nodedef + " requires Color3f output 'out'");
      return false;
    }
    colorcorrect.outputs["out"] = Type::Color3;
    *result = {colorcorrect.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(colorcorrect));
    return true;
  }

  if (colortransform_is_color3(nodedef)) {
    Node transform;
    transform.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    transform.nodedef = nodedef;
    if (!core_read_color3_operand(source_shader,
                                  nodedef,
                                  "in",
                                  graph,
                                  &transform,
                                  ctx.active_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    transform.outputs["out"] = Type::Color3;
    *result = {transform.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(transform));
    return true;
  }

  /* is_contrast_color3(nodedef). */
  const bool scalar_parameters = contrast_uses_scalar_parameters(nodedef);
  Node contrast;
  contrast.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  contrast.nodedef = nodedef;
  for (const char *input_name : {"pivot", "amount"}) {
    const pxr::UsdShadeInput parameter = source_shader.GetInput(pxr::TfToken(input_name));
    if (!parameter) {
      if (scalar_parameters) {
        contrast.inputs[input_name] = input_name[0] == 'p' ? 0.5f : 1.0f;
      }
      else {
        contrast.color3_inputs[input_name] = make_float3(input_name[0] == 'p' ? 0.5f : 1.0f);
      }
      continue;
    }
    if (parameter.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal parameter inputs");
      return false;
    }
    if (scalar_parameters) {
      float value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float || !parameter.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + input_name + "'");
        return false;
      }
      contrast.inputs[input_name] = value;
    }
    else {
      pxr::GfVec3f value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Color3f || !parameter.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite color3 input '" + input_name + "'");
        return false;
      }
      contrast.color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
    }
  }
  const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
  if (!input) {
    contrast.color3_inputs["in"] = zero_float3();
  }
  else if (!core_read_color3_operand(source_shader,
                                     nodedef,
                                     "in",
                                     graph,
                                     &contrast,
                                     ctx.active_shaders,
                                     ctx.emitted_color4_shaders,
                                     ctx.depth + 1,
                                     ctx.error_message))
  {
    return false;
  }
  contrast.outputs["out"] = Type::Color3;
  *result = {contrast.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(contrast));
  return true;
}

/* Replaces the contrast_vector2 else-if arm of the Vector2 chain's recorded
 * node section, reproducing the chain's node preamble and shared commit
 * tail. */
bool read_vector2_color_shader(const pxr::UsdShadeShader &source,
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

  const bool scalar_parameters = contrast_uses_scalar_parameters(nodedef);
  for (const char *name : {"pivot", "amount"}) {
    const pxr::UsdShadeInput parameter = source.GetInput(pxr::TfToken(name));
    if (!parameter) {
      if (scalar_parameters) {
        node.inputs[name] = name[0] == 'p' ? 0.5f : 1.0f;
      }
      else {
        node.vector2_inputs[name] = make_float2(name[0] == 'p' ? 0.5f : 1.0f);
      }
      continue;
    }
    if (parameter.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal parameter inputs");
      return false;
    }
    if (scalar_parameters) {
      float value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float || !parameter.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + name + "'");
        return false;
      }
      node.inputs[name] = value;
    }
    else {
      pxr::GfVec2f value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float2 || !parameter.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector2 input '" + name + "'");
        return false;
      }
      node.vector2_inputs[name] = make_float2(value[0], value[1]);
    }
  }
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input) {
    node.vector2_inputs["in"] = make_float2(0.0f);
  }
  else if (!core_read_vector2_operand(
               source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
               ctx.error_message))
  {
    return false;
  }
  /* The chain's shared commit tail. */
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Replaces the contrast_float else-if arm of the Float chain's recorded
 * section, reproducing the chain's node preamble and its memoizing shared
 * tail through the P2 float_emitted members. */
bool read_float_color_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;

  for (const char *input_name : {"pivot", "amount"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(input_name));
    if (!value_input) {
      node.inputs[input_name] = input_name[0] == 'p' ? 0.5f : 1.0f;
      continue;
    }
    if (!core_read_float_operand(source,
                                 nodedef,
                                 input_name,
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
  }
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input) {
    node.inputs["in"] = 0.0f;
  }
  else if (!core_read_float_operand(source,
                                    nodedef,
                                    "in",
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
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* Replaces the contrast_vector3 else-if arm of the Vector3 chain's recorded
 * node section, reproducing the chain's node preamble and shared commit
 * tail. */
bool read_vector3_color_shader(const pxr::UsdShadeShader &source,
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

  const bool scalar_parameters = contrast_uses_scalar_parameters(nodedef);
  for (const char *name : {"pivot", "amount"}) {
    const pxr::UsdShadeInput parameter = source.GetInput(pxr::TfToken(name));
    if (!parameter) {
      if (scalar_parameters) {
        node.inputs[name] = name[0] == 'p' ? 0.5f : 1.0f;
      }
      else {
        node.vector3_inputs[name] = make_float3(name[0] == 'p' ? 0.5f : 1.0f);
      }
      continue;
    }
    if (parameter.HasConnectedSource()) {
      core_set_error(ctx.error_message, nodedef + " requires literal parameter inputs");
      return false;
    }
    if (scalar_parameters) {
      float value;
      if (parameter.GetTypeName() != pxr::SdfValueTypeNames->Float || !parameter.Get(&value) ||
          !std::isfinite(value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite float input '" + name + "'");
        return false;
      }
      node.inputs[name] = value;
    }
    else {
      pxr::GfVec3f value;
      if (!core_is_usd_vector3_type(parameter.GetTypeName()) || !parameter.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector3 input '" + name + "'");
        return false;
      }
      node.vector3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
  }
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (!input) {
    node.vector3_inputs["in"] = zero_float3();
  }
  else if (!core_read_vector3_operand(
               source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
               ctx.error_message))
  {
    return false;
  }
  /* The chain's shared commit tail. */
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The one dispatch entry for the family's 43 registered ids. Each chain arm
 * admits exactly the ids the old chain branch handled; a (nodedef,
 * output_type) combination with no old branch reproduces that chain's
 * unsupported-node tail verbatim (every registered id intercepts all eight
 * typed chains). */
bool read_color(const pxr::UsdShadeShader &source,
                const string &nodedef,
                const string &shader_path,
                const Type output_type,
                const ReadContext &ctx,
                Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (is_contrast_vector4(nodedef)) {
        return read_vector4_color_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (is_premult_unpremult_color4(nodedef) || nodedef == saturate_color4_id ||
          nodedef == rgbtohsv_color4_id || nodedef == hsvtorgb_color4_id ||
          nodedef == hsvadjust_color4_id || nodedef == colorcorrect_color4_id ||
          nodedef == luminance_color4_id || colortransform_is_color4(nodedef))
      {
        return read_color4_color_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == luminance_color3_id || nodedef == saturate_color3_id ||
          nodedef == rgbtohsv_color3_id || nodedef == hsvtorgb_color3_id ||
          nodedef == hsvadjust_color3_id || nodedef == colorcorrect_color3_id ||
          colortransform_is_color3(nodedef) || is_contrast_color3(nodedef))
      {
        return read_color3_color_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (is_contrast_vector2(nodedef)) {
        return read_vector2_color_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (is_contrast_float(nodedef)) {
        return read_float_color_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (is_contrast_vector3(nodedef)) {
        return read_vector3_color_shader(source, nodedef, shader_path, ctx, result);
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

void register_color_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_color};
  for (const char *id : {luminance_color3_id,
                         luminance_color4_id,
                         saturate_color3_id,
                         saturate_color4_id,
                         hsvadjust_color3_id,
                         hsvadjust_color4_id,
                         colorcorrect_color3_id,
                         colorcorrect_color4_id,
                         rgbtohsv_color3_id,
                         rgbtohsv_color4_id,
                         hsvtorgb_color3_id,
                         hsvtorgb_color4_id,
                         premult_color4_id,
                         unpremult_color4_id,
                         g18_rec709_to_lin_rec709_color3_id,
                         g18_rec709_to_lin_rec709_color4_id,
                         g22_rec709_to_lin_rec709_color3_id,
                         g22_rec709_to_lin_rec709_color4_id,
                         rec709_display_to_lin_rec709_color3_id,
                         rec709_display_to_lin_rec709_color4_id,
                         acescg_to_lin_rec709_color3_id,
                         acescg_to_lin_rec709_color4_id,
                         g22_ap1_to_lin_rec709_color3_id,
                         g22_ap1_to_lin_rec709_color4_id,
                         srgb_texture_to_lin_rec709_color3_id,
                         srgb_texture_to_lin_rec709_color4_id,
                         lin_adobergb_to_lin_rec709_color3_id,
                         lin_adobergb_to_lin_rec709_color4_id,
                         adobergb_to_lin_rec709_color3_id,
                         adobergb_to_lin_rec709_color4_id,
                         srgb_displayp3_to_lin_rec709_color3_id,
                         srgb_displayp3_to_lin_rec709_color4_id,
                         lin_displayp3_to_lin_rec709_color3_id,
                         lin_displayp3_to_lin_rec709_color4_id,
                         contrast_float_id,
                         contrast_color3_id,
                         contrast_color3fa_id,
                         contrast_vector2_id,
                         contrast_vector2fa_id,
                         contrast_vector3_id,
                         contrast_vector3fa_id,
                         contrast_vector4_id,
                         contrast_vector4fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
