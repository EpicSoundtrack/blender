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

/* MaterialX color operations (see lower_color_transform.cpp for the family's
 * colorspace-transform and contrast siblings): luminance, saturate, hsvadjust,
 * colorcorrect and the RGB<->HSV conversions in color3 and color4, plus the
 * color4 premult/unpremult alpha-compositing pair. */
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

/* Family-local copies: graph.cpp keeps its own predicates for the shared
 * float4 literal-payload admission allow-list, which inspects nodes of any
 * nodedef before the registry hook. */
bool is_color4_rgb_hsv_conversion(const string &nodedef)
{
  return nodedef == rgbtohsv_color4_id || nodedef == hsvtorgb_color4_id;
}

bool is_luminance_color4(const string &nodedef)
{
  return nodedef == luminance_color4_id;
}

bool is_premult_unpremult_color4(const string &nodedef)
{
  return nodedef == premult_color4_id || nodedef == unpremult_color4_id;
}

bool is_luminance_color3(const string &nodedef)
{
  return nodedef == luminance_color3_id;
}

bool is_saturate(const string &nodedef)
{
  return nodedef == saturate_color3_id || nodedef == saturate_color4_id;
}

bool is_hsvadjust(const string &nodedef)
{
  return nodedef == hsvadjust_color3_id || nodedef == hsvadjust_color4_id;
}

bool is_colorcorrect(const string &nodedef)
{
  return nodedef == colorcorrect_color3_id || nodedef == colorcorrect_color4_id;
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
float color4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'R') {
    return value.x;
  }
  if (channel[0] == 'G') {
    return value.y;
  }
  return value.z;
}

/* Replaces this family's validate() chain branches, in the chain's own
 * dispatch order. */
bool validate_color(const Node &node, const ValidateContext &ctx)
{
  if (is_premult_unpremult_color4(node.nodedef)) {
    const auto output = node.outputs.find("out");
    const auto input = node.links.find("in");
    const auto literal = node.float4_inputs.find("in");
    if ((input == node.links.end()) == (literal == node.float4_inputs.end()) ||
        (input != node.links.end() && !ctx.valid_link(input->second, Type::Color4)) ||
        (literal != node.float4_inputs.end() && !ctx.finite(literal->second)) ||
        node.links.size() != size_t(input != node.links.end()) ||
        node.float4_inputs.size() != size_t(literal != node.float4_inputs.end()) ||
        output == node.outputs.end() || output->second != Type::Color4 ||
        node.outputs.size() != 1 || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == rgbtohsv_color3_id || node.nodedef == hsvtorgb_color3_id) {
    const auto input = node.color3_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    if ((input == node.color3_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.color3_inputs.end() && !ctx.finite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Color3)) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        node.color3_inputs.size() != (input == node.color3_inputs.end() ? 0 : 1) ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        output == node.outputs.end() || output->second != Type::Color3 ||
        node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_color4_rgb_hsv_conversion(node.nodedef)) {
    const auto input = node.float4_inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    if ((input == node.float4_inputs.end()) == (input_link == node.links.end()) ||
        (input != node.float4_inputs.end() && !color4_has_finite_components(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Color4)) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        node.float4_inputs.size() != (input == node.float4_inputs.end() ? 0 : 1) ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Color4 || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_luminance_color3(node.nodedef) || is_luminance_color4(node.nodedef) ||
      is_saturate(node.nodedef) || is_hsvadjust(node.nodedef))
  {
    const bool color4 = is_luminance_color4(node.nodedef) ||
                        node.nodedef == saturate_color4_id ||
                        node.nodedef == hsvadjust_color4_id;
    const bool saturate = is_saturate(node.nodedef);
    const bool hsvadjust = is_hsvadjust(node.nodedef);
    const bool input_literal = color4 ? node.float4_inputs.contains("in") :
                                        node.color3_inputs.contains("in");
    const auto input_link = node.links.find("in");
    const auto coefficients = node.color3_inputs.find("lumacoeffs");
    const auto amount = node.inputs.find("amount");
    const auto amount_vector = node.vector3_inputs.find("amount");
    /* hsvadjust 'amount' may be a connected vector3 (measured support). */
    const auto amount_link = node.links.find("amount");
    const bool amount_linked = hsvadjust && amount_link != node.links.end();
    const auto output = node.outputs.find("out");
    /* Checked reads of the literal 'in' payload the admission expression
     * consumes after proving it present. */
    const float4 *literal_color4 = ctx.find(node.float4_inputs, "in");
    const float3 *literal_color3 = ctx.find(node.color3_inputs, "in");
    if (input_literal == (input_link != node.links.end()) ||
        (amount_linked &&
         (amount_vector != node.vector3_inputs.end() ||
          !ctx.valid_link(amount_link->second, Type::Vector3))) ||
        (input_link != node.links.end() &&
         !ctx.valid_link(input_link->second, color4 ? Type::Color4 : Type::Color3)) ||
        (!hsvadjust &&
         (coefficients == node.color3_inputs.end() || !std::isfinite(coefficients->second.x) ||
          !std::isfinite(coefficients->second.y) || !std::isfinite(coefficients->second.z))) ||
        (saturate && (amount == node.inputs.end() || !std::isfinite(amount->second))) ||
        (hsvadjust && !amount_linked &&
         (amount_vector == node.vector3_inputs.end() || !ctx.finite(amount_vector->second))) ||
        (color4 && input_literal &&
         (literal_color4 == nullptr || !color4_has_finite_components(*literal_color4))) ||
        (!color4 && input_literal &&
         (literal_color3 == nullptr || !ctx.finite(*literal_color3))) ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) + size_t(amount_linked) ||
        node.color3_inputs.size() != (hsvadjust ? size_t(!color4 && input_literal) :
                                                  1 + size_t(!color4 && input_literal)) ||
        node.float4_inputs.size() != size_t(color4 && input_literal) ||
        node.inputs.size() != size_t(saturate) || !node.int_inputs.empty() ||
        !node.vector2_inputs.empty() ||
        node.vector3_inputs.size() != size_t(hsvadjust && !amount_linked) ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != (color4 ? Type::Color4 : Type::Color3) || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (is_colorcorrect(node.nodedef)) {
    const bool color4 = node.nodedef == colorcorrect_color4_id;
    const bool input_literal = color4 ? node.float4_inputs.contains("in") :
                                        node.color3_inputs.contains("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    for (const char *name :
         {"hue", "saturation", "gamma", "lift", "gain", "contrast", "contrastpivot", "exposure"})
    {
      const auto value = node.inputs.find(name);
      if (value == node.inputs.end() || !std::isfinite(value->second)) {
        return false;
      }
    }
    /* gamma was pinned to 1 here as well as in the reader. lower() already
     * builds GammaNode with set_gamma(1/gamma), so any finite non-zero value
     * works; only zero is undefined. */
    const float *gamma = ctx.find(node.inputs, "gamma");
    const float4 *literal_color4 = ctx.find(node.float4_inputs, "in");
    const float3 *literal_color3 = ctx.find(node.color3_inputs, "in");
    if (gamma == nullptr || !std::isfinite(*gamma) || *gamma == 0.0f ||
        input_literal == (input_link != node.links.end()) ||
        (input_link != node.links.end() &&
         !ctx.valid_link(input_link->second, color4 ? Type::Color4 : Type::Color3)) ||
        (color4 && input_literal &&
         (literal_color4 == nullptr || !color4_has_finite_components(*literal_color4))) ||
        (!color4 && input_literal &&
         (literal_color3 == nullptr || !ctx.finite(*literal_color3))) ||
        node.inputs.size() != 8 ||
        node.links.size() != (input_link == node.links.end() ? 0 : 1) ||
        node.color3_inputs.size() != size_t(!color4 && input_literal) ||
        node.float4_inputs.size() != size_t(color4 && input_literal) ||
        !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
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

  /* Every registered id is handled above. */
  return false;
}

/* Replaces this family's lower_nodes() creation-pass branches. The premult and
 * luminance_color4 branches were self-tailed `continue` branches; the
 * saturate / rgb-hsv / hsvadjust / luminance_color3 / colorcorrect arms were
 * else-if arms relying on the pass's shared name-and-register tail, which each
 * arm reproduces here (no family branch sets preserve_lowered_name). */
bool lower_create_color(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;

  if (is_premult_unpremult_color4(node.nodedef)) {
    const bool unpremult = node.nodedef == unpremult_color4_id;
    SeparateColorNode *input = graph->create_node<SeparateColorNode>();
    input->name = node.name + ".input";
    input->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(input->name, input);

    const float4 *literal = ctx.find(node.float4_inputs, "in");
    const float4 value = literal != nullptr ? *literal : zero_float4();
    if (unpremult) {
      MathNode *absolute_alpha = graph->create_node<MathNode>();
      absolute_alpha->name = node.name + ".Alpha.absolute";
      absolute_alpha->set_math_type(NODE_MATH_ABSOLUTE);
      absolute_alpha->set_value1(value.w);
      MathNode *nonzero_alpha = graph->create_node<MathNode>();
      nonzero_alpha->name = node.name + ".Alpha.nonzero";
      nonzero_alpha->set_math_type(NODE_MATH_GREATER_THAN);
      nonzero_alpha->set_value2(0.0f);
      lowered_nodes.emplace(absolute_alpha->name, absolute_alpha);
      lowered_nodes.emplace(nonzero_alpha->name, nonzero_alpha);
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      const float channel_value = color4_channel_value(value, channel);
      if (!unpremult) {
        MathNode *multiply = graph->create_node<MathNode>();
        multiply->name = node.name + "." + channel;
        multiply->set_math_type(NODE_MATH_MULTIPLY);
        multiply->set_value1(channel_value);
        multiply->set_value2(value.w);
        lowered_nodes.emplace(multiply->name, multiply);
        continue;
      }
      for (const auto &[suffix, type] : {std::pair{"is_zero", NODE_MATH_SUBTRACT},
                                         std::pair{"safe_alpha", NODE_MATH_ADD},
                                         std::pair{"divide", NODE_MATH_DIVIDE},
                                         std::pair{"inverse_condition", NODE_MATH_SUBTRACT},
                                         std::pair{"unpremultiplied", NODE_MATH_MULTIPLY},
                                         std::pair{"original", NODE_MATH_MULTIPLY},
                                         std::pair{"result", NODE_MATH_ADD}})
      {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + channel + "." + suffix;
        math->set_math_type(type);
        lowered_nodes.emplace(math->name, math);
      }
      /* Checked reads of the stage nodes just registered above (an unguarded
       * map lookup here would throw out of the lowering into the renderer). */
      for (const auto &[suffix, stage_value] :
           {std::pair{"is_zero", 1.0f},
            std::pair{"safe_alpha", value.w},
            std::pair{"divide", channel_value},
            std::pair{"inverse_condition", 1.0f},
            std::pair{"unpremultiplied", channel_value / (value.w == 0.0f ? 1.0f : value.w)},
            std::pair{"original", channel_value}})
      {
        ShaderNode *stage = ctx.require_lowered(node.name + "." + channel + "." + suffix, node);
        if (stage == nullptr) {
          return false;
        }
        static_cast<MathNode *>(stage)->set_value1(stage_value);
      }
    }

    MathNode *alpha = graph->create_node<MathNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_math_type(NODE_MATH_ADD);
    alpha->set_value1(value.w);
    alpha->set_value2(0.0f);
    lowered_nodes.emplace(alpha->name, alpha);
    lowered = combine;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  if (is_luminance_color4(node.nodedef)) {
    const float3 *lumacoeffs = ctx.require(node.color3_inputs, "lumacoeffs", node, "input");
    if (lumacoeffs == nullptr) {
      return false;
    }
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    vector->name = node.name + ".vector";
    VectorMathNode *dot = graph->create_node<VectorMathNode>();
    dot->name = node.name + ".luminance";
    dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    dot->set_vector2(*lumacoeffs);
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    MathNode *alpha = graph->create_node<MathNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_math_type(NODE_MATH_ADD);
    alpha->set_value2(0.0f);
    if (const auto value = node.float4_inputs.find("in"); value != node.float4_inputs.end()) {
      separate->set_color(make_float3(value->second.x, value->second.y, value->second.z));
      alpha->set_value1(value->second.w);
    }
    lowered_nodes.emplace(separate->name, separate);
    lowered_nodes.emplace(vector->name, vector);
    lowered_nodes.emplace(dot->name, dot);
    lowered_nodes.emplace(alpha->name, alpha);
    lowered = combine;
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  if (is_saturate(node.nodedef)) {
    const bool color4 = node.nodedef == saturate_color4_id;
    const float3 *lumacoeffs = ctx.require(node.color3_inputs, "lumacoeffs", node, "input");
    const float *amount = ctx.require(node.inputs, "amount", node, "input");
    if (lumacoeffs == nullptr || amount == nullptr) {
      return false;
    }
    ShaderNode *separate =
        color4 ? static_cast<ShaderNode *>(graph->create_node<SeparateColorNode>()) :
                 static_cast<ShaderNode *>(graph->create_node<SeparateColorNode>());
    separate->name = node.name + ".separate";
    static_cast<SeparateColorNode *>(separate)->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    vector->name = node.name + ".vector";
    if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end()) {
      static_cast<SeparateColorNode *>(separate)->set_color(input->second);
    }
    else if (const auto input = node.float4_inputs.find("in"); input != node.float4_inputs.end())
    {
      static_cast<SeparateColorNode *>(separate)->set_color(
          make_float3(input->second.x, input->second.y, input->second.z));
    }
    VectorMathNode *coefficients = graph->create_node<VectorMathNode>();
    coefficients->name = node.name + ".luminance";
    coefficients->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    coefficients->set_vector2(*lumacoeffs);
    CombineColorNode *gray = graph->create_node<CombineColorNode>();
    gray->name = node.name + ".gray";
    gray->set_color_type(NODE_COMBSEP_COLOR_RGB);
    MixColorNode *mix = graph->create_node<MixColorNode>();
    mix->set_blend_type(NODE_MIX_BLEND);
    mix->set_use_clamp(false);
    mix->set_use_clamp_result(false);
    mix->set_fac(*amount);
    if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end()) {
      mix->set_b(input->second);
    }
    else if (const auto input = node.float4_inputs.find("in"); input != node.float4_inputs.end())
    {
      mix->set_b(make_float3(input->second.x, input->second.y, input->second.z));
    }
    lowered_nodes.emplace(separate->name, separate);
    lowered_nodes.emplace(vector->name, vector);
    lowered_nodes.emplace(coefficients->name, coefficients);
    lowered_nodes.emplace(gray->name, gray);
    if (color4) {
      MathNode *alpha = graph->create_node<MathNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_math_type(NODE_MATH_ADD);
      /* MaterialX saturate_color4 preserves the input alpha. Keep the add
       * node as an explicit sidecar carrier, but make it a true passthrough:
       * Cycles MathNode's Value2 default is 0.5, which measured as alpha +
       * 0.5 for every linked-input sample. */
      alpha->set_value2(0.0f);
      if (const auto input = node.float4_inputs.find("in"); input != node.float4_inputs.end()) {
        alpha->set_value1(input->second.w);
      }
      lowered_nodes.emplace(alpha->name, alpha);
    }
    lowered = mix;
  }
  else if (node.nodedef == rgbtohsv_color3_id || node.nodedef == hsvtorgb_color3_id ||
           is_color4_rgb_hsv_conversion(node.nodedef))
  {
    const bool color4 = is_color4_rgb_hsv_conversion(node.nodedef);
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(node.nodedef == rgbtohsv_color3_id ||
                                     node.nodedef == rgbtohsv_color4_id ?
                                 NODE_COMBSEP_COLOR_HSV :
                                 NODE_COMBSEP_COLOR_RGB);
    if (!color4) {
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(node.nodedef == rgbtohsv_color3_id ? NODE_COMBSEP_COLOR_RGB :
                                                                   NODE_COMBSEP_COLOR_HSV);
      if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
        separate->set_color(value->second);
      }
      lowered = combine;
    }
    else {
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(node.nodedef == rgbtohsv_color4_id ? NODE_COMBSEP_COLOR_RGB :
                                                                   NODE_COMBSEP_COLOR_HSV);
      MathNode *alpha = graph->create_node<MathNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_math_type(NODE_MATH_ADD);
      alpha->set_value1(1.0f);
      alpha->set_value2(0.0f);
      /* validate() admits `in` as EITHER a float4 literal or a link (it is an
       * exclusive-or check), but only the link case was ever handled -- the
       * literal was accepted and then dropped, and the connect pass went on
       * to do an unconditional unguarded links lookup of "in", which threw
       * std::out_of_range and CRASHED Blender. Reproduced on
       * ND_hsvtorgb_color4. Same shape as the sibling color4 branch above. */
      if (const auto value = node.float4_inputs.find("in"); value != node.float4_inputs.end()) {
        separate->set_color(make_float3(value->second.x, value->second.y, value->second.z));
        /* Alpha is deliberately NOT taken from the input here. MaterialX
         * specifies a CONSTANT 1.0 for these two:
         *   mx_hsvtorgb_color4:  result = vec4(mx_hsvtorgb(_in.rgb), 1.0)
         *   mx_rgbtohsv_color4:  result = vec4(mx_rgbtohsv(_in.rgb), 1.0)
         * whereas the luminance_color4 sibling this literal fold was copied
         * from passes it through:
         *   mx_luminance_color4: result = vec4(vec3(dot(...)), _in.a)
         * Copying the passthrough to here made the output alpha track the
         * input (measured 0.2 / 0.4 / 0.7 against an expected 1.0 on all
         * three samples of both nodes). The .Alpha MathNode above is already
         * 1.0 + 0.0 and must stay that way. */
      }
      lowered_nodes.emplace(alpha->name, alpha);
      lowered = combine;
    }
    lowered_nodes.emplace(separate->name, separate);
  }
  else if (is_hsvadjust(node.nodedef)) {
    const bool color4 = node.nodedef == hsvadjust_color4_id;
    SeparateColorNode *rgb_to_hsv = graph->create_node<SeparateColorNode>();
    rgb_to_hsv->name = node.name + ".rgb_to_hsv";
    rgb_to_hsv->set_color_type(NODE_COMBSEP_COLOR_HSV);
    MathNode *hue = graph->create_node<MathNode>();
    hue->name = node.name + ".hue";
    hue->set_math_type(NODE_MATH_ADD);
    MathNode *hue_fract = graph->create_node<MathNode>();
    hue_fract->name = node.name + ".hue.fract";
    hue_fract->set_math_type(NODE_MATH_FRACTION);
    MathNode *saturation = graph->create_node<MathNode>();
    saturation->name = node.name + ".saturation";
    saturation->set_math_type(NODE_MATH_MULTIPLY);
    MathNode *value = graph->create_node<MathNode>();
    value->name = node.name + ".value";
    value->set_math_type(NODE_MATH_MULTIPLY);
    CombineColorNode *rgb = graph->create_node<CombineColorNode>();
    rgb->set_color_type(NODE_COMBSEP_COLOR_HSV);
    if (const float3 *input = ctx.find(node.color3_inputs, "in"); !color4 && input != nullptr) {
      rgb_to_hsv->set_color(*input);
    }
    else if (const float4 *input = ctx.find(node.float4_inputs, "in");
             color4 && input != nullptr)
    {
      rgb_to_hsv->set_color(make_float3(input->x, input->y, input->z));
    }
    if (node.links.contains("amount")) {
      SeparateXYZNode *amount = graph->create_node<SeparateXYZNode>();
      amount->name = node.name + ".amount";
      lowered_nodes.emplace(amount->name, amount);
    }
    else {
      const float3 *amount = ctx.require(node.vector3_inputs, "amount", node, "input");
      if (amount == nullptr) {
        return false;
      }
      hue->set_value2(amount->x);
      saturation->set_value2(amount->y);
      value->set_value2(amount->z);
    }
    lowered_nodes.emplace(rgb_to_hsv->name, rgb_to_hsv);
    lowered_nodes.emplace(hue->name, hue);
    lowered_nodes.emplace(hue_fract->name, hue_fract);
    lowered_nodes.emplace(saturation->name, saturation);
    lowered_nodes.emplace(value->name, value);
    if (color4) {
      MathNode *alpha = graph->create_node<MathNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_math_type(NODE_MATH_ADD);
      /* NG_hsvadjust_color4 flows through rgbtohsv_color4 and
       * hsvtorgb_color4, whose reference implementations return alpha 1.0
       * rather than preserving the incoming alpha. This is the same alpha
       * contract as the explicit rgbtohsv/hsvtorgb color4 lowerers above. */
      alpha->set_value1(1.0f);
      alpha->set_value2(0.0f);
      lowered_nodes.emplace(alpha->name, alpha);
    }
    lowered = rgb;
  }
  else if (is_luminance_color3(node.nodedef)) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    /* validate() admits `in` as a color3 LITERAL or a link, but this branch
     * only ever handled the link -- the literal was accepted and dropped, so
     * SeparateColorNode kept its zero_float3() default and luminance came out
     * as dot(0, lumacoeffs) = 0. That used to crash loudly in the connect
     * pass instead; guarding the lookup there turned it into a silent black.
     * Fold it here, exactly as the color4 sibling above does. */
    if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
      separate->set_color(value->second);
    }
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->name = node.name + ".vector";
    VectorMathNode *dot = graph->create_node<VectorMathNode>();
    dot->name = node.name + ".luminance";
    dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    const float3 *lumacoeffs = ctx.require(node.color3_inputs, "lumacoeffs", node, "input");
    if (lumacoeffs == nullptr) {
      return false;
    }
    dot->set_vector2(*lumacoeffs);
    CombineColorNode *color = graph->create_node<CombineColorNode>();
    color->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(separate->name, separate);
    lowered_nodes.emplace(combine->name, combine);
    lowered_nodes.emplace(dot->name, dot);
    lowered = color;
  }
  else if (is_colorcorrect(node.nodedef)) {
    const bool color4 = node.nodedef == colorcorrect_color4_id;
    /* Checked reads of the eight scalar controls validate() proved present
     * and finite. */
    const float *hue_value = ctx.require(node.inputs, "hue", node, "input");
    const float *saturation_value = ctx.require(node.inputs, "saturation", node, "input");
    const float *gamma_control = ctx.require(node.inputs, "gamma", node, "input");
    const float *lift_value = ctx.require(node.inputs, "lift", node, "input");
    const float *gain_value = ctx.require(node.inputs, "gain", node, "input");
    const float *contrast_value = ctx.require(node.inputs, "contrast", node, "input");
    const float *contrastpivot_value = ctx.require(node.inputs, "contrastpivot", node, "input");
    const float *exposure_value = ctx.require(node.inputs, "exposure", node, "input");
    if (hue_value == nullptr || saturation_value == nullptr || gamma_control == nullptr ||
        lift_value == nullptr || gain_value == nullptr || contrast_value == nullptr ||
        contrastpivot_value == nullptr || exposure_value == nullptr)
    {
      return false;
    }
    SeparateColorNode *hsv_input = graph->create_node<SeparateColorNode>();
    hsv_input->name = node.name + ".hsv.input";
    hsv_input->set_color_type(NODE_COMBSEP_COLOR_HSV);
    MathNode *hsv_hue = graph->create_node<MathNode>();
    hsv_hue->name = node.name + ".hsv.hue";
    hsv_hue->set_math_type(NODE_MATH_ADD);
    hsv_hue->set_value2(*hue_value);
    MathNode *hsv_hue_fract = graph->create_node<MathNode>();
    hsv_hue_fract->name = node.name + ".hsv.hue.fract";
    hsv_hue_fract->set_math_type(NODE_MATH_FRACTION);
    CombineColorNode *hsv = graph->create_node<CombineColorNode>();
    hsv->name = node.name + ".hsv";
    hsv->set_color_type(NODE_COMBSEP_COLOR_HSV);
    SeparateColorNode *saturate_separate = graph->create_node<SeparateColorNode>();
    saturate_separate->name = node.name + ".saturate.separate";
    saturate_separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineXYZNode *saturate_vector = graph->create_node<CombineXYZNode>();
    saturate_vector->name = node.name + ".saturate.vector";
    VectorMathNode *saturate_luminance = graph->create_node<VectorMathNode>();
    saturate_luminance->name = node.name + ".saturate.luminance";
    saturate_luminance->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    saturate_luminance->set_vector2(make_float3(0.2722287f, 0.6740818f, 0.0536895f));
    CombineColorNode *saturate_gray = graph->create_node<CombineColorNode>();
    saturate_gray->name = node.name + ".saturate.gray";
    saturate_gray->set_color_type(NODE_COMBSEP_COLOR_RGB);
    MixColorNode *saturate = graph->create_node<MixColorNode>();
    saturate->name = node.name + ".saturate";
    saturate->set_blend_type(NODE_MIX_BLEND);
    saturate->set_use_clamp(false);
    saturate->set_use_clamp_result(false);
    saturate->set_fac(*saturation_value);
    ShaderNode *gamma = nullptr;
    const float gamma_value = *gamma_control;
    if (gamma_value == 1.0f) {
      GammaNode *identity_gamma = graph->create_node<GammaNode>();
      identity_gamma->name = node.name + ".gamma";
      identity_gamma->set_gamma(1.0f);
      gamma = identity_gamma;
    }
    else {
      /* MaterialX colorcorrect routes gamma through ND_range_color3FA with
       * doclamp=false, not through a display Gamma node.  The exact range
       * stage is sign(t) * pow(abs(t), 1/gamma), so out-of-[0,1] and negative
       * intermediate values remain finite instead of being clamped to black. */
      SeparateColorNode *gamma_separate = graph->create_node<SeparateColorNode>();
      gamma_separate->name = node.name + ".gamma.separate";
      gamma_separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      CombineColorNode *gamma_combine = graph->create_node<CombineColorNode>();
      gamma_combine->name = node.name + ".gamma";
      gamma_combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(gamma_separate->name, gamma_separate);
      for (const char *channel : {"Red", "Green", "Blue"}) {
        const string prefix = node.name + ".gamma." + channel;
        MathNode *absolute = graph->create_node<MathNode>();
        absolute->name = prefix + ".abs";
        absolute->set_math_type(NODE_MATH_ABSOLUTE);
        MathNode *power = graph->create_node<MathNode>();
        power->name = prefix + ".power";
        power->set_math_type(NODE_MATH_POWER);
        power->set_value2(1.0f / gamma_value);
        MathNode *sign = graph->create_node<MathNode>();
        sign->name = prefix + ".sign";
        sign->set_math_type(NODE_MATH_SIGN);
        MathNode *result = graph->create_node<MathNode>();
        result->name = prefix;
        result->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(absolute->name, absolute);
        lowered_nodes.emplace(power->name, power);
        lowered_nodes.emplace(sign->name, sign);
        lowered_nodes.emplace(result->name, result);
      }
      gamma = gamma_combine;
    }
    MixNode *lift_mult = graph->create_node<MixNode>();
    lift_mult->name = node.name + ".lift_mult";
    lift_mult->set_mix_type(NODE_MIX_MUL);
    lift_mult->set_fac(1.0f);
    lift_mult->set_color2(make_float3(1.0f - *lift_value));
    MixNode *lift_add = graph->create_node<MixNode>();
    lift_add->name = node.name + ".lift_add";
    lift_add->set_mix_type(NODE_MIX_ADD);
    lift_add->set_fac(1.0f);
    lift_add->set_color2(make_float3(*lift_value));
    MixNode *gain = graph->create_node<MixNode>();
    gain->name = node.name + ".gain";
    gain->set_mix_type(NODE_MIX_MUL);
    gain->set_fac(1.0f);
    gain->set_color2(make_float3(*gain_value));
    SeparateColorNode *contrast_input = graph->create_node<SeparateColorNode>();
    contrast_input->name = node.name + ".contrast.input";
    contrast_input->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineColorNode *contrast = graph->create_node<CombineColorNode>();
    contrast->name = node.name + ".contrast";
    contrast->set_color_type(NODE_COMBSEP_COLOR_RGB);
    for (const char *channel : {"Red", "Green", "Blue"}) {
      const string prefix = node.name + ".contrast." + channel;
      MathNode *subtract = graph->create_node<MathNode>();
      subtract->name = prefix + ".subtract";
      subtract->set_math_type(NODE_MATH_SUBTRACT);
      subtract->set_value2(*contrastpivot_value);
      MathNode *multiply = graph->create_node<MathNode>();
      multiply->name = prefix + ".multiply";
      multiply->set_math_type(NODE_MATH_MULTIPLY);
      multiply->set_value2(*contrast_value);
      MathNode *add = graph->create_node<MathNode>();
      add->name = prefix;
      add->set_math_type(NODE_MATH_ADD);
      add->set_value2(*contrastpivot_value);
      lowered_nodes.emplace(subtract->name, subtract);
      lowered_nodes.emplace(multiply->name, multiply);
      lowered_nodes.emplace(add->name, add);
    }
    MixNode *exposure = graph->create_node<MixNode>();
    exposure->set_mix_type(NODE_MIX_MUL);
    exposure->set_fac(1.0f);
    exposure->set_color2(make_float3(powf(2.0f, *exposure_value)));
    lowered_nodes.emplace(hsv_input->name, hsv_input);
    lowered_nodes.emplace(hsv_hue->name, hsv_hue);
    lowered_nodes.emplace(hsv_hue_fract->name, hsv_hue_fract);
    lowered_nodes.emplace(hsv->name, hsv);
    lowered_nodes.emplace(saturate_separate->name, saturate_separate);
    lowered_nodes.emplace(saturate_vector->name, saturate_vector);
    lowered_nodes.emplace(saturate_luminance->name, saturate_luminance);
    lowered_nodes.emplace(saturate_gray->name, saturate_gray);
    lowered_nodes.emplace(saturate->name, saturate);
    lowered_nodes.emplace(gamma->name, gamma);
    lowered_nodes.emplace(lift_mult->name, lift_mult);
    lowered_nodes.emplace(lift_add->name, lift_add);
    lowered_nodes.emplace(gain->name, gain);
    lowered_nodes.emplace(contrast_input->name, contrast_input);
    lowered_nodes.emplace(contrast->name, contrast);
    if (color4) {
      MathNode *alpha = graph->create_node<MathNode>();
      alpha->name = node.name + ".Alpha";
      alpha->set_math_type(NODE_MATH_ADD);
      /* MaterialX NG_colorcorrect_color4 recombines the ORIGINAL alpha -- the
       * correction applies to RGB only, so this node is a pass-through. But
       * Cycles MathNode defaults BOTH value sockets to 0.5, so leaving value2
       * unset made it compute alpha + 0.5. Measured as exactly that across all
       * three samples: 0.2 -> 0.7, 0.4 -> 0.9, 0.7 -> 1.2. */
      alpha->set_value2(0.0f);
      if (const auto input = node.float4_inputs.find("in"); input != node.float4_inputs.end())
      {
        alpha->set_value1(input->second.w);
      }
      lowered_nodes.emplace(alpha->name, alpha);
    }
    lowered = exposure;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") has no color creation handler");
  }
  /* The creation pass's shared name-and-register tail. */
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* Replaces this family's lower_nodes() connection-pass branches, in the
 * chain's own dispatch order. */
bool lower_connect_color(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;

  if (is_premult_unpremult_color4(node.nodedef)) {
    const bool unpremult = node.nodedef == unpremult_color4_id;
    ShaderNode *input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr) {
      return false;
    }
    ShaderOutput *alpha_source = nullptr;
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), input->input("Color"));
      alpha_source = ctx.resolve_color4_alpha(link->second);
    }
    if (unpremult) {
      ShaderNode *absolute_alpha = ctx.require_lowered(node.name + ".Alpha.absolute", node);
      ShaderNode *nonzero_alpha = ctx.require_lowered(node.name + ".Alpha.nonzero", node);
      if (absolute_alpha == nullptr || nonzero_alpha == nullptr) {
        return false;
      }
      if (alpha_source) {
        graph->connect(alpha_source, absolute_alpha->input("Value1"));
      }
      graph->connect(absolute_alpha->output("Value"), nonzero_alpha->input("Value1"));
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderOutput *color_source = node.links.contains("in") ? input->output(channel) : nullptr;
      if (!unpremult) {
        ShaderNode *multiply = ctx.require_lowered(node.name + "." + channel, node);
        if (multiply == nullptr) {
          return false;
        }
        if (color_source) {
          graph->connect(color_source, multiply->input("Value1"));
        }
        if (alpha_source) {
          graph->connect(alpha_source, multiply->input("Value2"));
        }
        graph->connect(multiply->output("Value"), combine->input(channel));
        continue;
      }
      ShaderNode *condition = ctx.require_lowered(node.name + "." + channel + ".is_zero", node);
      ShaderNode *safe_alpha = ctx.require_lowered(node.name + "." + channel + ".safe_alpha",
                                                   node);
      ShaderNode *divide = ctx.require_lowered(node.name + "." + channel + ".divide", node);
      ShaderNode *inverse_condition = ctx.require_lowered(
          node.name + "." + channel + ".inverse_condition", node);
      ShaderNode *unpremultiplied = ctx.require_lowered(
          node.name + "." + channel + ".unpremultiplied", node);
      ShaderNode *original = ctx.require_lowered(node.name + "." + channel + ".original", node);
      ShaderNode *result = ctx.require_lowered(node.name + "." + channel + ".result", node);
      if (condition == nullptr || safe_alpha == nullptr || divide == nullptr ||
          inverse_condition == nullptr || unpremultiplied == nullptr || original == nullptr ||
          result == nullptr)
      {
        return false;
      }
      if (alpha_source) {
        graph->connect(alpha_source, safe_alpha->input("Value1"));
      }
      if (color_source) {
        graph->connect(color_source, divide->input("Value1"));
        graph->connect(color_source, original->input("Value1"));
      }
      /* Checked re-read, as the chain's in-loop lookup did. */
      ShaderNode *nonzero_alpha = ctx.require_lowered(node.name + ".Alpha.nonzero", node);
      if (nonzero_alpha == nullptr) {
        return false;
      }
      graph->connect(nonzero_alpha->output("Value"), condition->input("Value2"));
      graph->connect(condition->output("Value"), safe_alpha->input("Value2"));
      graph->connect(safe_alpha->output("Value"), divide->input("Value2"));
      graph->connect(condition->output("Value"), inverse_condition->input("Value2"));
      graph->connect(divide->output("Value"), unpremultiplied->input("Value1"));
      graph->connect(inverse_condition->output("Value"), unpremultiplied->input("Value2"));
      graph->connect(condition->output("Value"), original->input("Value2"));
      graph->connect(unpremultiplied->output("Value"), result->input("Value1"));
      graph->connect(original->output("Value"), result->input("Value2"));
      graph->connect(result->output("Value"), combine->input(channel));
    }
    if (alpha_source) {
      ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
      if (alpha == nullptr) {
        return false;
      }
      graph->connect(alpha_source, alpha->input("Value1"));
    }
    return true;
  }

  if (is_saturate(node.nodedef)) {
    const bool color4 = node.nodedef == saturate_color4_id;
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *luminance = ctx.require_lowered(node.name + ".luminance", node);
    ShaderNode *gray = ctx.require_lowered(node.name + ".gray", node);
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    ShaderNode *vector = ctx.require_lowered(node.name + ".vector", node);
    if (separate == nullptr || luminance == nullptr || gray == nullptr || mix == nullptr ||
        vector == nullptr)
    {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), separate->input("Color"));
      if (color4) {
        ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
        if (alpha == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_color4_alpha(input->second), alpha->input("Value1"));
      }
    }
    graph->connect(separate->output("Red"), vector->input("X"));
    graph->connect(separate->output("Green"), vector->input("Y"));
    graph->connect(separate->output("Blue"), vector->input("Z"));
    graph->connect(vector->output("Vector"), luminance->input("Vector1"));
    graph->connect(luminance->output("Value"), gray->input("Red"));
    graph->connect(luminance->output("Value"), gray->input("Green"));
    graph->connect(luminance->output("Value"), gray->input("Blue"));
    graph->connect(gray->output("Color"), mix->input("A"));
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), mix->input("B"));
    }
    return true;
  }

  if (node.nodedef == rgbtohsv_color3_id || node.nodedef == hsvtorgb_color3_id ||
      is_color4_rgb_hsv_conversion(node.nodedef))
  {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* Guarded: color3 and color4 forms legitimately accept literals, which
     * lowering folds straight onto the separate node. An unconditional
     * unguarded links lookup of "in" here throws std::out_of_range in that
     * case and crashes Blender mid-render. */
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), separate->input("Color"));
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      graph->connect(separate->output(channel), combine->input(channel));
    }
    return true;
  }

  if (is_hsvadjust(node.nodedef)) {
    ShaderNode *rgb_to_hsv = ctx.require_lowered(node.name + ".rgb_to_hsv", node);
    ShaderNode *hue = ctx.require_lowered(node.name + ".hue", node);
    ShaderNode *saturation = ctx.require_lowered(node.name + ".saturation", node);
    ShaderNode *value = ctx.require_lowered(node.name + ".value", node);
    ShaderNode *rgb = ctx.require_lowered(node.name, node);
    ShaderNode *hue_fract = ctx.require_lowered(node.name + ".hue.fract", node);
    if (rgb_to_hsv == nullptr || hue == nullptr || saturation == nullptr || value == nullptr ||
        rgb == nullptr || hue_fract == nullptr)
    {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), rgb_to_hsv->input("Color"));
    }
    graph->connect(rgb_to_hsv->output("Red"), hue->input("Value1"));
    graph->connect(rgb_to_hsv->output("Green"), saturation->input("Value1"));
    graph->connect(rgb_to_hsv->output("Blue"), value->input("Value1"));
    if (const auto amount = node.links.find("amount"); amount != node.links.end()) {
      ShaderNode *components = ctx.require_lowered(node.name + ".amount", node);
      if (components == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(amount->second), components->input("Vector"));
      graph->connect(components->output("X"), hue->input("Value2"));
      graph->connect(components->output("Y"), saturation->input("Value2"));
      graph->connect(components->output("Z"), value->input("Value2"));
    }
    graph->connect(hue->output("Value"), hue_fract->input("Value1"));
    graph->connect(hue_fract->output("Value"), rgb->input("Red"));
    graph->connect(saturation->output("Value"), rgb->input("Green"));
    graph->connect(value->output("Value"), rgb->input("Blue"));
    return true;
  }

  if (is_colorcorrect(node.nodedef)) {
    const bool color4 = node.nodedef == colorcorrect_color4_id;
    ShaderNode *hsv_input = ctx.require_lowered(node.name + ".hsv.input", node);
    ShaderNode *hsv_hue = ctx.require_lowered(node.name + ".hsv.hue", node);
    ShaderNode *hsv_hue_fract = ctx.require_lowered(node.name + ".hsv.hue.fract", node);
    ShaderNode *hsv = ctx.require_lowered(node.name + ".hsv", node);
    ShaderNode *gamma = ctx.require_lowered(node.name + ".gamma", node);
    ShaderNode *lift_mult = ctx.require_lowered(node.name + ".lift_mult", node);
    ShaderNode *lift_add = ctx.require_lowered(node.name + ".lift_add", node);
    ShaderNode *gain = ctx.require_lowered(node.name + ".gain", node);
    ShaderNode *contrast_input = ctx.require_lowered(node.name + ".contrast.input", node);
    ShaderNode *contrast = ctx.require_lowered(node.name + ".contrast", node);
    ShaderNode *exposure = ctx.require_lowered(node.name, node);
    const float *gamma_control = ctx.require(node.inputs, "gamma", node, "input");
    if (hsv_input == nullptr || hsv_hue == nullptr || hsv_hue_fract == nullptr ||
        hsv == nullptr || gamma == nullptr || lift_mult == nullptr || lift_add == nullptr ||
        gain == nullptr || contrast_input == nullptr || contrast == nullptr ||
        exposure == nullptr || gamma_control == nullptr)
    {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), hsv_input->input("Color"));
      if (color4) {
        ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
        if (alpha == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_color4_alpha(input->second), alpha->input("Value1"));
      }
    }
    else if (color4) {
      const float4 *input = ctx.require(node.float4_inputs, "in", node, "input");
      if (input == nullptr) {
        return false;
      }
      static_cast<SeparateColorNode *>(hsv_input)->set_color(
          make_float3(input->x, input->y, input->z));
    }
    else {
      const float3 *input = ctx.require(node.color3_inputs, "in", node, "input");
      if (input == nullptr) {
        return false;
      }
      static_cast<SeparateColorNode *>(hsv_input)->set_color(*input);
    }
    graph->connect(hsv_input->output("Red"), hsv_hue->input("Value1"));
    graph->connect(hsv_hue->output("Value"), hsv_hue_fract->input("Value1"));
    graph->connect(hsv_hue_fract->output("Value"), hsv->input("Red"));
    graph->connect(hsv_input->output("Green"), hsv->input("Green"));
    graph->connect(hsv_input->output("Blue"), hsv->input("Blue"));
    ShaderNode *saturate_separate = ctx.require_lowered(node.name + ".saturate.separate", node);
    ShaderNode *saturate_vector = ctx.require_lowered(node.name + ".saturate.vector", node);
    ShaderNode *saturate_luminance = ctx.require_lowered(node.name + ".saturate.luminance",
                                                         node);
    ShaderNode *saturate_gray = ctx.require_lowered(node.name + ".saturate.gray", node);
    ShaderNode *saturate = ctx.require_lowered(node.name + ".saturate", node);
    if (saturate_separate == nullptr || saturate_vector == nullptr ||
        saturate_luminance == nullptr || saturate_gray == nullptr || saturate == nullptr)
    {
      return false;
    }
    graph->connect(hsv->output("Color"), saturate_separate->input("Color"));
    graph->connect(saturate_separate->output("Red"), saturate_vector->input("X"));
    graph->connect(saturate_separate->output("Green"), saturate_vector->input("Y"));
    graph->connect(saturate_separate->output("Blue"), saturate_vector->input("Z"));
    graph->connect(saturate_vector->output("Vector"), saturate_luminance->input("Vector1"));
    graph->connect(saturate_luminance->output("Value"), saturate_gray->input("Red"));
    graph->connect(saturate_luminance->output("Value"), saturate_gray->input("Green"));
    graph->connect(saturate_luminance->output("Value"), saturate_gray->input("Blue"));
    graph->connect(saturate_gray->output("Color"), saturate->input("A"));
    graph->connect(hsv->output("Color"), saturate->input("B"));
    if (*gamma_control == 1.0f) {
      graph->connect(saturate->output("Result"), gamma->input("Color"));
      graph->connect(gamma->output("Color"), lift_mult->input("Color1"));
    }
    else {
      ShaderNode *gamma_separate = ctx.require_lowered(node.name + ".gamma.separate", node);
      if (gamma_separate == nullptr) {
        return false;
      }
      graph->connect(saturate->output("Result"), gamma_separate->input("Color"));
      for (const char *channel : {"Red", "Green", "Blue"}) {
        const string prefix = node.name + ".gamma." + channel;
        ShaderNode *absolute = ctx.require_lowered(prefix + ".abs", node);
        ShaderNode *power = ctx.require_lowered(prefix + ".power", node);
        ShaderNode *sign = ctx.require_lowered(prefix + ".sign", node);
        ShaderNode *result = ctx.require_lowered(prefix, node);
        if (absolute == nullptr || power == nullptr || sign == nullptr || result == nullptr) {
          return false;
        }
        graph->connect(gamma_separate->output(channel), absolute->input("Value1"));
        graph->connect(gamma_separate->output(channel), sign->input("Value1"));
        graph->connect(absolute->output("Value"), power->input("Value1"));
        graph->connect(sign->output("Value"), result->input("Value1"));
        graph->connect(power->output("Value"), result->input("Value2"));
        graph->connect(result->output("Value"), gamma->input(channel));
      }
      graph->connect(gamma->output("Color"), lift_mult->input("Color1"));
    }
    graph->connect(lift_mult->output("Color"), lift_add->input("Color1"));
    graph->connect(lift_add->output("Color"), gain->input("Color1"));
    graph->connect(gain->output("Color"), contrast_input->input("Color"));
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderNode *subtract = ctx.require_lowered(node.name + ".contrast." + channel + ".subtract",
                                                 node);
      ShaderNode *multiply = ctx.require_lowered(node.name + ".contrast." + channel + ".multiply",
                                                 node);
      ShaderNode *add = ctx.require_lowered(node.name + ".contrast." + channel, node);
      if (subtract == nullptr || multiply == nullptr || add == nullptr) {
        return false;
      }
      graph->connect(contrast_input->output(channel), subtract->input("Value1"));
      graph->connect(subtract->output("Value"), multiply->input("Value1"));
      graph->connect(multiply->output("Value"), add->input("Value1"));
      graph->connect(add->output("Value"), contrast->input(channel));
    }
    graph->connect(contrast->output("Color"), exposure->input("Color1"));
    return true;
  }

  if (is_luminance_color3(node.nodedef) || is_luminance_color4(node.nodedef)) {
    const bool color4 = is_luminance_color4(node.nodedef);
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name + ".vector", node);
    ShaderNode *dot = ctx.require_lowered(node.name + ".luminance", node);
    ShaderNode *color = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr || dot == nullptr || color == nullptr) {
      return false;
    }
    /* `in` is legitimately a float4 LITERAL or a link -- lowering already
     * folds the literal onto the separate node and the alpha. Both lookups
     * below were unconditional unguarded links lookups of "in", which throw
     * std::out_of_range on the literal case and crash Blender mid-render
     * (reproduced on ND_luminance_color4). */
    const auto in_link = node.links.find("in");
    if (in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(in_link->second), separate->input("Color"));
    }
    graph->connect(separate->output("Red"), combine->input("X"));
    graph->connect(separate->output("Green"), combine->input("Y"));
    graph->connect(separate->output("Blue"), combine->input("Z"));
    graph->connect(combine->output("Vector"), dot->input("Vector1"));
    graph->connect(dot->output("Value"), color->input("Red"));
    graph->connect(dot->output("Value"), color->input("Green"));
    graph->connect(dot->output("Value"), color->input("Blue"));
    if (color4) {
      if (in_link != node.links.end()) {
        ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
        if (alpha == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_color4_alpha(in_link->second), alpha->input("Value1"));
      }
    }
    return true;
  }

  /* Every registered id is handled above. */
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") has no color connection handler");
}

/* Replaces this family's lowered_output() branches, reproducing per
 * (id, link.type) exactly what the chain returned, INCLUDING the generic
 * section tails its ids relied on: the Float tail "Value", the Color3 tail
 * "Color" (every family color3 producer except saturate_color3 resolved only
 * through that tail) and the Vector2 tail "Vector". A Vector3 link matched no
 * membership term for these ids and fell through every later type gate to the
 * chain's trailing nullptr, and keeps doing so; the Matrix/BSDF/SurfaceShader
 * sections below the typed gates are unreachable for family producers past
 * validate_link()'s producer/consumer type agreement. */
ShaderOutput *resolve_color_output(const Link &link,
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
      if (source.nodedef == saturate_color3_id) {
        return lowered->output("Result");
      }
      return lowered->output("Color");
    case Type::Vector2:
      return lowered->output("Vector");
    case Type::Color4:
      if (is_color4_rgb_hsv_conversion(source.nodedef) || is_luminance_color4(source.nodedef) ||
          source.nodedef == hsvadjust_color4_id || source.nodedef == colorcorrect_color4_id ||
          is_premult_unpremult_color4(source.nodedef))
      {
        return lowered->output("Color");
      }
      if (source.nodedef == saturate_color4_id) {
        return lowered->output("Result");
      }
      return nullptr;
    default:
      return nullptr;
  }
}

/* Replaces this family's terms in graph.cpp's lowered_color4_alpha_output()
 * trailing membership branch: every color4 operation here emits a ".Alpha"
 * MathNode companion in the creation pass. */
ShaderOutput *lowered_color_color4_alpha(const Link &link,
                                         const Node & /*source*/,
                                         const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

}  // namespace

void register_color_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{
      validate_color, lower_create_color, lower_connect_color, resolve_color_output};
  /* The six color3 operations, no four-component sidecar. */
  for (const char *id : {luminance_color3_id,
                         saturate_color3_id,
                         hsvadjust_color3_id,
                         colorcorrect_color3_id,
                         rgbtohsv_color3_id,
                         hsvtorgb_color3_id})
  {
    registry.add(id, handlers);
  }
  /* The color4 operations own their alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_color_color4_alpha;
  for (const char *id : {luminance_color4_id,
                         saturate_color4_id,
                         hsvadjust_color4_id,
                         colorcorrect_color4_id,
                         rgbtohsv_color4_id,
                         hsvtorgb_color4_id,
                         premult_color4_id,
                         unpremult_color4_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after the id group: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_color4_alpha = nullptr;
}

}  // namespace materialx

CCL_NAMESPACE_END
