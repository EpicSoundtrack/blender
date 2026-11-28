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

/* MaterialX color4-sidecar compositing (see lower_color4.cpp for the
 * family's per-channel math/adjustment siblings, lower_color4_mix.cpp for
 * mix and inside/outside, and lower_color4_adapters.cpp for the Color4
 * boundary converts): the five color4 blend operators, the exact color4
 * burn/dodge pair, and the six alpha-composite operators. The RGB path uses
 * Cycles' native MixColor node; alpha is carried through exact scalar math so
 * RGBA stays componentwise and downstream Color4 alpha readback is a real
 * Value socket rather than an RGB proxy. */
constexpr const char *plus_color4_id = "ND_plus_color4";
constexpr const char *minus_color4_id = "ND_minus_color4";
constexpr const char *difference_color4_id = "ND_difference_color4";
constexpr const char *burn_color4_id = "ND_burn_color4";
constexpr const char *dodge_color4_id = "ND_dodge_color4";
constexpr const char *screen_color4_id = "ND_screen_color4";
constexpr const char *overlay_color4_id = "ND_overlay_color4";
constexpr const char *disjointover_color4_id = "ND_disjointover_color4";
constexpr const char *in_color4_id = "ND_in_color4";
constexpr const char *mask_color4_id = "ND_mask_color4";
constexpr const char *matte_color4_id = "ND_matte_color4";
constexpr const char *out_color4_id = "ND_out_color4";
constexpr const char *over_color4_id = "ND_over_color4";

/* The float/color3 blend, burn/dodge and mix sibling ids. The blends and
 * burn/dodge pairs register in this file too (step 16) on the same fused
 * bodies; the mix ids register in lower_color4_mix.cpp. */
constexpr const char *plus_float_id = "ND_plus_float";
constexpr const char *minus_float_id = "ND_minus_float";
constexpr const char *difference_float_id = "ND_difference_float";
constexpr const char *screen_float_id = "ND_screen_float";
constexpr const char *overlay_float_id = "ND_overlay_float";
constexpr const char *burn_float_id = "ND_burn_float";
constexpr const char *dodge_float_id = "ND_dodge_float";
constexpr const char *plus_color3_id = "ND_plus_color3";
constexpr const char *minus_color3_id = "ND_minus_color3";
constexpr const char *difference_color3_id = "ND_difference_color3";
constexpr const char *burn_color3_id = "ND_burn_color3";
constexpr const char *dodge_color3_id = "ND_dodge_color3";
constexpr const char *screen_color3_id = "ND_screen_color3";
constexpr const char *overlay_color3_id = "ND_overlay_color3";
constexpr const char *mix_float_id = "ND_mix_float";
constexpr const char *mix_color3_id = "ND_mix_color3";
constexpr const char *mix_color3_color3_id = "ND_mix_color3_color3";
constexpr const char *mix_color4_id = "ND_mix_color4";
constexpr const char *mix_color4_color4_id = "ND_mix_color4_color4";
constexpr const char *mix_vector2_id = "ND_mix_vector2";
constexpr const char *mix_vector2_vector2_id = "ND_mix_vector2_vector2";
constexpr const char *mix_vector3_id = "ND_mix_vector3";
constexpr const char *mix_vector3_vector3_id = "ND_mix_vector3_vector3";
constexpr const char *mix_vector4_id = "ND_mix_vector4";
constexpr const char *mix_vector4_vector4_id = "ND_mix_vector4_vector4";

/* Family-local copies: graph.cpp keeps its own originals because the shared
 * float4 literal-payload admission allow-list, the staying fused
 * mix/blend/composite branches (float/color3 members) and the staying
 * lowered_output sections inspect nodes of any nodedef through them. */
bool color4_blend_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == plus_color4_id)
    result = NODE_MIX_ADD;
  else if (nodedef == minus_color4_id)
    result = NODE_MIX_SUB;
  else if (nodedef == difference_color4_id)
    result = NODE_MIX_DIFF;
  else if (nodedef == screen_color4_id)
    result = NODE_MIX_SCREEN;
  else if (nodedef == overlay_color4_id)
    result = NODE_MIX_OVERLAY;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

bool is_color4_alpha_composite(const string &nodedef)
{
  return nodedef == disjointover_color4_id || nodedef == in_color4_id ||
         nodedef == mask_color4_id || nodedef == matte_color4_id || nodedef == out_color4_id ||
         nodedef == over_color4_id;
}

bool is_exact_color_burn_dodge(const string &nodedef)
{
  return nodedef == burn_color3_id || nodedef == dodge_color3_id || nodedef == burn_color4_id ||
         nodedef == dodge_color4_id;
}

bool is_exact_scalar_burn_dodge(const string &nodedef)
{
  return nodedef == burn_float_id || nodedef == dodge_float_id;
}

Type exact_color_burn_dodge_type(const string &nodedef)
{
  return nodedef == burn_color4_id || nodedef == dodge_color4_id ? Type::Color4 : Type::Color3;
}

bool scalar_blend_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == plus_float_id)
    result = NODE_MIX_ADD;
  else if (nodedef == minus_float_id)
    result = NODE_MIX_SUB;
  else if (nodedef == difference_float_id)
    result = NODE_MIX_DIFF;
  else if (nodedef == screen_float_id)
    result = NODE_MIX_SCREEN;
  else if (nodedef == overlay_float_id)
    result = NODE_MIX_OVERLAY;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

bool color_blend_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == plus_color3_id)
    result = NODE_MIX_ADD;
  else if (nodedef == minus_color3_id)
    result = NODE_MIX_SUB;
  else if (nodedef == difference_color3_id)
    result = NODE_MIX_DIFF;
  else if (nodedef == burn_color3_id)
    result = NODE_MIX_BURN;
  else if (nodedef == dodge_color3_id)
    result = NODE_MIX_DODGE;
  else if (nodedef == screen_color3_id)
    result = NODE_MIX_SCREEN;
  else if (nodedef == overlay_color3_id)
    result = NODE_MIX_OVERLAY;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

Type mix_value_type(const string &nodedef)
{
  if (nodedef == mix_float_id)
    return Type::Float;
  if (nodedef == mix_color3_id || nodedef == mix_color3_color3_id)
    return Type::Color3;
  if (nodedef == mix_color4_id || nodedef == mix_color4_color4_id)
    return Type::Color4;
  if (nodedef == mix_vector2_id || nodedef == mix_vector2_vector2_id)
    return Type::Vector2;
  if (nodedef == mix_vector4_id || nodedef == mix_vector4_vector4_id)
    return Type::Vector4;
  return Type::Vector3;
}

bool is_mix(const string &nodedef)
{
  return nodedef == mix_float_id || nodedef == mix_color3_id || nodedef == mix_color3_color3_id ||
         nodedef == mix_color4_id || nodedef == mix_color4_color4_id ||
         nodedef == mix_vector2_id || nodedef == mix_vector2_vector2_id ||
         nodedef == mix_vector3_id || nodedef == mix_vector3_vector3_id ||
         nodedef == mix_vector4_id || nodedef == mix_vector4_vector4_id;
}

Type mix_factor_type(const string &nodedef)
{
  if (nodedef == mix_color3_color3_id)
    return Type::Color3;
  if (nodedef == mix_color4_color4_id)
    return Type::Color4;
  if (nodedef == mix_vector2_vector2_id)
    return Type::Vector2;
  if (nodedef == mix_vector3_vector3_id)
    return Type::Vector3;
  if (nodedef == mix_vector4_vector4_id)
    return Type::Vector4;
  return Type::Float;
}

/* --- Creation handlers (verbatim from lower_nodes()'s creation pass; the
 * non-family float/color3/vector arms of the fused bodies are retained
 * verbatim and are unreachable here because only the registered color4 ids
 * dispatch through this file). --- */

bool lower_create_color4_composite(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  if (is_color4_alpha_composite(node.nodedef)) {
    SeparateColorNode *foreground = graph->create_node<SeparateColorNode>();
    foreground->name = node.name + ".foreground";
    foreground->set_color_type(NODE_COMBSEP_COLOR_RGB);
    SeparateColorNode *background = graph->create_node<SeparateColorNode>();
    background->name = node.name + ".background";
    background->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    ctx.lowered_nodes.emplace(foreground->name, foreground);
    ctx.lowered_nodes.emplace(background->name, background);
    const auto channel_value = [](const float4 &value, const char *channel) {
      return channel[0] == 'R' ? value.x :
             channel[0] == 'G' ? value.y :
             channel[0] == 'B' ? value.z :
                                 value.w;
    };
    const float4 *foreground_literal = ctx.find(node.float4_inputs, "fg");
    const float4 foreground_value = foreground_literal != nullptr ? *foreground_literal :
                                                                    zero_float4();
    const float4 *background_literal = ctx.find(node.float4_inputs, "bg");
    const float4 background_value = background_literal != nullptr ? *background_literal :
                                                                    zero_float4();
    const float *mix_literal = ctx.find(node.inputs, "mix");
    const float mix_value = mix_literal != nullptr ? *mix_literal : 1.0f;
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      const string prefix = node.name + "." + channel + ".";
      const float fg = channel_value(foreground_value, channel);
      const float bg = channel_value(background_value, channel);
      const float fg_alpha = foreground_value.w;
      const float bg_alpha = background_value.w;
      const auto create_math = [&](const char *suffix, const NodeMathType type) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = prefix + suffix;
        math->set_math_type(type);
        ctx.lowered_nodes.emplace(math->name, math);
        return math;
      };
      if (node.nodedef == disjointover_color4_id) {
        MathNode *summed_alpha = create_math("summed_alpha", NODE_MATH_ADD);
        summed_alpha->set_value1(fg_alpha);
        summed_alpha->set_value2(bg_alpha);
        if (channel[0] == 'A') {
          MathNode *composited_alpha = create_math("composited_alpha", NODE_MATH_MINIMUM);
          composited_alpha->set_value2(1.0f);
          MathNode *mixed_composite = create_math("mixed_composite", NODE_MATH_MULTIPLY);
          mixed_composite->set_value2(mix_value);
          MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
          one_minus_mix->set_value1(1.0f);
          one_minus_mix->set_value2(mix_value);
          MathNode *background_term = create_math("background_term", NODE_MATH_MULTIPLY);
          background_term->set_value1(bg);
          MathNode *result = create_math("result", NODE_MATH_ADD);
          (void)mixed_composite;
          (void)background_term;
          ctx.lowered_nodes.emplace(node.name + ".Alpha", result);
        }
        else {
          MathNode *sum_color = create_math("sum_color", NODE_MATH_ADD);
          sum_color->set_value1(fg);
          sum_color->set_value2(bg);
          MathNode *over_limit = create_math("over_limit", NODE_MATH_GREATER_THAN);
          over_limit->set_value2(1.0f);
          MathNode *one_minus_over = create_math("one_minus_over", NODE_MATH_SUBTRACT);
          one_minus_over->set_value1(1.0f);
          MathNode *base_term = create_math("base_term", NODE_MATH_MULTIPLY);
          MathNode *bg_abs = create_math("bg_alpha_abs", NODE_MATH_ABSOLUTE);
          bg_abs->set_value1(bg_alpha);
          MathNode *bg_zero = create_math("bg_alpha_zero", NODE_MATH_LESS_THAN);
          bg_zero->set_value2(1.0e-8f);
          MathNode *safe_denominator = create_math("safe_denominator", NODE_MATH_ADD);
          safe_denominator->set_value1(bg_alpha);
          MathNode *one_minus_fg_alpha = create_math("one_minus_fg_alpha", NODE_MATH_SUBTRACT);
          one_minus_fg_alpha->set_value1(1.0f);
          one_minus_fg_alpha->set_value2(fg_alpha);
          MathNode *scale = create_math("scale", NODE_MATH_DIVIDE);
          MathNode *scaled_background = create_math("scaled_background", NODE_MATH_MULTIPLY);
          scaled_background->set_value1(bg);
          MathNode *scaled_composite = create_math("scaled_composite", NODE_MATH_ADD);
          scaled_composite->set_value1(fg);
          MathNode *inverse_bg_zero = create_math("inverse_bg_zero", NODE_MATH_SUBTRACT);
          inverse_bg_zero->set_value1(1.0f);
          MathNode *safe_scaled = create_math("safe_scaled", NODE_MATH_MULTIPLY);
          MathNode *over_term = create_math("over_term", NODE_MATH_MULTIPLY);
          MathNode *composited = create_math("composited", NODE_MATH_ADD);
          MathNode *mixed_composite = create_math("mixed_composite", NODE_MATH_MULTIPLY);
          mixed_composite->set_value2(mix_value);
          MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
          one_minus_mix->set_value1(1.0f);
          one_minus_mix->set_value2(mix_value);
          MathNode *background_term = create_math("background_term", NODE_MATH_MULTIPLY);
          background_term->set_value1(bg);
          create_math("result", NODE_MATH_ADD);
          (void)base_term;
          (void)scale;
          (void)scaled_composite;
          (void)safe_scaled;
          (void)over_term;
          (void)composited;
          (void)background_term;
        }
      }
      else if (node.nodedef == in_color4_id || node.nodedef == mask_color4_id) {
        const bool mask = node.nodedef == mask_color4_id;
        MathNode *alpha_gate = create_math(mask ? "fg_alpha_mix" : "bg_alpha_mix",
                                           NODE_MATH_MULTIPLY);
        alpha_gate->set_value1(mask ? fg_alpha : bg_alpha);
        alpha_gate->set_value2(mix_value);
        MathNode *gated = create_math("gated", NODE_MATH_MULTIPLY);
        gated->set_value1(mask ? bg : fg);
        MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
        one_minus_mix->set_value1(1.0f);
        one_minus_mix->set_value2(mix_value);
        MathNode *background_term = create_math("background_term", NODE_MATH_MULTIPLY);
        background_term->set_value1(bg);
        MathNode *result = create_math("result", NODE_MATH_ADD);
        (void)gated;
        (void)background_term;
        if (channel[0] == 'A') {
          ctx.lowered_nodes.emplace(node.name + ".Alpha", result);
        }
      }
      else if (node.nodedef == matte_color4_id || node.nodedef == over_color4_id) {
        const bool matte = node.nodedef == matte_color4_id;
        MathNode *one_minus_fg_alpha = create_math("one_minus_fg_alpha", NODE_MATH_SUBTRACT);
        one_minus_fg_alpha->set_value1(1.0f);
        one_minus_fg_alpha->set_value2(fg_alpha);
        MathNode *foreground_term = matte ? create_math("foreground_term", NODE_MATH_MULTIPLY) :
                                            nullptr;
        if (foreground_term) {
          foreground_term->set_value1(fg);
          foreground_term->set_value2(channel[0] == 'A' ? 1.0f : fg_alpha);
        }
        MathNode *background_alpha_term = create_math("background_alpha_term",
                                                      NODE_MATH_MULTIPLY);
        background_alpha_term->set_value1(bg);
        MathNode *composited = create_math("composited", NODE_MATH_ADD);
        if (!matte) {
          composited->set_value1(fg);
        }
        MathNode *mixed_composite = create_math("mixed_composite", NODE_MATH_MULTIPLY);
        mixed_composite->set_value2(mix_value);
        MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
        one_minus_mix->set_value1(1.0f);
        one_minus_mix->set_value2(mix_value);
        MathNode *background_term = create_math("background_term", NODE_MATH_MULTIPLY);
        background_term->set_value1(bg);
        MathNode *result = create_math("result", NODE_MATH_ADD);
        (void)background_alpha_term;
        (void)mixed_composite;
        (void)background_term;
        if (channel[0] == 'A') {
          ctx.lowered_nodes.emplace(node.name + ".Alpha", result);
        }
      }
      else {
        MathNode *one_minus_bg_alpha = create_math("one_minus_bg_alpha", NODE_MATH_SUBTRACT);
        one_minus_bg_alpha->set_value1(1.0f);
        one_minus_bg_alpha->set_value2(bg_alpha);
        MathNode *foreground_alpha_term = create_math("foreground_alpha_term",
                                                      NODE_MATH_MULTIPLY);
        foreground_alpha_term->set_value1(fg);
        MathNode *mixed_foreground = create_math("mixed_foreground", NODE_MATH_MULTIPLY);
        mixed_foreground->set_value2(mix_value);
        MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
        one_minus_mix->set_value1(1.0f);
        one_minus_mix->set_value2(mix_value);
        MathNode *background_term = create_math("background_term", NODE_MATH_MULTIPLY);
        background_term->set_value1(bg);
        MathNode *result = create_math("result", NODE_MATH_ADD);
        (void)foreground_alpha_term;
        (void)mixed_foreground;
        (void)background_term;
        if (channel[0] == 'A') {
          ctx.lowered_nodes.emplace(node.name + ".Alpha", result);
        }
      }
    }
    lowered = combine;
  }
  else if (is_exact_color_burn_dodge(node.nodedef)) {
    const bool burn = node.nodedef == burn_color3_id || node.nodedef == burn_color4_id;
    const bool color4 = exact_color_burn_dodge_type(node.nodedef) == Type::Color4;
    SeparateColorNode *foreground = graph->create_node<SeparateColorNode>();
    foreground->name = node.name + ".foreground";
    foreground->set_color_type(NODE_COMBSEP_COLOR_RGB);
    SeparateColorNode *background = graph->create_node<SeparateColorNode>();
    background->name = node.name + ".background";
    background->set_color_type(NODE_COMBSEP_COLOR_RGB);
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    ctx.lowered_nodes.emplace(foreground->name, foreground);
    ctx.lowered_nodes.emplace(background->name, background);
    const auto component = [](const float3 &value, const char *channel) {
      return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
    };
    const auto component4 = [](const float4 &value, const char *channel) {
      return channel[0] == 'R' ? value.x :
             channel[0] == 'G' ? value.y :
             channel[0] == 'B' ? value.z :
                                 value.w;
    };
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      if (!color4 && channel[0] == 'A') {
        continue;
      }
      const string prefix = node.name + "." + channel + ".";
      const auto create_math = [&](const char *suffix, const NodeMathType type) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = prefix + suffix;
        math->set_math_type(type);
        ctx.lowered_nodes.emplace(math->name, math);
        return math;
      };
      MathNode *foreground_term = create_math(burn ? "foreground_abs" : "denominator",
                                              burn ? NODE_MATH_ABSOLUTE : NODE_MATH_SUBTRACT);
      MathNode *denominator_abs = burn ? nullptr :
                                         create_math("denominator_abs", NODE_MATH_ABSOLUTE);
      MathNode *condition = create_math("condition", NODE_MATH_LESS_THAN);
      condition->set_value2(1.0e-8f);
      MathNode *safe_denominator = create_math("safe_denominator", NODE_MATH_ADD);
      MathNode *one_minus_background = burn ? create_math("one_minus_background",
                                                          NODE_MATH_SUBTRACT) :
                                              nullptr;
      if (one_minus_background) {
        one_minus_background->set_value1(1.0f);
      }
      if (!burn) {
        foreground_term->set_value1(1.0f);
      }
      MathNode *divide = create_math("divide", NODE_MATH_DIVIDE);
      MathNode *blend = burn ? create_math("blend", NODE_MATH_SUBTRACT) : divide;
      if (burn) {
        blend->set_value1(1.0f);
      }
      MathNode *mix_product = create_math("mix_product", NODE_MATH_MULTIPLY);
      MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
      one_minus_mix->set_value1(1.0f);
      MathNode *background_product = create_math("background_product", NODE_MATH_MULTIPLY);
      MathNode *sum = create_math("sum", NODE_MATH_ADD);
      MathNode *inverse_condition = create_math("inverse_condition", NODE_MATH_SUBTRACT);
      inverse_condition->set_value1(1.0f);
      create_math("result", NODE_MATH_MULTIPLY);

      if (const auto fg = node.color3_inputs.find("fg"); fg != node.color3_inputs.end()) {
        const float value = component(fg->second, channel);
        foreground_term->set_value2(value);
        if (burn) {
          foreground_term->set_value1(value);
          safe_denominator->set_value1(value);
        }
      }
      if (const auto fg = node.float4_inputs.find("fg"); fg != node.float4_inputs.end()) {
        const float value = component4(fg->second, channel);
        foreground_term->set_value2(value);
        if (burn) {
          foreground_term->set_value1(value);
          safe_denominator->set_value1(value);
        }
      }
      if (const auto bg = node.color3_inputs.find("bg"); bg != node.color3_inputs.end()) {
        const float value = component(bg->second, channel);
        if (burn) {
          one_minus_background->set_value2(value);
        }
        else {
          divide->set_value1(value);
        }
        background_product->set_value2(value);
      }
      if (const auto bg = node.float4_inputs.find("bg"); bg != node.float4_inputs.end()) {
        const float value = component4(bg->second, channel);
        if (burn) {
          one_minus_background->set_value2(value);
        }
        else {
          divide->set_value1(value);
        }
        background_product->set_value2(value);
      }
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        mix_product->set_value2(mix->second);
        one_minus_mix->set_value2(mix->second);
      }
      (void)denominator_abs;
      (void)safe_denominator;
      (void)sum;
    }
    if (color4) {
      ShaderNode *alpha_result = ctx.require_lowered(node.name + ".Alpha.result", node);
      if (alpha_result == nullptr) {
        return false;
      }
      ctx.lowered_nodes.emplace(node.name + ".Alpha", alpha_result);
    }
    lowered = combine;
  }
  else if (NodeMix blend_type; scalar_blend_type(node.nodedef, &blend_type) ||
                               color_blend_type(node.nodedef, &blend_type) ||
                               color4_blend_type(node.nodedef, &blend_type))
  {
    const bool color4 = color4_blend_type(node.nodedef, nullptr);
    MixColorNode *blend = graph->create_node<MixColorNode>();
    blend->set_blend_type(blend_type);
    blend->set_use_clamp(false);
    blend->set_use_clamp_result(false);
    if (const auto background = node.inputs.find("bg"); background != node.inputs.end()) {
      blend->set_a(make_float3(background->second, background->second, background->second));
    }
    if (const auto foreground = node.inputs.find("fg"); foreground != node.inputs.end()) {
      blend->set_b(make_float3(foreground->second, foreground->second, foreground->second));
    }
    if (const auto background = node.color3_inputs.find("bg");
        background != node.color3_inputs.end())
    {
      blend->set_a(background->second);
    }
    if (const auto foreground = node.color3_inputs.find("fg");
        foreground != node.color3_inputs.end())
    {
      blend->set_b(foreground->second);
    }
    if (const auto background = node.float4_inputs.find("bg");
        background != node.float4_inputs.end())
    {
      blend->set_a(
          make_float3(background->second.x, background->second.y, background->second.z));
    }
    if (const auto foreground = node.float4_inputs.find("fg");
        foreground != node.float4_inputs.end())
    {
      blend->set_b(
          make_float3(foreground->second.x, foreground->second.y, foreground->second.z));
    }
    if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
      blend->set_fac(mix->second);
    }
    if (color4) {
      const float4 *background_literal = ctx.find(node.float4_inputs, "bg");
      const float4 background = background_literal != nullptr ? *background_literal :
                                                                zero_float4();
      const float4 *foreground_literal = ctx.find(node.float4_inputs, "fg");
      const float4 foreground = foreground_literal != nullptr ? *foreground_literal :
                                                                zero_float4();
      MathNode *alpha_delta = graph->create_node<MathNode>();
      alpha_delta->name = node.name + ".Alpha.delta";
      alpha_delta->set_math_type(blend_type == NODE_MIX_ADD     ? NODE_MATH_ADD :
                                 blend_type == NODE_MIX_SUB     ? NODE_MATH_SUBTRACT :
                                 blend_type == NODE_MIX_DIFF    ? NODE_MATH_SUBTRACT :
                                 blend_type == NODE_MIX_SCREEN  ? NODE_MATH_MULTIPLY :
                                 blend_type == NODE_MIX_OVERLAY ? NODE_MATH_GREATER_THAN :
                                                                  NODE_MATH_MULTIPLY);
      alpha_delta->set_value1(blend_type == NODE_MIX_SCREEN  ? 1.0f - foreground.w :
                              blend_type == NODE_MIX_SUB     ? background.w :
                              blend_type == NODE_MIX_OVERLAY ? background.w :
                                                               foreground.w);
      alpha_delta->set_value2(blend_type == NODE_MIX_SCREEN  ? 1.0f - background.w :
                              blend_type == NODE_MIX_SUB     ? foreground.w :
                              blend_type == NODE_MIX_OVERLAY ? 0.5f :
                                                               background.w);
      if (blend_type == NODE_MIX_DIFF) {
        MathNode *alpha_abs = graph->create_node<MathNode>();
        alpha_abs->name = node.name + ".Alpha.abs";
        alpha_abs->set_math_type(NODE_MATH_ABSOLUTE);
        ctx.lowered_nodes.emplace(alpha_abs->name, alpha_abs);
      }
      if (blend_type == NODE_MIX_SCREEN) {
        MathNode *alpha_screen = graph->create_node<MathNode>();
        alpha_screen->name = node.name + ".Alpha.screen";
        alpha_screen->set_math_type(NODE_MATH_SUBTRACT);
        alpha_screen->set_value1(1.0f);
        ctx.lowered_nodes.emplace(alpha_screen->name, alpha_screen);
      }
      if (blend_type == NODE_MIX_OVERLAY) {
        MathNode *upper_product = graph->create_node<MathNode>();
        upper_product->name = node.name + ".Alpha.overlay_upper_product";
        upper_product->set_math_type(NODE_MATH_MULTIPLY);
        upper_product->set_value1(foreground.w);
        upper_product->set_value2(background.w);
        MathNode *upper = graph->create_node<MathNode>();
        upper->name = node.name + ".Alpha.overlay_upper";
        upper->set_math_type(NODE_MATH_MULTIPLY);
        upper->set_value2(2.0f);
        MathNode *one_minus_background = graph->create_node<MathNode>();
        one_minus_background->name = node.name + ".Alpha.overlay_one_minus_background";
        one_minus_background->set_math_type(NODE_MATH_SUBTRACT);
        one_minus_background->set_value1(1.0f);
        one_minus_background->set_value2(background.w);
        MathNode *one_minus_foreground = graph->create_node<MathNode>();
        one_minus_foreground->name = node.name + ".Alpha.overlay_one_minus_foreground";
        one_minus_foreground->set_math_type(NODE_MATH_SUBTRACT);
        one_minus_foreground->set_value1(1.0f);
        one_minus_foreground->set_value2(foreground.w);
        MathNode *lower_product = graph->create_node<MathNode>();
        lower_product->name = node.name + ".Alpha.overlay_lower_product";
        lower_product->set_math_type(NODE_MATH_MULTIPLY);
        MathNode *lower_double = graph->create_node<MathNode>();
        lower_double->name = node.name + ".Alpha.overlay_lower_double";
        lower_double->set_math_type(NODE_MATH_MULTIPLY);
        lower_double->set_value2(2.0f);
        MathNode *lower = graph->create_node<MathNode>();
        lower->name = node.name + ".Alpha.overlay_lower";
        lower->set_math_type(NODE_MATH_SUBTRACT);
        lower->set_value1(1.0f);
        MathNode *lower_delta = graph->create_node<MathNode>();
        lower_delta->name = node.name + ".Alpha.overlay_delta";
        lower_delta->set_math_type(NODE_MATH_SUBTRACT);
        MathNode *lower_product_selected = graph->create_node<MathNode>();
        lower_product_selected->name = node.name + ".Alpha.overlay_selected_product";
        lower_product_selected->set_math_type(NODE_MATH_MULTIPLY);
        MathNode *overlay = graph->create_node<MathNode>();
        overlay->name = node.name + ".Alpha.overlay";
        overlay->set_math_type(NODE_MATH_ADD);
        ctx.lowered_nodes.emplace(upper_product->name, upper_product);
        ctx.lowered_nodes.emplace(upper->name, upper);
        ctx.lowered_nodes.emplace(one_minus_background->name, one_minus_background);
        ctx.lowered_nodes.emplace(one_minus_foreground->name, one_minus_foreground);
        ctx.lowered_nodes.emplace(lower_product->name, lower_product);
        ctx.lowered_nodes.emplace(lower_double->name, lower_double);
        ctx.lowered_nodes.emplace(lower->name, lower);
        ctx.lowered_nodes.emplace(lower_delta->name, lower_delta);
        ctx.lowered_nodes.emplace(lower_product_selected->name, lower_product_selected);
        ctx.lowered_nodes.emplace(overlay->name, overlay);
      }
      MathNode *alpha_product = graph->create_node<MathNode>();
      alpha_product->name = node.name + ".Alpha.product";
      alpha_product->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        alpha_product->set_value2(mix->second);
      }
      MathNode *alpha_one_minus_mix = graph->create_node<MathNode>();
      alpha_one_minus_mix->name = node.name + ".Alpha.one_minus_mix";
      alpha_one_minus_mix->set_math_type(NODE_MATH_SUBTRACT);
      alpha_one_minus_mix->set_value1(1.0f);
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        alpha_one_minus_mix->set_value2(mix->second);
      }
      MathNode *alpha_background_product = graph->create_node<MathNode>();
      alpha_background_product->name = node.name + ".Alpha.background_product";
      alpha_background_product->set_math_type(NODE_MATH_MULTIPLY);
      alpha_background_product->set_value2(background.w);
      MathNode *alpha_result = graph->create_node<MathNode>();
      alpha_result->name = node.name + ".Alpha";
      alpha_result->set_math_type(NODE_MATH_ADD);
      alpha_result->set_value2(0.0f);
      ctx.lowered_nodes.emplace(alpha_delta->name, alpha_delta);
      ctx.lowered_nodes.emplace(alpha_product->name, alpha_product);
      ctx.lowered_nodes.emplace(alpha_one_minus_mix->name, alpha_one_minus_mix);
      ctx.lowered_nodes.emplace(alpha_background_product->name, alpha_background_product);
      ctx.lowered_nodes.emplace(alpha_result->name, alpha_result);
      /* Keep the historic sidecar nodes for structural compatibility with
       * existing tests, but route Color4 alpha through the exact scalar
       * result above. */
      CombineColorNode *alpha_background = graph->create_node<CombineColorNode>();
      alpha_background->name = node.name + ".Alpha.background";
      alpha_background->set_color_type(NODE_COMBSEP_COLOR_RGB);
      alpha_background->set_r(background.w);
      alpha_background->set_g(background.w);
      alpha_background->set_b(background.w);
      CombineColorNode *alpha_foreground = graph->create_node<CombineColorNode>();
      alpha_foreground->name = node.name + ".Alpha.foreground";
      alpha_foreground->set_color_type(NODE_COMBSEP_COLOR_RGB);
      alpha_foreground->set_r(foreground.w);
      alpha_foreground->set_g(foreground.w);
      alpha_foreground->set_b(foreground.w);
      MixColorNode *alpha_blend = graph->create_node<MixColorNode>();
      alpha_blend->name = node.name + ".Alpha.blend";
      alpha_blend->set_blend_type(blend_type);
      alpha_blend->set_use_clamp(false);
      alpha_blend->set_use_clamp_result(false);
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        alpha_blend->set_fac(mix->second);
      }
      SeparateColorNode *alpha = graph->create_node<SeparateColorNode>();
      alpha->name = node.name + ".Alpha.legacy_rgb";
      alpha->set_color_type(NODE_COMBSEP_COLOR_RGB);
      ctx.lowered_nodes.emplace(alpha_background->name, alpha_background);
      ctx.lowered_nodes.emplace(alpha_foreground->name, alpha_foreground);
      ctx.lowered_nodes.emplace(alpha_blend->name, alpha_blend);
      ctx.lowered_nodes.emplace(alpha->name, alpha);
    }
    lowered = blend;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") reached the color4 compositing family with no creation handler");
  }
  /* The creation pass's shared registration tail (no branch above sets
   * preserve_lowered_name). */
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection handlers (verbatim from lower_nodes()'s connection pass) --- */

bool lower_connect_color4_composite(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (is_exact_color_burn_dodge(node.nodedef)) {
    const bool burn = node.nodedef == burn_color3_id || node.nodedef == burn_color4_id;
    const bool color4 = exact_color_burn_dodge_type(node.nodedef) == Type::Color4;
    ShaderNode *foreground = ctx.require_lowered(node.name + ".foreground", node);
    ShaderNode *background = ctx.require_lowered(node.name + ".background", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (foreground == nullptr || background == nullptr || combine == nullptr) {
      return false;
    }
    const auto fg_link = node.links.find("fg");
    const auto bg_link = node.links.find("bg");
    const auto mix_link = node.links.find("mix");
    if (fg_link != node.links.end()) {
      graph->connect(ctx.resolve_output(fg_link->second), foreground->input("Color"));
    }
    if (bg_link != node.links.end()) {
      graph->connect(ctx.resolve_output(bg_link->second), background->input("Color"));
    }
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      if (!color4 && channel[0] == 'A') {
        continue;
      }
      const string prefix = node.name + "." + channel + ".";
      ShaderOutput *fg = fg_link == node.links.end() ?
                             nullptr :
                             (color4 && channel[0] == 'A' ?
                                  ctx.resolve_color4_alpha(fg_link->second) :
                                  foreground->output(channel));
      ShaderOutput *bg = bg_link == node.links.end() ?
                             nullptr :
                             (color4 && channel[0] == 'A' ?
                                  ctx.resolve_color4_alpha(bg_link->second) :
                                  background->output(channel));
      ShaderNode *foreground_term = ctx.require_lowered(
          prefix + (burn ? "foreground_abs" : "denominator"), node);
      ShaderNode *denominator_abs = burn ? nullptr :
                                           ctx.require_lowered(prefix + "denominator_abs", node);
      ShaderNode *condition = ctx.require_lowered(prefix + "condition", node);
      ShaderNode *safe_denominator = ctx.require_lowered(prefix + "safe_denominator", node);
      ShaderNode *one_minus_background = burn ? ctx.require_lowered(
                                                    prefix + "one_minus_background", node) :
                                                nullptr;
      ShaderNode *divide = ctx.require_lowered(prefix + "divide", node);
      ShaderNode *blend = burn ? ctx.require_lowered(prefix + "blend", node) : divide;
      ShaderNode *mix_product = ctx.require_lowered(prefix + "mix_product", node);
      ShaderNode *one_minus_mix = ctx.require_lowered(prefix + "one_minus_mix", node);
      ShaderNode *background_product = ctx.require_lowered(prefix + "background_product", node);
      ShaderNode *sum = ctx.require_lowered(prefix + "sum", node);
      ShaderNode *inverse_condition = ctx.require_lowered(prefix + "inverse_condition", node);
      ShaderNode *result = ctx.require_lowered(prefix + "result", node);
      if (foreground_term == nullptr || (!burn && denominator_abs == nullptr) ||
          condition == nullptr || safe_denominator == nullptr ||
          (burn && one_minus_background == nullptr) || divide == nullptr || blend == nullptr ||
          mix_product == nullptr || one_minus_mix == nullptr || background_product == nullptr ||
          sum == nullptr || inverse_condition == nullptr || result == nullptr)
      {
        return false;
      }

      if (burn) {
        if (fg) {
          graph->connect(fg, foreground_term->input("Value1"));
          graph->connect(fg, safe_denominator->input("Value1"));
        }
        if (bg) {
          graph->connect(bg, one_minus_background->input("Value2"));
        }
        graph->connect(foreground_term->output("Value"), condition->input("Value1"));
        graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
        graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
        graph->connect(one_minus_background->output("Value"), divide->input("Value1"));
        graph->connect(divide->output("Value"), blend->input("Value2"));
      }
      else {
        if (fg) {
          graph->connect(fg, foreground_term->input("Value2"));
        }
        if (bg) {
          graph->connect(bg, divide->input("Value1"));
        }
        graph->connect(foreground_term->output("Value"), denominator_abs->input("Value1"));
        graph->connect(denominator_abs->output("Value"), condition->input("Value1"));
        graph->connect(foreground_term->output("Value"), safe_denominator->input("Value1"));
        graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
        graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
      }
      if (bg) {
        graph->connect(bg, background_product->input("Value2"));
      }
      if (mix_link != node.links.end()) {
        ShaderOutput *mix = ctx.resolve_output(mix_link->second);
        graph->connect(mix, mix_product->input("Value2"));
        graph->connect(mix, one_minus_mix->input("Value2"));
      }
      graph->connect(blend->output("Value"), mix_product->input("Value1"));
      graph->connect(one_minus_mix->output("Value"), background_product->input("Value1"));
      graph->connect(mix_product->output("Value"), sum->input("Value1"));
      graph->connect(background_product->output("Value"), sum->input("Value2"));
      graph->connect(condition->output("Value"), inverse_condition->input("Value2"));
      graph->connect(sum->output("Value"), result->input("Value1"));
      graph->connect(inverse_condition->output("Value"), result->input("Value2"));
      if (channel[0] != 'A') {
        graph->connect(result->output("Value"), combine->input(channel));
      }
    }
    return true;
  }
  if (is_color4_alpha_composite(node.nodedef)) {
    ShaderNode *foreground = ctx.require_lowered(node.name + ".foreground", node);
    ShaderNode *background = ctx.require_lowered(node.name + ".background", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (foreground == nullptr || background == nullptr || combine == nullptr) {
      return false;
    }
    const auto fg_link = node.links.find("fg");
    const auto bg_link = node.links.find("bg");
    const auto mix_link = node.links.find("mix");
    if (fg_link != node.links.end()) {
      graph->connect(ctx.resolve_output(fg_link->second), foreground->input("Color"));
    }
    if (bg_link != node.links.end()) {
      graph->connect(ctx.resolve_output(bg_link->second), background->input("Color"));
    }
    const auto alpha_output = [&](const auto link) -> ShaderOutput * {
      return link == node.links.end() ? nullptr : ctx.resolve_color4_alpha(link->second);
    };
    bool stage_missing = false;
    const auto lookup = [&](const string &key) -> ShaderNode * {
      ShaderNode *found = ctx.require_lowered(key, node);
      if (found == nullptr) {
        stage_missing = true;
      }
      return found;
    };
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      const string prefix = node.name + "." + channel + ".";
      ShaderOutput *fg = channel[0] == 'A' ?
                             alpha_output(fg_link) :
                             (fg_link == node.links.end() ? nullptr :
                                                            foreground->output(channel));
      ShaderOutput *bg = channel[0] == 'A' ?
                             alpha_output(bg_link) :
                             (bg_link == node.links.end() ? nullptr :
                                                            background->output(channel));
      if (node.nodedef == disjointover_color4_id) {
        ShaderNode *summed_alpha = lookup(prefix + "summed_alpha");
        if (stage_missing) {
          return false;
        }
        if (fg_link != node.links.end()) {
          graph->connect(alpha_output(fg_link), summed_alpha->input("Value1"));
        }
        if (bg_link != node.links.end()) {
          graph->connect(alpha_output(bg_link), summed_alpha->input("Value2"));
        }
        if (channel[0] == 'A') {
          ShaderNode *composited_alpha = lookup(prefix + "composited_alpha");
          ShaderNode *mixed_composite = lookup(prefix + "mixed_composite");
          ShaderNode *one_minus_mix = lookup(prefix + "one_minus_mix");
          ShaderNode *background_term = lookup(prefix + "background_term");
          ShaderNode *result = lookup(prefix + "result");
          if (stage_missing) {
            return false;
          }
          graph->connect(summed_alpha->output("Value"), composited_alpha->input("Value1"));
          if (mix_link != node.links.end()) {
            ShaderOutput *mix = ctx.resolve_output(mix_link->second);
            graph->connect(mix, mixed_composite->input("Value2"));
            graph->connect(mix, one_minus_mix->input("Value2"));
          }
          graph->connect(composited_alpha->output("Value"), mixed_composite->input("Value1"));
          if (bg) {
            graph->connect(bg, background_term->input("Value1"));
          }
          graph->connect(one_minus_mix->output("Value"), background_term->input("Value2"));
          graph->connect(mixed_composite->output("Value"), result->input("Value1"));
          graph->connect(background_term->output("Value"), result->input("Value2"));
        }
        else {
          ShaderNode *sum_color = lookup(prefix + "sum_color");
          ShaderNode *over_limit = lookup(prefix + "over_limit");
          ShaderNode *one_minus_over = lookup(prefix + "one_minus_over");
          ShaderNode *base_term = lookup(prefix + "base_term");
          ShaderNode *bg_abs = lookup(prefix + "bg_alpha_abs");
          ShaderNode *bg_zero = lookup(prefix + "bg_alpha_zero");
          ShaderNode *safe_denominator = lookup(prefix + "safe_denominator");
          ShaderNode *one_minus_fg_alpha = lookup(prefix + "one_minus_fg_alpha");
          ShaderNode *scale = lookup(prefix + "scale");
          ShaderNode *scaled_background = lookup(prefix + "scaled_background");
          ShaderNode *scaled_composite = lookup(prefix + "scaled_composite");
          ShaderNode *inverse_bg_zero = lookup(prefix + "inverse_bg_zero");
          ShaderNode *safe_scaled = lookup(prefix + "safe_scaled");
          ShaderNode *over_term = lookup(prefix + "over_term");
          ShaderNode *composited = lookup(prefix + "composited");
          ShaderNode *mixed_composite = lookup(prefix + "mixed_composite");
          ShaderNode *one_minus_mix = lookup(prefix + "one_minus_mix");
          ShaderNode *background_term = lookup(prefix + "background_term");
          ShaderNode *result = lookup(prefix + "result");
          if (stage_missing) {
            return false;
          }
          if (fg) {
            graph->connect(fg, sum_color->input("Value1"));
            graph->connect(fg, scaled_composite->input("Value1"));
          }
          if (bg) {
            graph->connect(bg, sum_color->input("Value2"));
            graph->connect(bg, scaled_background->input("Value1"));
            graph->connect(bg, background_term->input("Value1"));
          }
          if (bg_link != node.links.end()) {
            ShaderOutput *bg_alpha = alpha_output(bg_link);
            graph->connect(bg_alpha, bg_abs->input("Value1"));
            graph->connect(bg_alpha, safe_denominator->input("Value1"));
          }
          if (fg_link != node.links.end()) {
            graph->connect(alpha_output(fg_link), one_minus_fg_alpha->input("Value2"));
          }
          graph->connect(summed_alpha->output("Value"), over_limit->input("Value1"));
          graph->connect(over_limit->output("Value"), one_minus_over->input("Value2"));
          graph->connect(sum_color->output("Value"), base_term->input("Value1"));
          graph->connect(one_minus_over->output("Value"), base_term->input("Value2"));
          graph->connect(bg_abs->output("Value"), bg_zero->input("Value1"));
          graph->connect(bg_zero->output("Value"), safe_denominator->input("Value2"));
          graph->connect(one_minus_fg_alpha->output("Value"), scale->input("Value1"));
          graph->connect(safe_denominator->output("Value"), scale->input("Value2"));
          graph->connect(scale->output("Value"), scaled_background->input("Value2"));
          graph->connect(scaled_background->output("Value"), scaled_composite->input("Value2"));
          graph->connect(bg_zero->output("Value"), inverse_bg_zero->input("Value2"));
          graph->connect(scaled_composite->output("Value"), safe_scaled->input("Value1"));
          graph->connect(inverse_bg_zero->output("Value"), safe_scaled->input("Value2"));
          graph->connect(safe_scaled->output("Value"), over_term->input("Value1"));
          graph->connect(over_limit->output("Value"), over_term->input("Value2"));
          graph->connect(base_term->output("Value"), composited->input("Value1"));
          graph->connect(over_term->output("Value"), composited->input("Value2"));
          if (mix_link != node.links.end()) {
            ShaderOutput *mix = ctx.resolve_output(mix_link->second);
            graph->connect(mix, mixed_composite->input("Value2"));
            graph->connect(mix, one_minus_mix->input("Value2"));
          }
          graph->connect(composited->output("Value"), mixed_composite->input("Value1"));
          graph->connect(one_minus_mix->output("Value"), background_term->input("Value2"));
          graph->connect(mixed_composite->output("Value"), result->input("Value1"));
          graph->connect(background_term->output("Value"), result->input("Value2"));
          graph->connect(result->output("Value"), combine->input(channel));
        }
      }
      else if (node.nodedef == in_color4_id || node.nodedef == mask_color4_id) {
        const bool mask = node.nodedef == mask_color4_id;
        ShaderNode *alpha_gate = lookup(prefix + (mask ? "fg_alpha_mix" : "bg_alpha_mix"));
        ShaderNode *gated = lookup(prefix + "gated");
        ShaderNode *one_minus_mix = lookup(prefix + "one_minus_mix");
        ShaderNode *background_term = lookup(prefix + "background_term");
        ShaderNode *result = lookup(prefix + "result");
        if (stage_missing) {
          return false;
        }
        if (mask ? fg_link != node.links.end() : bg_link != node.links.end()) {
          graph->connect(mask ? alpha_output(fg_link) : alpha_output(bg_link),
                         alpha_gate->input("Value1"));
        }
        if (mix_link != node.links.end()) {
          ShaderOutput *mix = ctx.resolve_output(mix_link->second);
          graph->connect(mix, alpha_gate->input("Value2"));
          graph->connect(mix, one_minus_mix->input("Value2"));
        }
        if (!mask && fg) {
          graph->connect(fg, gated->input("Value1"));
        }
        if (bg) {
          if (mask) {
            graph->connect(bg, gated->input("Value1"));
          }
          graph->connect(bg, background_term->input("Value1"));
        }
        graph->connect(alpha_gate->output("Value"), gated->input("Value2"));
        graph->connect(one_minus_mix->output("Value"), background_term->input("Value2"));
        graph->connect(gated->output("Value"), result->input("Value1"));
        graph->connect(background_term->output("Value"), result->input("Value2"));
        if (channel[0] != 'A') {
          graph->connect(result->output("Value"), combine->input(channel));
        }
      }
      else if (node.nodedef == matte_color4_id || node.nodedef == over_color4_id) {
        const bool matte = node.nodedef == matte_color4_id;
        ShaderNode *one_minus_fg_alpha = lookup(prefix + "one_minus_fg_alpha");
        ShaderNode *foreground_term = matte ? lookup(prefix + "foreground_term") : nullptr;
        ShaderNode *background_alpha_term = lookup(prefix + "background_alpha_term");
        ShaderNode *composited = lookup(prefix + "composited");
        ShaderNode *mixed_composite = lookup(prefix + "mixed_composite");
        ShaderNode *one_minus_mix = lookup(prefix + "one_minus_mix");
        ShaderNode *background_term = lookup(prefix + "background_term");
        ShaderNode *result = lookup(prefix + "result");
        if (stage_missing) {
          return false;
        }
        if (fg_link != node.links.end()) {
          graph->connect(alpha_output(fg_link), one_minus_fg_alpha->input("Value2"));
        }
        if (matte && fg) {
          graph->connect(fg, foreground_term->input("Value1"));
          if (channel[0] != 'A') {
            graph->connect(alpha_output(fg_link), foreground_term->input("Value2"));
          }
        }
        if (bg) {
          graph->connect(bg, background_alpha_term->input("Value1"));
          graph->connect(bg, background_term->input("Value1"));
        }
        graph->connect(one_minus_fg_alpha->output("Value"),
                       background_alpha_term->input("Value2"));
        if (matte) {
          graph->connect(foreground_term->output("Value"), composited->input("Value1"));
        }
        else if (fg) {
          graph->connect(fg, composited->input("Value1"));
        }
        graph->connect(background_alpha_term->output("Value"), composited->input("Value2"));
        if (mix_link != node.links.end()) {
          ShaderOutput *mix = ctx.resolve_output(mix_link->second);
          graph->connect(mix, mixed_composite->input("Value2"));
          graph->connect(mix, one_minus_mix->input("Value2"));
        }
        graph->connect(composited->output("Value"), mixed_composite->input("Value1"));
        graph->connect(one_minus_mix->output("Value"), background_term->input("Value2"));
        graph->connect(mixed_composite->output("Value"), result->input("Value1"));
        graph->connect(background_term->output("Value"), result->input("Value2"));
        if (channel[0] != 'A') {
          graph->connect(result->output("Value"), combine->input(channel));
        }
      }
      else {
        ShaderNode *one_minus_bg_alpha = lookup(prefix + "one_minus_bg_alpha");
        ShaderNode *foreground_alpha_term = lookup(prefix + "foreground_alpha_term");
        ShaderNode *mixed_foreground = lookup(prefix + "mixed_foreground");
        ShaderNode *one_minus_mix = lookup(prefix + "one_minus_mix");
        ShaderNode *background_term = lookup(prefix + "background_term");
        ShaderNode *result = lookup(prefix + "result");
        if (stage_missing) {
          return false;
        }
        if (bg_link != node.links.end()) {
          graph->connect(alpha_output(bg_link), one_minus_bg_alpha->input("Value2"));
        }
        if (fg) {
          graph->connect(fg, foreground_alpha_term->input("Value1"));
        }
        graph->connect(one_minus_bg_alpha->output("Value"),
                       foreground_alpha_term->input("Value2"));
        if (mix_link != node.links.end()) {
          ShaderOutput *mix = ctx.resolve_output(mix_link->second);
          graph->connect(mix, mixed_foreground->input("Value2"));
          graph->connect(mix, one_minus_mix->input("Value2"));
        }
        graph->connect(foreground_alpha_term->output("Value"),
                       mixed_foreground->input("Value1"));
        if (bg) {
          graph->connect(bg, background_term->input("Value1"));
        }
        graph->connect(one_minus_mix->output("Value"), background_term->input("Value2"));
        graph->connect(mixed_foreground->output("Value"), result->input("Value1"));
        graph->connect(background_term->output("Value"), result->input("Value2"));
        if (channel[0] != 'A') {
          graph->connect(result->output("Value"), combine->input(channel));
        }
      }
    }
    return true;
  }
  if (scalar_blend_type(node.nodedef, nullptr) || color_blend_type(node.nodedef, nullptr) ||
      color4_blend_type(node.nodedef, nullptr))
  {
    MixColorNode *blend = static_cast<MixColorNode *>(ctx.require_lowered(node.name, node));
    if (blend == nullptr) {
      return false;
    }
    const auto connect_if_linked = [&](const char *input, ShaderInput *socket) {
      if (const auto link = node.links.find(input); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), socket);
      }
    };
    connect_if_linked("bg", blend->input("A"));
    connect_if_linked("fg", blend->input("B"));
    connect_if_linked("mix", blend->input("Factor"));
    if (color4_blend_type(node.nodedef, nullptr)) {
      ShaderNode *alpha_background = ctx.require_lowered(node.name + ".Alpha.background", node);
      ShaderNode *alpha_foreground = ctx.require_lowered(node.name + ".Alpha.foreground", node);
      ShaderNode *alpha_blend = ctx.require_lowered(node.name + ".Alpha.blend", node);
      ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha.legacy_rgb", node);
      if (alpha_background == nullptr || alpha_foreground == nullptr || alpha_blend == nullptr ||
          alpha == nullptr)
      {
        return false;
      }
      if (const auto link = node.links.find("bg"); link != node.links.end()) {
        ShaderOutput *output = ctx.resolve_color4_alpha(link->second);
        graph->connect(output, alpha_background->input("Red"));
        graph->connect(output, alpha_background->input("Green"));
        graph->connect(output, alpha_background->input("Blue"));
      }
      if (const auto link = node.links.find("fg"); link != node.links.end()) {
        ShaderOutput *output = ctx.resolve_color4_alpha(link->second);
        graph->connect(output, alpha_foreground->input("Red"));
        graph->connect(output, alpha_foreground->input("Green"));
        graph->connect(output, alpha_foreground->input("Blue"));
      }
      if (const auto link = node.links.find("mix"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), alpha_blend->input("Factor"));
      }
      graph->connect(alpha_background->output("Color"), alpha_blend->input("A"));
      graph->connect(alpha_foreground->output("Color"), alpha_blend->input("B"));
      graph->connect(alpha_blend->output("Result"), alpha->input("Color"));

      ShaderNode *alpha_delta = ctx.require_lowered(node.name + ".Alpha.delta", node);
      if (alpha_delta == nullptr) {
        return false;
      }
      ShaderNode *alpha_source = alpha_delta;
      if (node.nodedef == difference_color4_id) {
        ShaderNode *alpha_abs = ctx.require_lowered(node.name + ".Alpha.abs", node);
        if (alpha_abs == nullptr) {
          return false;
        }
        graph->connect(alpha_delta->output("Value"), alpha_abs->input("Value1"));
        alpha_source = alpha_abs;
      }
      else if (node.nodedef == screen_color4_id) {
        ShaderNode *alpha_screen = ctx.require_lowered(node.name + ".Alpha.screen", node);
        if (alpha_screen == nullptr) {
          return false;
        }
        graph->connect(alpha_delta->output("Value"), alpha_screen->input("Value2"));
        alpha_source = alpha_screen;
      }
      else if (node.nodedef == overlay_color4_id) {
        ShaderNode *upper_product = ctx.require_lowered(node.name + ".Alpha.overlay_upper_product",
                                                        node);
        ShaderNode *upper = ctx.require_lowered(node.name + ".Alpha.overlay_upper", node);
        ShaderNode *one_minus_background = ctx.require_lowered(
            node.name + ".Alpha.overlay_one_minus_background", node);
        ShaderNode *one_minus_foreground = ctx.require_lowered(
            node.name + ".Alpha.overlay_one_minus_foreground", node);
        ShaderNode *lower_product = ctx.require_lowered(node.name + ".Alpha.overlay_lower_product",
                                                        node);
        ShaderNode *lower_double = ctx.require_lowered(node.name + ".Alpha.overlay_lower_double",
                                                       node);
        ShaderNode *lower = ctx.require_lowered(node.name + ".Alpha.overlay_lower", node);
        ShaderNode *lower_delta = ctx.require_lowered(node.name + ".Alpha.overlay_delta", node);
        ShaderNode *lower_product_selected = ctx.require_lowered(
            node.name + ".Alpha.overlay_selected_product", node);
        ShaderNode *overlay = ctx.require_lowered(node.name + ".Alpha.overlay", node);
        if (upper_product == nullptr || upper == nullptr || one_minus_background == nullptr ||
            one_minus_foreground == nullptr || lower_product == nullptr ||
            lower_double == nullptr || lower == nullptr || lower_delta == nullptr ||
            lower_product_selected == nullptr || overlay == nullptr)
        {
          return false;
        }
        graph->connect(upper_product->output("Value"), upper->input("Value1"));
        graph->connect(one_minus_background->output("Value"), lower_product->input("Value1"));
        graph->connect(one_minus_foreground->output("Value"), lower_product->input("Value2"));
        graph->connect(lower_product->output("Value"), lower_double->input("Value1"));
        graph->connect(lower_double->output("Value"), lower->input("Value2"));
        graph->connect(lower->output("Value"), lower_delta->input("Value1"));
        graph->connect(upper->output("Value"), lower_delta->input("Value2"));
        graph->connect(lower_delta->output("Value"), lower_product_selected->input("Value1"));
        graph->connect(alpha_delta->output("Value"), lower_product_selected->input("Value2"));
        graph->connect(upper->output("Value"), overlay->input("Value1"));
        graph->connect(lower_product_selected->output("Value"), overlay->input("Value2"));
        alpha_source = overlay;
      }
      ShaderNode *alpha_product = ctx.require_lowered(node.name + ".Alpha.product", node);
      ShaderNode *alpha_one_minus_mix = ctx.require_lowered(node.name + ".Alpha.one_minus_mix",
                                                            node);
      ShaderNode *alpha_background_product = ctx.require_lowered(
          node.name + ".Alpha.background_product", node);
      ShaderNode *alpha_result = ctx.require_lowered(node.name + ".Alpha", node);
      if (alpha_product == nullptr || alpha_one_minus_mix == nullptr ||
          alpha_background_product == nullptr || alpha_result == nullptr)
      {
        return false;
      }
      if (const auto link = node.links.find("fg"); link != node.links.end()) {
        ShaderOutput *output = ctx.resolve_color4_alpha(link->second);
        if (node.nodedef == screen_color4_id) {
          MathNode *one_minus_foreground = graph->create_node<MathNode>();
          one_minus_foreground->name = node.name + ".Alpha.one_minus_foreground";
          one_minus_foreground->set_math_type(NODE_MATH_SUBTRACT);
          one_minus_foreground->set_value1(1.0f);
          ctx.lowered_nodes.emplace(one_minus_foreground->name, one_minus_foreground);
          graph->connect(output, one_minus_foreground->input("Value2"));
          graph->connect(one_minus_foreground->output("Value"), alpha_delta->input("Value1"));
        }
        else {
          if (node.nodedef == overlay_color4_id) {
            ShaderNode *upper_product = ctx.require_lowered(
                node.name + ".Alpha.overlay_upper_product", node);
            ShaderNode *one_minus_foreground = ctx.require_lowered(
                node.name + ".Alpha.overlay_one_minus_foreground", node);
            if (upper_product == nullptr || one_minus_foreground == nullptr) {
              return false;
            }
            graph->connect(output, upper_product->input("Value1"));
            graph->connect(output, one_minus_foreground->input("Value2"));
          }
          else {
            graph->connect(
                output, alpha_delta->input(node.nodedef == minus_color4_id ? "Value2" : "Value1"));
          }
        }
      }
      if (const auto link = node.links.find("bg"); link != node.links.end()) {
        ShaderOutput *output = ctx.resolve_color4_alpha(link->second);
        if (node.nodedef == screen_color4_id) {
          MathNode *one_minus_background = graph->create_node<MathNode>();
          one_minus_background->name = node.name + ".Alpha.one_minus_background";
          one_minus_background->set_math_type(NODE_MATH_SUBTRACT);
          one_minus_background->set_value1(1.0f);
          ctx.lowered_nodes.emplace(one_minus_background->name, one_minus_background);
          graph->connect(output, one_minus_background->input("Value2"));
          graph->connect(one_minus_background->output("Value"), alpha_delta->input("Value2"));
        }
        else {
          if (node.nodedef == overlay_color4_id) {
            ShaderNode *upper_product = ctx.require_lowered(
                node.name + ".Alpha.overlay_upper_product", node);
            ShaderNode *one_minus_background = ctx.require_lowered(
                node.name + ".Alpha.overlay_one_minus_background", node);
            if (upper_product == nullptr || one_minus_background == nullptr) {
              return false;
            }
            graph->connect(output, alpha_delta->input("Value1"));
            graph->connect(output, upper_product->input("Value2"));
            graph->connect(output, one_minus_background->input("Value2"));
          }
          else {
            graph->connect(
                output, alpha_delta->input(node.nodedef == minus_color4_id ? "Value1" : "Value2"));
          }
        }
        graph->connect(output, alpha_background_product->input("Value2"));
      }
      if (const auto link = node.links.find("mix"); link != node.links.end()) {
        ShaderOutput *output = ctx.resolve_output(link->second);
        graph->connect(output, alpha_product->input("Value2"));
        graph->connect(output, alpha_one_minus_mix->input("Value2"));
      }
      graph->connect(alpha_source->output("Value"), alpha_product->input("Value1"));
      graph->connect(alpha_one_minus_mix->output("Value"),
                     alpha_background_product->input("Value1"));
      graph->connect(alpha_product->output("Value"), alpha_result->input("Value1"));
      graph->connect(alpha_background_product->output("Value"), alpha_result->input("Value2"));
    }
    return true;
  }
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") reached the color4 compositing family with no connection handler");
}

/* --- Output resolution (verbatim from lowered_output()'s Color4 section) --- */

/* --- The exact scalar burn/dodge pair (step 16): creation and connection
 * bodies moved verbatim from lower_nodes()'s chain branches (the raw
 * `lowered_nodes.at()` reads converted to the checked accessor). --- */

bool lower_create_scalar_burn_dodge(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool burn = node.nodedef == burn_float_id;
  const auto create_math = [&](const char *suffix, const NodeMathType type) {
    MathNode *math = graph->create_node<MathNode>();
    math->name = node.name + "." + suffix;
    math->set_math_type(type);
    ctx.lowered_nodes.emplace(math->name, math);
    return math;
  };
  MathNode *foreground_term = create_math(burn ? "foreground_abs" : "denominator",
                                          burn ? NODE_MATH_ABSOLUTE : NODE_MATH_SUBTRACT);
  MathNode *denominator_abs = burn ? nullptr :
                                     create_math("denominator_abs", NODE_MATH_ABSOLUTE);
  MathNode *condition = create_math("condition", NODE_MATH_LESS_THAN);
  condition->set_value2(1.0e-8f);
  MathNode *safe_denominator = create_math("safe_denominator", NODE_MATH_ADD);
  MathNode *one_minus_background = burn ? create_math("one_minus_background",
                                                      NODE_MATH_SUBTRACT) :
                                          nullptr;
  if (one_minus_background) {
    one_minus_background->set_value1(1.0f);
  }
  if (!burn) {
    foreground_term->set_value1(1.0f);
  }
  MathNode *divide = create_math("divide", NODE_MATH_DIVIDE);
  MathNode *blend = burn ? create_math("blend", NODE_MATH_SUBTRACT) : divide;
  if (burn) {
    blend->set_value1(1.0f);
  }
  MathNode *mix_product = create_math("mix_product", NODE_MATH_MULTIPLY);
  MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
  one_minus_mix->set_value1(1.0f);
  MathNode *background_product = create_math("background_product", NODE_MATH_MULTIPLY);
  MathNode *sum = create_math("sum", NODE_MATH_ADD);
  MathNode *inverse_condition = create_math("inverse_condition", NODE_MATH_SUBTRACT);
  inverse_condition->set_value1(1.0f);
  MathNode *result = create_math("result", NODE_MATH_MULTIPLY);

  if (const auto fg = node.inputs.find("fg"); fg != node.inputs.end()) {
    foreground_term->set_value2(fg->second);
    if (burn) {
      foreground_term->set_value1(fg->second);
      safe_denominator->set_value1(fg->second);
    }
  }
  if (const auto bg = node.inputs.find("bg"); bg != node.inputs.end()) {
    if (burn) {
      one_minus_background->set_value2(bg->second);
    }
    else {
      divide->set_value1(bg->second);
    }
    background_product->set_value2(bg->second);
  }
  if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
    mix_product->set_value2(mix->second);
    one_minus_mix->set_value2(mix->second);
  }
  (void)denominator_abs;
  (void)safe_denominator;
  (void)sum;
  ShaderNode *lowered = result;
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_scalar_burn_dodge(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const bool burn = node.nodedef == burn_float_id;
  const auto fg_link = node.links.find("fg");
  const auto bg_link = node.links.find("bg");
  const auto mix_link = node.links.find("mix");
  ShaderNode *foreground_term = ctx.require_lowered(
      node.name + (burn ? ".foreground_abs" : ".denominator"), node);
  ShaderNode *denominator_abs = burn ? nullptr :
                                       ctx.require_lowered(node.name + ".denominator_abs", node);
  ShaderNode *condition = ctx.require_lowered(node.name + ".condition", node);
  ShaderNode *safe_denominator = ctx.require_lowered(node.name + ".safe_denominator", node);
  ShaderNode *one_minus_background = burn ? ctx.require_lowered(node.name +
                                                                    ".one_minus_background",
                                                                node) :
                                            nullptr;
  ShaderNode *divide = ctx.require_lowered(node.name + ".divide", node);
  ShaderNode *blend = burn ? ctx.require_lowered(node.name + ".blend", node) : divide;
  ShaderNode *mix_product = ctx.require_lowered(node.name + ".mix_product", node);
  ShaderNode *one_minus_mix = ctx.require_lowered(node.name + ".one_minus_mix", node);
  ShaderNode *background_product = ctx.require_lowered(node.name + ".background_product", node);
  ShaderNode *sum = ctx.require_lowered(node.name + ".sum", node);
  ShaderNode *inverse_condition = ctx.require_lowered(node.name + ".inverse_condition", node);
  ShaderNode *result = ctx.require_lowered(node.name, node);
  if (foreground_term == nullptr || (!burn && denominator_abs == nullptr) ||
      condition == nullptr || safe_denominator == nullptr ||
      (burn && one_minus_background == nullptr) || divide == nullptr || blend == nullptr ||
      mix_product == nullptr || one_minus_mix == nullptr || background_product == nullptr ||
      sum == nullptr || inverse_condition == nullptr || result == nullptr)
  {
    return false;
  }

  if (burn) {
    if (fg_link != node.links.end()) {
      ShaderOutput *fg = ctx.resolve_output(fg_link->second);
      graph->connect(fg, foreground_term->input("Value1"));
      graph->connect(fg, safe_denominator->input("Value1"));
    }
    if (bg_link != node.links.end()) {
      graph->connect(ctx.resolve_output(bg_link->second),
                     one_minus_background->input("Value2"));
    }
    graph->connect(foreground_term->output("Value"), condition->input("Value1"));
    graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
    graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
    graph->connect(one_minus_background->output("Value"), divide->input("Value1"));
    graph->connect(divide->output("Value"), blend->input("Value2"));
  }
  else {
    if (fg_link != node.links.end()) {
      graph->connect(ctx.resolve_output(fg_link->second), foreground_term->input("Value2"));
    }
    if (bg_link != node.links.end()) {
      graph->connect(ctx.resolve_output(bg_link->second), divide->input("Value1"));
    }
    graph->connect(foreground_term->output("Value"), denominator_abs->input("Value1"));
    graph->connect(denominator_abs->output("Value"), condition->input("Value1"));
    graph->connect(foreground_term->output("Value"), safe_denominator->input("Value1"));
    graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
    graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
  }
  if (bg_link != node.links.end()) {
    graph->connect(ctx.resolve_output(bg_link->second), background_product->input("Value2"));
  }
  if (mix_link != node.links.end()) {
    ShaderOutput *mix = ctx.resolve_output(mix_link->second);
    graph->connect(mix, mix_product->input("Value2"));
    graph->connect(mix, one_minus_mix->input("Value2"));
  }
  graph->connect(blend->output("Value"), mix_product->input("Value1"));
  graph->connect(one_minus_mix->output("Value"), background_product->input("Value1"));
  graph->connect(mix_product->output("Value"), sum->input("Value1"));
  graph->connect(background_product->output("Value"), sum->input("Value2"));
  graph->connect(condition->output("Value"), inverse_condition->input("Value2"));
  graph->connect(sum->output("Value"), result->input("Value1"));
  graph->connect(inverse_condition->output("Value"), result->input("Value2"));
  return true;
}

ShaderOutput *resolve_color4_composite_output(const Link &link,
                                              const Node &source,
                                              const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  /* Verbatim from lowered_output()'s blend term (step 16): the scalar and
   * color3 blends (exact burn/dodge excluded) resolve "Result" for any link
   * type, exactly as the chain's membership term did. */
  if (scalar_blend_type(source.nodedef, nullptr) ||
      (color_blend_type(source.nodedef, nullptr) && !is_exact_color_burn_dodge(source.nodedef)))
  {
    return lowered->output("Result");
  }
  /* The exact float/color3 burn/dodge pairs resolved through the generic
   * Float/Color3 section tails. */
  if (link.type == Type::Float) {
    return lowered->output("Value");
  }
  if (link.type == Type::Color3) {
    return lowered->output("Color");
  }
  if (link.type == Type::Color4) {
    if (source.nodedef == burn_color4_id || source.nodedef == dodge_color4_id) {
      return lowered->output("Color");
    }
    if (is_color4_alpha_composite(source.nodedef)) {
      return lowered->output("Color");
    }
    if (color4_blend_type(source.nodedef, nullptr)) {
      return lowered->output("Result");
    }
  }
  return nullptr;
}

/* Replaces this family's branches in graph.cpp's lowered_color4_alpha_output()
 * chain: every id here emits a scalar ".Alpha" MathNode result in the
 * creation pass. */
ShaderOutput *lowered_color4_composite_alpha(const Link &link,
                                             const Node & /*source*/,
                                             const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

/* --- Validation --- */

}  // namespace

/* The fused mix/blend/composite/burn-dodge validate body, verbatim from
 * validate()'s chain branch (the god branch is gone since step 16: every
 * member id validates through this body now). It is registered for the
 * compositing, blend and burn/dodge ids by this file and for the mix ids by
 * lower_color4_mix.cpp (the body is one fused admission over all its member
 * shapes — exporting it once is the smaller deviation from the
 * one-symbol-per-family-file convention, the fused-validate precedent). */
bool validate_color4_blend_mix_composite(const Node &node, const ValidateContext &ctx)
{
  const Type value_type = is_exact_scalar_burn_dodge(node.nodedef) ?
                              Type::Float :
                          is_exact_color_burn_dodge(node.nodedef) ?
                              exact_color_burn_dodge_type(node.nodedef) :
                          color_blend_type(node.nodedef, nullptr) ? Type::Color3 :
                          (color4_blend_type(node.nodedef, nullptr) ||
                           is_color4_alpha_composite(node.nodedef)) ?
                                                                    Type::Color4 :
                          is_mix(node.nodedef) ? mix_value_type(node.nodedef) :
                                                 Type::Float;
  const Type factor_type = is_mix(node.nodedef) ? mix_factor_type(node.nodedef) : Type::Float;
  const auto output = node.outputs.find("out");
  const auto valid_value = [&](const char *name) {
    const float *literal_float = ValidateContext::find(node.inputs, name);
    const float3 *literal_color3 = ValidateContext::find(node.color3_inputs, name);
    const float4 *literal_color4 = ValidateContext::find(node.float4_inputs, name);
    const float2 *literal_vector2 = ValidateContext::find(node.vector2_inputs, name);
    const float3 *literal_vector3 = ValidateContext::find(node.vector3_inputs, name);
    const float4 *literal_vector4 = ValidateContext::find(node.vector4_inputs, name);
    const bool literal = value_type == Type::Float   ? literal_float != nullptr :
                         value_type == Type::Color3  ? literal_color3 != nullptr :
                         value_type == Type::Color4  ? literal_color4 != nullptr :
                         value_type == Type::Vector2 ? literal_vector2 != nullptr :
                         value_type == Type::Vector3 ? literal_vector3 != nullptr :
                                                       literal_vector4 != nullptr;
    const auto link = node.links.find(name);
    const auto finite_color = [&](const float3 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    const auto finite_four = [&](const float4 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
             std::isfinite(value.w);
    };
    const auto finite_two = [&](const float2 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y);
    };
    return literal != (link != node.links.end()) &&
           (!literal ||
            (value_type == Type::Float   ? std::isfinite(*literal_float) :
             value_type == Type::Color3  ? finite_color(*literal_color3) :
             value_type == Type::Color4  ? finite_four(*literal_color4) :
             value_type == Type::Vector2 ? finite_two(*literal_vector2) :
             value_type == Type::Vector3 ? finite_color(*literal_vector3) :
                                           finite_four(*literal_vector4))) &&
           (link == node.links.end() || ctx.valid_link(link->second, value_type));
  };
  const auto valid_factor = [&]() {
    const float *literal_float = ValidateContext::find(node.inputs, "mix");
    const float3 *literal_color3 = ValidateContext::find(node.color3_inputs, "mix");
    const float4 *literal_color4 = ValidateContext::find(node.float4_inputs, "mix");
    const float2 *literal_vector2 = ValidateContext::find(node.vector2_inputs, "mix");
    const float3 *literal_vector3 = ValidateContext::find(node.vector3_inputs, "mix");
    const float4 *literal_vector4 = ValidateContext::find(node.vector4_inputs, "mix");
    const bool literal = factor_type == Type::Float   ? literal_float != nullptr :
                         factor_type == Type::Color3  ? literal_color3 != nullptr :
                         factor_type == Type::Color4  ? literal_color4 != nullptr :
                         factor_type == Type::Vector2 ? literal_vector2 != nullptr :
                         factor_type == Type::Vector3 ? literal_vector3 != nullptr :
                                                        literal_vector4 != nullptr;
    const auto link = node.links.find("mix");
    const auto finite_color = [](const float3 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    const auto finite_four = [](const float4 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
             std::isfinite(value.w);
    };
    const auto finite_two = [](const float2 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y);
    };
    return literal != (link != node.links.end()) &&
           (!literal ||
            (factor_type == Type::Float   ? std::isfinite(*literal_float) :
             factor_type == Type::Color3  ? finite_color(*literal_color3) :
             factor_type == Type::Color4  ? finite_four(*literal_color4) :
             factor_type == Type::Vector2 ? finite_two(*literal_vector2) :
             factor_type == Type::Vector3 ? finite_color(*literal_vector3) :
                                            finite_four(*literal_vector4))) &&
           (link == node.links.end() || ctx.valid_link(link->second, factor_type));
  };
  if (!valid_value("bg") || !valid_value("fg") || !valid_factor() ||
      node.links.size() + node.inputs.size() + node.color3_inputs.size() +
              node.float4_inputs.size() + node.vector2_inputs.size() +
              node.vector3_inputs.size() + node.vector4_inputs.size() !=
          3 ||
      !node.int_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty() || output == node.outputs.end() ||
      output->second != value_type || node.outputs.size() != 1)
  {
    return false;
  }
  return true;
}

void register_color4_composite_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_color4_blend_mix_composite,
                           lower_create_color4_composite,
                           lower_connect_color4_composite,
                           resolve_color4_composite_output};
  /* Every id in this file owns its alpha sidecar. */
  handlers.lowered_color4_alpha = lowered_color4_composite_alpha;
  for (const char *id : {plus_color4_id,
                         minus_color4_id,
                         difference_color4_id,
                         burn_color4_id,
                         dodge_color4_id,
                         screen_color4_id,
                         overlay_color4_id,
                         disjointover_color4_id,
                         in_color4_id,
                         mask_color4_id,
                         matte_color4_id,
                         out_color4_id,
                         over_color4_id})
  {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after the id group: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_color4_alpha = nullptr;
  /* The float/color3 blend siblings and the exact color3 burn/dodge pair
   * (step 16): the fused creation/connection bodies above already carry
   * their arms verbatim. */
  for (const char *id : {plus_float_id,
                         minus_float_id,
                         difference_float_id,
                         screen_float_id,
                         overlay_float_id,
                         plus_color3_id,
                         minus_color3_id,
                         difference_color3_id,
                         burn_color3_id,
                         dodge_color3_id,
                         screen_color3_id,
                         overlay_color3_id})
  {
    registry.add(id, handlers);
  }
  /* The exact scalar burn/dodge pair (step 16): the moved god bodies. */
  handlers.lower_create = lower_create_scalar_burn_dodge;
  handlers.lower_connect = lower_connect_scalar_burn_dodge;
  for (const char *id : {burn_float_id, dodge_float_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
