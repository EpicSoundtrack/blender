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

/* The fused mix/blend/composite/burn-dodge validate body, defined once in
 * lower_color4_composite.cpp (the fused-validate precedent); this file
 * registers it for the mix_color4 pair the same chain branch admitted. */
bool validate_color4_blend_mix_composite(const Node &node, const ValidateContext &ctx);

namespace {

/* MaterialX mix and inside/outside masking in every value type (see
 * lower_color4_composite.cpp for the blend/composite siblings): mix is a
 * genuine lerp per channel including the color4 alpha and vector4 W
 * sidecars; inside = in * mask and outside = in * (1 - mask) multiply the
 * value and the color4 alpha sidecar by the same scalar mask. The color4
 * pairs registered here first (the color4-sidecar lane); step 16 registered
 * the remaining mix and inside/outside ids on the same fused bodies, which
 * were already verbatim copies of the god chain's fused branches. */
constexpr const char *mix_color4_id = "ND_mix_color4";
constexpr const char *mix_color4_color4_id = "ND_mix_color4_color4";
constexpr const char *inside_color4_id = "ND_inside_color4";
constexpr const char *outside_color4_id = "ND_outside_color4";

constexpr const char *mix_float_id = "ND_mix_float";
constexpr const char *mix_color3_id = "ND_mix_color3";
constexpr const char *mix_color3_color3_id = "ND_mix_color3_color3";
constexpr const char *mix_vector2_id = "ND_mix_vector2";
constexpr const char *mix_vector2_vector2_id = "ND_mix_vector2_vector2";
constexpr const char *mix_vector3_id = "ND_mix_vector3";
constexpr const char *mix_vector3_vector3_id = "ND_mix_vector3_vector3";
constexpr const char *mix_vector4_id = "ND_mix_vector4";
constexpr const char *mix_vector4_vector4_id = "ND_mix_vector4_vector4";
constexpr const char *inside_float_id = "ND_inside_float";
constexpr const char *outside_float_id = "ND_outside_float";
constexpr const char *inside_color3_id = "ND_inside_color3";
constexpr const char *outside_color3_id = "ND_outside_color3";

/* Family-local copies: graph.cpp keeps its own originals because the staying
 * fused mix/inside-outside branches (float/color3/vector members), the
 * vector4 literal-payload admission list and the staying W-chain membership
 * inspect nodes of any nodedef through them. */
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

bool is_inside_outside(const string &nodedef)
{
  return nodedef == inside_float_id || nodedef == outside_float_id ||
         nodedef == inside_color3_id || nodedef == outside_color3_id ||
         nodedef == inside_color4_id || nodedef == outside_color4_id;
}

bool is_outside(const string &nodedef)
{
  return nodedef == outside_float_id || nodedef == outside_color3_id ||
         nodedef == outside_color4_id;
}

Type inside_outside_type(const string &nodedef)
{
  if (nodedef == inside_color3_id || nodedef == outside_color3_id) {
    return Type::Color3;
  }
  if (nodedef == inside_color4_id || nodedef == outside_color4_id) {
    return Type::Color4;
  }
  return Type::Float;
}

/* --- Validation (inside/outside; the mix pair registers the exported fused
 * body above) --- */

bool validate_color4_inside_outside(const Node &node, const ValidateContext &ctx)
{
  const Type value_type = inside_outside_type(node.nodedef);
  const auto output = node.outputs.find("out");
  const auto valid_mask = [&]() {
    const auto literal = node.inputs.find("mask");
    const auto link = node.links.find("mask");
    return (literal != node.inputs.end()) != (link != node.links.end()) &&
           (literal != node.inputs.end() ? std::isfinite(literal->second) :
                                           ctx.valid_link(link->second, Type::Float));
  };
  const auto valid_input = [&]() {
    const auto link = node.links.find("in");
    if (value_type == Type::Float) {
      const auto literal = node.inputs.find("in");
      return (literal != node.inputs.end()) != (link != node.links.end()) &&
             (literal != node.inputs.end() ? std::isfinite(literal->second) :
                                             ctx.valid_link(link->second, value_type));
    }
    if (value_type == Type::Color3) {
      const auto literal = node.color3_inputs.find("in");
      return (literal != node.color3_inputs.end()) != (link != node.links.end()) &&
             (literal != node.color3_inputs.end() ? ctx.finite(literal->second) :
                                                    ctx.valid_link(link->second, value_type));
    }
    const auto literal = node.float4_inputs.find("in");
    return (literal != node.float4_inputs.end()) != (link != node.links.end()) &&
           (literal != node.float4_inputs.end() ? ctx.finite(literal->second) :
                                                  ctx.valid_link(link->second, value_type));
  };
  const size_t expected_float_inputs = size_t(node.inputs.contains("mask")) +
                                       size_t(value_type == Type::Float &&
                                              node.inputs.contains("in"));
  if (!valid_mask() || !valid_input() || node.inputs.size() != expected_float_inputs ||
      node.color3_inputs.size() !=
          size_t(value_type == Type::Color3 && node.color3_inputs.contains("in")) ||
      node.float4_inputs.size() !=
          size_t(value_type == Type::Color4 && node.float4_inputs.contains("in")) ||
      node.links.size() !=
          2 - expected_float_inputs - node.color3_inputs.size() - node.float4_inputs.size() ||
      !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      output == node.outputs.end() || output->second != value_type || node.outputs.size() != 1)
  {
    return false;
  }
  return true;
}

/* --- Creation handlers (verbatim from lower_nodes()'s creation pass; the
 * non-family float/color3/vector arms of the fused bodies are retained
 * verbatim and are unreachable here because only the registered color4 ids
 * dispatch through this file). --- */

bool lower_create_color4_inside_outside(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  const Type value_type = inside_outside_type(node.nodedef);
  const bool outside = is_outside(node.nodedef);
  MathNode *one_minus_mask = nullptr;
  if (outside) {
    one_minus_mask = graph->create_node<MathNode>();
    one_minus_mask->name = node.name + ".mask";
    one_minus_mask->set_math_type(NODE_MATH_SUBTRACT);
    one_minus_mask->set_value1(1.0f);
    if (const auto mask = node.inputs.find("mask"); mask != node.inputs.end()) {
      one_minus_mask->set_value2(mask->second);
    }
    ctx.lowered_nodes.emplace(one_minus_mask->name, one_minus_mask);
  }
  if (value_type == Type::Float) {
    MathNode *multiply = graph->create_node<MathNode>();
    multiply->set_math_type(NODE_MATH_MULTIPLY);
    if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
      multiply->set_value1(input->second);
    }
    if (!outside) {
      if (const auto mask = node.inputs.find("mask"); mask != node.inputs.end()) {
        multiply->set_value2(mask->second);
      }
    }
    lowered = multiply;
  }
  else if (value_type == Type::Color3) {
    CombineColorNode *mask = graph->create_node<CombineColorNode>();
    mask->name = node.name + ".mask_color";
    mask->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (!outside) {
      if (const auto mask_value = node.inputs.find("mask"); mask_value != node.inputs.end()) {
        mask->set_r(mask_value->second);
        mask->set_g(mask_value->second);
        mask->set_b(mask_value->second);
      }
    }
    MixNode *multiply = graph->create_node<MixNode>();
    multiply->set_mix_type(NODE_MIX_MUL);
    multiply->set_fac(1.0f);
    if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end()) {
      multiply->set_color1(input->second);
    }
    ctx.lowered_nodes.emplace(mask->name, mask);
    lowered = multiply;
  }
  else {
    CombineColorNode *mask = graph->create_node<CombineColorNode>();
    mask->name = node.name + ".mask_color";
    mask->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (!outside) {
      if (const auto mask_value = node.inputs.find("mask"); mask_value != node.inputs.end()) {
        mask->set_r(mask_value->second);
        mask->set_g(mask_value->second);
        mask->set_b(mask_value->second);
      }
    }
    MixNode *multiply = graph->create_node<MixNode>();
    multiply->set_mix_type(NODE_MIX_MUL);
    multiply->set_fac(1.0f);
    const float4 *value_literal = ctx.find(node.float4_inputs, "in");
    const float4 value = value_literal != nullptr ? *value_literal : zero_float4();
    multiply->set_color1(make_float3(value.x, value.y, value.z));
    MathNode *alpha = graph->create_node<MathNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_math_type(NODE_MATH_MULTIPLY);
    alpha->set_value1(value.w);
    if (!outside) {
      if (const auto mask_value = node.inputs.find("mask"); mask_value != node.inputs.end()) {
        alpha->set_value2(mask_value->second);
      }
    }
    ctx.lowered_nodes.emplace(mask->name, mask);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    lowered = multiply;
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_color4_mix(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  const Type value_type = mix_value_type(node.nodedef);
  if (value_type == Type::Float) {
    MathNode *delta = graph->create_node<MathNode>();
    delta->name = node.name + ".delta";
    delta->set_math_type(NODE_MATH_SUBTRACT);
    if (const auto foreground = node.inputs.find("fg"); foreground != node.inputs.end())
      delta->set_value1(foreground->second);
    if (const auto background = node.inputs.find("bg"); background != node.inputs.end())
      delta->set_value2(background->second);
    MathNode *product = graph->create_node<MathNode>();
    product->name = node.name + ".product";
    product->set_math_type(NODE_MATH_MULTIPLY);
    if (const auto factor = node.inputs.find("mix"); factor != node.inputs.end()) {
      product->set_value2(factor->second);
    }
    MathNode *sum = graph->create_node<MathNode>();
    sum->set_math_type(NODE_MATH_ADD);
    if (const auto background = node.inputs.find("bg"); background != node.inputs.end())
      sum->set_value1(background->second);
    ctx.lowered_nodes.emplace(delta->name, delta);
    ctx.lowered_nodes.emplace(product->name, product);
    lowered = sum;
  }
  else if (value_type == Type::Color3 || value_type == Type::Color4) {
    const bool color4 = value_type == Type::Color4;
    MixNode *delta = graph->create_node<MixNode>();
    delta->name = node.name + ".delta";
    delta->set_mix_type(NODE_MIX_SUB);
    delta->set_fac(1.0f);
    if (const auto foreground = node.color3_inputs.find("fg");
        foreground != node.color3_inputs.end())
    {
      delta->set_color1(foreground->second);
    }
    if (const auto background = node.color3_inputs.find("bg");
        background != node.color3_inputs.end())
    {
      delta->set_color2(background->second);
    }
    if (const auto foreground = node.float4_inputs.find("fg");
        foreground != node.float4_inputs.end())
    {
      delta->set_color1(
          make_float3(foreground->second.x, foreground->second.y, foreground->second.z));
    }
    if (const auto background = node.float4_inputs.find("bg");
        background != node.float4_inputs.end())
    {
      delta->set_color2(
          make_float3(background->second.x, background->second.y, background->second.z));
    }
    CombineColorNode *factor = nullptr;
    if (mix_factor_type(node.nodedef) == Type::Float) {
      factor = graph->create_node<CombineColorNode>();
      factor->name = node.name + ".factor";
      factor->set_color_type(NODE_COMBSEP_COLOR_RGB);
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        factor->set_r(mix->second);
        factor->set_g(mix->second);
        factor->set_b(mix->second);
      }
    }
    MixNode *product = graph->create_node<MixNode>();
    product->name = node.name + ".product";
    product->set_mix_type(NODE_MIX_MUL);
    product->set_fac(1.0f);
    if (const auto mix = node.color3_inputs.find("mix"); mix != node.color3_inputs.end()) {
      product->set_color2(mix->second);
    }
    if (const auto mix = node.float4_inputs.find("mix"); mix != node.float4_inputs.end()) {
      product->set_color2(make_float3(mix->second.x, mix->second.y, mix->second.z));
    }
    MixNode *sum = graph->create_node<MixNode>();
    sum->set_mix_type(NODE_MIX_ADD);
    sum->set_fac(1.0f);
    if (const auto background = node.color3_inputs.find("bg");
        background != node.color3_inputs.end())
    {
      sum->set_color1(background->second);
    }
    if (const auto background = node.float4_inputs.find("bg");
        background != node.float4_inputs.end())
    {
      sum->set_color1(
          make_float3(background->second.x, background->second.y, background->second.z));
    }
    ctx.lowered_nodes.emplace(delta->name, delta);
    if (factor) {
      ctx.lowered_nodes.emplace(factor->name, factor);
    }
    ctx.lowered_nodes.emplace(product->name, product);
    if (color4) {
      const float4 *foreground_literal = ctx.find(node.float4_inputs, "fg");
      const float4 foreground = foreground_literal != nullptr ? *foreground_literal :
                                                                zero_float4();
      const float4 *background_literal = ctx.find(node.float4_inputs, "bg");
      const float4 background = background_literal != nullptr ? *background_literal :
                                                                zero_float4();
      MathNode *alpha_delta = graph->create_node<MathNode>();
      alpha_delta->name = node.name + ".Alpha.delta";
      alpha_delta->set_math_type(NODE_MATH_SUBTRACT);
      alpha_delta->set_value1(foreground.w);
      alpha_delta->set_value2(background.w);
      MathNode *alpha_product = graph->create_node<MathNode>();
      alpha_product->name = node.name + ".Alpha.product";
      alpha_product->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        alpha_product->set_value2(mix->second);
      }
      else if (const auto mix = node.float4_inputs.find("mix");
               mix != node.float4_inputs.end())
      {
        alpha_product->set_value2(mix->second.w);
      }
      MathNode *alpha_sum = graph->create_node<MathNode>();
      alpha_sum->name = node.name + ".Alpha";
      alpha_sum->set_math_type(NODE_MATH_ADD);
      alpha_sum->set_value1(background.w);
      alpha_sum->set_value2(0.0f);
      ctx.lowered_nodes.emplace(alpha_delta->name, alpha_delta);
      ctx.lowered_nodes.emplace(alpha_product->name, alpha_product);
      ctx.lowered_nodes.emplace(alpha_sum->name, alpha_sum);
    }
    lowered = sum;
  }
  else {
    const bool vector2 = value_type == Type::Vector2;
    const bool vector4 = value_type == Type::Vector4;
    VectorMathNode *delta = graph->create_node<VectorMathNode>();
    delta->name = node.name + ".delta";
    delta->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
    if (const auto foreground = node.vector3_inputs.find("fg");
        foreground != node.vector3_inputs.end())
    {
      delta->set_vector1(foreground->second);
    }
    if (const auto background = node.vector3_inputs.find("bg");
        background != node.vector3_inputs.end())
    {
      delta->set_vector2(background->second);
    }
    if (const auto foreground = node.vector2_inputs.find("fg");
        foreground != node.vector2_inputs.end())
    {
      delta->set_vector1(make_float3(foreground->second.x, foreground->second.y, 0.0f));
    }
    if (const auto background = node.vector2_inputs.find("bg");
        background != node.vector2_inputs.end())
    {
      delta->set_vector2(make_float3(background->second.x, background->second.y, 0.0f));
    }
    if (const auto foreground = node.vector4_inputs.find("fg");
        foreground != node.vector4_inputs.end())
    {
      delta->set_vector1(
          make_float3(foreground->second.x, foreground->second.y, foreground->second.z));
    }
    if (const auto background = node.vector4_inputs.find("bg");
        background != node.vector4_inputs.end())
    {
      delta->set_vector2(
          make_float3(background->second.x, background->second.y, background->second.z));
    }
    CombineXYZNode *factor = nullptr;
    if (mix_factor_type(node.nodedef) == Type::Float) {
      factor = graph->create_node<CombineXYZNode>();
      factor->name = node.name + ".factor";
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        factor->set_x(mix->second);
        factor->set_y(mix->second);
        factor->set_z(vector2 ? 0.0f : mix->second);
      }
    }
    VectorMathNode *product = graph->create_node<VectorMathNode>();
    product->name = node.name + ".product";
    product->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
    if (const auto mix = node.vector2_inputs.find("mix"); mix != node.vector2_inputs.end()) {
      product->set_vector2(make_float3(mix->second.x, mix->second.y, 0.0f));
    }
    if (const auto mix = node.vector3_inputs.find("mix"); mix != node.vector3_inputs.end()) {
      product->set_vector2(mix->second);
    }
    if (const auto mix = node.vector4_inputs.find("mix"); mix != node.vector4_inputs.end()) {
      product->set_vector2(make_float3(mix->second.x, mix->second.y, mix->second.z));
    }
    VectorMathNode *sum = graph->create_node<VectorMathNode>();
    sum->set_math_type(NODE_VECTOR_MATH_ADD);
    if (const auto background = node.vector3_inputs.find("bg");
        background != node.vector3_inputs.end())
    {
      sum->set_vector1(background->second);
    }
    if (const auto background = node.vector2_inputs.find("bg");
        background != node.vector2_inputs.end())
    {
      sum->set_vector1(make_float3(background->second.x, background->second.y, 0.0f));
    }
    if (const auto background = node.vector4_inputs.find("bg");
        background != node.vector4_inputs.end())
    {
      sum->set_vector1(
          make_float3(background->second.x, background->second.y, background->second.z));
    }
    ctx.lowered_nodes.emplace(delta->name, delta);
    if (factor) {
      ctx.lowered_nodes.emplace(factor->name, factor);
    }
    ctx.lowered_nodes.emplace(product->name, product);
    if (vector4) {
      const float4 *foreground_literal = ctx.find(node.vector4_inputs, "fg");
      const float4 foreground = foreground_literal != nullptr ? *foreground_literal :
                                                                zero_float4();
      const float4 *background_literal = ctx.find(node.vector4_inputs, "bg");
      const float4 background = background_literal != nullptr ? *background_literal :
                                                                zero_float4();
      MathNode *w_delta = graph->create_node<MathNode>();
      w_delta->name = node.name + ".W.delta";
      w_delta->set_math_type(NODE_MATH_SUBTRACT);
      w_delta->set_value1(foreground.w);
      w_delta->set_value2(background.w);
      MathNode *w_product = graph->create_node<MathNode>();
      w_product->name = node.name + ".W.product";
      w_product->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        w_product->set_value2(mix->second);
      }
      else if (const auto mix = node.vector4_inputs.find("mix");
               mix != node.vector4_inputs.end())
      {
        w_product->set_value2(mix->second.w);
      }
      MathNode *w_sum = graph->create_node<MathNode>();
      w_sum->name = node.name + ".W";
      w_sum->set_math_type(NODE_MATH_ADD);
      w_sum->set_value1(background.w);
      w_sum->set_value2(0.0f);
      ctx.lowered_nodes.emplace(w_delta->name, w_delta);
      ctx.lowered_nodes.emplace(w_product->name, w_product);
      ctx.lowered_nodes.emplace(w_sum->name, w_sum);
    }
    lowered = sum;
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection handlers (verbatim from lower_nodes()'s connection pass) --- */

bool lower_connect_color4_inside_outside(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const Type value_type = inside_outside_type(node.nodedef);
  const bool outside = is_outside(node.nodedef);
  ShaderOutput *mask = nullptr;
  if (outside) {
    MathNode *one_minus_mask = static_cast<MathNode *>(
        ctx.require_lowered(node.name + ".mask", node));
    if (one_minus_mask == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("mask"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), one_minus_mask->input("Value2"));
    }
    mask = one_minus_mask->output("Value");
  }
  else if (const auto link = node.links.find("mask"); link != node.links.end()) {
    mask = ctx.resolve_output(link->second);
  }
  if (value_type == Type::Float) {
    MathNode *multiply = static_cast<MathNode *>(ctx.require_lowered(node.name, node));
    if (multiply == nullptr) {
      return false;
    }
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), multiply->input("Value1"));
    }
    if (mask) {
      graph->connect(mask, multiply->input("Value2"));
    }
  }
  else {
    ShaderNode *mask_color = ctx.require_lowered(node.name + ".mask_color", node);
    ShaderNode *multiply = ctx.require_lowered(node.name, node);
    if (mask_color == nullptr || multiply == nullptr) {
      return false;
    }
    if (mask) {
      for (const char *channel : {"Red", "Green", "Blue"}) {
        graph->connect(mask, mask_color->input(channel));
      }
    }
    graph->connect(mask_color->output("Color"), multiply->input("Color2"));
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), multiply->input("Color1"));
      if (value_type == Type::Color4) {
        ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
        if (alpha == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_color4_alpha(link->second), alpha->input("Value1"));
      }
    }
    if (value_type == Type::Color4) {
      if (mask) {
        ShaderNode *alpha = ctx.require_lowered(node.name + ".Alpha", node);
        if (alpha == nullptr) {
          return false;
        }
        graph->connect(mask, alpha->input("Value2"));
      }
    }
  }
  return true;
}

bool lower_connect_color4_mix(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const Type value_type = mix_value_type(node.nodedef);
  ShaderNode *delta = ctx.require_lowered(node.name + ".delta", node);
  if (delta == nullptr) {
    return false;
  }
  ShaderNode *factor = (value_type == Type::Float ||
                        mix_factor_type(node.nodedef) == Type::Color3 ||
                        mix_factor_type(node.nodedef) == Type::Color4 ||
                        mix_factor_type(node.nodedef) == Type::Vector2 ||
                        mix_factor_type(node.nodedef) == Type::Vector3 ||
                        mix_factor_type(node.nodedef) == Type::Vector4) ?
                           nullptr :
                           ctx.require_lowered(node.name + ".factor", node);
  if (factor == nullptr &&
      !(value_type == Type::Float || mix_factor_type(node.nodedef) == Type::Color3 ||
        mix_factor_type(node.nodedef) == Type::Color4 ||
        mix_factor_type(node.nodedef) == Type::Vector2 ||
        mix_factor_type(node.nodedef) == Type::Vector3 ||
        mix_factor_type(node.nodedef) == Type::Vector4))
  {
    return false;
  }
  ShaderNode *product = ctx.require_lowered(node.name + ".product", node);
  ShaderNode *sum = ctx.require_lowered(node.name, node);
  if (product == nullptr || sum == nullptr) {
    return false;
  }
  const auto connect_if_linked = [&](const char *input, ShaderInput *socket) {
    if (const auto link = node.links.find(input); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), socket);
    }
  };
  if (value_type == Type::Float) {
    connect_if_linked("fg", delta->input("Value1"));
    connect_if_linked("bg", delta->input("Value2"));
    graph->connect(delta->output("Value"), product->input("Value1"));
    if (const auto mix = node.links.find("mix"); mix != node.links.end())
      graph->connect(ctx.resolve_output(mix->second), product->input("Value2"));
    connect_if_linked("bg", sum->input("Value1"));
    graph->connect(product->output("Value"), sum->input("Value2"));
  }
  else if (value_type == Type::Color3 || value_type == Type::Color4) {
    connect_if_linked("fg", delta->input("Color1"));
    connect_if_linked("bg", delta->input("Color2"));
    if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
      ShaderOutput *mix_output = ctx.resolve_output(mix->second);
      if (mix_factor_type(node.nodedef) == Type::Color3 ||
          mix_factor_type(node.nodedef) == Type::Color4)
      {
        graph->connect(mix_output, product->input("Color2"));
      }
      else {
        graph->connect(mix_output, factor->input("Red"));
        graph->connect(mix_output, factor->input("Green"));
        graph->connect(mix_output, factor->input("Blue"));
      }
    }
    graph->connect(delta->output("Color"), product->input("Color1"));
    if (mix_factor_type(node.nodedef) == Type::Float) {
      graph->connect(factor->output("Color"), product->input("Color2"));
    }
    connect_if_linked("bg", sum->input("Color1"));
    graph->connect(product->output("Color"), sum->input("Color2"));
    if (value_type == Type::Color4) {
      ShaderNode *alpha_delta = ctx.require_lowered(node.name + ".Alpha.delta", node);
      ShaderNode *alpha_product = ctx.require_lowered(node.name + ".Alpha.product", node);
      ShaderNode *alpha_sum = ctx.require_lowered(node.name + ".Alpha", node);
      if (alpha_delta == nullptr || alpha_product == nullptr || alpha_sum == nullptr) {
        return false;
      }
      if (const auto link = node.links.find("fg"); link != node.links.end()) {
        graph->connect(ctx.resolve_color4_alpha(link->second), alpha_delta->input("Value1"));
      }
      if (const auto link = node.links.find("bg"); link != node.links.end()) {
        ShaderOutput *alpha = ctx.resolve_color4_alpha(link->second);
        graph->connect(alpha, alpha_delta->input("Value2"));
        graph->connect(alpha, alpha_sum->input("Value1"));
      }
      if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
        ShaderOutput *mix_output = mix_factor_type(node.nodedef) == Type::Color4 ?
                                       ctx.resolve_color4_alpha(mix->second) :
                                       ctx.resolve_output(mix->second);
        graph->connect(mix_output, alpha_product->input("Value2"));
      }
      graph->connect(alpha_delta->output("Value"), alpha_product->input("Value1"));
      graph->connect(alpha_product->output("Value"), alpha_sum->input("Value2"));
    }
  }
  else {
    connect_if_linked("fg", delta->input("Vector1"));
    connect_if_linked("bg", delta->input("Vector2"));
    if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
      ShaderOutput *mix_output = ctx.resolve_output(mix->second);
      if (mix_factor_type(node.nodedef) == Type::Vector2 ||
          mix_factor_type(node.nodedef) == Type::Vector3 ||
          mix_factor_type(node.nodedef) == Type::Vector4)
      {
        graph->connect(mix_output, product->input("Vector2"));
      }
      else {
        graph->connect(mix_output, factor->input("X"));
        graph->connect(mix_output, factor->input("Y"));
        graph->connect(mix_output, factor->input("Z"));
      }
    }
    graph->connect(delta->output("Vector"), product->input("Vector1"));
    if (mix_factor_type(node.nodedef) == Type::Float) {
      graph->connect(factor->output("Vector"), product->input("Vector2"));
    }
    connect_if_linked("bg", sum->input("Vector1"));
    graph->connect(product->output("Vector"), sum->input("Vector2"));
    if (value_type == Type::Vector4) {
      ShaderNode *w_delta = ctx.require_lowered(node.name + ".W.delta", node);
      ShaderNode *w_product = ctx.require_lowered(node.name + ".W.product", node);
      ShaderNode *w_sum = ctx.require_lowered(node.name + ".W", node);
      if (w_delta == nullptr || w_product == nullptr || w_sum == nullptr) {
        return false;
      }
      if (const auto link = node.links.find("fg"); link != node.links.end()) {
        graph->connect(ctx.resolve_vector4_w(link->second), w_delta->input("Value1"));
      }
      if (const auto link = node.links.find("bg"); link != node.links.end()) {
        ShaderOutput *w = ctx.resolve_vector4_w(link->second);
        graph->connect(w, w_delta->input("Value2"));
        graph->connect(w, w_sum->input("Value1"));
      }
      if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
        ShaderOutput *mix_output = mix_factor_type(node.nodedef) == Type::Vector4 ?
                                       ctx.resolve_vector4_w(mix->second) :
                                       ctx.resolve_output(mix->second);
        graph->connect(mix_output, w_product->input("Value2"));
      }
      graph->connect(w_delta->output("Value"), w_product->input("Value1"));
      graph->connect(w_product->output("Value"), w_sum->input("Value2"));
    }
  }
  return true;
}

/* --- Output resolution (verbatim from lowered_output()'s type-section
 * membership for every registered id: the color3/color4 forms resolve the
 * lowered node's "Color" socket, the float forms "Value", and the vector
 * forms "Vector" -- the exact sockets the generic Color3/Float/Vector2
 * sections' tails and the Vector3/Vector4 mix arms returned). --- */

ShaderOutput *resolve_color4_mix_output(const Link &link,
                                        const Node & /*source*/,
                                        const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (link.type == Type::Color4 || link.type == Type::Color3) {
    return lowered->output("Color");
  }
  if (link.type == Type::Float) {
    return lowered->output("Value");
  }
  if (link.type == Type::Vector2 || link.type == Type::Vector3 || link.type == Type::Vector4) {
    return lowered->output("Vector");
  }
  return nullptr;
}

/* Replaces this family's branches in graph.cpp's lowered_color4_alpha_output()
 * chain: mix and inside/outside both emit a scalar ".Alpha" MathNode in the
 * creation pass. */
ShaderOutput *lowered_color4_mix_alpha(const Link &link,
                                       const Node & /*source*/,
                                       const ResolveContext &ctx)
{
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

/* Replaces the vector4 mix pair's membership in graph.cpp's
 * lowered_vector4_w_output() trailing term: mix_vector4 emits a scalar ".W"
 * MathNode chain in the creation pass. */
ShaderOutput *lowered_vector4_mix_w(const Link &link,
                                    const Node & /*source*/,
                                    const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_color4_mix_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_color4_blend_mix_composite,
                           lower_create_color4_mix,
                           lower_connect_color4_mix,
                           resolve_color4_mix_output};
  handlers.lowered_color4_alpha = lowered_color4_mix_alpha;
  for (const char *id : {mix_color4_id, mix_color4_color4_id}) {
    registry.add(id, handlers);
  }
  /* Reset the reused aggregate's sidecar hook after each id group: a stale
   * member would silently attach the previous group's hook to the next id. */
  handlers.lowered_color4_alpha = nullptr;
  /* The remaining mix pairs (step 16): the fused creation/connection bodies
   * above already carry their float/color3/vector arms verbatim; the vector4
   * pair also owns its W sidecar resolution. */
  for (const char *id : {mix_float_id,
                         mix_color3_id,
                         mix_color3_color3_id,
                         mix_vector2_id,
                         mix_vector2_vector2_id,
                         mix_vector3_id,
                         mix_vector3_vector3_id})
  {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = lowered_vector4_mix_w;
  for (const char *id : {mix_vector4_id, mix_vector4_vector4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_vector4_w = nullptr;
  handlers.validate = validate_color4_inside_outside;
  handlers.lower_create = lower_create_color4_inside_outside;
  handlers.lower_connect = lower_connect_color4_inside_outside;
  handlers.lowered_color4_alpha = lowered_color4_mix_alpha;
  for (const char *id : {inside_color4_id, outside_color4_id}) {
    registry.add(id, handlers);
  }
  handlers.lowered_color4_alpha = nullptr;
  /* The float/color3 inside/outside pairs (step 16): same fused bodies. */
  for (const char *id :
       {inside_float_id, outside_float_id, inside_color3_id, outside_color3_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
