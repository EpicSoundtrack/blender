/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX color3 component math: the per-channel arithmetic operators
 * (separate/combine plus one MathNode per channel), the MixNode-vehicle
 * add/subtract/invert forms, clamp and safepower. (The color-correct
 * operators are the color family's; the color4 variants are the color4
 * family's.) */
constexpr const char *add_color3_id = "ND_add_color3";
constexpr const char *add_color3_fa_id = "ND_add_color3FA";
constexpr const char *subtract_color3_id = "ND_subtract_color3";
constexpr const char *subtract_color3_fa_id = "ND_subtract_color3FA";
constexpr const char *multiply_color3_id = "ND_multiply_color3";
constexpr const char *multiply_color3_fa_id = "ND_multiply_color3FA";
constexpr const char *divide_color3_id = "ND_divide_color3";
constexpr const char *divide_color3_fa_id = "ND_divide_color3FA";
constexpr const char *modulo_color3_id = "ND_modulo_color3";
constexpr const char *modulo_color3fa_id = "ND_modulo_color3FA";
constexpr const char *power_color3_id = "ND_power_color3";
constexpr const char *power_color3fa_id = "ND_power_color3FA";
constexpr const char *min_color3_id = "ND_min_color3";
constexpr const char *min_color3_fa_id = "ND_min_color3FA";
constexpr const char *max_color3_id = "ND_max_color3";
constexpr const char *max_color3_fa_id = "ND_max_color3FA";
constexpr const char *invert_color3_id = "ND_invert_color3";
constexpr const char *invert_color3fa_id = "ND_invert_color3FA";
constexpr const char *absval_color3_id = "ND_absval_color3";
constexpr const char *floor_color3_id = "ND_floor_color3";
constexpr const char *ceil_color3_id = "ND_ceil_color3";
constexpr const char *fract_color3_id = "ND_fract_color3";
constexpr const char *round_color3_id = "ND_round_color3";
constexpr const char *sign_color3_id = "ND_sign_color3";
constexpr const char *clamp_color3_id = "ND_clamp_color3";
constexpr const char *clamp_color3fa_id = "ND_clamp_color3FA";
constexpr const char *safepower_color3_id = "ND_safepower_color3";
constexpr const char *safepower_color3fa_id = "ND_safepower_color3FA";

/* MOVED whole with the family (graph.cpp's remaining callers all moved; the
 * reader keeps its own color3 predicates). */
bool color_mix_type(const string &nodedef, NodeMix *mix_type)
{
  if (nodedef == add_color3_id) {
    *mix_type = NODE_MIX_ADD;
  }
  else if (nodedef == invert_color3fa_id) {
    *mix_type = NODE_MIX_SUB;
  }
  else {
    return false;
  }
  return true;
}

bool color_unary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == absval_color3_id)
    result = NODE_MATH_ABSOLUTE;
  else if (nodedef == floor_color3_id)
    result = NODE_MATH_FLOOR;
  else if (nodedef == ceil_color3_id)
    result = NODE_MATH_CEIL;
  else if (nodedef == fract_color3_id)
    result = NODE_MATH_FRACTION;
  else if (nodedef == round_color3_id)
    result = NODE_MATH_ROUND;
  else if (nodedef == sign_color3_id)
    result = NODE_MATH_SIGN;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool color_binary_component_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == modulo_color3_id || nodedef == modulo_color3fa_id)
    result = NODE_MATH_FLOORED_MODULO;
  else if (nodedef == power_color3_id || nodedef == power_color3fa_id)
    result = NODE_MATH_POWER;
  else if (nodedef == divide_color3_id || nodedef == divide_color3_fa_id)
    result = NODE_MATH_MATERIALX_DIVIDE;
  else if (nodedef == multiply_color3_id || nodedef == multiply_color3_fa_id)
    result = NODE_MATH_MATERIALX_MULTIPLY;
  /* MaterialX min/max select an operand exactly: Mix interpolation at factor1
   * can cancel a selected finite endpoint. Invert must keep amount-in as an
   * arithmetic operation even when both ports share a possible-NaN producer. */
  else if (nodedef == min_color3_id || nodedef == min_color3_fa_id)
    result = NODE_MATH_MINIMUM;
  else if (nodedef == max_color3_id || nodedef == max_color3_fa_id)
    result = NODE_MATH_MAXIMUM;
  else if (nodedef == invert_color3_id || nodedef == subtract_color3_id)
    result = NODE_MATH_SUBTRACT;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool is_safepower_color3(const string &nodedef)
{
  return nodedef == safepower_color3_id || nodedef == safepower_color3fa_id;
}

bool safepower_color3_uses_scalar_exponent(const string &nodedef)
{
  return nodedef == safepower_color3fa_id;
}

bool color_binary_component_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == modulo_color3fa_id || nodedef == power_color3fa_id ||
         nodedef == divide_color3_fa_id || nodedef == multiply_color3_fa_id ||
         nodedef == min_color3_fa_id || nodedef == max_color3_fa_id;
}

bool color_scalar_mix_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == add_color3_fa_id)
    result = NODE_MIX_ADD;
  else if (nodedef == subtract_color3_fa_id)
    result = NODE_MIX_SUB;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

/* Family-local copy (the graph.cpp original stays for shared literal
 * checks). */
bool finite_float3_value(const float3 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

bool validate_math_color(const Node &node, const ValidateContext &ctx)
{
  NodeMix unused_mix_type;
  if (NodeMathType unused; color_binary_component_math_type(node.nodedef, &unused)) {
    const bool scalar_second = color_binary_component_math_uses_scalar_second(node.nodedef);
    const bool invert = node.nodedef == invert_color3_id;
    const char *first_name = invert ? "amount" : "in1";
    const char *second_name = invert ? "in" : "in2";
    const bool first_literal = node.color3_inputs.contains(first_name);
    const bool first_link = node.links.contains(first_name);
    const bool second_literal = scalar_second ? node.inputs.contains(second_name) :
                                                node.color3_inputs.contains(second_name);
    const bool second_link = node.links.contains(second_name);
    /* Hoisted checked reads; each deref sits behind the same short-circuit
     * guards as the original raw reads. */
    const float3 *first_value = ValidateContext::find(node.color3_inputs, first_name);
    const Link *first_link_value = ValidateContext::find(node.links, first_name);
    const float *second_scalar = ValidateContext::find(node.inputs, second_name);
    const float3 *second_color = ValidateContext::find(node.color3_inputs, second_name);
    const Link *second_link_value = ValidateContext::find(node.links, second_name);
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (first_literal == first_link || second_literal == second_link ||
        (first_literal && !ctx.finite(*first_value)) ||
        (first_link && !ctx.valid_link(*first_link_value, Type::Color3)) ||
        (second_literal && (scalar_second ? !std::isfinite(*second_scalar) :
                                            !ctx.finite(*second_color))) ||
        (second_link && !(scalar_second ? ctx.valid_finite_float_link(*second_link_value) :
                                          ctx.valid_link(*second_link_value, Type::Color3))) ||
        node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Color3 ||
        !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    return true;
  }
  if (node.nodedef == clamp_color3_id || node.nodedef == clamp_color3fa_id) {
    const bool scalar_bounds = node.nodedef == clamp_color3fa_id;
    const auto finite = [](const float3 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    for (const char *name : {"in", "low", "high"}) {
      const bool scalar = scalar_bounds && string(name) != "in";
      const bool literal = scalar ? node.inputs.contains(name) :
                                    node.color3_inputs.contains(name);
      const bool linked = node.links.contains(name);
      const float *scalar_value = ValidateContext::find(node.inputs, name);
      const float3 *color_value = ValidateContext::find(node.color3_inputs, name);
      const Link *link_value = ValidateContext::find(node.links, name);
      if (literal == linked ||
          (literal &&
           !(scalar ? std::isfinite(*scalar_value) : finite(*color_value))) ||
          (linked && !(scalar ? ctx.valid_finite_float_link(*link_value) :
                                ctx.valid_link(*link_value, Type::Color3))))
      {
        return false;
      }
    }
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (node.inputs.size() + node.color3_inputs.size() + node.links.size() != 3 ||
        node.outputs.size() != 1 || !node.outputs.contains("out") || out == nullptr ||
        *out != Type::Color3 || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
      return false;
    /* MaterialX clamp requires ordered bounds. Literal ordering is decidable here;
     * linked ordering belongs to the authored defined domain, never guessed. */
    if (!node.links.contains("low") && !node.links.contains("high")) {
      const float *low_scalar = ValidateContext::find(node.inputs, "low");
      const float *high_scalar = ValidateContext::find(node.inputs, "high");
      const float3 *low_color = ValidateContext::find(node.color3_inputs, "low");
      const float3 *high_color = ValidateContext::find(node.color3_inputs, "high");
      const float3 low = scalar_bounds ? make_float3(*low_scalar) : *low_color;
      const float3 high = scalar_bounds ? make_float3(*high_scalar) : *high_color;
      if (low.x > high.x || low.y > high.y || low.z > high.z)
        return false;
    }
    return true;
  }
  if (is_safepower_color3(node.nodedef)) {
    const bool scalar_exponent = safepower_color3_uses_scalar_exponent(node.nodedef);
    const auto finite_color = [](const float3 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    const bool first_literal = node.color3_inputs.contains("in1");
    const bool first_link = node.links.contains("in1");
    const bool second_literal = scalar_exponent ? node.inputs.contains("in2") :
                                                  node.color3_inputs.contains("in2");
    const bool second_link = node.links.contains("in2");
    const float3 *first_value = ValidateContext::find(node.color3_inputs, "in1");
    const Link *first_link_value = ValidateContext::find(node.links, "in1");
    const float *second_scalar = ValidateContext::find(node.inputs, "in2");
    const float3 *second_color = ValidateContext::find(node.color3_inputs, "in2");
    const Link *second_link_value = ValidateContext::find(node.links, "in2");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (first_literal == first_link || second_literal == second_link ||
        (first_literal && !finite_color(*first_value)) ||
        (first_link && !ctx.valid_link(*first_link_value, Type::Color3)) ||
        (second_literal && (scalar_exponent ? !std::isfinite(*second_scalar) :
                                              !finite_color(*second_color))) ||
        (second_link && !(scalar_exponent ? ctx.valid_finite_float_link(*second_link_value) :
                                            ctx.valid_link(*second_link_value, Type::Color3))) ||
        node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Color3)
    {
      return false;
    }
    return true;
  }
  if (color_scalar_mix_type(node.nodedef, &unused_mix_type)) {
    const bool color_literal = node.color3_inputs.contains("in1");
    const bool color_link = node.links.contains("in1");
    const bool scalar_literal = node.inputs.contains("in2");
    const bool scalar_link = node.links.contains("in2");
    const auto output = node.outputs.find("out");
    const float3 *color_value = ValidateContext::find(node.color3_inputs, "in1");
    const Link *color_link_value = ValidateContext::find(node.links, "in1");
    const float *scalar_value = ValidateContext::find(node.inputs, "in2");
    const Link *scalar_link_value = ValidateContext::find(node.links, "in2");
    if (color_literal == color_link || scalar_literal == scalar_link ||
        (color_literal && !ctx.finite(*color_value)) ||
        (color_link && !ctx.valid_link(*color_link_value, Type::Color3)) ||
        (scalar_literal && !std::isfinite(*scalar_value)) ||
        (scalar_link && !ctx.valid_finite_float_link(*scalar_link_value)) ||
        output == node.outputs.end() || output->second != Type::Color3 ||
        node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
        !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == invert_color3fa_id) {
    const auto finite_color = [](const float3 &value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    const bool amount_literal = node.inputs.contains("amount");
    const bool amount_link = node.links.contains("amount");
    const bool input_literal = node.color3_inputs.contains("in");
    const bool input_link = node.links.contains("in");
    const float *amount_value = ValidateContext::find(node.inputs, "amount");
    const Link *amount_link_value = ValidateContext::find(node.links, "amount");
    const float3 *input_value = ValidateContext::find(node.color3_inputs, "in");
    const Link *input_link_value = ValidateContext::find(node.links, "in");
    const Type *out = ValidateContext::find(node.outputs, "out");
    if (amount_literal == amount_link || input_literal == input_link ||
        (amount_literal && !std::isfinite(*amount_value)) ||
        (amount_link && !ctx.valid_finite_float_link(*amount_link_value)) ||
        (input_literal && !finite_color(*input_value)) ||
        (input_link && !ctx.valid_link(*input_link_value, Type::Color3)) ||
        node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
        node.outputs.size() != 1 || out == nullptr || *out != Type::Color3)
    {
      return false;
    }
    return true;
  }
  if (color_mix_type(node.nodedef, &unused_mix_type)) {
    const bool is_invert = node.nodedef == invert_color3_id;
    const char *first_name = is_invert ? "amount" : "in1";
    const char *second_name = is_invert ? "in" : "in2";
    const auto output = node.outputs.find("out");
    /* An operand may be a LITERAL or a connection. Requiring a link for both
     * made ND_divide_color3 / ND_multiply_color3 unlowerable whenever their
     * operands were authored as plain values, while the vector3 equivalents
     * lowered and round-tripped exactly on identical values. */
    const auto operand_ok = [&](const char *name) {
      if (const auto link = node.links.find(name); link != node.links.end()) {
        return ctx.valid_link(link->second, Type::Color3);
      }
      /* The literal finite check matters now that literals are admitted at
       * all: every sibling literal read in this family checks it, and
       * without it a USD author can put inf/nan straight into a MixNode
       * colour socket. */
      const auto value = node.color3_inputs.find(name);
      return value != node.color3_inputs.end() && finite_float3_value(value->second);
    };
    if (!operand_ok(first_name) || !operand_ok(second_name) || output == node.outputs.end() ||
        output->second != Type::Color3)
    {
      return false;
    }
    return true;
  }
  /* color_unary_math_type. */
  const auto input = node.color3_inputs.find("in");
  const auto input_link = node.links.find("in");
  const Type *out = ValidateContext::find(node.outputs, "out");
  if ((input == node.color3_inputs.end()) == (input_link == node.links.end()) ||
      (input != node.color3_inputs.end() && !ctx.finite(input->second)) ||
      (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Color3)) ||
      node.color3_inputs.size() != size_t(input != node.color3_inputs.end()) ||
      node.links.size() != size_t(input_link != node.links.end()) || node.outputs.size() != 1 ||
      out == nullptr || *out != Type::Color3 || !node.inputs.empty() ||
      !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool lower_create_math_color(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (NodeMix mix_type; color_mix_type(node.nodedef, &mix_type)) {
    MixNode *mix = graph->create_node<MixNode>();
    mix->set_mix_type(mix_type);
    mix->set_fac(1.0f);
    if (node.nodedef == invert_color3fa_id) {
      CombineColorNode *broadcast = graph->create_node<CombineColorNode>();
      broadcast->name = node.name + ".scalar";
      broadcast->set_color_type(NODE_COMBSEP_COLOR_RGB);
      if (const auto amount = node.inputs.find("amount"); amount != node.inputs.end()) {
        broadcast->set_r(amount->second);
        broadcast->set_g(amount->second);
        broadcast->set_b(amount->second);
      }
      if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end())
        mix->set_color2(input->second);
      lowered_nodes.emplace(broadcast->name, broadcast);
    }
    else {
      /* Literal operands are folded straight into the MixNode colour sockets;
       * connected ones are wired by the connect pass, which skips whichever
       * operand has no link. */
      const bool is_invert = node.nodedef == invert_color3_id;
      if (const auto a = node.color3_inputs.find(is_invert ? "amount" : "in1");
          a != node.color3_inputs.end())
      {
        mix->set_color1(a->second);
      }
      if (const auto b = node.color3_inputs.find(is_invert ? "in" : "in2");
          b != node.color3_inputs.end())
      {
        mix->set_color2(b->second);
      }
    }
    lowered = mix;
  }
  else if (NodeMix mix_type; color_scalar_mix_type(node.nodedef, &mix_type)) {
    MixNode *mix = graph->create_node<MixNode>();
    mix->set_mix_type(mix_type);
    mix->set_fac(1.0f);
    if (const auto value = node.color3_inputs.find("in1"); value != node.color3_inputs.end()) {
      mix->set_color1(value->second);
    }
    CombineColorNode *broadcast = graph->create_node<CombineColorNode>();
    broadcast->name = node.name + ".scalar";
    broadcast->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto value = node.inputs.find("in2"); value != node.inputs.end()) {
      broadcast->set_r(value->second);
      broadcast->set_g(value->second);
      broadcast->set_b(value->second);
    }
    lowered_nodes.emplace(broadcast->name, broadcast);
    lowered = mix;
  }
  else if (NodeMathType math_type; color_unary_math_type(node.nodedef, &math_type)) {
    SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
    separate->name = node.name + ".separate";
    separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
    if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
      separate->set_color(value->second);
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(separate->name, separate);
    for (const char *channel : {"Red", "Green", "Blue"}) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (NodeMathType math_type; color_binary_component_math_type(node.nodedef, &math_type)) {
    const bool scalar_second = color_binary_component_math_uses_scalar_second(node.nodedef);
    const bool invert = node.nodedef == invert_color3_id;
    const char *first_name = invert ? "amount" : "in1";
    const char *second_name = invert ? "in" : "in2";
    SeparateColorNode *first = graph->create_node<SeparateColorNode>();
    first->name = node.name + ".first";
    first->set_color_type(NODE_COMBSEP_COLOR_RGB);
    SeparateColorNode *second = scalar_second ? nullptr : graph->create_node<SeparateColorNode>();
    if (second) {
      second->name = node.name + ".second";
      second->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(first->name, first);
    if (second)
      lowered_nodes.emplace(second->name, second);
    for (const char *channel : {"Red", "Green", "Blue"}) {
      const auto component = [channel](const float3 &value) {
        return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
      };
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + channel;
      math->set_math_type(math_type);
      if (const auto value = node.color3_inputs.find(first_name);
          value != node.color3_inputs.end())
      {
        math->set_value1(component(value->second));
      }
      if (scalar_second) {
        if (const auto value = node.inputs.find(second_name); value != node.inputs.end()) {
          math->set_value2(value->second);
        }
      }
      else if (const auto value = node.color3_inputs.find(second_name);
               value != node.color3_inputs.end())
      {
        math->set_value2(component(value->second));
      }
      lowered_nodes.emplace(math->name, math);
    }
    lowered = combine;
  }
  else if (node.nodedef == clamp_color3_id || node.nodedef == clamp_color3fa_id) {
    const bool scalar_bounds = node.nodedef == clamp_color3fa_id;
    const float *low_scalar = ctx.find(node.inputs, "low");
    const float *high_scalar = ctx.find(node.inputs, "high");
    const float3 *low_color = ctx.find(node.color3_inputs, "low");
    const float3 *high_color = ctx.find(node.color3_inputs, "high");
    /* validate admitted literal-XOR-link per bound; a linked bound leaves the
     * literal at the placeholder the connect pass overrides. */
    const float3 low = node.links.contains("low") ?
                           make_float3(0.0f) :
                           (scalar_bounds ?
                                make_float3(low_scalar != nullptr ? *low_scalar : 0.0f) :
                                (low_color != nullptr ? *low_color : make_float3(0.0f)));
    const float3 high = node.links.contains("high") ?
                            make_float3(0.0f) :
                            (scalar_bounds ?
                                 make_float3(high_scalar != nullptr ? *high_scalar : 0.0f) :
                                 (high_color != nullptr ? *high_color : make_float3(0.0f)));
    if (!scalar_bounds) {
      for (const char *name : {"low", "high"}) {
        if (node.links.contains(name)) {
          SeparateColorNode *bound = graph->create_node<SeparateColorNode>();
          bound->name = node.name + "." + name;
          bound->set_color_type(NODE_COMBSEP_COLOR_RGB);
          lowered_nodes.emplace(bound->name, bound);
        }
      }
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
      const float lo = channel[0] == 'R' ? low.x : channel[0] == 'G' ? low.y : low.z;
      const float hi = channel[0] == 'R' ? high.x : channel[0] == 'G' ? high.y : high.z;
      MathNode *minimum = graph->create_node<MathNode>();
      minimum->name = node.name + "." + channel + ".minimum";
      minimum->set_math_type(NODE_MATH_MINIMUM);
      minimum->set_value2(hi);
      MathNode *maximum = graph->create_node<MathNode>();
      maximum->name = node.name + "." + channel + ".maximum";
      maximum->set_math_type(NODE_MATH_MAXIMUM);
      maximum->set_value2(lo);
      lowered_nodes.emplace(minimum->name, minimum);
      lowered_nodes.emplace(maximum->name, maximum);
    }
    lowered = combine;
  }
  else if (is_safepower_color3(node.nodedef)) {
    const bool scalar_exponent = safepower_color3_uses_scalar_exponent(node.nodedef);
    SeparateColorNode *first = graph->create_node<SeparateColorNode>();
    first->name = node.name + ".first";
    first->set_color_type(NODE_COMBSEP_COLOR_RGB);
    SeparateColorNode *second = scalar_exponent ? nullptr :
                                                  graph->create_node<SeparateColorNode>();
    if (second) {
      second->name = node.name + ".second";
      second->set_color_type(NODE_COMBSEP_COLOR_RGB);
    }
    CombineColorNode *combine = graph->create_node<CombineColorNode>();
    combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
    lowered_nodes.emplace(first->name, first);
    if (second)
      lowered_nodes.emplace(second->name, second);
    for (const char *c : {"Red", "Green", "Blue"}) {
      for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                         std::pair{"sign", NODE_MATH_SIGN},
                                         std::pair{"power", NODE_MATH_POWER},
                                         std::pair{"multiply", NODE_MATH_MULTIPLY}})
      {
        MathNode *m = graph->create_node<MathNode>();
        m->name = node.name + "." + c + "." + suffix;
        m->set_math_type(type);
        lowered_nodes.emplace(m->name, m);
      }
      const auto component = [c](const float3 &v) {
        return c[0] == 'R' ? v.x : c[0] == 'G' ? v.y : v.z;
      };
      ShaderNode *abs_stage = ctx.require_lowered(node.name + "." + c + ".abs", node);
      ShaderNode *sign_stage = ctx.require_lowered(node.name + "." + c + ".sign", node);
      ShaderNode *power_stage = ctx.require_lowered(node.name + "." + c + ".power", node);
      if (abs_stage == nullptr || sign_stage == nullptr || power_stage == nullptr) {
        return false;
      }
      if (const auto value = node.color3_inputs.find("in1"); value != node.color3_inputs.end()) {
        static_cast<MathNode *>(abs_stage)->set_value1(component(value->second));
        static_cast<MathNode *>(sign_stage)->set_value1(component(value->second));
      }
      if (scalar_exponent) {
        if (const auto value = node.inputs.find("in2"); value != node.inputs.end())
          static_cast<MathNode *>(power_stage)->set_value2(value->second);
      }
      else if (const auto value = node.color3_inputs.find("in2");
               value != node.color3_inputs.end())
      {
        static_cast<MathNode *>(power_stage)->set_value2(component(value->second));
      }
    }
    lowered = combine;
  }
  /* The creation chain's shared finish for the arms above. */
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_math_color(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  NodeMix unused_mix_type;
  if (color_scalar_mix_type(node.nodedef, &unused_mix_type)) {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    ShaderNode *broadcast = ctx.require_lowered(node.name + ".scalar", node);
    if (mix == nullptr || broadcast == nullptr) {
      return false;
    }
    if (const auto color = node.links.find("in1"); color != node.links.end()) {
      graph->connect(ctx.resolve_output(color->second), mix->input("Color1"));
    }
    if (const auto scalar = node.links.find("in2"); scalar != node.links.end()) {
      ShaderOutput *scalar_output = ctx.resolve_output(scalar->second);
      for (const char *channel : {"Red", "Green", "Blue"}) {
        graph->connect(scalar_output, broadcast->input(channel));
      }
    }
    graph->connect(broadcast->output("Color"), mix->input("Color2"));
    return true;
  }
  if (color_mix_type(node.nodedef, &unused_mix_type)) {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    if (mix == nullptr) {
      return false;
    }
    const bool is_invert = node.nodedef == invert_color3_id ||
                           node.nodedef == invert_color3fa_id;
    if (node.nodedef == invert_color3fa_id) {
      ShaderNode *broadcast = ctx.require_lowered(node.name + ".scalar", node);
      if (broadcast == nullptr) {
        return false;
      }
      if (const auto amount = node.links.find("amount"); amount != node.links.end()) {
        ShaderOutput *output = ctx.resolve_output(amount->second);
        for (const char *channel : {"Red", "Green", "Blue"})
          graph->connect(output, broadcast->input(channel));
      }
      graph->connect(broadcast->output("Color"), mix->input("Color1"));
    }
    else if (const auto first = node.links.find(is_invert ? "amount" : "in1");
             first != node.links.end())
    {
      /* Guarded, matching the `in2` handling directly below. This was an
       * unconditional raw links lookup, which throws std::out_of_range the
       * moment the operand is a LITERAL rather than a connection -- surfacing
       * as an uncaught C++ exception mid-render. Literal operands are folded
       * into the MixNode colour sockets during lowering instead. */
      graph->connect(ctx.resolve_output(first->second), mix->input("Color1"));
    }
    if (const auto input = node.links.find(is_invert ? "in" : "in2"); input != node.links.end())
      graph->connect(ctx.resolve_output(input->second), mix->input("Color2"));
    return true;
  }
  if (color_unary_math_type(node.nodedef, nullptr)) {
    ShaderNode *separate = ctx.require_lowered(node.name + ".separate", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (separate == nullptr || combine == nullptr) {
      return false;
    }
    /* Guarded: an unguarded raw links lookup throws std::out_of_range
     * mid-render as soon as validate admits a literal for this input -- a
     * renderer abort instead of a rejected graph. lower() seeds the literal. */
    if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
      graph->connect(ctx.resolve_output(_in_link->second), separate->input("Color"));
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
      if (math == nullptr) {
        return false;
      }
      graph->connect(separate->output(channel), math->input("Value1"));
      graph->connect(math->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (color_binary_component_math_type(node.nodedef, nullptr)) {
    const bool scalar_second = color_binary_component_math_uses_scalar_second(node.nodedef);
    const bool invert = node.nodedef == invert_color3_id;
    const char *first_name = invert ? "amount" : "in1";
    const char *second_name = invert ? "in" : "in2";
    ShaderNode *first = ctx.require_lowered(node.name + ".first", node);
    ShaderNode *second = scalar_second ? nullptr :
                                         ctx.require_lowered(node.name + ".second", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (first == nullptr || combine == nullptr || (!scalar_second && second == nullptr)) {
      return false;
    }
    const Link *first_link_value = ctx.find(node.links, first_name);
    const Link *second_link_value = ctx.find(node.links, second_name);
    const bool first_link = first_link_value != nullptr;
    const bool second_link = second_link_value != nullptr;
    if (first_link)
      graph->connect(ctx.resolve_output(*first_link_value), first->input("Color"));
    if (second && second_link)
      graph->connect(ctx.resolve_output(*second_link_value), second->input("Color"));
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderNode *math = ctx.require_lowered(node.name + "." + channel, node);
      if (math == nullptr) {
        return false;
      }
      if (first_link)
        graph->connect(first->output(channel), math->input("Value1"));
      if (second && second_link)
        graph->connect(second->output(channel), math->input("Value2"));
      else if (scalar_second && second_link)
        graph->connect(ctx.resolve_output(*second_link_value), math->input("Value2"));
      graph->connect(math->output("Value"), combine->input(channel));
    }
    return true;
  }
  if (node.nodedef == clamp_color3_id || node.nodedef == clamp_color3fa_id) {
    const bool scalar_bounds = node.nodedef == clamp_color3fa_id;
    ShaderNode *input = ctx.require_lowered(node.name + ".input", node);
    ShaderNode *combine = ctx.require_lowered(node.name, node);
    if (input == nullptr || combine == nullptr) {
      return false;
    }
    if (const auto source = node.links.find("in"); source != node.links.end()) {
      graph->connect(ctx.resolve_output(source->second), input->input("Color"));
    }
    const Link *low_link = ctx.find(node.links, "low");
    const Link *high_link = ctx.find(node.links, "high");
    if (!scalar_bounds) {
      for (const char *name : {"low", "high"}) {
        const Link *bound_link = ctx.find(node.links, name);
        if (bound_link != nullptr) {
          ShaderNode *bound = ctx.require_lowered(node.name + "." + name, node);
          if (bound == nullptr) {
            return false;
          }
          graph->connect(ctx.resolve_output(*bound_link), bound->input("Color"));
        }
      }
    }
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ShaderNode *minimum = ctx.require_lowered(node.name + "." + channel + ".minimum", node);
      ShaderNode *maximum = ctx.require_lowered(node.name + "." + channel + ".maximum", node);
      if (minimum == nullptr || maximum == nullptr) {
        return false;
      }
      if (low_link != nullptr) {
        ShaderOutput *bound;
        if (scalar_bounds) {
          bound = ctx.resolve_output(*low_link);
        }
        else {
          ShaderNode *low_bound = ctx.require_lowered(node.name + ".low", node);
          if (low_bound == nullptr) {
            return false;
          }
          bound = low_bound->output(channel);
        }
        graph->connect(bound, maximum->input("Value2"));
      }
      if (high_link != nullptr) {
        ShaderOutput *bound;
        if (scalar_bounds) {
          bound = ctx.resolve_output(*high_link);
        }
        else {
          ShaderNode *high_bound = ctx.require_lowered(node.name + ".high", node);
          if (high_bound == nullptr) {
            return false;
          }
          bound = high_bound->output(channel);
        }
        graph->connect(bound, minimum->input("Value2"));
      }
      /* Preserve the independent stdlib oracle min(max(in, low), high). */
      graph->connect(input->output(channel), maximum->input("Value1"));
      graph->connect(maximum->output("Value"), minimum->input("Value1"));
      graph->connect(minimum->output("Value"), combine->input(channel));
    }
    return true;
  }
  /* is_safepower_color3. */
  const bool scalar_exponent = safepower_color3_uses_scalar_exponent(node.nodedef);
  ShaderNode *first = ctx.require_lowered(node.name + ".first", node);
  ShaderNode *second = scalar_exponent ? nullptr :
                                         ctx.require_lowered(node.name + ".second", node);
  ShaderNode *combine = ctx.require_lowered(node.name, node);
  if (first == nullptr || combine == nullptr || (!scalar_exponent && second == nullptr)) {
    return false;
  }
  const Link *first_link_value = ctx.find(node.links, "in1");
  const Link *second_link_value = ctx.find(node.links, "in2");
  const bool first_link = first_link_value != nullptr;
  const bool second_link = second_link_value != nullptr;
  if (first_link)
    graph->connect(ctx.resolve_output(*first_link_value), first->input("Color"));
  if (second && second_link)
    graph->connect(ctx.resolve_output(*second_link_value), second->input("Color"));
  for (const char *c : {"Red", "Green", "Blue"}) {
    ShaderNode *abs = ctx.require_lowered(node.name + "." + c + ".abs", node);
    ShaderNode *sign = ctx.require_lowered(node.name + "." + c + ".sign", node);
    ShaderNode *power = ctx.require_lowered(node.name + "." + c + ".power", node);
    ShaderNode *multiply = ctx.require_lowered(node.name + "." + c + ".multiply", node);
    if (abs == nullptr || sign == nullptr || power == nullptr || multiply == nullptr) {
      return false;
    }
    if (first_link) {
      graph->connect(first->output(c), abs->input("Value1"));
      graph->connect(first->output(c), sign->input("Value1"));
    }
    graph->connect(abs->output("Value"), power->input("Value1"));
    if (second_link)
      graph->connect(scalar_exponent ? ctx.resolve_output(*second_link_value) :
                                       second->output(c),
                     power->input("Value2"));
    graph->connect(sign->output("Value"), multiply->input("Value1"));
    graph->connect(power->output("Value"), multiply->input("Value2"));
    graph->connect(multiply->output("Value"), combine->input(c));
  }
  return true;
}

ShaderOutput *resolve_math_color_output(const Link &link,
                                        const Node &source,
                                        const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  /* The Color3 section of graph.cpp's output resolution, restricted to this
   * family's producers: the generic "Color" tail (CombineColorNode and
   * MixNode both expose it). */
  if (link.type == Type::Color3) {
    return lowered->output("Color");
  }
  (void)source;
  return nullptr;
}

}  // namespace

void register_math_color_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_math_color,
                           lower_create_math_color,
                           lower_connect_math_color,
                           resolve_math_color_output};
  for (const char *id : {add_color3_id,        add_color3_fa_id,     subtract_color3_id,
                         subtract_color3_fa_id, multiply_color3_id,  multiply_color3_fa_id,
                         divide_color3_id,     divide_color3_fa_id,  modulo_color3_id,
                         modulo_color3fa_id,   power_color3_id,      power_color3fa_id,
                         min_color3_id,        min_color3_fa_id,     max_color3_id,
                         max_color3_fa_id,     invert_color3_id,     invert_color3fa_id,
                         absval_color3_id,     floor_color3_id,      ceil_color3_id,
                         fract_color3_id,      round_color3_id,      sign_color3_id,
                         clamp_color3_id,      clamp_color3fa_id,    safepower_color3_id,
                         safepower_color3fa_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
