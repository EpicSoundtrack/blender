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

/* MaterialX scalar float math: the arithmetic/trig/domain operators that
 * lower to one Cycles MathNode, plus clamp, safepower (sign-preserving
 * power) and trianglewave, and the literal-modulo fold. The shared
 * accurate-round post-pass in graph.cpp keeps running for ND_round_float
 * after this family registers (it reads the same lowered node names). */
constexpr const char *add_float_id = "ND_add_float";
constexpr const char *subtract_float_id = "ND_subtract_float";
constexpr const char *multiply_float_id = "ND_multiply_float";
constexpr const char *power_float_id = "ND_power_float";
constexpr const char *modulo_float_id = "ND_modulo_float";
constexpr const char *divide_float_id = "ND_divide_float";
constexpr const char *invert_float_id = "ND_invert_float";
constexpr const char *absval_float_id = "ND_absval_float";
constexpr const char *floor_float_id = "ND_floor_float";
constexpr const char *ceil_float_id = "ND_ceil_float";
constexpr const char *round_float_id = "ND_round_float";
constexpr const char *sqrt_float_id = "ND_sqrt_float";
constexpr const char *fract_float_id = "ND_fract_float";
constexpr const char *sign_float_id = "ND_sign_float";
constexpr const char *min_float_id = "ND_min_float";
constexpr const char *max_float_id = "ND_max_float";
constexpr const char *sin_float_id = "ND_sin_float";
constexpr const char *cos_float_id = "ND_cos_float";
constexpr const char *tan_float_id = "ND_tan_float";
constexpr const char *exp_float_id = "ND_exp_float";
constexpr const char *acos_float_id = "ND_acos_float";
constexpr const char *asin_float_id = "ND_asin_float";
constexpr const char *atan2_float_id = "ND_atan2_float";
constexpr const char *ln_float_id = "ND_ln_float";
constexpr const char *safepower_float_id = "ND_safepower_float";
constexpr const char *trianglewave_float_id = "ND_trianglewave_float";
constexpr const char *clamp_float_id = "ND_clamp_float";

/* MOVED whole with the family (graph.cpp's remaining callers all moved; the
 * reader keeps its own scalar predicates). */
bool scalar_math_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef == add_float_id) {
    *math_type = NODE_MATH_ADD;
  }
  else if (nodedef == subtract_float_id) {
    *math_type = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == multiply_float_id) {
    *math_type = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else if (nodedef == power_float_id) {
    *math_type = NODE_MATH_POWER;
  }
  else if (nodedef == modulo_float_id) {
    *math_type = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == divide_float_id) {
    *math_type = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == invert_float_id) {
    *math_type = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == absval_float_id) {
    *math_type = NODE_MATH_ABSOLUTE;
  }
  else if (nodedef == floor_float_id) {
    *math_type = NODE_MATH_FLOOR;
  }
  else if (nodedef == ceil_float_id) {
    *math_type = NODE_MATH_CEIL;
  }
  else if (nodedef == round_float_id) {
    *math_type = NODE_MATH_ROUND;
  }
  else if (nodedef == sqrt_float_id) {
    *math_type = NODE_MATH_MATERIALX_SQRT;
  }
  else if (nodedef == fract_float_id) {
    *math_type = NODE_MATH_FRACTION;
  }
  else if (nodedef == sign_float_id) {
    *math_type = NODE_MATH_SIGN;
  }
  else if (nodedef == min_float_id) {
    *math_type = NODE_MATH_MINIMUM;
  }
  else if (nodedef == max_float_id) {
    *math_type = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == sin_float_id) {
    *math_type = NODE_MATH_MATERIALX_SINE;
  }
  else if (nodedef == cos_float_id) {
    *math_type = NODE_MATH_MATERIALX_COSINE;
  }
  else if (nodedef == tan_float_id) {
    *math_type = NODE_MATH_TANGENT;
  }
  else if (nodedef == exp_float_id) {
    *math_type = NODE_MATH_EXPONENT;
  }
  else if (nodedef == acos_float_id) {
    *math_type = NODE_MATH_ARCCOSINE;
  }
  else if (nodedef == asin_float_id) {
    *math_type = NODE_MATH_ARCSINE;
  }
  else if (nodedef == atan2_float_id) {
    *math_type = NODE_MATH_ARCTAN2;
  }
  else if (nodedef == ln_float_id) {
    *math_type = NODE_MATH_LOGARITHM;
  }
  else {
    return false;
  }
  return true;
}

bool scalar_math_is_unary(const string &nodedef)
{
  return nodedef == absval_float_id || nodedef == floor_float_id || nodedef == ceil_float_id ||
         nodedef == round_float_id || nodedef == fract_float_id || nodedef == sign_float_id ||
         nodedef == sqrt_float_id || nodedef == sin_float_id || nodedef == cos_float_id ||
         nodedef == tan_float_id || nodedef == exp_float_id || nodedef == acos_float_id ||
         nodedef == asin_float_id || nodedef == ln_float_id;
}

bool is_safepower_float(const string &nodedef)
{
  return nodedef == safepower_float_id;
}

bool is_trianglewave_float(const string &nodedef)
{
  return nodedef == trianglewave_float_id;
}

bool validate_math(const Node &node, const ValidateContext &ctx)
{
  NodeMathType unused_math_type;
  if (scalar_math_type(node.nodedef, &unused_math_type)) {
    const bool is_unary = scalar_math_is_unary(node.nodedef);
    const bool is_invert = node.nodedef == invert_float_id;
    const bool is_atan2 = node.nodedef == atan2_float_id;
    const char *first_input = is_unary ? "in" :
                                         (is_invert ? "amount" : (is_atan2 ? "iny" : "in1"));
    const char *second_input = is_invert ? "in" : (is_atan2 ? "inx" : "in2");
    const auto output = node.outputs.find("out");
    const auto valid_operand = [&](const char *name) {
      const auto literal = node.inputs.find(name);
      const auto link = node.links.find(name);
      if ((literal != node.inputs.end()) == (link != node.links.end())) {
        return false;
      }
      return literal != node.inputs.end() ? std::isfinite(literal->second) :
                                            ctx.valid_link(link->second, Type::Float);
    };
    const float *modulo_divisor = ValidateContext::find(node.inputs, "in2");
    if (!valid_operand(first_input) || (!is_unary && !valid_operand(second_input)) ||
        ((node.nodedef == modulo_float_id) &&
         (modulo_divisor != nullptr && *modulo_divisor == 0.0f)) ||
        node.inputs.size() + node.links.size() != (is_unary ? 1 : 2) ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Float || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }
  if (is_safepower_float(node.nodedef)) {
    const auto output = node.outputs.find("out");
    const auto valid_operand = [&](const char *name) {
      const auto literal = node.inputs.find(name);
      const auto link = node.links.find(name);
      return (literal != node.inputs.end()) != (link != node.links.end()) &&
             (literal != node.inputs.end() ? std::isfinite(literal->second) :
                                             ctx.valid_link(link->second, Type::Float));
    };
    if (!valid_operand("in1") || !valid_operand("in2") ||
        node.inputs.size() + node.links.size() != 2 || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || output == node.outputs.end() ||
        output->second != Type::Float || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }
  if (is_trianglewave_float(node.nodedef)) {
    const auto input = node.inputs.find("in");
    const auto input_link = node.links.find("in");
    const auto output = node.outputs.find("out");
    if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
        (input != node.inputs.end() && !std::isfinite(input->second)) ||
        (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Float)) ||
        node.inputs.size() + node.links.size() != 1 || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() ||
        output == node.outputs.end() || output->second != Type::Float ||
        node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }
  /* ND_clamp_float. */
  const auto output = node.outputs.find("out");
  const auto valid_operand = [&](const char *name) {
    const auto literal = node.inputs.find(name);
    const auto link = node.links.find(name);
    if ((literal != node.inputs.end()) == (link != node.links.end())) {
      return false;
    }
    return literal != node.inputs.end() ? std::isfinite(literal->second) :
                                          ctx.valid_link(link->second, Type::Float);
  };
  if (!valid_operand("in") || !valid_operand("low") || !valid_operand("high") ||
      node.inputs.size() + node.links.size() != 3 || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      output == node.outputs.end() || output->second != Type::Float ||
      node.outputs.size() != 1)
  {
    return false;
  }
  return true;
}

bool lower_create_math(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  bool preserve_lowered_name = false;
  if (node.nodedef == modulo_float_id && node.inputs.contains("in1") &&
      node.inputs.contains("in2"))
  {
    const float *lhs_literal = ctx.require(node.inputs, "in1", node, "input");
    const float *rhs_literal = ctx.require(node.inputs, "in2", node, "input");
    if (lhs_literal == nullptr || rhs_literal == nullptr) {
      return false;
    }
    const float lhs = *lhs_literal;
    const float rhs = *rhs_literal;
    const float value = rhs != 0.0f ? lhs - std::floor(lhs / rhs) * rhs : 0.0f;
    ValueNode *result = graph->create_node<ValueNode>();
    result->name = node.name;
    result->set_value(value);
    lowered_nodes.emplace(node.name, result);
    return true;
  }
  if (is_trianglewave_float(node.nodedef)) {
    const std::pair<const char *, NodeMathType> stages[] = {{"abs", NODE_MATH_ABSOLUTE},
                                                            {"modulo", NODE_MATH_MODULO},
                                                            {"center", NODE_MATH_SUBTRACT},
                                                            {"center_abs", NODE_MATH_ABSOLUTE},
                                                            {"result", NODE_MATH_SUBTRACT}};
    for (const auto &[suffix, type] : stages) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + suffix;
      math->set_math_type(type);
      lowered_nodes.emplace(math->name, math);
    }
    ShaderNode *abs_stage = ctx.require_lowered(node.name + ".abs", node);
    ShaderNode *modulo_stage = ctx.require_lowered(node.name + ".modulo", node);
    ShaderNode *center_stage = ctx.require_lowered(node.name + ".center", node);
    ShaderNode *result_stage = ctx.require_lowered(node.name + ".result", node);
    if (abs_stage == nullptr || modulo_stage == nullptr || center_stage == nullptr ||
        result_stage == nullptr)
    {
      return false;
    }
    if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
      static_cast<MathNode *>(abs_stage)->set_value1(input->second);
    }
    static_cast<MathNode *>(modulo_stage)->set_value2(1.0f);
    static_cast<MathNode *>(center_stage)->set_value2(0.5f);
    static_cast<MathNode *>(result_stage)->set_value1(0.5f);
    lowered_nodes.emplace(node.name, result_stage);
    return true;
  }
  if (is_safepower_float(node.nodedef)) {
    for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                       std::pair{"sign", NODE_MATH_SIGN},
                                       std::pair{"power", NODE_MATH_POWER},
                                       std::pair{"multiply", NODE_MATH_MULTIPLY}})
    {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + "." + suffix;
      math->set_math_type(type);
      lowered_nodes.emplace(math->name, math);
    }
    ShaderNode *abs_stage = ctx.require_lowered(node.name + ".abs", node);
    ShaderNode *sign_stage = ctx.require_lowered(node.name + ".sign", node);
    ShaderNode *power_stage = ctx.require_lowered(node.name + ".power", node);
    ShaderNode *multiply_stage = ctx.require_lowered(node.name + ".multiply", node);
    if (abs_stage == nullptr || sign_stage == nullptr || power_stage == nullptr ||
        multiply_stage == nullptr)
    {
      return false;
    }
    if (const auto input = node.inputs.find("in1"); input != node.inputs.end()) {
      static_cast<MathNode *>(abs_stage)->set_value1(input->second);
      static_cast<MathNode *>(sign_stage)->set_value1(input->second);
    }
    if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
      static_cast<MathNode *>(power_stage)->set_value2(input->second);
    }
    lowered = multiply_stage;
    preserve_lowered_name = true;
  }
  else if (NodeMathType math_type; scalar_math_type(node.nodedef, &math_type)) {
    MathNode *math = graph->create_node<MathNode>();
    math->set_math_type(math_type);
    const bool is_unary = scalar_math_is_unary(node.nodedef);
    const bool is_atan2 = node.nodedef == atan2_float_id;
    if (node.nodedef == ln_float_id) {
      math->set_value2(M_E);
    }
    if (const auto input = node.inputs.find(
            is_unary ? "in" :
                       (node.nodedef == invert_float_id ? "amount" : (is_atan2 ? "iny" : "in1")));
        input != node.inputs.end())
    {
      math->set_value1(input->second);
    }
    if (!is_unary) {
      if (const auto input = node.inputs.find(
              node.nodedef == invert_float_id ? "in" : (is_atan2 ? "inx" : "in2"));
          input != node.inputs.end())
      {
        math->set_value2(input->second);
      }
    }
    lowered = math;
  }
  else if (node.nodedef == clamp_float_id) {
    ClampNode *clamp = graph->create_node<ClampNode>();
    clamp->set_clamp_type(NODE_CLAMP_MINMAX);
    if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
      clamp->set_value(input->second);
    }
    if (const auto input = node.inputs.find("low"); input != node.inputs.end()) {
      clamp->set_min(input->second);
    }
    if (const auto input = node.inputs.find("high"); input != node.inputs.end()) {
      clamp->set_max(input->second);
    }
    lowered = clamp;
  }
  /* The creation chain's shared finish for the else-if arms above. */
  if (!preserve_lowered_name) {
    lowered->name = node.name;
  }
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_math(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (is_safepower_float(node.nodedef)) {
    ShaderNode *absolute = ctx.require_lowered(node.name + ".abs", node);
    ShaderNode *sign = ctx.require_lowered(node.name + ".sign", node);
    ShaderNode *power = ctx.require_lowered(node.name + ".power", node);
    ShaderNode *multiply = ctx.require_lowered(node.name, node);
    if (absolute == nullptr || sign == nullptr || power == nullptr || multiply == nullptr) {
      return false;
    }
    if (const auto input = node.links.find("in1"); input != node.links.end()) {
      ShaderOutput *source = ctx.resolve_output(input->second);
      graph->connect(source, absolute->input("Value1"));
      graph->connect(source, sign->input("Value1"));
    }
    if (const auto input = node.links.find("in2"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), power->input("Value2"));
    }
    graph->connect(absolute->output("Value"), power->input("Value1"));
    graph->connect(sign->output("Value"), multiply->input("Value1"));
    graph->connect(power->output("Value"), multiply->input("Value2"));
    return true;
  }
  if (is_trianglewave_float(node.nodedef)) {
    ShaderNode *absolute = ctx.require_lowered(node.name + ".abs", node);
    ShaderNode *modulo = ctx.require_lowered(node.name + ".modulo", node);
    ShaderNode *center = ctx.require_lowered(node.name + ".center", node);
    ShaderNode *center_abs = ctx.require_lowered(node.name + ".center_abs", node);
    ShaderNode *result = ctx.require_lowered(node.name, node);
    if (absolute == nullptr || modulo == nullptr || center == nullptr ||
        center_abs == nullptr || result == nullptr)
    {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), absolute->input("Value1"));
    }
    graph->connect(absolute->output("Value"), modulo->input("Value1"));
    graph->connect(modulo->output("Value"), center->input("Value1"));
    graph->connect(center->output("Value"), center_abs->input("Value1"));
    graph->connect(center_abs->output("Value"), result->input("Value2"));
    return true;
  }
  NodeMathType unused_math_type;
  if (scalar_math_type(node.nodedef, &unused_math_type)) {
    /* A literal <modulo> was folded to a ValueNode in the creation pass and
     * has nothing to wire. */
    if (node.nodedef == modulo_float_id && node.inputs.contains("in1") &&
        node.inputs.contains("in2"))
    {
      return true;
    }
    ShaderNode *math = ctx.require_lowered(node.name, node);
    if (math == nullptr) {
      return false;
    }
    const bool is_unary = scalar_math_is_unary(node.nodedef);
    const bool is_atan2 = node.nodedef == atan2_float_id;
    if (const auto input = node.links.find(
            is_unary ? "in" :
                       (node.nodedef == invert_float_id ? "amount" : (is_atan2 ? "iny" : "in1")));
        input != node.links.end())
    {
      graph->connect(ctx.resolve_output(input->second), math->input("Value1"));
    }
    if (!is_unary) {
      if (const auto input = node.links.find(
              node.nodedef == invert_float_id ? "in" : (is_atan2 ? "inx" : "in2"));
          input != node.links.end())
      {
        graph->connect(ctx.resolve_output(input->second), math->input("Value2"));
      }
    }
    return true;
  }
  /* ND_clamp_float. */
  ShaderNode *clamp = ctx.require_lowered(node.name, node);
  if (clamp == nullptr) {
    return false;
  }
  for (const auto &[input_name, socket] :
       {std::pair{"in", "Value"}, std::pair{"low", "Min"}, std::pair{"high", "Max"}})
  {
    if (const auto input = node.links.find(input_name); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), clamp->input(socket));
    }
  }
  return true;
}

ShaderOutput *resolve_math_output(const Link &link, const Node &source, const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  /* The Float section of graph.cpp's output resolution, restricted to this
   * family's producers: clamp resolves its ClampNode "Result"; everything
   * else takes the section's generic MathNode "Value" tail. */
  if (link.type == Type::Float) {
    if (source.nodedef == clamp_float_id) {
      return lowered->output("Result");
    }
    return lowered->output("Value");
  }
  return nullptr;
}

}  // namespace

void register_math_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_math, lower_create_math, lower_connect_math,
                           resolve_math_output};
  for (const char *id : {add_float_id,     subtract_float_id, multiply_float_id,
                         power_float_id,   modulo_float_id,   divide_float_id,
                         invert_float_id,  absval_float_id,   floor_float_id,
                         ceil_float_id,    round_float_id,    sqrt_float_id,
                         fract_float_id,   sign_float_id,     min_float_id,
                         max_float_id,     sin_float_id,      cos_float_id,
                         tan_float_id,     exp_float_id,      acos_float_id,
                         asin_float_id,    atan2_float_id,    ln_float_id,
                         safepower_float_id, trianglewave_float_id, clamp_float_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
