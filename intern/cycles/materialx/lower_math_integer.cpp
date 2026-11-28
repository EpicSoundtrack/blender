/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <utility>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX boolean/integer exact-domain family: the logical boolean
 * operators, the boolean/integer constants and their cross-converts, and the
 * exact-int32 integer math incl. the word-split carry network for a varying
 * ND_add_integer (an Int32 never passes through one Float32; each value is
 * the exact word pair (high, low) -- the attested word-leaf readers of this
 * transport lower in lower_geometric.cpp). */
constexpr const char *logical_and_id = "ND_logical_and";
constexpr const char *logical_or_id = "ND_logical_or";
constexpr const char *logical_xor_id = "ND_logical_xor";
constexpr const char *logical_not_id = "ND_logical_not";
constexpr const char *constant_boolean_id = "ND_constant_boolean";
constexpr const char *constant_integer_id = "ND_constant_integer";
constexpr const char *convert_integer_boolean_id = "ND_convert_integer_boolean";
constexpr const char *convert_boolean_integer_id = "ND_convert_boolean_integer";
constexpr const char *add_integer_id = "ND_add_integer";
constexpr const char *subtract_integer_id = "ND_subtract_integer";
constexpr const char *floor_integer_id = "ND_floor_integer";
constexpr const char *ceil_integer_id = "ND_ceil_integer";
constexpr const char *round_integer_id = "ND_round_integer";

/* Word-leaf ids for the family-local is_integer_word_leaf copy below. */
constexpr const char *geompropvalue_integer_id = "ND_geompropvalue_integer";
constexpr const char *usd_primvar_reader_integer_id = "ND_UsdPrimvarReader_integer";

/* MOVED whole with the family (graph.cpp's chain callers all moved;
 * lower_geometric.cpp and lower_conditionals_predicate.cpp keep their own
 * copies, as before). */
bool is_logical_boolean(const string &nodedef)
{
  return nodedef == logical_and_id || nodedef == logical_or_id || nodedef == logical_xor_id ||
         nodedef == logical_not_id;
}

bool is_integer_math(const string &nodedef)
{
  return nodedef == add_integer_id || nodedef == subtract_integer_id ||
         nodedef == floor_integer_id || nodedef == ceil_integer_id || nodedef == round_integer_id;
}

bool logical_boolean_is_unary(const string &nodedef)
{
  return nodedef == logical_not_id;
}

bool is_integer_word_leaf(const Node &node)
{
  return (node.nodedef == geompropvalue_integer_id ||
          node.nodedef == usd_primvar_reader_integer_id) &&
         node.string_inputs.contains("mx_private_words_out");
}

bool is_varying_add_integer(const Node &node)
{
  return node.nodedef == add_integer_id && !node.links.empty();
}

/* The reads are checked: the original read in1/in2/in unconditionally,
 * guarded by the validate admission that precedes every lowering. */
bool integer_math_literal_result(const Node &node, int *result)
{
  if (node.nodedef == add_integer_id || node.nodedef == subtract_integer_id) {
    const int *in1 = LowerContext::find(node.int_inputs, "in1");
    const int *in2 = LowerContext::find(node.int_inputs, "in2");
    if (in1 == nullptr || in2 == nullptr) {
      return false;
    }
    const long long a = static_cast<long long>(*in1);
    const long long b = static_cast<long long>(*in2);
    const long long value = node.nodedef == add_integer_id ? a + b : a - b;
    if (node.nodedef == add_integer_id) {
      /* MaterialX Int32 add wraps (two's complement). */
      *result = int32_t(uint32_t(*in1) + uint32_t(*in2));
      return true;
    }
    if (value < INT_MIN || value > INT_MAX) {
      return false;
    }
    *result = int(value);
    return true;
  }
  const float *in = LowerContext::find(node.inputs, "in");
  if (in == nullptr) {
    return false;
  }
  const double rounded = node.nodedef == floor_integer_id ? std::floor(double(*in)) :
                         node.nodedef == ceil_integer_id  ? std::ceil(double(*in)) :
                                                            std::round(double(*in));
  if (rounded < INT_MIN || rounded > INT_MAX) {
    return false;
  }
  *result = int(rounded);
  return true;
}

std::pair<float, float> integer_words(const int value)
{
  const int64_t integer = value;
  const int64_t high = integer >= 0 ? integer / 65536 : -((-integer + 65535) / 65536);
  return {float(high), float(integer - high * 65536)};
}

bool validate_math_integer(const Node &node, const ValidateContext &ctx)
{
  if (is_logical_boolean(node.nodedef)) {
    const auto output = node.outputs.find("out");
    const bool unary = logical_boolean_is_unary(node.nodedef);
    const auto valid_boolean_operand = [&](const char *name) {
      const auto literal = node.int_inputs.find(name);
      const auto link = node.links.find(name);
      return (literal != node.int_inputs.end()) != (link != node.links.end()) &&
             (literal != node.int_inputs.end() ?
                  (literal->second == 0 || literal->second == 1) :
                  ctx.valid_link(link->second, Type::Boolean));
    };
    const size_t expected_int = size_t(node.int_inputs.contains(unary ? "in" : "in1")) +
                                size_t(!unary && node.int_inputs.contains("in2"));
    if (!valid_boolean_operand(unary ? "in" : "in1") ||
        (!unary && !valid_boolean_operand("in2")) || output == node.outputs.end() ||
        output->second != Type::Boolean || node.outputs.size() != 1 ||
        node.int_inputs.size() != expected_int ||
        node.links.size() != (unary ? 1 : 2) - expected_int || !node.inputs.empty() ||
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
  if (node.nodedef == constant_boolean_id) {
    const auto value = node.int_inputs.find("value");
    const auto output = node.outputs.find("out");
    if (output == node.outputs.end() || output->second != Type::Boolean ||
        (value != node.int_inputs.end() && value->second != 0 && value->second != 1) ||
        node.int_inputs.size() > 1 || node.outputs.size() != 1 || !node.links.empty() ||
        !node.inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == convert_integer_boolean_id) {
    const auto output = node.outputs.find("out");
    const bool has_literal = node.int_inputs.contains("in");
    const auto link = node.links.find("in");
    if (output == node.outputs.end() || output->second != Type::Boolean ||
        has_literal == (link != node.links.end()) ||
        (link != node.links.end() && !ctx.valid_link(link->second, Type::Integer)) ||
        node.int_inputs.size() != size_t(has_literal) ||
        node.links.size() != size_t(link != node.links.end()) || node.outputs.size() != 1 ||
        !node.inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (node.nodedef == constant_integer_id) {
    /* MaterialX's `integer` domain is a full signed 32-bit int -- no
     * value-range restriction beyond the shape/tag checks below (unlike
     * boolean's exact {0, 1} domain). */
    const auto output = node.outputs.find("out");
    if (output == node.outputs.end() || output->second != Type::Integer ||
        node.int_inputs.size() > 1 || node.outputs.size() != 1 || !node.links.empty() ||
        !node.inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (is_varying_add_integer(node)) {
    /* Each operand is a literal XOR a link to an attested word leaf or
     * another ND_add_integer (lowered on words; literal adds fold). */
    const auto output = node.outputs.find("out");
    const auto valid_operand = [&](const char *name) {
      const bool literal = node.int_inputs.contains(name);
      const auto link = node.links.find(name);
      if (literal == (link != node.links.end())) {
        return false;
      }
      if (literal) {
        return true;
      }
      if (!ctx.valid_link(link->second, Type::Integer)) {
        return false;
      }
      const Node *const *source_entry = ValidateContext::find(ctx.nodes_by_name,
                                                              link->second.source_node);
      if (source_entry == nullptr) {
        return false;
      }
      const Node &source = **source_entry;
      return source.nodedef == add_integer_id || is_integer_word_leaf(source);
    };
    if (!valid_operand("in1") || !valid_operand("in2") ||
        node.int_inputs.size() + node.links.size() != 2 || !node.inputs.empty() ||
        output == node.outputs.end() || output->second != Type::Integer ||
        node.outputs.size() != 1 || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  if (is_integer_math(node.nodedef)) {
    const auto output = node.outputs.find("out");
    int unused = 0;
    const bool binary_int = node.nodedef == add_integer_id ||
                            node.nodedef == subtract_integer_id;
    const auto input_link = node.links.find("in");
    const bool linked_unary = !binary_int && input_link != node.links.end();
    const float *float_in = ValidateContext::find(node.inputs, "in");
    const bool valid_inputs =
        binary_int ?
            (node.int_inputs.contains("in1") && node.int_inputs.contains("in2") &&
             node.int_inputs.size() == 2 && node.inputs.empty() && node.links.empty()) :
            (node.int_inputs.empty() &&
             (linked_unary ? (node.links.size() == 1 && node.inputs.empty() &&
                              ctx.valid_link(input_link->second, Type::Float)) :
                             (node.links.empty() && node.inputs.contains("in") &&
                              node.inputs.size() == 1 && float_in != nullptr &&
                              std::isfinite(*float_in))));
    if (output == node.outputs.end() || output->second != Type::Integer || !valid_inputs ||
        (!linked_unary && !integer_math_literal_result(node, &unused)) ||
        node.outputs.size() != 1 || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }
    return true;
  }
  /* ND_convert_boolean_integer. */
  const auto output = node.outputs.find("out");
  const bool has_literal = node.int_inputs.contains("in");
  const auto link = node.links.find("in");
  const int *int_literal = ValidateContext::find(node.int_inputs, "in");
  if (output == node.outputs.end() || output->second != Type::Integer ||
      has_literal == (link != node.links.end()) ||
      (int_literal != nullptr && *int_literal != 0 && *int_literal != 1) ||
      (link != node.links.end() && !ctx.valid_link(link->second, Type::Boolean)) ||
      node.int_inputs.size() != size_t(has_literal) ||
      node.links.size() != size_t(link != node.links.end()) || node.outputs.size() != 1 ||
      !node.inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
      !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool lower_create_math_integer(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (node.nodedef == convert_boolean_integer_id) {
    const int *in_literal = ctx.find(node.int_inputs, "in");
    const int literal = in_literal != nullptr ? *in_literal : 0;
    MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
    integer->name = node.name;
    integer->set_depth(literal);
    MathNode *as_float = graph->create_node<MathNode>();
    as_float->name = node.name + ".float";
    as_float->set_math_type(NODE_MATH_ADD);
    as_float->set_value1(float(literal));
    as_float->set_value2(0.0f);
    lowered_nodes.emplace(as_float->name, as_float);
    lowered_nodes.emplace(node.name, integer);
    return true;
  }
  if (node.nodedef == convert_integer_boolean_id) {
    const int *in_literal = ctx.find(node.int_inputs, "in");
    const bool has_literal = in_literal != nullptr;
    MixNode *boolean = graph->create_node<MixNode>();
    boolean->name = node.name;
    boolean->set_use_clamp(has_literal && *in_literal != 0);
    if (has_literal) {
      ValueNode *as_float = graph->create_node<ValueNode>();
      as_float->name = node.name + ".float";
      as_float->set_value(*in_literal != 0 ? 1.0f : 0.0f);
      lowered_nodes.emplace(as_float->name, as_float);
    }
    else {
      MathNode *is_zero = graph->create_node<MathNode>();
      is_zero->name = node.name + ".is_zero";
      is_zero->set_math_type(NODE_MATH_COMPARE);
      is_zero->set_value2(0.0f);
      is_zero->set_value3(0.0f);
      MathNode *as_float = graph->create_node<MathNode>();
      as_float->name = node.name + ".float";
      as_float->set_math_type(NODE_MATH_SUBTRACT);
      as_float->set_value1(1.0f);
      lowered_nodes.emplace(is_zero->name, is_zero);
      lowered_nodes.emplace(as_float->name, as_float);
    }
    lowered_nodes.emplace(node.name, boolean);
    return true;
  }
  if (is_logical_boolean(node.nodedef)) {
    const auto literal_value = [&](const char *name) {
      const int *literal = ctx.find(node.int_inputs, name);
      return literal != nullptr ? float(*literal) : 0.0f;
    };
    MathNode *value = graph->create_node<MathNode>();
    value->name = node.name + ".float";
    if (node.nodedef == logical_and_id) {
      value->set_math_type(NODE_MATH_MULTIPLY);
      value->set_value1(literal_value("in1"));
      value->set_value2(literal_value("in2"));
    }
    else if (node.nodedef == logical_or_id) {
      value->set_math_type(NODE_MATH_MAXIMUM);
      value->set_value1(literal_value("in1"));
      value->set_value2(literal_value("in2"));
    }
    else if (node.nodedef == logical_not_id) {
      value->set_math_type(NODE_MATH_SUBTRACT);
      value->set_value1(1.0f);
      value->set_value2(literal_value("in"));
    }
    else {
      MathNode *delta = graph->create_node<MathNode>();
      delta->name = node.name + ".xor.delta";
      delta->set_math_type(NODE_MATH_SUBTRACT);
      delta->set_value1(literal_value("in1"));
      delta->set_value2(literal_value("in2"));
      lowered_nodes.emplace(delta->name, delta);
      value->set_math_type(NODE_MATH_ABSOLUTE);
    }
    MixNode *boolean = graph->create_node<MixNode>();
    boolean->name = node.name;
    boolean->set_use_clamp(false);
    lowered_nodes.emplace(value->name, value);
    lowered_nodes.emplace(node.name, boolean);
    return true;
  }
  if (is_varying_add_integer(node)) {
    /* Exact-words add (two's-complement Int32): low_sum = l1 + l2 in
     * [0, 131070], carry = low_sum > 65535, low = low_sum - 65536 carry,
     * high = h1 + h2 + carry in [-65536, 65535], then wraps high into
     * [-32768, 32767]. Every intermediate is an integer below 2^18, so every
     * step is exact. Operand words are wired in the connect pass. The typed
     * Integer holder is metadata; Float consumers use ".float" =
     * 65536 high + low, the single rounding of the completed sum. */
    const auto make_math = [&](const string &suffix, const NodeMathType type) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = node.name + suffix;
      math->set_math_type(type);
      math->set_use_clamp(false);
      lowered_nodes.emplace(math->name, math);
      return math;
    };
    MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
    integer->name = node.name;
    integer->set_depth(0);
    lowered_nodes.emplace(node.name, integer);
    for (const char *port : {"in1", "in2"}) {
      if (const auto literal = node.int_inputs.find(port); literal != node.int_inputs.end()) {
        const std::pair<float, float> split = integer_words(literal->second);
        for (const auto &[part, value] :
             {std::pair{".high", split.first}, std::pair{".low", split.second}})
        {
          ValueNode *word = graph->create_node<ValueNode>();
          word->name = node.name + ".i32." + port + part;
          word->set_value(value);
          lowered_nodes.emplace(word->name, word);
        }
      }
    }
    make_math(".i32.low_sum", NODE_MATH_ADD);
    MathNode *carry = make_math(".i32.carry", NODE_MATH_GREATER_THAN);
    carry->set_value2(65535.5f);
    MathNode *carry_scaled = make_math(".i32.carry_scaled", NODE_MATH_MULTIPLY);
    carry_scaled->set_value2(65536.0f);
    ShaderNode *low_sum_node = ctx.require_lowered(node.name + ".i32.low_sum", node);
    if (low_sum_node == nullptr) {
      return false;
    }
    graph->connect(low_sum_node->output("Value"), carry->input("Value1"));
    graph->connect(carry->output("Value"), carry_scaled->input("Value1"));
    MathNode *low = make_math(".i32.low", NODE_MATH_SUBTRACT);
    graph->connect(low_sum_node->output("Value"), low->input("Value1"));
    graph->connect(carry_scaled->output("Value"), low->input("Value2"));
    MathNode *high_sum = make_math(".i32.high_sum", NODE_MATH_ADD);
    MathNode *high_carry = make_math(".i32.high_carry", NODE_MATH_ADD);
    graph->connect(high_sum->output("Value"), high_carry->input("Value1"));
    graph->connect(carry->output("Value"), high_carry->input("Value2"));
    MathNode *over = make_math(".i32.wrap_over", NODE_MATH_GREATER_THAN);
    over->set_value2(32767.5f);
    graph->connect(high_carry->output("Value"), over->input("Value1"));
    MathNode *under = make_math(".i32.wrap_under", NODE_MATH_LESS_THAN);
    under->set_value2(-32768.5f);
    graph->connect(high_carry->output("Value"), under->input("Value1"));
    MathNode *direction = make_math(".i32.wrap_direction", NODE_MATH_SUBTRACT);
    graph->connect(under->output("Value"), direction->input("Value1"));
    graph->connect(over->output("Value"), direction->input("Value2"));
    MathNode *shift = make_math(".i32.wrap_shift", NODE_MATH_MULTIPLY);
    shift->set_value2(65536.0f);
    graph->connect(direction->output("Value"), shift->input("Value1"));
    MathNode *high = make_math(".i32.high", NODE_MATH_ADD);
    graph->connect(high_carry->output("Value"), high->input("Value1"));
    graph->connect(shift->output("Value"), high->input("Value2"));
    MathNode *scale = make_math(".i32.float_high", NODE_MATH_MULTIPLY);
    scale->set_value2(65536.0f);
    graph->connect(high->output("Value"), scale->input("Value1"));
    MathNode *as_float = make_math(".float", NODE_MATH_ADD);
    graph->connect(scale->output("Value"), as_float->input("Value1"));
    graph->connect(low->output("Value"), as_float->input("Value2"));
    return true;
  }
  if (is_integer_math(node.nodedef) && node.links.contains("in")) {
    /* The typed Integer socket holder remains metadata. Runtime consumers
     * use the existing .float route, now driven by the Float link. */
    auto *integer = graph->create_node<MagicTextureNode>();
    integer->name = node.name;
    integer->set_depth(0);
    lowered_nodes.emplace(node.name, integer);
    auto *result = graph->create_node<MathNode>();
    result->name = node.name + ".float";
    result->set_math_type(node.nodedef == floor_integer_id ? NODE_MATH_FLOOR :
                          node.nodedef == ceil_integer_id  ? NODE_MATH_CEIL :
                                                             NODE_MATH_MULTIPLY);
    lowered_nodes.emplace(result->name, result);
    if (node.nodedef == round_integer_id) {
      for (const auto &spec :
           {std::pair<const char *, NodeMathType>{".round.abs", NODE_MATH_ABSOLUTE},
            {".round.magnitude", NODE_MATH_ROUND},
            {".round.sign", NODE_MATH_SIGN}})
      {
        auto *part = graph->create_node<MathNode>();
        part->name = node.name + spec.first;
        part->set_math_type(spec.second);
        lowered_nodes.emplace(part->name, part);
      }
    }
    return true;
  }
  if (is_integer_math(node.nodedef)) {
    int value = 0;
    if (!integer_math_literal_result(node, &value)) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): its literal integer result is out of the Int32 domain");
    }
    MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
    integer->name = node.name;
    integer->set_depth(value);
    ValueNode *as_float = graph->create_node<ValueNode>();
    as_float->name = node.name + ".float";
    as_float->set_value(float(value));
    lowered_nodes.emplace(as_float->name, as_float);
    lowered_nodes.emplace(node.name, integer);
    return true;
  }
  if (node.nodedef == constant_boolean_id) {
    /* Boolean exact-domain observation. `MixNode::use_clamp` is a genuine
     * native `SocketType::BOOLEAN` field (declared with the `SOCKET_BOOLEAN`
     * macro, stored and read back as `bool`, never routed through a float
     * socket) -- reused here purely as a vehicle to carry the observed
     * boolean value with no float coercion. The rest of the node's sockets
     * are left at their defaults; only `use_clamp` is meaningful for this
     * observation. */
    const int *literal = ctx.find(node.int_inputs, "value");
    const int value = literal != nullptr ? *literal : 0;
    MixNode *boolean = graph->create_node<MixNode>();
    boolean->set_use_clamp(value != 0);
    ValueNode *as_float = graph->create_node<ValueNode>();
    as_float->name = node.name + ".float";
    as_float->set_value(value != 0 ? 1.0f : 0.0f);
    lowered_nodes.emplace(as_float->name, as_float);
    lowered = boolean;
  }
  else if (node.nodedef == constant_integer_id) {
    /* Integer exact-domain observation. `MagicTextureNode::depth` is a
     * genuine native `SocketType::INT` field, stored and read back as `int`
     * with no float coercion -- reused here purely as a vehicle to carry the
     * observed integer value. */
    const int *literal = ctx.find(node.int_inputs, "value");
    const int value = literal != nullptr ? *literal : 0;
    MagicTextureNode *integer = graph->create_node<MagicTextureNode>();
    integer->set_depth(value);
    ValueNode *as_float = graph->create_node<ValueNode>();
    as_float->name = node.name + ".float";
    as_float->set_value(float(value));
    lowered_nodes.emplace(as_float->name, as_float);
    lowered = integer;
  }
  /* The creation chain's shared finish for the two constant arms above. */
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_connect_math_integer(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  auto &lowered_nodes = ctx.lowered_nodes;
  if (is_varying_add_integer(node)) {
    /* Feed the word carry network (see the creation pass) from each
     * operand's exact words: a literal's split ValueNodes or the producer's
     * ".i32.*". */
    bool missing_word = false;
    const auto word = [&](const char *port, const char *part) -> ShaderOutput * {
      const auto link = node.links.find(port);
      const string prefix = link == node.links.end() ? node.name + ".i32." + port :
                                                       link->second.source_node + ".i32";
      ShaderNode *const *word_node = ctx.find(lowered_nodes, prefix + "." + part);
      if (word_node == nullptr) {
        ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                 "): missing lowered word '" + prefix + "." + part + "'");
        missing_word = true;
        return nullptr;
      }
      return (*word_node)->output("Value");
    };
    ShaderNode *low_sum = ctx.require_lowered(node.name + ".i32.low_sum", node);
    ShaderNode *high_sum = ctx.require_lowered(node.name + ".i32.high_sum", node);
    if (low_sum == nullptr || high_sum == nullptr) {
      return false;
    }
    ShaderOutput *in1_low = word("in1", "low");
    ShaderOutput *in2_low = word("in2", "low");
    ShaderOutput *in1_high = word("in1", "high");
    ShaderOutput *in2_high = word("in2", "high");
    if (missing_word) {
      return false;
    }
    graph->connect(in1_low, low_sum->input("Value1"));
    graph->connect(in2_low, low_sum->input("Value2"));
    graph->connect(in1_high, high_sum->input("Value1"));
    graph->connect(in2_high, high_sum->input("Value2"));
    return true;
  }
  if (is_integer_math(node.nodedef) && node.links.contains("in")) {
    const Link *in_link = ctx.require(node.links, "in", node, "link");
    if (in_link == nullptr) {
      return false;
    }
    ShaderOutput *producer = ctx.resolve_output(*in_link);
    ShaderNode *result = ctx.require_lowered(node.name + ".float", node);
    if (result == nullptr) {
      return false;
    }
    if (node.nodedef == round_integer_id) {
      ShaderNode *absolute = ctx.require_lowered(node.name + ".round.abs", node);
      ShaderNode *magnitude = ctx.require_lowered(node.name + ".round.magnitude", node);
      ShaderNode *sign = ctx.require_lowered(node.name + ".round.sign", node);
      if (absolute == nullptr || magnitude == nullptr || sign == nullptr) {
        return false;
      }
      graph->connect(producer, absolute->input("Value1"));
      graph->connect(producer, sign->input("Value1"));
      graph->connect(absolute->output("Value"), magnitude->input("Value1"));
      graph->connect(magnitude->output("Value"), result->input("Value1"));
      graph->connect(sign->output("Value"), result->input("Value2"));
    }
    else {
      graph->connect(producer, result->input("Value1"));
    }
    return true;
  }
  if (node.nodedef == convert_boolean_integer_id) {
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      ShaderNode *as_float = ctx.require_lowered(node.name + ".float", node);
      if (as_float == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(link->second), as_float->input("Value1"));
    }
    return true;
  }
  if (node.nodedef == convert_integer_boolean_id) {
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      ShaderNode *is_zero = ctx.require_lowered(node.name + ".is_zero", node);
      ShaderNode *as_float = ctx.require_lowered(node.name + ".float", node);
      if (is_zero == nullptr || as_float == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(link->second), is_zero->input("Value1"));
      graph->connect(is_zero->output("Value"), as_float->input("Value2"));
    }
    return true;
  }
  if (is_logical_boolean(node.nodedef)) {
    ShaderNode *value = ctx.require_lowered(node.name + ".float", node);
    if (value == nullptr) {
      return false;
    }
    const auto connect_boolean_input = [&](const char *name, const char *socket) {
      if (const auto input = node.links.find(name); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), value->input(socket));
      }
    };
    if (node.nodedef == logical_not_id) {
      connect_boolean_input("in", "Value2");
    }
    else if (node.nodedef == logical_xor_id) {
      ShaderNode *delta = ctx.require_lowered(node.name + ".xor.delta", node);
      if (delta == nullptr) {
        return false;
      }
      if (const auto input = node.links.find("in1"); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), delta->input("Value1"));
      }
      if (const auto input = node.links.find("in2"); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), delta->input("Value2"));
      }
      graph->connect(delta->output("Value"), value->input("Value1"));
    }
    else {
      connect_boolean_input("in1", "Value1");
      connect_boolean_input("in2", "Value2");
    }
    return true;
  }
  /* Constants need no wiring, exactly as the chain's fall-through did. */
  return true;
}

ShaderOutput *resolve_math_integer_output(const Link &link,
                                          const Node &source,
                                          const ResolveContext &ctx)
{
  /* The Boolean/Integer sections of graph.cpp's output resolution,
   * restricted to this family's producers: every boolean/integer value is
   * exposed to runtime consumers through its ".float" companion. */
  if (link.type == Type::Boolean || link.type == Type::Integer) {
    ShaderNode *const *as_float = ctx.find(ctx.lowered_nodes, link.source_node + ".float");
    return as_float == nullptr ? nullptr : (*as_float)->output("Value");
  }
  (void)source;
  return nullptr;
}

}  // namespace

void register_math_integer_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_math_integer,
                           lower_create_math_integer,
                           lower_connect_math_integer,
                           resolve_math_integer_output};
  for (const char *id : {logical_and_id,
                         logical_or_id,
                         logical_xor_id,
                         logical_not_id,
                         constant_boolean_id,
                         constant_integer_id,
                         convert_integer_boolean_id,
                         convert_boolean_integer_id,
                         add_integer_id,
                         subtract_integer_id,
                         floor_integer_id,
                         ceil_integer_id,
                         round_integer_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
