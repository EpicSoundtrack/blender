/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "materialx/graph.h"
#include "kernel/svm/materialx_math.h"
#include "kernel/svm/math.h"
#include "scene/constant_fold.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Shared graph-test scaffolding copied file-locally from
 * materialx_graph_test.cpp (the original stays there for its remaining
 * constant-folding consumer tests): the folding ShaderGraph helper. */
namespace {
class BaseContractFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};
}  // namespace

TEST(materialx_graph, lowers_float_conditionals_with_exact_boundary_semantics)
{
  for (const char *nodedef : {"ND_ifgreater_float", "ND_ifgreatereq_float", "ND_ifequal_float"}) {
    for (const bool linked : {false, true}) {
      SCOPED_TRACE(nodedef);
      SCOPED_TRACE(linked ? "linked operands" : "literal operands");
      materialx::Graph source;
      materialx::Node conditional;
      conditional.name = nodedef;
      conditional.nodedef = nodedef;
      conditional.outputs["out"] = materialx::Type::Float;
      const char *ports[] = {"value1", "value2", "in1", "in2"};
      const float values[] = {0.0f, 0x1p-24f, 0.75f, 0.25f};
      for (size_t i = 0; i < 4; ++i) {
        if (linked) {
          materialx::Node operand;
          operand.name = string("PredicateOperand_") + ports[i];
          operand.nodedef = "ND_constant_float";
          operand.inputs["value"] = values[i];
          operand.outputs["out"] = materialx::Type::Float;
          conditional.links[ports[i]] = {operand.name, "out", materialx::Type::Float};
          source.nodes.push_back(operand);
        }
        else {
          conditional.inputs[ports[i]] = values[i];
        }
      }
      source.nodes.push_back(conditional);
      ShaderGraph graph;
      ASSERT_TRUE(materialx::lower(source, &graph));
      std::unordered_map<string, ShaderNode *> nodes;
      for (ShaderNode *node : graph.nodes) {
        nodes[node->name.string()] = node;
      }
      const auto math = [&](const char *suffix) {
        return dynamic_cast<MathNode *>(nodes[conditional.name + suffix]);
      };
      auto *condition = math(".condition");
      /* A true select, not a 0/1-factor Mix (0 * NaN leaked; measured). */
      auto *select = math("");
      ASSERT_NE(condition, nullptr);
      ASSERT_NE(select, nullptr);
      EXPECT_EQ(select->get_math_type(), NODE_MATH_MATERIALX_SELECT);
      std::vector<MathNode *> predicates;
      if (conditional.nodedef == "ND_ifgreater_float") {
        EXPECT_EQ(condition->get_math_type(), NODE_MATH_GREATER_THAN);
        predicates.push_back(condition);
      }
      else {
        auto *less = math(".less");
        ASSERT_NE(less, nullptr);
        EXPECT_EQ(less->get_math_type(), NODE_MATH_LESS_THAN);
        EXPECT_EQ(condition->get_math_type(), NODE_MATH_SUBTRACT);
        predicates.push_back(less);
        if (conditional.nodedef == "ND_ifequal_float") {
          auto *greater = math(".greater");
          auto *not_less = math(".not_less");
          ASSERT_NE(greater, nullptr);
          ASSERT_NE(not_less, nullptr);
          EXPECT_EQ(greater->get_math_type(), NODE_MATH_GREATER_THAN);
          EXPECT_EQ(not_less->get_math_type(), NODE_MATH_SUBTRACT);
          EXPECT_EQ(not_less->get_value1(), 1.0f);
          EXPECT_EQ(not_less->input("Value2")->link, less->output("Value"));
          EXPECT_EQ(condition->input("Value1")->link, not_less->output("Value"));
          EXPECT_EQ(condition->input("Value2")->link, greater->output("Value"));
          predicates.push_back(greater);
        }
        else {
          EXPECT_EQ(condition->get_value1(), 1.0f);
          EXPECT_EQ(condition->input("Value1")->link, nullptr);
          EXPECT_EQ(condition->input("Value2")->link, less->output("Value"));
        }
      }
      if (linked) {
        for (const char *port : ports) {
          ASSERT_NE(nodes[string("PredicateOperand_") + port], nullptr) << port;
          ASSERT_NE(nodes[string("PredicateOperand_") + port]->output("Value"), nullptr) << port;
        }
      }
      for (MathNode *predicate : predicates) {
        if (linked) {
          EXPECT_EQ(predicate->input("Value1")->link,
                    nodes["PredicateOperand_value1"]->output("Value"));
          EXPECT_EQ(predicate->input("Value2")->link,
                    nodes["PredicateOperand_value2"]->output("Value"));
        }
        else {
          EXPECT_EQ(predicate->input("Value1")->link, nullptr);
          EXPECT_EQ(predicate->input("Value2")->link, nullptr);
          EXPECT_EQ(predicate->get_value1(), 0.0f);
          EXPECT_EQ(predicate->get_value2(), 0x1p-24f);
        }
      }
      if (linked) {
        EXPECT_EQ(select->input("Value3")->link, nodes["PredicateOperand_in2"]->output("Value"));
        EXPECT_EQ(select->input("Value2")->link, nodes["PredicateOperand_in1"]->output("Value"));
      }
      else {
        EXPECT_EQ(select->input("Value3")->link, nullptr);
        EXPECT_EQ(select->input("Value2")->link, nullptr);
        EXPECT_EQ(select->get_value3(), 0.25f);
        EXPECT_EQ(select->get_value2(), 0.75f);
      }
      EXPECT_EQ(select->input("Value1")->link, condition->output("Value"));
      ASSERT_NE(select->output("Value"), nullptr);
      EXPECT_EQ(math(".delta"), nullptr);
      EXPECT_EQ(math(".product"), nullptr);
      EXPECT_EQ(math(".equal"), nullptr);
    }
  }
}

TEST(materialx_graph, lowers_vector2_and_color4_float_predicate_conditionals)
{
  /* MaterialX stdlib_defs.mtlx declares ND_if{greater,greatereq,equal}_vector2
   * and _color4 with float value1/value2 predicates and typed in1/in2 arms.
   * graph.cpp lowers them with the same select predicate used by the existing
   * float/color3/vector3 family, while preserving Color4 alpha through the
   * existing sidecar scalar channel. */
  materialx::Node vector2;
  vector2.name = "Vector2Conditional";
  vector2.nodedef = "ND_ifgreatereq_vector2";
  vector2.inputs = {{"value1", 2.0f}, {"value2", 2.0f}};
  vector2.vector2_inputs = {{"in1", make_float2(0.25f, 0.5f)},
                            {"in2", make_float2(0.75f, 1.0f)}};
  vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node color4;
  color4.name = "Color4Conditional";
  color4.nodedef = "ND_ifequal_color4";
  color4.inputs = {{"value1", 1.0f}, {"value2", 1.0f}};
  color4.float4_inputs = {{"in1", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                          {"in2", make_float4(0.5f, 0.6f, 0.7f, 0.8f)}};
  color4.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{vector2, color4}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *vector_mix = dynamic_cast<MixVectorNode *>(nodes["Vector2Conditional"]);
  auto *vector_condition = dynamic_cast<MathNode *>(nodes["Vector2Conditional.condition"]);
  auto *vector_less = dynamic_cast<MathNode *>(nodes["Vector2Conditional.less"]);
  ASSERT_NE(vector_mix, nullptr);
  ASSERT_NE(vector_condition, nullptr);
  ASSERT_NE(vector_less, nullptr);
  EXPECT_EQ(vector_condition->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(vector_less->get_math_type(), NODE_MATH_LESS_THAN);
  EXPECT_EQ(vector_condition->get_value1(), 1.0f);
  EXPECT_EQ(vector_condition->input("Value2")->link, vector_less->output("Value"));
  EXPECT_EQ(vector_mix->get_a(), make_float3(0.75f, 1.0f, 0.0f));
  EXPECT_EQ(vector_mix->get_b(), make_float3(0.25f, 0.5f, 0.0f));
  EXPECT_EQ(vector_mix->input("Factor")->link, vector_condition->output("Value"));

  auto *color_mix = dynamic_cast<MixNode *>(nodes["Color4Conditional"]);
  auto *color_condition = dynamic_cast<MathNode *>(nodes["Color4Conditional.condition"]);
  auto *alpha_delta = dynamic_cast<MathNode *>(nodes["Color4Conditional.Alpha.delta"]);
  auto *alpha_product = dynamic_cast<MathNode *>(nodes["Color4Conditional.Alpha.product"]);
  auto *alpha_sum = dynamic_cast<MathNode *>(nodes["Color4Conditional.Alpha"]);
  ASSERT_NE(color_mix, nullptr);
  ASSERT_NE(color_condition, nullptr);
  ASSERT_NE(alpha_delta, nullptr);
  ASSERT_NE(alpha_product, nullptr);
  ASSERT_NE(alpha_sum, nullptr);
  EXPECT_EQ(color_condition->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(color_mix->get_mix_type(), NODE_MIX_BLEND);
  EXPECT_EQ(color_mix->get_color1(), make_float3(0.5f, 0.6f, 0.7f));
  EXPECT_EQ(color_mix->get_color2(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(color_mix->input("Fac")->link, color_condition->output("Value"));
  EXPECT_FLOAT_EQ(alpha_delta->get_value1(), 0.4f);
  EXPECT_FLOAT_EQ(alpha_delta->get_value2(), 0.8f);
  EXPECT_EQ(alpha_product->input("Value2")->link, color_condition->output("Value"));
  EXPECT_FLOAT_EQ(alpha_sum->get_value1(), 0.8f);
  EXPECT_EQ(alpha_sum->input("Value2")->link, alpha_product->output("Value"));
}

TEST(materialx_graph, lowers_vector4_float_predicate_conditionals_preserving_w)
{
  /* MaterialX 1.39 stdlib/stdlib_defs.mtlx declares ND_if{greater,greatereq,equal}_vector4
   * as the Vector4-valued siblings of the existing float/color/vector conditional family:
   * float value1/value2 select between typed in1/in2 arms. Cycles carries Vector4 as
   * XYZ plus a parallel W scalar, so the W arm must be selected by the same predicate. */
  struct ConditionalCase {
    const char *nodedef;
    NodeMathType condition_type;
  };
  const ConditionalCase cases[] = {{"ND_ifgreater_vector4", NODE_MATH_GREATER_THAN},
                                   {"ND_ifgreatereq_vector4", NODE_MATH_SUBTRACT},
                                   {"ND_ifequal_vector4", NODE_MATH_SUBTRACT}};

  for (const ConditionalCase &conditional_case : cases) {
    materialx::Node source_node;
    source_node.name = conditional_case.nodedef;
    source_node.nodedef = conditional_case.nodedef;
    source_node.inputs = {{"value1", 2.0f}, {"value2", 1.0f}};
    source_node.vector4_inputs = {{"in1", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                                  {"in2", make_float4(0.5f, 0.6f, 0.7f, 0.8f)}};
    source_node.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source_node}}, &graph)) << conditional_case.nodedef;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }

    auto *vector_mix = dynamic_cast<MixVectorNode *>(nodes[conditional_case.nodedef]);
    auto *condition = dynamic_cast<MathNode *>(nodes[string(conditional_case.nodedef) + ".condition"]);
    auto *w_delta = dynamic_cast<MathNode *>(nodes[string(conditional_case.nodedef) + ".W.delta"]);
    auto *w_product = dynamic_cast<MathNode *>(nodes[string(conditional_case.nodedef) + ".W.product"]);
    auto *w_sum = dynamic_cast<MathNode *>(nodes[string(conditional_case.nodedef) + ".W"]);
    ASSERT_NE(vector_mix, nullptr) << conditional_case.nodedef;
    ASSERT_NE(condition, nullptr) << conditional_case.nodedef;
    ASSERT_NE(w_delta, nullptr) << conditional_case.nodedef;
    ASSERT_NE(w_product, nullptr) << conditional_case.nodedef;
    ASSERT_NE(w_sum, nullptr) << conditional_case.nodedef;
    EXPECT_EQ(condition->get_math_type(), conditional_case.condition_type) << conditional_case.nodedef;
    EXPECT_EQ(vector_mix->get_a(), make_float3(0.5f, 0.6f, 0.7f)) << conditional_case.nodedef;
    EXPECT_EQ(vector_mix->get_b(), make_float3(0.1f, 0.2f, 0.3f)) << conditional_case.nodedef;
    EXPECT_EQ(vector_mix->input("Factor")->link, condition->output("Value")) << conditional_case.nodedef;
    EXPECT_EQ(w_delta->get_math_type(), NODE_MATH_SUBTRACT) << conditional_case.nodedef;
    EXPECT_FLOAT_EQ(w_delta->get_value1(), 0.4f) << conditional_case.nodedef;
    EXPECT_FLOAT_EQ(w_delta->get_value2(), 0.8f) << conditional_case.nodedef;
    EXPECT_EQ(w_product->get_math_type(), NODE_MATH_MULTIPLY) << conditional_case.nodedef;
    EXPECT_EQ(w_product->input("Value2")->link, condition->output("Value")) << conditional_case.nodedef;
    EXPECT_EQ(w_sum->get_math_type(), NODE_MATH_ADD) << conditional_case.nodedef;
    EXPECT_FLOAT_EQ(w_sum->get_value1(), 0.8f) << conditional_case.nodedef;
    EXPECT_EQ(w_sum->input("Value2")->link, w_product->output("Value")) << conditional_case.nodedef;
  }
}

TEST(materialx_graph, lowers_remaining_integer_and_boolean_result_conditionals)
{
  /* MaterialX 1.39 stdlib/stdlib_defs.mtlx declares the remaining conditional
   * result-type siblings in lines 3850-3910, 3991-4051, 4132-4192,
   * 4268-4274, and 4324-4328: integer-valued ifgreater/ifgreatereq/ifequal
   * nodes select between integer in1/in2 arms, while boolean-valued siblings
   * output the predicate itself. genosl/stdlib_genosl_impl.mtlx lines
   * 606/614, 628/636, 650/658, 670, and 678 implement the same mx_ternary
   * predicate semantics. */
  materialx::Node float_predicate_integer;
  float_predicate_integer.name = "IntegerFloatPredicate";
  float_predicate_integer.nodedef = "ND_ifgreater_integer";
  float_predicate_integer.inputs = {{"value1", 2.0f}, {"value2", 1.0f}};
  float_predicate_integer.int_inputs = {{"in1", 16777217}, {"in2", -13}};
  float_predicate_integer.outputs["out"] = materialx::Type::Integer;

  materialx::Node integer_predicate_integer;
  integer_predicate_integer.name = "IntegerIntegerPredicate";
  integer_predicate_integer.nodedef = "ND_ifequal_integerI";
  integer_predicate_integer.int_inputs = {{"value1", 42}, {"value2", 42}, {"in1", 21}, {"in2", 17}};
  integer_predicate_integer.outputs["out"] = materialx::Type::Integer;

  materialx::Node boolean_predicate_integer;
  boolean_predicate_integer.name = "IntegerBooleanPredicate";
  boolean_predicate_integer.nodedef = "ND_ifequal_integerB";
  boolean_predicate_integer.int_inputs = {{"value1", 1}, {"value2", 0}, {"in1", 11}, {"in2", 17}};
  boolean_predicate_integer.outputs["out"] = materialx::Type::Integer;

  materialx::Node float_source;
  float_source.name = "FloatSource";
  float_source.nodedef = "ND_constant_float";
  float_source.inputs["value"] = 0.75f;
  float_source.outputs["out"] = materialx::Type::Float;

  materialx::Node float_predicate_boolean;
  float_predicate_boolean.name = "BooleanFloatPredicate";
  float_predicate_boolean.nodedef = "ND_ifequal_boolean";
  float_predicate_boolean.links["value1"] = {"FloatSource", "out", materialx::Type::Float};
  float_predicate_boolean.inputs["value2"] = 0.75f;
  float_predicate_boolean.outputs["out"] = materialx::Type::Boolean;

  materialx::Node integer_predicate_boolean;
  integer_predicate_boolean.name = "BooleanIntegerPredicate";
  integer_predicate_boolean.nodedef = "ND_ifgreater_booleanI";
  integer_predicate_boolean.int_inputs = {{"value1", 9}, {"value2", 3}};
  integer_predicate_boolean.outputs["out"] = materialx::Type::Boolean;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{float_predicate_integer,
                                 integer_predicate_integer,
                                 boolean_predicate_integer,
                                 float_source,
                                 float_predicate_boolean,
                                 integer_predicate_boolean}},
                                &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *float_predicate_integer_value = dynamic_cast<ValueNode *>(nodes["IntegerFloatPredicate.float"]);
  auto *integer_predicate_integer_value = dynamic_cast<ValueNode *>(nodes["IntegerIntegerPredicate.float"]);
  auto *boolean_predicate_integer_value = dynamic_cast<ValueNode *>(nodes["IntegerBooleanPredicate.float"]);
  ASSERT_NE(float_predicate_integer_value, nullptr);
  ASSERT_NE(integer_predicate_integer_value, nullptr);
  ASSERT_NE(boolean_predicate_integer_value, nullptr);
  EXPECT_FLOAT_EQ(float_predicate_integer_value->get_value(), 16777217.0f);
  EXPECT_FLOAT_EQ(integer_predicate_integer_value->get_value(), 21.0f);
  EXPECT_FLOAT_EQ(boolean_predicate_integer_value->get_value(), 17.0f);

  auto *float_predicate_boolean_condition = dynamic_cast<MathNode *>(nodes["BooleanFloatPredicate.condition"]);
  auto *integer_predicate_boolean_condition = dynamic_cast<ValueNode *>(nodes["BooleanIntegerPredicate.condition"]);
  ASSERT_NE(float_predicate_boolean_condition, nullptr);
  ASSERT_NE(integer_predicate_boolean_condition, nullptr);
  auto *float_predicate_boolean_less = dynamic_cast<MathNode *>(nodes["BooleanFloatPredicate.less"]);
  auto *float_predicate_boolean_greater = dynamic_cast<MathNode *>(nodes["BooleanFloatPredicate.greater"]);
  auto *float_predicate_boolean_not_less = dynamic_cast<MathNode *>(nodes["BooleanFloatPredicate.not_less"]);
  ASSERT_NE(float_predicate_boolean_less, nullptr);
  ASSERT_NE(float_predicate_boolean_greater, nullptr);
  ASSERT_NE(float_predicate_boolean_not_less, nullptr);
  EXPECT_EQ(float_predicate_boolean_condition->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(float_predicate_boolean_less->get_math_type(), NODE_MATH_LESS_THAN);
  EXPECT_EQ(float_predicate_boolean_greater->get_math_type(), NODE_MATH_GREATER_THAN);
  EXPECT_EQ(float_predicate_boolean_less->input("Value1")->link, nodes["FloatSource"]->output("Value"));
  EXPECT_EQ(float_predicate_boolean_greater->input("Value1")->link, nodes["FloatSource"]->output("Value"));
  EXPECT_FLOAT_EQ(float_predicate_boolean_less->get_value2(), 0.75f);
  EXPECT_FLOAT_EQ(float_predicate_boolean_greater->get_value2(), 0.75f);
  EXPECT_EQ(float_predicate_boolean_not_less->input("Value2")->link, float_predicate_boolean_less->output("Value"));
  EXPECT_EQ(float_predicate_boolean_condition->input("Value1")->link, float_predicate_boolean_not_less->output("Value"));
  EXPECT_EQ(float_predicate_boolean_condition->input("Value2")->link, float_predicate_boolean_greater->output("Value"));
  EXPECT_FLOAT_EQ(integer_predicate_boolean_condition->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_color3_conditionals_with_exact_boundary_predicates)
{
  const char *ids[] = {"ND_ifgreater_color3", "ND_ifgreatereq_color3", "ND_ifequal_color3"};
  const NodeMathType predicates[] = {NODE_MATH_GREATER_THAN, NODE_MATH_SUBTRACT, NODE_MATH_SUBTRACT};
  for (int i = 0; i < 3; i++) {
    materialx::Node node; node.name = ids[i]; node.nodedef = ids[i];
    node.inputs = {{"value1", 1.0f}, {"value2", 1.0f}};
    node.color3_inputs = {{"in1", make_float3(0.8f, 0.4f, 0.2f)}, {"in2", make_float3(0.1f, 0.3f, 0.5f)}};
    node.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph; ASSERT_TRUE(materialx::lower({{node}}, &graph));
    bool found = false; for (ShaderNode *shader_node : graph.nodes) if (const auto *math = dynamic_cast<MathNode *>(shader_node)) found |= math->get_math_type() == predicates[i];
    EXPECT_TRUE(found) << ids[i];
  }
}

TEST(materialx_graph, lowers_vector3_conditionals_with_exact_boundary_predicates)
{
  for (const char *id : {"ND_ifgreater_vector3", "ND_ifgreatereq_vector3", "ND_ifequal_vector3"}) {
    materialx::Node conditional{"Conditional", id};
    conditional.inputs["value1"] = 1.0f; conditional.inputs["value2"] = 1.0f;
    conditional.vector3_inputs["in1"] = make_float3(0.8f, 0.4f, 0.2f);
    conditional.vector3_inputs["in2"] = make_float3(0.1f, 0.3f, 0.5f);
    conditional.outputs["out"] = materialx::Type::Vector3;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{conditional}}, &graph)) << id;
    bool mix_seen = false, predicate_seen = false;
    for (ShaderNode *node : graph.nodes) {
      mix_seen |= dynamic_cast<MixVectorNode *>(node) != nullptr;
      if (const auto *math = dynamic_cast<MathNode *>(node)) {
        predicate_seen |= math->get_math_type() == NODE_MATH_GREATER_THAN ||
                          math->get_math_type() == NODE_MATH_LESS_THAN ||
                          math->get_math_type() == NODE_MATH_SUBTRACT;
      }
    }
    EXPECT_TRUE(mix_seen) << id;
    EXPECT_TRUE(predicate_seen) << id;
  }
}

namespace {

/* Evaluate the generated graph through the existing Cycles constant folder.
 * MathNode::constant_fold uses svm_math, also used by the SVM kernel; these
 * checks observe numbers, not only predicate enums or node names. Linked
 * constants exercise lowerer edges, but do not qualify variable-input SVM
 * bytecode execution or rendered pixels. */
void expect_materialx_select_consumer(const char *nodedef,
                                     const float value1,
                                     const float value2,
                                     const float in1,
                                     const float in2,
                                     const float expected,
                                     const bool linked)
{
  SCOPED_TRACE(nodedef);
  SCOPED_TRACE(linked ? "linked constants" : "literal operands");
  materialx::Graph source;
  materialx::Node select;
  select.name = "Select";
  select.nodedef = nodedef;
  select.outputs["out"] = materialx::Type::Float;
  const char *ports[] = {"value1", "value2", "in1", "in2"};
  const float values[] = {value1, value2, in1, in2};
  for (size_t i = 0; i < 4; ++i) {
    if (linked) {
      materialx::Node operand;
      operand.name = string("Operand_") + ports[i];
      operand.nodedef = "ND_constant_float";
      operand.inputs["value"] = values[i];
      operand.outputs["out"] = materialx::Type::Float;
      select.links[ports[i]] = {operand.name, "out", materialx::Type::Float};
      source.nodes.push_back(operand);
    }
    else {
      select.inputs[ports[i]] = values[i];
    }
  }
  source.nodes.push_back(select);

  materialx::Node color;
  color.name = "ObservedColor";
  color.nodedef = "ND_convert_float_color3";
  color.links["in"] = {select.name, "out", materialx::Type::Float};
  color.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(color);
  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface_unlit";
  surface.inputs["emission"] = 1.0f;
  surface.links["emission_color"] = {color.name, "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(surface);

  BaseContractFoldGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  EmissionNode *emission = nullptr;
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
    if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
      ASSERT_EQ(emission, nullptr);
      emission = candidate;
    }
  }
  if (linked) {
    /* Every authored operand must have a real generated consumer edge before
     * folding. Never replace this path with precomputed Python reference math. */
    for (const char *port : ports) {
      const auto found = nodes.find(string("Operand_") + port);
      ASSERT_NE(found, nodes.end()) << port;
      auto *operand = dynamic_cast<ValueNode *>(found->second);
      ASSERT_NE(operand, nullptr) << port;
      ASSERT_NE(operand->output("Value"), nullptr) << port;
      EXPECT_FALSE(operand->output("Value")->links.empty()) << port;
    }
  }
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(emission->input("Color")->link, nullptr);
  ASSERT_NE(graph.output()->input("Surface")->link, nullptr);
  graph.fold_constants();
  ASSERT_EQ(emission->input("Color")->link, nullptr);
  /* A conditional selects an existing float branch exactly. An ULP tolerance
   * here would conceal a numerical selection error. */
  EXPECT_EQ(emission->get_color().x, expected);
  EXPECT_EQ(emission->get_color().y, expected);
  EXPECT_EQ(emission->get_color().z, expected);
}

}  // namespace


/* Copied file-locally from materialx_graph_test.cpp (the original stays for
 * the gltf linked-sheen evaluation test): evaluate the UNFOLDED lowered graph
 * with the kernel's own scalar functions -- svm_math() for every MathNode,
 * and saturatef() + endvalue_preserving_mix() exactly as
 * svm_node_mix_float() does -- so the runtime selection is observed, not
 * ConstantFolder shortcuts. */
namespace {
float if_select_eval(ShaderOutput *output);
float if_select_input(ShaderInput *input)
{
  if (input->link) {
    return if_select_eval(input->link);
  }
  return input->parent->get_float(input->socket_type);
}
float if_select_eval(ShaderOutput *output)
{
  ShaderNode *node = output->parent;
  if (auto *value = dynamic_cast<ValueNode *>(node)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<MathNode *>(node)) {
    return svm_math(math->get_math_type(),
                    if_select_input(math->input("Value1")),
                    if_select_input(math->input("Value2")),
                    if_select_input(math->input("Value3")));
  }
  if (auto *mix = dynamic_cast<MixFloatNode *>(node)) {
    float t = if_select_input(mix->input("Factor"));
    if (mix->get_use_clamp()) {
      t = saturatef(t);
    }
    return endvalue_preserving_mix(if_select_input(mix->input("A")),
                                   if_select_input(mix->input("B")), t);
  }
  ADD_FAILURE() << "unexpected producer in if-select graph: " << node->name.string();
  return -999.0f;
}

/* One float branch operand: a literal, a linked ND_constant_float, or a
 * linked ND_divide_float with literal operands (MaterialX IEEE divide: 0/0 is
 * NaN, 2^100/2^-100 overflows to +-Inf). */
struct IfSelectOperand {
  enum Kind { Literal, Constant, Divide, Frame } kind;
  float a;
  float b;
};

materialx::Graph if_select_source(const char *nodedef,
                                  const float value1,
                                  const float value2,
                                  const IfSelectOperand &in1,
                                  const IfSelectOperand &in2,
                                  const bool consumer)
{
  materialx::Graph source;
  materialx::Node select;
  select.name = "Select";
  select.nodedef = nodedef;
  select.outputs["out"] = materialx::Type::Float;
  select.inputs["value1"] = value1;
  select.inputs["value2"] = value2;
  const std::pair<const char *, IfSelectOperand> operands[] = {{"in1", in1}, {"in2", in2}};
  for (const auto &[port, operand] : operands) {
    if (operand.kind == IfSelectOperand::Literal) {
      select.inputs[port] = operand.a;
      continue;
    }
    materialx::Node producer;
    producer.name = string("Branch_") + port;
    producer.outputs["out"] = materialx::Type::Float;
    if (operand.kind == IfSelectOperand::Constant) {
      producer.nodedef = "ND_constant_float";
      producer.inputs["value"] = operand.a;
    }
    else if (operand.kind == IfSelectOperand::Frame) {
      producer.nodedef = "ND_frame_float"; /* runtime value, never folds */
    }
    else {
      producer.nodedef = "ND_divide_float";
      producer.inputs["in1"] = operand.a;
      producer.inputs["in2"] = operand.b;
    }
    select.links[port] = {producer.name, "out", materialx::Type::Float};
    source.nodes.push_back(producer);
  }
  source.nodes.push_back(select);
  if (consumer) {
    materialx::Node color;
    color.name = "ObservedColor";
    color.nodedef = "ND_convert_float_color3";
    color.links["in"] = {select.name, "out", materialx::Type::Float};
    color.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(color);
    materialx::Node surface;
    surface.name = "Surface";
    surface.nodedef = "ND_surface_unlit";
    surface.inputs["emission"] = 1.0f;
    surface.links["emission_color"] = {color.name, "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    source.nodes.push_back(surface);
  }
  return source;
}

ShaderOutput *if_select_output(ShaderGraph &graph, const char *name)
{
  for (ShaderNode *node : graph.nodes) {
    if (node->name == name) {
      return node->outputs.empty() ? nullptr : node->outputs[0];
    }
  }
  return nullptr;
}

}  // namespace

TEST(materialx_graph, float_conditionals_consumer_keeps_exact_near_zero_predicates)
{
  struct Case {
    const char *nodedef;
    float value1;
    float value2;
    float expected;
  };
  /* MaterialX float predicates use == and >=, not an epsilon neighbourhood.
   * Hex powers of two are exact Float32 inputs, well inside finite domains. */
  const Case cases[] = {{"ND_ifequal_float", 0.0f, 0x1p-24f, 20.0f},
                        {"ND_ifequal_float", 0x1p-24f, 0.0f, 20.0f},
                        {"ND_ifequal_float", 0.0f, 0.0f, 10.0f},
                        {"ND_ifgreatereq_float", 0.0f, 0x1p-24f, 20.0f},
                        {"ND_ifgreatereq_float", 0x1p-24f, 0.0f, 10.0f},
                        {"ND_ifgreatereq_float", 0.0f, 0.0f, 10.0f}};
  for (const bool linked : {false, true}) {
    for (const Case &test : cases) {
      expect_materialx_select_consumer(
          test.nodedef, test.value1, test.value2, 10.0f, 20.0f, test.expected, linked);
    }
  }
}

TEST(materialx_graph, float_conditionals_consumer_preserves_selected_arm_without_cancellation)
{
  struct Case {
    const char *nodedef;
    float value1;
    float value2;
  };
  const Case true_cases[] = {{"ND_ifgreater_float", 2.0f, 1.0f},
                             {"ND_ifgreatereq_float", 1.0f, 1.0f},
                             {"ND_ifequal_float", 1.0f, 1.0f}};
  for (const bool linked : {false, true}) {
    for (const Case &test : true_cases) {
      /* These are valid selected branch values. in2+(in1-in2)*1 can round to
       * zero even though selecting in1 must return it unchanged. */
      expect_materialx_select_consumer(
          test.nodedef, test.value1, test.value2, 1.0f, 0x1p26f, 1.0f, linked);
      expect_materialx_select_consumer(
          test.nodedef, test.value1, test.value2, 0x1p-13f, 4096.0f, 0x1p-13f, linked);
    }
    /* Control cases protect the other branch and ordinary exact selection. */
    expect_materialx_select_consumer(
        "ND_ifgreater_float", 1.0f, 2.0f, 1.0f, 0x1p26f, 0x1p26f, linked);
    expect_materialx_select_consumer(
        "ND_ifgreater_float", 2.0f, 1.0f, 10.0f, 20.0f, 10.0f, linked);
  }
}

TEST(materialx_graph, float_conditionals_unselected_nonfinite_branch_does_not_leak)
{
  /* Measured anisotropy_strength case: ifgreatereq selects in1 = 0 while the
   * unselected in2 is sqrt(0/0) = NaN. A Mix with factor exactly 1 still
   * multiplies the unselected arm (0 * NaN = NaN), so the selected value must
   * come from a true select. Checked for NaN, +Inf and -Inf in the unselected
   * arm, on both arms, at runtime (unfolded) and through constant folding. */
  struct Predicate {
    const char *nodedef;
    float value1;
    float value2;
    bool selects_in1;
  };
  const Predicate predicates[] = {{"ND_ifgreater_float", 2.0f, 1.0f, true},
                                  {"ND_ifgreater_float", 1.0f, 2.0f, false},
                                  {"ND_ifgreatereq_float", 0.0f, 0.0f, true},
                                  {"ND_ifgreatereq_float", 1.0f, 2.0f, false},
                                  {"ND_ifequal_float", 1.0f, 1.0f, true},
                                  {"ND_ifequal_float", 1.0f, 2.0f, false}};
  const IfSelectOperand nonfinite[] = {{IfSelectOperand::Divide, 0.0f, 0.0f},
                                       {IfSelectOperand::Divide, 0x1p100f, 0x1p-100f},
                                       {IfSelectOperand::Divide, -0x1p100f, 0x1p-100f}};
  const IfSelectOperand selected[] = {{IfSelectOperand::Literal, 0.0f, 0.0f},
                                      {IfSelectOperand::Literal, -0.75f, 0.0f},
                                      {IfSelectOperand::Constant, 0x1p-13f, 0.0f},
                                      {IfSelectOperand::Constant, -0.0f, 0.0f}};
  for (const Predicate &predicate : predicates) {
    for (const IfSelectOperand &bad : nonfinite) {
      for (const IfSelectOperand &good : selected) {
        SCOPED_TRACE(string(predicate.nodedef) + (predicate.selects_in1 ? " selects in1" :
                                                                          " selects in2"));
        SCOPED_TRACE("unselected " + std::to_string(bad.a) + "/" + std::to_string(bad.b));
        SCOPED_TRACE("selected " + std::to_string(good.a) +
                     (good.kind == IfSelectOperand::Literal ? " literal" : " linked"));
        const IfSelectOperand &in1 = predicate.selects_in1 ? good : bad;
        const IfSelectOperand &in2 = predicate.selects_in1 ? bad : good;
        ShaderGraph runtime;
        string error;
        ASSERT_TRUE(materialx::lower(
            if_select_source(predicate.nodedef, predicate.value1, predicate.value2, in1, in2,
                             false),
            &runtime, &error))
            << error;
        ShaderOutput *unselected = if_select_output(
            runtime, predicate.selects_in1 ? "Branch_in2" : "Branch_in1");
        ASSERT_NE(unselected, nullptr);
        /* The unselected arm really is non-finite at runtime. */
        EXPECT_FALSE(std::isfinite(if_select_eval(unselected)));
        /* Expected = the selected arm's own runtime value as it reaches the
         * select socket. (-0 authored as a literal or ND_constant_float reads
         * +0 when the socket default is 0: Cycles' Node::set skips a value
         * equal to the current one -- independent of the select.) */
        auto *select = dynamic_cast<MathNode *>(if_select_output(runtime, "Select")->parent);
        ASSERT_NE(select, nullptr);
        EXPECT_EQ(select->get_math_type(), NODE_MATH_MATERIALX_SELECT);
        const float expected_value = if_select_input(
            select->input(predicate.selects_in1 ? "Value2" : "Value3"));
        /* Absolute anchor (float == tolerates only the +-0 socket artifact):
         * the socket read must be the authored finite arm, so an in1/in2 swap
         * cannot make NaN == NaN pass. */
        ASSERT_TRUE(std::isfinite(expected_value));
        ASSERT_EQ(expected_value, good.a);
        const uint32_t expected = std::bit_cast<uint32_t>(expected_value);
        ShaderOutput *result = if_select_output(runtime, "Select");
        ASSERT_NE(result, nullptr);
        EXPECT_EQ(std::bit_cast<uint32_t>(if_select_eval(result)), expected)
            << "runtime select returned " << if_select_eval(result);

        BaseContractFoldGraph folded;
        ASSERT_TRUE(materialx::lower(
            if_select_source(predicate.nodedef, predicate.value1, predicate.value2, in1, in2,
                             true),
            &folded, &error))
            << error;
        EmissionNode *emission = nullptr;
        for (ShaderNode *node : folded.nodes) {
          if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
            emission = candidate;
          }
        }
        ASSERT_NE(emission, nullptr);
        folded.fold_constants();
        ASSERT_EQ(emission->input("Color")->link, nullptr);
        EXPECT_EQ(std::bit_cast<uint32_t>(emission->get_color().x), expected)
            << "folded select returned " << emission->get_color().x;
      }
    }
  }
}

TEST(materialx_graph, float_conditionals_constant_predicate_bypasses_to_runtime_arm)
{
  /* MathNode::constant_fold for MATERIALX_SELECT: once the predicate folds
   * to a constant, a linked runtime arm is bypassed through and the other
   * arm is dropped; a literal selected arm becomes the constant. */
  for (const bool take_in1 : {true, false}) {
    SCOPED_TRACE(take_in1 ? "selects runtime in1" : "selects literal in2");
    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(
        if_select_source("ND_ifgreater_float", take_in1 ? 2.0f : 1.0f, take_in1 ? 1.0f : 2.0f,
                         {IfSelectOperand::Frame, 0.0f, 0.0f},
                         {IfSelectOperand::Literal, 0.25f, 0.0f}, true),
        &graph, &error))
        << error;
    EmissionNode *emission = nullptr;
    for (ShaderNode *node : graph.nodes) {
      if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
        emission = candidate;
      }
    }
    ASSERT_NE(emission, nullptr);
    graph.fold_constants();
    if (take_in1) {
      ShaderOutput *color = emission->input("Color")->link;
      ASSERT_NE(color, nullptr);
      ShaderInput *red = color->parent->input("Red");
      ASSERT_NE(red, nullptr);
      ASSERT_NE(red->link, nullptr);
      EXPECT_NE(dynamic_cast<SceneTimeNode *>(red->link->parent), nullptr)
          << red->link->parent->name.string();
    }
    else {
      ASSERT_EQ(emission->input("Color")->link, nullptr);
      EXPECT_EQ(emission->get_color(), make_float3(0.25f));
    }
  }
}

TEST(materialx_graph, float_conditionals_finite_selection_is_bit_exact)
{
  /* For finite arms the runtime result must be the selected arm bit for bit.
   * The former Mix form (1-t)*a + t*b agreed with that everywhere except the
   * sign of a zero result (e.g. selected -0 with a non-negative unselected arm
   * gave +0); any other old/new difference fails here. */
  const float values[] = {0.0f,    -0.0f,   0x1p-149f, -0x1p-149f,   0x1p-126f,
                          1.0f,    -1.0f,   0.1f,      -1.0f / 3.0f, 0x1p-13f,
                          4096.0f, 0x1p26f, FLT_MAX,   -FLT_MAX};
  int old_differs = 0;
  for (const bool linked : {false, true}) {
    for (const bool take_in1 : {false, true}) {
      for (const float a : values) {
        for (const float b : values) {
          const IfSelectOperand::Kind kind = linked ? IfSelectOperand::Constant :
                                                      IfSelectOperand::Literal;
          ShaderGraph runtime;
          string error;
          ASSERT_TRUE(materialx::lower(
              if_select_source("ND_ifgreater_float", take_in1 ? 2.0f : 1.0f,
                               take_in1 ? 1.0f : 2.0f, {kind, a, 0.0f}, {kind, b, 0.0f},
                               false),
              &runtime, &error))
              << error;
          ShaderOutput *result = if_select_output(runtime, "Select");
          ASSERT_NE(result, nullptr);
          /* The arm's own runtime value at the select socket (see the -0 note
           * in the non-finite test above). */
          auto *select = dynamic_cast<MathNode *>(result->parent);
          ASSERT_NE(select, nullptr);
          const float arm1 = if_select_input(select->input("Value2"));
          const float arm2 = if_select_input(select->input("Value3"));
          const float selected = take_in1 ? arm1 : arm2;
          ASSERT_EQ(arm1, a);
          ASSERT_EQ(arm2, b);
          const float actual = if_select_eval(result);
          EXPECT_EQ(std::bit_cast<uint32_t>(actual), std::bit_cast<uint32_t>(selected))
              << "in1=" << a << " in2=" << b << " take_in1=" << take_in1;
          const float old_mix = endvalue_preserving_mix(arm2, arm1, take_in1 ? 1.0f : 0.0f);
          if (std::bit_cast<uint32_t>(old_mix) != std::bit_cast<uint32_t>(actual)) {
            ++old_differs;
            EXPECT_TRUE(old_mix == 0.0f && actual == 0.0f)
                << "old Mix and select differ beyond the sign of zero: in1=" << a
                << " in2=" << b;
          }
        }
      }
    }
  }
  std::cout << "[ exact-select ] finite cases where the old Mix differed from the selected arm "
               "(signed zero only): "
            << old_differs << "\n";
}

CCL_NAMESPACE_END
