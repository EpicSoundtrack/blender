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

/* Copied file-locally from materialx_graph_test.cpp (the original stays for
 * its divide/convert consumer tests): named-node lookup. */
namespace {
ShaderNode *materialx_divide_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}
}  // namespace

/* REDUCED file-local copy of materialx_graph_test.cpp's SVM round-trip
 * evaluator (the original, with its vector/separate arms, stays there for
 * the math-family consumers): only the ValueNode and MathNode arms the moved
 * runtime-comparison test evaluates; an unexpected producer still fails the
 * test loudly. */
namespace {
float materialx_round_test_scalar(ShaderOutput *output);
float materialx_round_test_input(ShaderInput *input)
{
  return input->link ? materialx_round_test_scalar(input->link) :
                       input->parent->get_float(input->socket_type);
}
float materialx_round_test_scalar(ShaderOutput *output)
{
  if (auto *value = dynamic_cast<ValueNode *>(output->parent)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<MathNode *>(output->parent)) {
    /* Evaluate the actual emitted operation and linked sockets through SVM,
     * including the old ROUND on the RED preimage, never a copied equation. */
    return svm_math(math->get_math_type(),
                    materialx_round_test_input(math->input("Value1")),
                    materialx_round_test_input(math->input("Value2")),
                    materialx_round_test_input(math->input("Value3")));
  }
  ADD_FAILURE() << "Unexpected actual scalar producer in MaterialX round graph";
  return -999.0f;
}
}  // namespace

TEST(materialx_graph, lowers_boolean_predicate_conditionals_with_exact_boolean_compare)
{
  /* MaterialX stdlib/stdlib_defs.mtlx declares ND_ifequal_*B boolean-predicate
   * siblings (lines 4261-4308 in the vendored 1.39 library), and
   * genosl/stdlib_genosl_impl.mtlx implements them as
   * mx_ternary(value1 == value2, in1, in2). */
  materialx::Node true_value;
  true_value.name = "TrueValue";
  true_value.nodedef = "ND_constant_boolean";
  true_value.int_inputs["value"] = 1;
  true_value.outputs["out"] = materialx::Type::Boolean;

  materialx::Node float_conditional;
  float_conditional.name = "FloatBConditional";
  float_conditional.nodedef = "ND_ifequal_floatB";
  float_conditional.links["value1"] = {"TrueValue", "out", materialx::Type::Boolean};
  float_conditional.int_inputs["value2"] = 1;
  float_conditional.inputs = {{"in1", 0.75f}, {"in2", 0.25f}};
  float_conditional.outputs["out"] = materialx::Type::Float;

  materialx::Node color4_conditional;
  color4_conditional.name = "Color4BConditional";
  color4_conditional.nodedef = "ND_ifequal_color4B";
  color4_conditional.int_inputs = {{"value1", 1}, {"value2", 0}};
  color4_conditional.float4_inputs = {{"in1", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                                      {"in2", make_float4(0.5f, 0.6f, 0.7f, 0.8f)}};
  color4_conditional.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector4_conditional;
  vector4_conditional.name = "Vector4BConditional";
  vector4_conditional.nodedef = "ND_ifequal_vector4B";
  vector4_conditional.int_inputs = {{"value1", 0}, {"value2", 0}};
  vector4_conditional.vector4_inputs = {{"in1", make_float4(1.0f, 2.0f, 3.0f, 4.0f)},
                                        {"in2", make_float4(5.0f, 6.0f, 7.0f, 8.0f)}};
  vector4_conditional.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{true_value, float_conditional, color4_conditional, vector4_conditional}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *float_condition = dynamic_cast<MathNode *>(nodes["FloatBConditional.condition"]);
  auto *float_sum = dynamic_cast<MathNode *>(nodes["FloatBConditional"]);
  ASSERT_NE(float_condition, nullptr);
  ASSERT_NE(float_sum, nullptr);
  EXPECT_EQ(float_condition->get_math_type(), NODE_MATH_COMPARE);
  ASSERT_NE(float_condition->input("Value1")->link, nullptr);
  EXPECT_EQ(float_condition->input("Value1")->link, nodes["TrueValue.float"]->output("Value"));
  EXPECT_FLOAT_EQ(float_condition->get_value2(), 1.0f);
  EXPECT_EQ(float_sum->get_math_type(), NODE_MATH_ADD);

  auto *color_condition = dynamic_cast<MathNode *>(nodes["Color4BConditional.condition"]);
  auto *color_mix = dynamic_cast<MixNode *>(nodes["Color4BConditional"]);
  auto *alpha_product = dynamic_cast<MathNode *>(nodes["Color4BConditional.Alpha.product"]);
  ASSERT_NE(color_condition, nullptr);
  ASSERT_NE(color_mix, nullptr);
  ASSERT_NE(alpha_product, nullptr);
  EXPECT_FLOAT_EQ(color_condition->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(color_condition->get_value2(), 0.0f);
  EXPECT_EQ(color_mix->input("Fac")->link, color_condition->output("Value"));
  EXPECT_EQ(alpha_product->input("Value2")->link, color_condition->output("Value"));

  auto *vector_condition = dynamic_cast<MathNode *>(nodes["Vector4BConditional.condition"]);
  auto *vector_mix = dynamic_cast<MixVectorNode *>(nodes["Vector4BConditional"]);
  auto *w_product = dynamic_cast<MathNode *>(nodes["Vector4BConditional.W.product"]);
  ASSERT_NE(vector_condition, nullptr);
  ASSERT_NE(vector_mix, nullptr);
  ASSERT_NE(w_product, nullptr);
  EXPECT_FLOAT_EQ(vector_condition->get_value1(), 0.0f);
  EXPECT_FLOAT_EQ(vector_condition->get_value2(), 0.0f);
  EXPECT_EQ(vector_mix->input("Factor")->link, vector_condition->output("Value"));
  EXPECT_EQ(w_product->input("Value2")->link, vector_condition->output("Value"));
}

TEST(materialx_graph, lowers_integer_predicate_conditionals_with_exact_integer_compare)
{
  /* MaterialX stdlib/stdlib_defs.mtlx declares the integer-predicate conditional
   * siblings (for example ND_ifgreater_floatI, ND_ifgreatereq_color4I, and
   * ND_ifequal_vector4I) with integer value1/value2 predicates and the same
   * typed in1/in2 result arms as the float-predicate family.  Use adjacent
   * integers above 2^24 here so a lowering that coerces the predicate to float
   * before comparing would choose the wrong branch. */
  materialx::Node float_conditional;
  float_conditional.name = "FloatIConditional";
  float_conditional.nodedef = "ND_ifgreater_floatI";
  float_conditional.int_inputs = {{"value1", 16777217}, {"value2", 16777216}};
  float_conditional.inputs = {{"in1", 0.75f}, {"in2", 0.25f}};
  float_conditional.outputs["out"] = materialx::Type::Float;

  materialx::Node color4_conditional;
  color4_conditional.name = "Color4IConditional";
  color4_conditional.nodedef = "ND_ifgreatereq_color4I";
  color4_conditional.int_inputs = {{"value1", -3}, {"value2", -3}};
  color4_conditional.float4_inputs = {{"in1", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                                      {"in2", make_float4(0.5f, 0.6f, 0.7f, 0.8f)}};
  color4_conditional.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector4_conditional;
  vector4_conditional.name = "Vector4IConditional";
  vector4_conditional.nodedef = "ND_ifequal_vector4I";
  vector4_conditional.int_inputs = {{"value1", 16777217}, {"value2", 16777216}};
  vector4_conditional.vector4_inputs = {{"in1", make_float4(1.0f, 2.0f, 3.0f, 4.0f)},
                                        {"in2", make_float4(5.0f, 6.0f, 7.0f, 8.0f)}};
  vector4_conditional.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{float_conditional, color4_conditional, vector4_conditional}},
                               &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *float_condition = dynamic_cast<ValueNode *>(nodes["FloatIConditional.condition"]);
  auto *float_sum = dynamic_cast<MathNode *>(nodes["FloatIConditional"]);
  ASSERT_NE(float_condition, nullptr);
  ASSERT_NE(float_sum, nullptr);
  EXPECT_FLOAT_EQ(float_condition->get_value(), 1.0f);
  EXPECT_EQ(float_sum->get_math_type(), NODE_MATH_ADD);

  auto *color_condition = dynamic_cast<ValueNode *>(nodes["Color4IConditional.condition"]);
  auto *color_mix = dynamic_cast<MixNode *>(nodes["Color4IConditional"]);
  auto *alpha_product = dynamic_cast<MathNode *>(nodes["Color4IConditional.Alpha.product"]);
  ASSERT_NE(color_condition, nullptr);
  ASSERT_NE(color_mix, nullptr);
  ASSERT_NE(alpha_product, nullptr);
  EXPECT_FLOAT_EQ(color_condition->get_value(), 1.0f);
  EXPECT_EQ(color_mix->input("Fac")->link, color_condition->output("Value"));
  EXPECT_EQ(alpha_product->input("Value2")->link, color_condition->output("Value"));

  auto *vector_condition = dynamic_cast<ValueNode *>(nodes["Vector4IConditional.condition"]);
  auto *vector_mix = dynamic_cast<MixVectorNode *>(nodes["Vector4IConditional"]);
  auto *w_product = dynamic_cast<MathNode *>(nodes["Vector4IConditional.W.product"]);
  ASSERT_NE(vector_condition, nullptr);
  ASSERT_NE(vector_mix, nullptr);
  ASSERT_NE(w_product, nullptr);
  EXPECT_FLOAT_EQ(vector_condition->get_value(), 0.0f);
  EXPECT_EQ(vector_mix->input("Factor")->link, vector_condition->output("Value"));
  EXPECT_EQ(w_product->input("Value2")->link, vector_condition->output("Value"));
}

TEST(materialx_graph, ifequal_booleanB_with_linked_operand_outputs_live_comparison)
{
  /* ND_ifequal_booleanB outputs (value1 == value2). A linked operand must reach
   * the consumer through the COMPARE node, not the literal-only '.float' value. */
  class BooleanFoldGraph : public ShaderGraph {
   public:
    void fold_constants()
    {
      constant_fold(nullptr);
    }
  };
  for (const int literal : {0, 1}) {
    for (const int linked : {0, 1}) {
      materialx::Node constant{"Linked", "ND_constant_boolean"};
      constant.int_inputs["value"] = linked;
      constant.outputs["out"] = materialx::Type::Boolean;
      materialx::Node equal{"Equal", "ND_ifequal_booleanB"};
      equal.links["value1"] = {"Linked", "out", materialx::Type::Boolean};
      equal.int_inputs["value2"] = literal;
      equal.outputs["out"] = materialx::Type::Boolean;
      materialx::Node as_float{"AsFloat", "ND_convert_boolean_float"};
      as_float.links["in"] = {"Equal", "out", materialx::Type::Boolean};
      as_float.outputs["out"] = materialx::Type::Float;
      materialx::Node color{"Color", "ND_convert_float_color3"};
      color.links["in"] = {"AsFloat", "out", materialx::Type::Float};
      color.outputs["out"] = materialx::Type::Color3;
      materialx::Node surface{"Surface", "ND_surface_unlit"};
      surface.inputs["emission"] = 1.0f;
      surface.links["emission_color"] = {"Color", "out", materialx::Type::Color3};
      surface.outputs["out"] = materialx::Type::SurfaceShader;
      BooleanFoldGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower({{constant, equal, as_float, color, surface}}, &graph, &error))
          << error;
      EmissionNode *emission = nullptr;
      for (ShaderNode *node : graph.nodes) {
        if (auto *candidate = dynamic_cast<EmissionNode *>(node)) emission = candidate;
      }
      ASSERT_NE(emission, nullptr);
      graph.fold_constants();
      ASSERT_EQ(emission->input("Color")->link, nullptr);
      EXPECT_FLOAT_EQ(emission->get_color().x, linked == literal ? 1.0f : 0.0f)
          << "linked " << linked << " literal " << literal;
    }
  }
}

TEST(materialx_graph, booleanI_with_linked_integer_operand_outputs_runtime_condition)
{
  /* ND_if*_booleanI outputs value1 (>, >=, ==) value2 for Int32 operands. A
   * connected operand compares at shader evaluation; the Boolean consumer reads
   * the runtime condition, not a literal-only fold. */
  class BooleanFoldGraph : public ShaderGraph {
   public:
    void fold_constants()
    {
      constant_fold(nullptr);
    }
  };
  const struct {
    const char *id;
    int linked;
    int literal;
    float expected;
  } cases[] = {{"ND_ifequal_booleanI", 3, 3, 1.0f},     {"ND_ifequal_booleanI", 2, 3, 0.0f},
               {"ND_ifgreater_booleanI", 4, 3, 1.0f},   {"ND_ifgreater_booleanI", 3, 3, 0.0f},
               {"ND_ifgreatereq_booleanI", 3, 3, 1.0f}, {"ND_ifgreatereq_booleanI", 2, 3, 0.0f}};
  for (const auto &test : cases) {
    SCOPED_TRACE(string(test.id) + " " + std::to_string(test.linked) + " " +
                 std::to_string(test.literal));
    materialx::Node constant{"Linked", "ND_constant_integer"};
    constant.int_inputs["value"] = test.linked;
    constant.outputs["out"] = materialx::Type::Integer;
    materialx::Node predicate{"Predicate", test.id};
    predicate.links["value1"] = {"Linked", "out", materialx::Type::Integer};
    predicate.int_inputs["value2"] = test.literal;
    predicate.outputs["out"] = materialx::Type::Boolean;
    materialx::Node as_float{"AsFloat", "ND_convert_boolean_float"};
    as_float.links["in"] = {"Predicate", "out", materialx::Type::Boolean};
    as_float.outputs["out"] = materialx::Type::Float;
    materialx::Node color{"Color", "ND_convert_float_color3"};
    color.links["in"] = {"AsFloat", "out", materialx::Type::Float};
    color.outputs["out"] = materialx::Type::Color3;
    materialx::Node surface{"Surface", "ND_surface_unlit"};
    surface.inputs["emission"] = 1.0f;
    surface.links["emission_color"] = {"Color", "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    BooleanFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{constant, predicate, as_float, color, surface}}, &graph, &error))
        << error;
    EmissionNode *emission = nullptr;
    for (ShaderNode *node : graph.nodes) {
      if (auto *candidate = dynamic_cast<EmissionNode *>(node)) emission = candidate;
    }
    ASSERT_NE(emission, nullptr);
    graph.fold_constants();
    ASSERT_EQ(emission->input("Color")->link, nullptr);
    EXPECT_FLOAT_EQ(emission->get_color().x, test.expected);
  }
}

TEST(materialx_graph, lowers_literal_owned_conditional_backlog_variants)
{
  materialx::Graph source;

  const auto add_boolean_result = [&](const char *name,
                                      const char *nodedef,
                                      const int value1,
                                      const int value2,
                                      const bool integer_predicate) {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    if (integer_predicate) {
      node.int_inputs = {{"value1", value1}, {"value2", value2}};
    }
    else {
      node.inputs = {{"value1", float(value1)}, {"value2", float(value2)}};
    }
    node.outputs["out"] = materialx::Type::Boolean;
    source.nodes.push_back(std::move(node));
  };

  add_boolean_result("EqualBooleanFloat", "ND_ifequal_boolean", 3, 3, false);
  add_boolean_result("GreaterBooleanFloat", "ND_ifgreater_boolean", 5, 2, false);
  add_boolean_result("GreaterEqBooleanFloat", "ND_ifgreatereq_boolean", 4, 4, false);
  add_boolean_result("EqualBooleanInteger", "ND_ifequal_booleanI", 2, 2, true);
  add_boolean_result("EqualBooleanBoolean", "ND_ifequal_booleanB", 1, 1, true);
  add_boolean_result("GreaterBooleanInteger", "ND_ifgreater_booleanI", 5, 2, true);
  add_boolean_result("GreaterEqBooleanInteger", "ND_ifgreatereq_booleanI", 4, 4, true);

  materialx::Node greater_integer;
  greater_integer.name = "GreaterIntegerI";
  greater_integer.nodedef = "ND_ifgreater_integerI";
  greater_integer.int_inputs = {{"value1", 7}, {"value2", 3}, {"in1", 41}, {"in2", -9}};
  greater_integer.outputs["out"] = materialx::Type::Integer;
  source.nodes.push_back(greater_integer);

  materialx::Node greater_eq_integer_i;
  greater_eq_integer_i.name = "GreaterEqIntegerI";
  greater_eq_integer_i.nodedef = "ND_ifgreatereq_integerI";
  greater_eq_integer_i.int_inputs = {{"value1", 8}, {"value2", 8}, {"in1", 43}, {"in2", -43}};
  greater_eq_integer_i.outputs["out"] = materialx::Type::Integer;
  source.nodes.push_back(greater_eq_integer_i);

  materialx::Node equal_integer;
  equal_integer.name = "EqualInteger";
  equal_integer.nodedef = "ND_ifequal_integer";
  equal_integer.inputs = {{"value1", 6.0f}, {"value2", 6.0f}};
  equal_integer.int_inputs = {{"in1", 29}, {"in2", -29}};
  equal_integer.outputs["out"] = materialx::Type::Integer;
  source.nodes.push_back(equal_integer);

  materialx::Node greater_eq_integer;
  greater_eq_integer.name = "GreaterEqInteger";
  greater_eq_integer.nodedef = "ND_ifgreatereq_integer";
  greater_eq_integer.inputs = {{"value1", 2.0f}, {"value2", 2.0f}};
  greater_eq_integer.int_inputs = {{"in1", 13}, {"in2", -13}};
  greater_eq_integer.outputs["out"] = materialx::Type::Integer;
  source.nodes.push_back(greater_eq_integer);

  materialx::Node color3_boolean;
  color3_boolean.name = "Color3Boolean";
  color3_boolean.nodedef = "ND_ifequal_color3B";
  color3_boolean.int_inputs = {{"value1", 0}, {"value2", 0}};
  color3_boolean.color3_inputs = {{"in1", make_float3(0.1f, 0.2f, 0.3f)},
                                  {"in2", make_float3(0.4f, 0.5f, 0.6f)}};
  color3_boolean.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(color3_boolean);

  materialx::Node vector2_boolean;
  vector2_boolean.name = "Vector2Boolean";
  vector2_boolean.nodedef = "ND_ifequal_vector2B";
  vector2_boolean.int_inputs = {{"value1", 1}, {"value2", 0}};
  vector2_boolean.vector2_inputs = {{"in1", make_float2(1.0f, 2.0f)},
                                    {"in2", make_float2(3.0f, 4.0f)}};
  vector2_boolean.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(vector2_boolean);

  materialx::Node vector3_boolean;
  vector3_boolean.name = "Vector3Boolean";
  vector3_boolean.nodedef = "ND_ifequal_vector3B";
  vector3_boolean.int_inputs = {{"value1", 1}, {"value2", 1}};
  vector3_boolean.vector3_inputs = {{"in1", make_float3(1.0f, 2.0f, 3.0f)},
                                    {"in2", make_float3(4.0f, 5.0f, 6.0f)}};
  vector3_boolean.outputs["out"] = materialx::Type::Vector3;
  source.nodes.push_back(vector3_boolean);

  materialx::Node matrix33_integer;
  matrix33_integer.name = "Matrix33Integer";
  matrix33_integer.nodedef = "ND_ifgreater_matrix33I";
  matrix33_integer.int_inputs = {{"value1", 3}, {"value2", 2}};
  matrix33_integer.matrix33_inputs["in1"] = {1.0f, 0.0f, 0.0f,
                                             0.0f, 2.0f, 0.0f,
                                             0.0f, 0.0f, 3.0f};
  matrix33_integer.matrix33_inputs["in2"] = {4.0f, 0.0f, 0.0f,
                                             0.0f, 5.0f, 0.0f,
                                             0.0f, 0.0f, 6.0f};
  matrix33_integer.outputs["out"] = materialx::Type::Matrix33;
  source.nodes.push_back(matrix33_integer);

  materialx::Node matrix44_boolean;
  matrix44_boolean.name = "Matrix44Boolean";
  matrix44_boolean.nodedef = "ND_ifequal_matrix44B";
  matrix44_boolean.int_inputs = {{"value1", 0}, {"value2", 1}};
  matrix44_boolean.matrix44_inputs["in1"] = {1.0f, 0.0f, 0.0f, 0.0f,
                                             0.0f, 1.0f, 0.0f, 0.0f,
                                             0.0f, 0.0f, 1.0f, 0.0f,
                                             1.0f, 2.0f, 3.0f, 1.0f};
  matrix44_boolean.matrix44_inputs["in2"] = {2.0f, 0.0f, 0.0f, 0.0f,
                                             0.0f, 3.0f, 0.0f, 0.0f,
                                             0.0f, 0.0f, 4.0f, 0.0f,
                                             5.0f, 6.0f, 7.0f, 1.0f};
  matrix44_boolean.outputs["out"] = materialx::Type::Matrix44;
  source.nodes.push_back(matrix44_boolean);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  EXPECT_NE(dynamic_cast<MathNode *>(nodes["EqualBooleanFloat.condition"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["GreaterBooleanFloat.condition"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["GreaterEqBooleanFloat.condition"]), nullptr);
  EXPECT_NE(dynamic_cast<ValueNode *>(nodes["EqualBooleanInteger.condition"]), nullptr);
  EXPECT_NE(dynamic_cast<MixNode *>(nodes["EqualBooleanBoolean"]), nullptr);
  EXPECT_NE(dynamic_cast<ValueNode *>(nodes["GreaterBooleanInteger.condition"]), nullptr);
  EXPECT_NE(dynamic_cast<ValueNode *>(nodes["GreaterEqBooleanInteger.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterIntegerI.float"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["GreaterIntegerI.float"])->get_value(), 41.0f);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterEqIntegerI.float"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["GreaterEqIntegerI.float"])->get_value(), 43.0f);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["EqualInteger.float"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["EqualInteger.float"])->get_value(), 29.0f);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterEqInteger.float"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["GreaterEqInteger.float"])->get_value(), 13.0f);
  EXPECT_NE(dynamic_cast<MixNode *>(nodes["Color3Boolean"]), nullptr);
  EXPECT_NE(dynamic_cast<MixVectorNode *>(nodes["Vector2Boolean"]), nullptr);
  EXPECT_NE(dynamic_cast<MixVectorNode *>(nodes["Vector3Boolean"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Integer"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Boolean"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Integer"])->get_ob_tfm().y.y,
                  2.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Boolean"])->get_ob_tfm().z.z,
                  4.0f);
}

TEST(materialx_graph, lowers_literal_matrix_conditionals_to_selected_native_transform)
{
  materialx::Node float_predicate;
  float_predicate.name = "Matrix33FloatPredicate";
  float_predicate.nodedef = "ND_ifgreater_matrix33";
  float_predicate.inputs = {{"value1", 2.0f}, {"value2", 1.0f}};
  float_predicate.matrix33_inputs["in1"] = {1.0f, 2.0f, 3.0f,
                                            4.0f, 5.0f, 6.0f,
                                            7.0f, 8.0f, 9.0f};
  float_predicate.matrix33_inputs["in2"] = {9.0f, 8.0f, 7.0f,
                                            6.0f, 5.0f, 4.0f,
                                            3.0f, 2.0f, 1.0f};
  float_predicate.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node integer_predicate;
  integer_predicate.name = "Matrix44IntegerPredicate";
  integer_predicate.nodedef = "ND_ifequal_matrix44I";
  integer_predicate.int_inputs = {{"value1", 7}, {"value2", 8}};
  integer_predicate.matrix44_inputs["in1"] = {1.0f, 0.0f, 0.0f, 0.0f,
                                             0.0f, 1.0f, 0.0f, 0.0f,
                                             0.0f, 0.0f, 1.0f, 0.0f,
                                             10.0f, 20.0f, 30.0f, 1.0f};
  integer_predicate.matrix44_inputs["in2"] = {2.0f, 0.0f, 0.0f, 0.0f,
                                             0.0f, 3.0f, 0.0f, 0.0f,
                                             0.0f, 0.0f, 4.0f, 0.0f,
                                             40.0f, 50.0f, 60.0f, 1.0f};
  integer_predicate.outputs["out"] = materialx::Type::Matrix44;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{float_predicate, integer_predicate}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *matrix33 = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33FloatPredicate"]);
  auto *matrix44 = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44IntegerPredicate"]);
  ASSERT_NE(matrix33, nullptr);
  ASSERT_NE(matrix44, nullptr);

  /* Matrix values are authored in MaterialX row-vector/row-major order, while
   * Cycles' Transform stores the equivalent matrix-vector transform. The native
   * carrier is therefore the transpose of the authored matrix, with Matrix44
   * translation taken from the authored last row. */
  const Transform tfm33 = matrix33->get_ob_tfm();
  EXPECT_FLOAT_EQ(tfm33.x.x, 1.0f);
  EXPECT_FLOAT_EQ(tfm33.x.y, 4.0f);
  EXPECT_FLOAT_EQ(tfm33.y.x, 2.0f);
  EXPECT_FLOAT_EQ(tfm33.z.z, 9.0f);
  EXPECT_FLOAT_EQ(tfm33.x.w, 0.0f);

  const Transform tfm44 = matrix44->get_ob_tfm();
  EXPECT_FLOAT_EQ(tfm44.x.x, 2.0f);
  EXPECT_FLOAT_EQ(tfm44.y.y, 3.0f);
  EXPECT_FLOAT_EQ(tfm44.z.z, 4.0f);
  EXPECT_FLOAT_EQ(tfm44.x.w, 40.0f);
  EXPECT_FLOAT_EQ(tfm44.y.w, 50.0f);
  EXPECT_FLOAT_EQ(tfm44.z.w, 60.0f);
}

TEST(materialx_graph, lowers_remaining_literal_matrix_conditional_backlog_variants)
{
  /* These owned conditional backlog NodeDefs were already admitted by the
   * generic matrix-conditional lowering but lacked literal-operand lower()
   * coverage for their exact ids.  Keep them covered because matrix arms must
   * stay literal-only: there is no native Cycles matrix select socket. */
  materialx::Graph source;

  materialx::Node matrix33_gte_i;
  matrix33_gte_i.name = "Matrix33GreaterEqI";
  matrix33_gte_i.nodedef = "ND_ifgreatereq_matrix33I";
  matrix33_gte_i.int_inputs = {{"value1", 4}, {"value2", 4}};
  matrix33_gte_i.matrix33_inputs["in1"] = {1.0f, 0.0f, 0.0f,
                                            0.0f, 2.0f, 0.0f,
                                            0.0f, 0.0f, 3.0f};
  matrix33_gte_i.matrix33_inputs["in2"] = {7.0f, 0.0f, 0.0f,
                                            0.0f, 8.0f, 0.0f,
                                            0.0f, 0.0f, 9.0f};
  matrix33_gte_i.outputs["out"] = materialx::Type::Matrix33;
  source.nodes.push_back(matrix33_gte_i);

  materialx::Node matrix33_equal_i;
  matrix33_equal_i.name = "Matrix33EqualI";
  matrix33_equal_i.nodedef = "ND_ifequal_matrix33I";
  matrix33_equal_i.int_inputs = {{"value1", 4}, {"value2", 5}};
  matrix33_equal_i.matrix33_inputs["in1"] = {10.0f, 0.0f, 0.0f,
                                             0.0f, 11.0f, 0.0f,
                                             0.0f, 0.0f, 12.0f};
  matrix33_equal_i.matrix33_inputs["in2"] = {13.0f, 0.0f, 0.0f,
                                             0.0f, 14.0f, 0.0f,
                                             0.0f, 0.0f, 15.0f};
  matrix33_equal_i.outputs["out"] = materialx::Type::Matrix33;
  source.nodes.push_back(matrix33_equal_i);

  materialx::Node matrix33_equal_b;
  matrix33_equal_b.name = "Matrix33EqualB";
  matrix33_equal_b.nodedef = "ND_ifequal_matrix33B";
  matrix33_equal_b.int_inputs = {{"value1", 1}, {"value2", 1}};
  matrix33_equal_b.matrix33_inputs["in1"] = {16.0f, 0.0f, 0.0f,
                                             0.0f, 17.0f, 0.0f,
                                             0.0f, 0.0f, 18.0f};
  matrix33_equal_b.matrix33_inputs["in2"] = {19.0f, 0.0f, 0.0f,
                                             0.0f, 20.0f, 0.0f,
                                             0.0f, 0.0f, 21.0f};
  matrix33_equal_b.outputs["out"] = materialx::Type::Matrix33;
  source.nodes.push_back(matrix33_equal_b);

  materialx::Node matrix44_greater_i;
  matrix44_greater_i.name = "Matrix44GreaterI";
  matrix44_greater_i.nodedef = "ND_ifgreater_matrix44I";
  matrix44_greater_i.int_inputs = {{"value1", 9}, {"value2", 2}};
  matrix44_greater_i.matrix44_inputs["in1"] = {2.0f, 0.0f, 0.0f, 0.0f,
                                               0.0f, 3.0f, 0.0f, 0.0f,
                                               0.0f, 0.0f, 4.0f, 0.0f,
                                               5.0f, 6.0f, 7.0f, 1.0f};
  matrix44_greater_i.matrix44_inputs["in2"] = {8.0f, 0.0f, 0.0f, 0.0f,
                                               0.0f, 9.0f, 0.0f, 0.0f,
                                               0.0f, 0.0f, 10.0f, 0.0f,
                                               11.0f, 12.0f, 13.0f, 1.0f};
  matrix44_greater_i.outputs["out"] = materialx::Type::Matrix44;
  source.nodes.push_back(matrix44_greater_i);

  materialx::Node matrix44_gte_i;
  matrix44_gte_i.name = "Matrix44GreaterEqI";
  matrix44_gte_i.nodedef = "ND_ifgreatereq_matrix44I";
  matrix44_gte_i.int_inputs = {{"value1", 1}, {"value2", 1}};
  matrix44_gte_i.matrix44_inputs["in1"] = {14.0f, 0.0f, 0.0f, 0.0f,
                                           0.0f, 15.0f, 0.0f, 0.0f,
                                           0.0f, 0.0f, 16.0f, 0.0f,
                                           17.0f, 18.0f, 19.0f, 1.0f};
  matrix44_gte_i.matrix44_inputs["in2"] = {20.0f, 0.0f, 0.0f, 0.0f,
                                           0.0f, 21.0f, 0.0f, 0.0f,
                                           0.0f, 0.0f, 22.0f, 0.0f,
                                           23.0f, 24.0f, 25.0f, 1.0f};
  matrix44_gte_i.outputs["out"] = materialx::Type::Matrix44;
  source.nodes.push_back(matrix44_gte_i);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33GreaterEqI"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33EqualI"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33EqualB"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44GreaterI"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44GreaterEqI"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33GreaterEqI"])
                      ->get_ob_tfm()
                      .y.y,
                  2.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33EqualI"])->get_ob_tfm().z.z,
                  15.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33EqualB"])->get_ob_tfm().x.x,
                  16.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44GreaterI"])
                      ->get_ob_tfm()
                      .x.w,
                  5.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44GreaterEqI"])
                      ->get_ob_tfm()
                      .z.z,
                  16.0f);
}

TEST(materialx_graph, integer_predicate_conditional_connected_operands_compare_at_runtime)
{
  struct Case {
    const char *nodedef;
    int value1;
    int value2;
    bool link1;
    bool link2;
    float expected;
  };
  const Case cases[] = {
      /* The attested word descriptor: INT_MAX equality with both operands connected. */
      {"ND_ifequal_floatI", 2147483647, 2147483647, true, true, 1.0f},
      {"ND_ifequal_floatI", 7, 8, true, false, 0.0f},
      {"ND_ifequal_floatI", -3, -3, false, true, 1.0f},
      {"ND_ifgreater_floatI", 9, 8, true, true, 1.0f},
      {"ND_ifgreater_floatI", 8, 8, true, false, 0.0f},
      {"ND_ifgreatereq_floatI", 8, 8, false, true, 1.0f},
      {"ND_ifgreatereq_floatI", -5, 4, true, true, 0.0f},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(testing::Message() << test.nodedef << " " << test.value1 << " vs " << test.value2);
    materialx::Node k1{"K1", "ND_constant_integer"};
    k1.int_inputs["value"] = test.value1;
    k1.outputs["out"] = materialx::Type::Integer;
    materialx::Node k2{"K2", "ND_constant_integer"};
    k2.int_inputs["value"] = test.value2;
    k2.outputs["out"] = materialx::Type::Integer;
    materialx::Node conditional{"Cond", test.nodedef};
    if (test.link1) {
      conditional.links["value1"] = {"K1", "out", materialx::Type::Integer};
    }
    else {
      conditional.int_inputs["value1"] = test.value1;
    }
    if (test.link2) {
      conditional.links["value2"] = {"K2", "out", materialx::Type::Integer};
    }
    else {
      conditional.int_inputs["value2"] = test.value2;
    }
    conditional.inputs["in1"] = 1.0f;
    conditional.inputs["in2"] = 0.0f;
    conditional.outputs["out"] = materialx::Type::Float;
    const materialx::Graph source{{k1, k2, conditional}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    ShaderNode *result = materialx_divide_named_node(graph, "Cond");
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(materialx_round_test_scalar(result->output("Value")), test.expected);
  }

  /* An Integer-output predicate selects its literal arms at runtime (measured). */
  {
    materialx::Node k1{"K1", "ND_constant_integer"};
    k1.int_inputs["value"] = 3;
    k1.outputs["out"] = materialx::Type::Integer;
    materialx::Node conditional{"Cond", "ND_ifequal_integerI"};
    conditional.links["value1"] = {"K1", "out", materialx::Type::Integer};
    conditional.int_inputs["value2"] = 3;
    conditional.int_inputs["in1"] = 5;
    conditional.int_inputs["in2"] = -2;
    conditional.outputs["out"] = materialx::Type::Integer;
    const materialx::Graph source{{k1, conditional}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    ShaderNode *result = materialx_divide_named_node(graph, "Cond.float");
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(materialx_round_test_scalar(result->output("Value")), 5.0f);
  }

  /* Boolean-output predicates also compare connected operands at
   * runtime (booleanI_with_linked_integer_operand_outputs_runtime_condition). */
  for (const char *nodedef : {"ND_ifequal_booleanI"}) {
    SCOPED_TRACE(nodedef);
    materialx::Node k1{"K1", "ND_constant_integer"};
    k1.int_inputs["value"] = 3;
    k1.outputs["out"] = materialx::Type::Integer;
    materialx::Node conditional{"Cond", nodedef};
    conditional.links["value1"] = {"K1", "out", materialx::Type::Integer};
    conditional.int_inputs["value2"] = 3;
    const bool integer = string(nodedef) == "ND_ifequal_integerI";
    if (integer) {
      conditional.int_inputs["in1"] = 1;
      conditional.int_inputs["in2"] = 0;
    }
    conditional.outputs["out"] = integer ? materialx::Type::Integer : materialx::Type::Boolean;
    EXPECT_TRUE(materialx::validate({{k1, conditional}}));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{k1, conditional}}, &graph, &error)) << error;
    ShaderNode *result = materialx_divide_named_node(graph, "Cond.float");
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(materialx_round_test_scalar(result->output("Value")), 1.0f);
  }

  /* A link and a literal for the same predicate operand is ambiguous. */
  materialx::Node k1{"K1", "ND_constant_integer"};
  k1.int_inputs["value"] = 3;
  k1.outputs["out"] = materialx::Type::Integer;
  materialx::Node both{"Cond", "ND_ifequal_floatI"};
  both.links["value1"] = {"K1", "out", materialx::Type::Integer};
  both.int_inputs["value1"] = 3;
  both.int_inputs["value2"] = 3;
  both.inputs["in1"] = 1.0f;
  both.inputs["in2"] = 0.0f;
  both.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{k1, both}}));
}


/* Beside a private Int32 word operand (dot-integer replay, measured),
 * an ND_dot_integer with a literal input folds to exact words, and a runtime
 * Integer producer (public geomprop Float route) is wired through
 * ".condition.a" and split in the shader instead of being refused. */
TEST(materialx_graph, integer_predicate_private_words_beside_dot_and_runtime_operands)
{
  const auto words_conditional = [](const char *value1_source) {
    materialx::Node conditional{"Cond", "ND_ifequal_floatI"};
    conditional.links["value1"] = {value1_source, "out", materialx::Type::Integer};
    conditional.string_inputs = {{"mx_private_words_value2", "__mx_private_i32_words_0123"},
                                 {"mx_public_geomprop_value2", "bound"},
                                 {"mx_public_graph_sha256", string(64, 'c')},
                                 {"mx_projection_descriptor_sha256", string(64, 'd')}};
    conditional.inputs["in1"] = 1.0f;
    conditional.inputs["in2"] = 0.0f;
    conditional.outputs["out"] = materialx::Type::Float;
    return conditional;
  };
  std::function<float(ShaderOutput *, float, float)> eval =
      [&](ShaderOutput *output, const float high, const float low) -> float {
    ShaderNode *node = output->parent;
    if (auto *value = dynamic_cast<ValueNode *>(node)) {
      return value->get_value();
    }
    if (dynamic_cast<SeparateXYZNode *>(node)) {
      return output->name() == "X" ? high : output->name() == "Y" ? low : 0.0f;
    }
    if (dynamic_cast<ConvertNode *>(node)) {
      return eval(node->inputs[0]->link, high, low);
    }
    auto *math = dynamic_cast<MathNode *>(node);
    if (math == nullptr) {
      ADD_FAILURE() << node->name.string();
      return NAN;
    }
    const float a = math->input("Value1")->link ? eval(math->input("Value1")->link, high, low) :
                                                  math->get_value1();
    const float b = math->input("Value2")->link ? eval(math->input("Value2")->link, high, low) :
                                                  math->get_value2();
    switch (math->get_math_type()) {
      case NODE_MATH_GREATER_THAN:
        return a > b ? 1.0f : 0.0f;
      case NODE_MATH_LESS_THAN:
        return a < b ? 1.0f : 0.0f;
      case NODE_MATH_MAXIMUM:
        return std::max(a, b);
      case NODE_MATH_SUBTRACT:
        return a - b;
      case NODE_MATH_MULTIPLY:
        return a * b;
      default:
        ADD_FAILURE() << "unexpected math type in " << node->name.string();
        return NAN;
    }
  };

  /* Literal dot: -17 = words (-1, 65519). */
  materialx::Node dot{"Dot", "ND_dot_integer"};
  dot.int_inputs["in"] = -17;
  dot.outputs["out"] = materialx::Type::Integer;
  const materialx::Graph literal_source{{dot, words_conditional("Dot")}};
  ASSERT_TRUE(materialx::validate(literal_source));
  ShaderGraph literal_graph;
  string error;
  ASSERT_TRUE(materialx::lower(literal_source, &literal_graph, &error)) << error;
  ShaderNode *condition = nullptr;
  for (ShaderNode *node : literal_graph.nodes) {
    condition = node->name == "Cond.condition" ? node : condition;
    EXPECT_NE(node->name, "Cond.condition.a");
  }
  ASSERT_NE(condition, nullptr);
  EXPECT_EQ(eval(condition->output("Value"), -1.0f, 65519.0f), 1.0f);
  EXPECT_EQ(eval(condition->output("Value"), -1.0f, 65520.0f), 0.0f);
  EXPECT_EQ(eval(condition->output("Value"), 0.0f, 65519.0f), 0.0f);

  /* Runtime producer: public geomprop via its Float route. */
  materialx::Node geomprop{"Geom", "ND_geompropvalue_integer"};
  geomprop.string_inputs["geomprop"] = "artist_integer_source";
  geomprop.outputs["out"] = materialx::Type::Integer;
  const materialx::Graph runtime_source{{geomprop, words_conditional("Geom")}};
  ASSERT_TRUE(materialx::validate(runtime_source));
  ShaderGraph runtime_graph;
  ASSERT_TRUE(materialx::lower(runtime_source, &runtime_graph, &error)) << error;
  ShaderNode *pass = nullptr;
  for (ShaderNode *node : runtime_graph.nodes) {
    pass = node->name == "Cond.condition.a" ? node : pass;
  }
  ASSERT_NE(pass, nullptr);
  EXPECT_NE(pass->input("Value1")->link, nullptr);
}

CCL_NAMESPACE_END
