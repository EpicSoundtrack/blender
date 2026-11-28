/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "materialx/graph.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Shared graph-test scaffolding copied file-locally from
 * materialx_graph_test.cpp (the original stays there for the remaining
 * named-node consumers). */
namespace {

ShaderNode *materialx_divide_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}

}  // namespace

TEST(materialx_graph, lowers_literal_vector_to_color4_with_rgb_defaults)
{
  materialx::Node vector2;
  vector2.name = "Vector2ToColor4";
  vector2.nodedef = "ND_convert_vector2_color4";
  vector2.vector2_inputs["in"] = make_float2(10.125f, 11.125f);
  vector2.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector3;
  vector3.name = "Vector3ToColor4";
  vector3.nodedef = "ND_convert_vector3_color4";
  vector3.vector3_inputs["in"] = make_float3(20.125f, 21.125f, 22.125f);
  vector3.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{vector2, vector3}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *color2 = dynamic_cast<CombineColorNode *>(nodes["Vector2ToColor4"]);
  auto *color3 = dynamic_cast<CombineColorNode *>(nodes["Vector3ToColor4"]);
  ASSERT_NE(color2, nullptr);
  ASSERT_NE(color3, nullptr);
  EXPECT_FLOAT_EQ(color2->get_r(), 10.125f);
  EXPECT_FLOAT_EQ(color2->get_g(), 11.125f);
  EXPECT_FLOAT_EQ(color2->get_b(), 0.0f);
  EXPECT_FLOAT_EQ(color3->get_r(), 20.125f);
  EXPECT_FLOAT_EQ(color3->get_g(), 21.125f);
  EXPECT_FLOAT_EQ(color3->get_b(), 22.125f);
}

TEST(materialx_graph, lowers_literal_separate4_color4_with_seeded_alpha_sidecar)
{
  materialx::Node separate;
  separate.name = "SeparateColor4";
  separate.nodedef = "ND_separate4_color4";
  separate.float4_inputs["in"] = make_float4(0.125f, 0.25f, 0.5f, 0.75f);
  separate.outputs["outr"] = materialx::Type::Float;
  separate.outputs["outg"] = materialx::Type::Float;
  separate.outputs["outb"] = materialx::Type::Float;
  separate.outputs["outa"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{separate}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *rgb = dynamic_cast<SeparateColorNode *>(nodes["SeparateColor4"]);
  auto *alpha = dynamic_cast<ValueNode *>(nodes["SeparateColor4.Alpha"]);
  ASSERT_NE(rgb, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_EQ(rgb->get_color(), make_float3(0.125f, 0.25f, 0.5f));
  EXPECT_FLOAT_EQ(alpha->get_value(), 0.75f);
}

TEST(materialx_graph, lowers_color3_to_color4_with_literal_alpha_sidecar)
{
  materialx::Node source_color;
  source_color.name = "SourceColor";
  source_color.nodedef = "ND_constant_color3";
  source_color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  source_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node convert;
  convert.name = "Color4";
  convert.nodedef = "ND_convert_color3_color4";
  convert.links["in"] = {"SourceColor", "out", materialx::Type::Color3};
  convert.outputs["out"] = materialx::Type::Color4;

  materialx::Node alpha;
  alpha.name = "Alpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.int_inputs["index"] = 3;
  alpha.links["in"] = {"Color4", "out", materialx::Type::Color4};
  alpha.outputs["out"] = materialx::Type::Float;

  EXPECT_TRUE(materialx::validate({{source_color, convert, alpha}}));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source_color, convert, alpha}}, &graph));

  ColorNode *native_color = nullptr;
  ValueNode *native_alpha = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_color = node->name == "SourceColor" ? dynamic_cast<ColorNode *>(node) : native_color;
    native_alpha = node->name == "Color4.Alpha" ? dynamic_cast<ValueNode *>(node) : native_alpha;
  }
  ASSERT_NE(native_color, nullptr);
  ASSERT_NE(native_alpha, nullptr);
  EXPECT_FLOAT_EQ(native_alpha->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_color4_scalar_converts_and_combine_adapters)
{
  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 0.25f;
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node boolean;
  boolean.name = "Boolean";
  boolean.nodedef = "ND_constant_boolean";
  boolean.int_inputs["value"] = 1;
  boolean.outputs["out"] = materialx::Type::Boolean;

  materialx::Node integer;
  integer.name = "Integer";
  integer.nodedef = "ND_constant_integer";
  integer.int_inputs["value"] = 7;
  integer.outputs["out"] = materialx::Type::Integer;

  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node convert_float;
  convert_float.name = "FloatColor4";
  convert_float.nodedef = "ND_convert_float_color4";
  convert_float.links["in"] = {"Scalar", "out", materialx::Type::Float};
  convert_float.outputs["out"] = materialx::Type::Color4;

  materialx::Node convert_boolean;
  convert_boolean.name = "BooleanColor4";
  convert_boolean.nodedef = "ND_convert_boolean_color4";
  convert_boolean.links["in"] = {"Boolean", "out", materialx::Type::Boolean};
  convert_boolean.outputs["out"] = materialx::Type::Color4;

  materialx::Node convert_integer;
  convert_integer.name = "IntegerColor4";
  convert_integer.nodedef = "ND_convert_integer_color4";
  convert_integer.links["in"] = {"Integer", "out", materialx::Type::Integer};
  convert_integer.outputs["out"] = materialx::Type::Color4;

  materialx::Node literal_float;
  literal_float.name = "LiteralFloatColor4";
  literal_float.nodedef = "ND_convert_float_color4";
  literal_float.inputs["in"] = 0.625f;
  literal_float.outputs["out"] = materialx::Type::Color4;

  materialx::Node literal_boolean;
  literal_boolean.name = "LiteralBooleanColor4";
  literal_boolean.nodedef = "ND_convert_boolean_color4";
  literal_boolean.int_inputs["in"] = 1;
  literal_boolean.outputs["out"] = materialx::Type::Color4;

  materialx::Node literal_integer;
  literal_integer.name = "LiteralIntegerColor4";
  literal_integer.nodedef = "ND_convert_integer_color4";
  literal_integer.int_inputs["in"] = 7;
  literal_integer.outputs["out"] = materialx::Type::Color4;

  materialx::Node combine2;
  combine2.name = "Combine2";
  combine2.nodedef = "ND_combine2_color4CF";
  combine2.links["in1"] = {"Color", "out", materialx::Type::Color3};
  combine2.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  combine2.outputs["out"] = materialx::Type::Color4;

  materialx::Node combine4;
  combine4.name = "Combine4";
  combine4.nodedef = "ND_combine4_color4";
  combine4.inputs["in1"] = 0.4f;
  combine4.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  combine4.inputs["in3"] = 0.6f;
  combine4.inputs["in4"] = 0.8f;
  combine4.outputs["out"] = materialx::Type::Color4;

  materialx::Node alpha;
  alpha.name = "Alpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.int_inputs["index"] = 3;
  alpha.links["in"] = {"Combine4", "out", materialx::Type::Color4};
  alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node scalar_alpha;
  scalar_alpha.name = "FloatColor4Alpha";
  scalar_alpha.nodedef = "ND_extract_color4";
  scalar_alpha.int_inputs["index"] = 3;
  scalar_alpha.links["in"] = {"FloatColor4", "out", materialx::Type::Color4};
  scalar_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node scalar_alpha_consumer;
  scalar_alpha_consumer.name = "FloatColor4AlphaConsumer";
  scalar_alpha_consumer.nodedef = "ND_add_float";
  scalar_alpha_consumer.links["in1"] = {"FloatColor4Alpha", "out", materialx::Type::Float};
  scalar_alpha_consumer.inputs["in2"] = 0.0f;
  scalar_alpha_consumer.outputs["out"] = materialx::Type::Float;

  materialx::Node boolean_alpha = scalar_alpha;
  boolean_alpha.name = "BooleanColor4Alpha";
  boolean_alpha.links["in"] = {"BooleanColor4", "out", materialx::Type::Color4};

  materialx::Node boolean_alpha_consumer = scalar_alpha_consumer;
  boolean_alpha_consumer.name = "BooleanColor4AlphaConsumer";
  boolean_alpha_consumer.links["in1"] = {"BooleanColor4Alpha", "out", materialx::Type::Float};

  materialx::Node integer_alpha = scalar_alpha;
  integer_alpha.name = "IntegerColor4Alpha";
  integer_alpha.links["in"] = {"IntegerColor4", "out", materialx::Type::Color4};

  materialx::Node integer_alpha_consumer = scalar_alpha_consumer;
  integer_alpha_consumer.name = "IntegerColor4AlphaConsumer";
  integer_alpha_consumer.links["in1"] = {"IntegerColor4Alpha", "out", materialx::Type::Float};

  materialx::Node literal_alpha;
  literal_alpha.name = "LiteralFloatColor4Alpha";
  literal_alpha.nodedef = "ND_extract_color4";
  literal_alpha.int_inputs["index"] = 3;
  literal_alpha.links["in"] = {"LiteralFloatColor4", "out", materialx::Type::Color4};
  literal_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node literal_alpha_consumer;
  literal_alpha_consumer.name = "LiteralFloatColor4AlphaConsumer";
  literal_alpha_consumer.nodedef = "ND_add_float";
  literal_alpha_consumer.links["in1"] = {"LiteralFloatColor4Alpha", "out", materialx::Type::Float};
  literal_alpha_consumer.inputs["in2"] = 0.0f;
  literal_alpha_consumer.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {scalar,
                  boolean,
                  integer,
                  color,
                  convert_float,
                  convert_boolean,
                  convert_integer,
                  literal_float,
                  literal_boolean,
                  literal_integer,
                  combine2,
                  combine4,
                  alpha,
                  scalar_alpha,
                  scalar_alpha_consumer,
                  boolean_alpha,
                  boolean_alpha_consumer,
                  integer_alpha,
                  integer_alpha_consumer,
                  literal_alpha,
                  literal_alpha_consumer};
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["FloatColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["BooleanColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["IntegerColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["LiteralBooleanColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["LiteralIntegerColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(nodes["Combine2.input"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["Combine2"]), nullptr);
  CombineColorNode *native_combine4 = dynamic_cast<CombineColorNode *>(nodes["Combine4"]);
  ASSERT_NE(native_combine4, nullptr);
  EXPECT_FLOAT_EQ(native_combine4->get_r(), 0.4f);
  EXPECT_FLOAT_EQ(native_combine4->get_b(), 0.6f);
  ValueNode *native_alpha = dynamic_cast<ValueNode *>(nodes["Combine4.Alpha"]);
  ASSERT_NE(native_alpha, nullptr);
  EXPECT_FLOAT_EQ(native_alpha->get_value(), 0.8f);
  EXPECT_EQ(nodes["FloatColor4"]->input("Red")->link, nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4"]->input("Red")->link, nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4"]->input("Red")->link, nodes["Integer.float"]->output("Value"));
  EXPECT_EQ(nodes["FloatColor4"]->input("Green")->link, nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["FloatColor4"]->input("Blue")->link, nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4"]->input("Green")->link, nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4"]->input("Blue")->link, nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4"]->input("Green")->link, nodes["Integer.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4"]->input("Blue")->link, nodes["Integer.float"]->output("Value"));
  EXPECT_EQ(nodes["FloatColor4AlphaConsumer"]->input("Value1")->link,
            nodes["Scalar"]->output("Value"));
  EXPECT_EQ(nodes["BooleanColor4AlphaConsumer"]->input("Value1")->link,
            nodes["Boolean.float"]->output("Value"));
  EXPECT_EQ(nodes["IntegerColor4AlphaConsumer"]->input("Value1")->link,
            nodes["Integer.float"]->output("Value"));
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"])->get_r(), 0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"])->get_g(), 0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralFloatColor4"])->get_b(), 0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["LiteralFloatColor4.Alpha"])->get_value(),
                  0.625f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralBooleanColor4"])->get_r(), 1.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineColorNode *>(nodes["LiteralIntegerColor4"])->get_r(), 7.0f);
  EXPECT_EQ(nodes["LiteralFloatColor4AlphaConsumer"]->input("Value1")->link,
            nodes["LiteralFloatColor4.Alpha"]->output("Value"));
  EXPECT_EQ(nodes["Combine4"]->input("Green")->link, nodes["Scalar"]->output("Value"));
}

TEST(materialx_graph, lowers_color4_separate_four_channels)
{
  /* stdlib_defs.mtlx declares ND_separate4_color4 as outr/outg/outb/outa
   * float outputs from a color4 input; stdlib_ng.mtlx defines these through
   * indexed extracts, so outa must use the existing Color4 alpha sidecar. */
  materialx::Node color;
  color.name = "SourceColor4";
  color.nodedef = "ND_constant_color4";
  color.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node separate;
  separate.name = "Separate4";
  separate.nodedef = "ND_separate4_color4";
  separate.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  separate.outputs = {{"outr", materialx::Type::Float},
                      {"outg", materialx::Type::Float},
                      {"outb", materialx::Type::Float},
                      {"outa", materialx::Type::Float}};

  materialx::Node add;
  add.name = "AddA";
  add.nodedef = "ND_add_float";
  add.links["in1"] = {"Separate4", "outa", materialx::Type::Float};
  add.inputs["in2"] = 0.0f;
  add.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {color, separate, add};
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Separate4"]), nullptr);
  EXPECT_EQ(lowered["Separate4"]->input("Color")->link, lowered["SourceColor4"]->output("Color"));
  EXPECT_EQ(lowered["AddA"]->input("Value1")->link,
            lowered["SourceColor4.Alpha"]->output("Value"));
}

TEST(materialx_graph, lowers_color4_vector4_role_converts_preserving_four_components)
{
  /* Real stdlib mappings: stdlib_defs.mtlx declares ND_convert_color4_vector2,
   * ND_convert_color4_vector3, ND_convert_color4_vector4, ND_convert_vector4_color4,
   * ND_convert_vector2_color4, and ND_convert_vector3_color4; stdlib_ng.mtlx
   * implements them with separate/combineN, preserving shared channels and
   * filling missing Color4 channels as B=0/A=1. */
  materialx::Node color;
  color.name = "SourceColor4";
  color.nodedef = "ND_constant_color4";
  color.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector2;
  vector2.name = "SourceVector2";
  vector2.nodedef = "ND_constant_vector2";
  vector2.vector2_inputs["value"] = make_float2(0.5f, 0.6f);
  vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3;
  vector3.name = "SourceVector3";
  vector3.nodedef = "ND_constant_vector3";
  vector3.vector3_inputs["value"] = make_float3(0.7f, 0.8f, 0.9f);
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node to_vector2;
  to_vector2.name = "Color4ToVector2";
  to_vector2.nodedef = "ND_convert_color4_vector2";
  to_vector2.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  to_vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node to_vector3;
  to_vector3.name = "Color4ToVector3";
  to_vector3.nodedef = "ND_convert_color4_vector3";
  to_vector3.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  to_vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node to_vector4;
  to_vector4.name = "Color4ToVector4";
  to_vector4.nodedef = "ND_convert_color4_vector4";
  to_vector4.links["in"] = {"SourceColor4", "out", materialx::Type::Color4};
  to_vector4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector2_to_color4;
  vector2_to_color4.name = "Vector2ToColor4";
  vector2_to_color4.nodedef = "ND_convert_vector2_color4";
  vector2_to_color4.links["in"] = {"SourceVector2", "out", materialx::Type::Vector2};
  vector2_to_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector3_to_color4;
  vector3_to_color4.name = "Vector3ToColor4";
  vector3_to_color4.nodedef = "ND_convert_vector3_color4";
  vector3_to_color4.links["in"] = {"SourceVector3", "out", materialx::Type::Vector3};
  vector3_to_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node back_to_color4;
  back_to_color4.name = "Vector4ToColor4";
  back_to_color4.nodedef = "ND_convert_vector4_color4";
  back_to_color4.links["in"] = {"Color4ToVector4", "out", materialx::Type::Vector4};
  back_to_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract_alpha;
  extract_alpha.name = "ExtractAlpha";
  extract_alpha.nodedef = "ND_extract_color4";
  extract_alpha.int_inputs["index"] = 3;
  extract_alpha.links["in"] = {"Vector4ToColor4", "out", materialx::Type::Color4};
  extract_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node extract_vector2_alpha;
  extract_vector2_alpha.name = "ExtractVector2Alpha";
  extract_vector2_alpha.nodedef = "ND_extract_color4";
  extract_vector2_alpha.int_inputs["index"] = 3;
  extract_vector2_alpha.links["in"] = {"Vector2ToColor4", "out", materialx::Type::Color4};
  extract_vector2_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node use_alpha;
  use_alpha.name = "UseAlpha";
  use_alpha.nodedef = "ND_add_float";
  use_alpha.links["in1"] = {"ExtractAlpha", "out", materialx::Type::Float};
  use_alpha.links["in2"] = {"ExtractVector2Alpha", "out", materialx::Type::Float};
  use_alpha.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color,
                                 vector2,
                                 vector3,
                                 to_vector2,
                                 to_vector3,
                                 to_vector4,
                                 vector2_to_color4,
                                 vector3_to_color4,
                                 back_to_color4,
                                 extract_alpha,
                                 extract_vector2_alpha,
                                 use_alpha}},
                                &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Color4ToVector2.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Color4ToVector3.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["Color4ToVector4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector4ToColor4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2ToColor4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector3ToColor4.separate"]), nullptr);
  EXPECT_EQ(lowered["Color4ToVector2"]->input("X")->link,
            lowered["Color4ToVector2.separate"]->output("Red"));
  EXPECT_EQ(lowered["Color4ToVector3"]->input("Z")->link,
            lowered["Color4ToVector3.separate"]->output("Blue"));
  EXPECT_EQ(lowered["Color4ToVector4.W"]->input("Value1")->link,
            lowered["SourceColor4.Alpha"]->output("Value"));
  EXPECT_EQ(lowered["Vector4ToColor4.Alpha"]->input("Value1")->link,
            lowered["Color4ToVector4.W"]->output("Value"));
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Vector2ToColor4.Alpha"])->get_value1(), 1.0f);
  EXPECT_EQ(lowered["Vector2ToColor4"]->input("Red")->link,
            lowered["Vector2ToColor4.separate"]->output("X"));
  EXPECT_EQ(lowered["Vector2ToColor4"]->input("Green")->link,
            lowered["Vector2ToColor4.separate"]->output("Y"));
  EXPECT_EQ(lowered["Vector3ToColor4"]->input("Blue")->link,
            lowered["Vector3ToColor4.separate"]->output("Z"));
  EXPECT_EQ(lowered["UseAlpha"]->input("Value1")->link,
            lowered["Vector4ToColor4.Alpha"]->output("Value"));
  EXPECT_EQ(lowered["UseAlpha"]->input("Value2")->link,
            lowered["Vector2ToColor4.Alpha"]->output("Value"));
}

TEST(materialx_graph, lowers_literal_vector_to_color4_role_converts)
{
  materialx::Node vector2;
  vector2.name = "Vector2ToColor4";
  vector2.nodedef = "ND_convert_vector2_color4";
  vector2.vector2_inputs["in"] = make_float2(0.25f, 0.5f);
  vector2.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector3;
  vector3.name = "Vector3ToColor4";
  vector3.nodedef = "ND_convert_vector3_color4";
  vector3.vector3_inputs["in"] = make_float3(0.75f, 0.875f, 0.9375f);
  vector3.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{vector2, vector3}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }

  auto *vector2_separate = dynamic_cast<SeparateXYZNode *>(lowered["Vector2ToColor4.separate"]);
  auto *vector3_separate = dynamic_cast<SeparateXYZNode *>(lowered["Vector3ToColor4.separate"]);
  auto *vector2_color = dynamic_cast<CombineColorNode *>(lowered["Vector2ToColor4"]);
  auto *vector3_color = dynamic_cast<CombineColorNode *>(lowered["Vector3ToColor4"]);
  auto *vector2_alpha = dynamic_cast<MathNode *>(lowered["Vector2ToColor4.Alpha"]);
  auto *vector3_alpha = dynamic_cast<MathNode *>(lowered["Vector3ToColor4.Alpha"]);
  ASSERT_NE(vector2_separate, nullptr);
  ASSERT_NE(vector3_separate, nullptr);
  ASSERT_NE(vector2_color, nullptr);
  ASSERT_NE(vector3_color, nullptr);
  ASSERT_NE(vector2_alpha, nullptr);
  ASSERT_NE(vector3_alpha, nullptr);

  EXPECT_EQ(vector2_separate->get_vector(), make_float3(0.25f, 0.5f, 0.0f));
  EXPECT_EQ(vector3_separate->get_vector(), make_float3(0.75f, 0.875f, 0.9375f));
  EXPECT_EQ(vector2_separate->input("Vector")->link, nullptr);
  EXPECT_EQ(vector3_separate->input("Vector")->link, nullptr);
  EXPECT_EQ(vector2_color->input("Red")->link, vector2_separate->output("X"));
  EXPECT_EQ(vector2_color->input("Green")->link, vector2_separate->output("Y"));
  EXPECT_EQ(vector3_color->input("Blue")->link, vector3_separate->output("Z"));
  EXPECT_FLOAT_EQ(vector2_alpha->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(vector3_alpha->get_value1(), 1.0f);
}

TEST(materialx_graph, combine4_color4_linked_alpha_preserves_exact_producer_without_value_input)
{
  /* Regression for the retained four Float constants -> Combine4 Color4 ->
   * Extract index3 import crash. ValueNode has no input socket: the Color4
   * alpha accessor must route a linked in4 straight to its scalar producer. */
  for (const bool linked_alpha : {true, false}) {
    materialx::Graph source;
    for (int i = 0; i != 4; ++i) {
      materialx::Node scalar;
      scalar.name = "Scalar" + std::to_string(i);
      scalar.nodedef = "ND_constant_float";
      scalar.inputs["value"] = (i == 0 ? -1.25f : i == 1 ? 0.2f : i == 2 ? 2.3f : 3.1f);
      scalar.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(scalar);
    }
    materialx::Node combine;
    combine.name = "Combine"; combine.nodedef = "ND_combine4_color4";
    for (int i = 0; i != 3; ++i) {
      combine.links["in" + std::to_string(i + 1)] = {"Scalar" + std::to_string(i), "out", materialx::Type::Float};
    }
    if (linked_alpha) combine.links["in4"] = {"Scalar3", "out", materialx::Type::Float};
    else combine.inputs["in4"] = 3.1f;
    combine.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(combine);
    materialx::Node extract;
    extract.name = "Extract"; extract.nodedef = "ND_extract_color4";
    extract.links["in"] = {"Combine", "out", materialx::Type::Color4};
    extract.int_inputs["index"] = 3;
    extract.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(extract);
    materialx::Node consumer;
    consumer.name = "Consumer"; consumer.nodedef = "ND_add_float";
    consumer.links["in1"] = {"Extract", "out", materialx::Type::Float};
    consumer.inputs["in2"] = 0.0f; consumer.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(consumer);
    string error;
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    ShaderNode *native_combine = materialx_divide_named_node(graph, "Combine");
    ShaderNode *native_consumer = materialx_divide_named_node(graph, "Consumer");
    ShaderNode *native_alpha = materialx_divide_named_node(graph, "Combine.Alpha");
    ASSERT_NE(native_combine, nullptr); ASSERT_NE(native_consumer, nullptr);
    ASSERT_NE(dynamic_cast<ValueNode *>(native_alpha), nullptr);
    EXPECT_EQ(native_alpha->input("Value1"), nullptr);
    for (const auto &[socket, scalar] : {std::pair{"Red", "Scalar0"}, std::pair{"Green", "Scalar1"}, std::pair{"Blue", "Scalar2"}}) {
      EXPECT_EQ(native_combine->input(socket)->link, materialx_divide_named_node(graph, scalar)->output("Value"));
    }
    ShaderOutput *expected = linked_alpha ? materialx_divide_named_node(graph, "Scalar3")->output("Value") : native_alpha->output("Value");
    EXPECT_EQ(native_consumer->input("Value1")->link, expected);
    EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(materialx_divide_named_node(graph, "Scalar3"))->get_value(), 3.1f);
    if (!linked_alpha) EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(native_alpha)->get_value(), 3.1f);
  }
}

CCL_NAMESPACE_END
