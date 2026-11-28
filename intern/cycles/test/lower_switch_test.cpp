/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <array>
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

TEST(materialx_graph, lowers_literal_switch_nodes_to_selected_native_values)
{
  /* stdlib_ng.mtlx implements every ND_switch_* sibling as a nested
   * ifgreater ladder from in10 down to in1.  Literal selector/value folding is
   * therefore exact for these representative float/integer-selector and
   * scalar/vector/color/matrix result families. */
  materialx::Node float_switch;
  float_switch.name = "FloatSwitch";
  float_switch.nodedef = "ND_switch_float";
  float_switch.inputs = {{"which", 2.2f}, {"in3", 0.75f}};
  float_switch.outputs["out"] = materialx::Type::Float;

  materialx::Node color3_switch;
  color3_switch.name = "Color3Switch";
  color3_switch.nodedef = "ND_switch_color3";
  color3_switch.inputs["which"] = 1.0f;
  color3_switch.color3_inputs["in2"] = make_float3(0.1f, 0.2f, 0.3f);
  color3_switch.outputs["out"] = materialx::Type::Color3;

  materialx::Node color3_i_switch;
  color3_i_switch.name = "Color3ISwitch";
  color3_i_switch.nodedef = "ND_switch_color3I";
  color3_i_switch.int_inputs["which"] = 2;
  color3_i_switch.color3_inputs["in3"] = make_float3(0.4f, 0.5f, 0.6f);
  color3_i_switch.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4_switch;
  color4_switch.name = "Color4Switch";
  color4_switch.nodedef = "ND_switch_color4";
  color4_switch.inputs["which"] = 0.0f;
  color4_switch.float4_inputs["in1"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4_switch.outputs["out"] = materialx::Type::Color4;

  materialx::Node color4_i_switch;
  color4_i_switch.name = "Color4ISwitch";
  color4_i_switch.nodedef = "ND_switch_color4I";
  color4_i_switch.int_inputs["which"] = 4;
  color4_i_switch.float4_inputs["in5"] = make_float4(0.5f, 0.6f, 0.7f, 0.8f);
  color4_i_switch.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector2_switch;
  vector2_switch.name = "Vector2Switch";
  vector2_switch.nodedef = "ND_switch_vector2";
  vector2_switch.inputs["which"] = 1.0f;
  vector2_switch.vector2_inputs["in2"] = make_float2(5.0f, 6.0f);
  vector2_switch.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2_i_switch;
  vector2_i_switch.name = "Vector2ISwitch";
  vector2_i_switch.nodedef = "ND_switch_vector2I";
  vector2_i_switch.int_inputs["which"] = 2;
  vector2_i_switch.vector2_inputs["in3"] = make_float2(7.0f, 8.0f);
  vector2_i_switch.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3_switch;
  vector3_switch.name = "Vector3Switch";
  vector3_switch.nodedef = "ND_switch_vector3";
  vector3_switch.inputs["which"] = 3.0f;
  vector3_switch.vector3_inputs["in4"] = make_float3(9.0f, 10.0f, 11.0f);
  vector3_switch.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector3_i_switch;
  vector3_i_switch.name = "Vector3ISwitch";
  vector3_i_switch.nodedef = "ND_switch_vector3I";
  vector3_i_switch.int_inputs["which"] = 4;
  vector3_i_switch.vector3_inputs["in5"] = make_float3(12.0f, 13.0f, 14.0f);
  vector3_i_switch.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector4_switch;
  vector4_switch.name = "Vector4Switch";
  vector4_switch.nodedef = "ND_switch_vector4";
  vector4_switch.inputs["which"] = 2.0f;
  vector4_switch.vector4_inputs["in3"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  vector4_switch.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector4_i_switch;
  vector4_i_switch.name = "Vector4ISwitch";
  vector4_i_switch.nodedef = "ND_switch_vector4I";
  vector4_i_switch.int_inputs["which"] = 5;
  vector4_i_switch.vector4_inputs["in6"] = make_float4(5.0f, 6.0f, 7.0f, 8.0f);
  vector4_i_switch.outputs["out"] = materialx::Type::Vector4;

  materialx::Node matrix44_switch;
  matrix44_switch.name = "Matrix44Switch";
  matrix44_switch.nodedef = "ND_switch_matrix44";
  matrix44_switch.inputs["which"] = 9.0f;
  matrix44_switch.matrix44_inputs["in10"] = {2.0f, 0.0f, 0.0f, 0.0f,
                                             0.0f, 3.0f, 0.0f, 0.0f,
                                             0.0f, 0.0f, 6.0f, 0.0f,
                                             4.0f, 5.0f, 7.0f, 1.0f};
  matrix44_switch.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node matrix44_i_switch;
  matrix44_i_switch.name = "Matrix44ISwitch";
  matrix44_i_switch.nodedef = "ND_switch_matrix44I";
  matrix44_i_switch.int_inputs["which"] = 1;
  matrix44_i_switch.matrix44_inputs["in2"] = {8.0f, 0.0f, 0.0f, 0.0f,
                                             0.0f, 9.0f, 0.0f, 0.0f,
                                             0.0f, 0.0f, 10.0f, 0.0f,
                                             11.0f, 12.0f, 13.0f, 1.0f};
  matrix44_i_switch.outputs["out"] = materialx::Type::Matrix44;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{float_switch,
                                  color3_switch,
                                  color3_i_switch,
                                  color4_switch,
                                  color4_i_switch,
                                  vector2_switch,
                                  vector2_i_switch,
                                  vector3_switch,
                                  vector3_i_switch,
                                  vector4_switch,
                                  vector4_i_switch,
                                  matrix44_switch,
                                  matrix44_i_switch}},
                                 &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *float_value = dynamic_cast<ValueNode *>(nodes["FloatSwitch"]);
  auto *color3_value = dynamic_cast<ColorNode *>(nodes["Color3Switch"]);
  auto *color3_i_value = dynamic_cast<ColorNode *>(nodes["Color3ISwitch"]);
  auto *color4_value = dynamic_cast<CombineColorNode *>(nodes["Color4Switch"]);
  auto *color4_alpha = dynamic_cast<MathNode *>(nodes["Color4Switch.Alpha"]);
  auto *color4_i_value = dynamic_cast<CombineColorNode *>(nodes["Color4ISwitch"]);
  auto *color4_i_alpha = dynamic_cast<MathNode *>(nodes["Color4ISwitch.Alpha"]);
  auto *vector2_value = dynamic_cast<CombineXYZNode *>(nodes["Vector2Switch"]);
  auto *vector2_i_value = dynamic_cast<CombineXYZNode *>(nodes["Vector2ISwitch"]);
  auto *vector3_value = dynamic_cast<CombineXYZNode *>(nodes["Vector3Switch"]);
  auto *vector3_i_value = dynamic_cast<CombineXYZNode *>(nodes["Vector3ISwitch"]);
  auto *vector4_value = dynamic_cast<CombineXYZNode *>(nodes["Vector4Switch"]);
  auto *vector4_w = dynamic_cast<ValueNode *>(nodes["Vector4Switch.W"]);
  auto *vector4_i_value = dynamic_cast<CombineXYZNode *>(nodes["Vector4ISwitch"]);
  auto *vector4_i_w = dynamic_cast<ValueNode *>(nodes["Vector4ISwitch.W"]);
  auto *matrix44_value = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44Switch"]);
  auto *matrix44_i_value = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44ISwitch"]);
  ASSERT_NE(float_value, nullptr);
  ASSERT_NE(color3_value, nullptr);
  ASSERT_NE(color3_i_value, nullptr);
  ASSERT_NE(color4_value, nullptr);
  ASSERT_NE(color4_alpha, nullptr);
  ASSERT_NE(color4_i_value, nullptr);
  ASSERT_NE(color4_i_alpha, nullptr);
  ASSERT_NE(vector2_value, nullptr);
  ASSERT_NE(vector2_i_value, nullptr);
  ASSERT_NE(vector3_value, nullptr);
  ASSERT_NE(vector3_i_value, nullptr);
  ASSERT_NE(vector4_value, nullptr);
  ASSERT_NE(vector4_w, nullptr);
  ASSERT_NE(vector4_i_value, nullptr);
  ASSERT_NE(vector4_i_w, nullptr);
  ASSERT_NE(matrix44_value, nullptr);
  ASSERT_NE(matrix44_i_value, nullptr);
  EXPECT_FLOAT_EQ(float_value->get_value(), 0.75f);
  EXPECT_EQ(color3_value->get_value(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(color3_i_value->get_value(), make_float3(0.4f, 0.5f, 0.6f));
  EXPECT_FLOAT_EQ(color4_value->get_r(), 0.1f);
  EXPECT_FLOAT_EQ(color4_value->get_g(), 0.2f);
  EXPECT_FLOAT_EQ(color4_value->get_b(), 0.3f);
  EXPECT_FLOAT_EQ(color4_alpha->get_value1(), 0.4f);
  EXPECT_FLOAT_EQ(color4_i_value->get_r(), 0.5f);
  EXPECT_FLOAT_EQ(color4_i_value->get_g(), 0.6f);
  EXPECT_FLOAT_EQ(color4_i_value->get_b(), 0.7f);
  EXPECT_FLOAT_EQ(color4_i_alpha->get_value1(), 0.8f);
  EXPECT_FLOAT_EQ(vector2_value->get_x(), 5.0f);
  EXPECT_FLOAT_EQ(vector2_value->get_y(), 6.0f);
  EXPECT_FLOAT_EQ(vector2_value->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(vector2_i_value->get_x(), 7.0f);
  EXPECT_FLOAT_EQ(vector2_i_value->get_y(), 8.0f);
  EXPECT_FLOAT_EQ(vector2_i_value->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(vector3_value->get_x(), 9.0f);
  EXPECT_FLOAT_EQ(vector3_value->get_y(), 10.0f);
  EXPECT_FLOAT_EQ(vector3_value->get_z(), 11.0f);
  EXPECT_FLOAT_EQ(vector3_i_value->get_x(), 12.0f);
  EXPECT_FLOAT_EQ(vector3_i_value->get_y(), 13.0f);
  EXPECT_FLOAT_EQ(vector3_i_value->get_z(), 14.0f);
  EXPECT_FLOAT_EQ(vector4_value->get_x(), 1.0f);
  EXPECT_FLOAT_EQ(vector4_value->get_y(), 2.0f);
  EXPECT_FLOAT_EQ(vector4_value->get_z(), 3.0f);
  EXPECT_FLOAT_EQ(vector4_w->get_value(), 4.0f);
  EXPECT_FLOAT_EQ(vector4_i_value->get_x(), 5.0f);
  EXPECT_FLOAT_EQ(vector4_i_value->get_y(), 6.0f);
  EXPECT_FLOAT_EQ(vector4_i_value->get_z(), 7.0f);
  EXPECT_FLOAT_EQ(vector4_i_w->get_value(), 8.0f);
  const Transform tfm44 = matrix44_value->get_ob_tfm();
  EXPECT_FLOAT_EQ(tfm44.x.x, 2.0f);
  EXPECT_FLOAT_EQ(tfm44.y.y, 3.0f);
  EXPECT_FLOAT_EQ(tfm44.z.z, 6.0f);
  EXPECT_FLOAT_EQ(tfm44.x.w, 4.0f);
  EXPECT_FLOAT_EQ(tfm44.y.w, 5.0f);
  EXPECT_FLOAT_EQ(tfm44.z.w, 7.0f);
  const Transform tfm44_i = matrix44_i_value->get_ob_tfm();
  EXPECT_FLOAT_EQ(tfm44_i.x.x, 8.0f);
  EXPECT_FLOAT_EQ(tfm44_i.y.y, 9.0f);
  EXPECT_FLOAT_EQ(tfm44_i.z.z, 10.0f);
  EXPECT_FLOAT_EQ(tfm44_i.x.w, 11.0f);
  EXPECT_FLOAT_EQ(tfm44_i.y.w, 12.0f);
  EXPECT_FLOAT_EQ(tfm44_i.z.w, 13.0f);
}

TEST(materialx_graph, lowers_non_matrix_switch_default_arms_to_typed_zero_values)
{
  /* The switch NodeDefs in stdlib_defs.mtlx provide zero defaults for each
   * non-matrix typed arm.  A graph whose literal selector picks an omitted arm
   * should fold that default, not reject before lower() can run. */
  materialx::Graph source;
  for (const auto &[name, nodedef, selector_type, output_type] :
       {std::tuple{"FloatSwitch", "ND_switch_float", materialx::Type::Float, materialx::Type::Float},
        std::tuple{"FloatSwitchI", "ND_switch_floatI", materialx::Type::Integer, materialx::Type::Float},
        std::tuple{"Color3Switch", "ND_switch_color3", materialx::Type::Float, materialx::Type::Color3},
        std::tuple{"Color3SwitchI", "ND_switch_color3I", materialx::Type::Integer, materialx::Type::Color3},
        std::tuple{"Color4Switch", "ND_switch_color4", materialx::Type::Float, materialx::Type::Color4},
        std::tuple{"Color4SwitchI", "ND_switch_color4I", materialx::Type::Integer, materialx::Type::Color4},
        std::tuple{"Vector2Switch", "ND_switch_vector2", materialx::Type::Float, materialx::Type::Vector2},
        std::tuple{"Vector2SwitchI", "ND_switch_vector2I", materialx::Type::Integer, materialx::Type::Vector2},
        std::tuple{"Vector3Switch", "ND_switch_vector3", materialx::Type::Float, materialx::Type::Vector3},
        std::tuple{"Vector3SwitchI", "ND_switch_vector3I", materialx::Type::Integer, materialx::Type::Vector3},
        std::tuple{"Vector4Switch", "ND_switch_vector4", materialx::Type::Float, materialx::Type::Vector4},
        std::tuple{"Vector4SwitchI", "ND_switch_vector4I", materialx::Type::Integer, materialx::Type::Vector4}})
  {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    if (selector_type == materialx::Type::Integer) {
      node.int_inputs["which"] = 0;
    }
    else {
      node.inputs["which"] = 0.0f;
    }
    if (output_type == materialx::Type::Float) {
      node.inputs["in1"] = 0.0f;
    }
    else if (output_type == materialx::Type::Color3) {
      node.color3_inputs["in1"] = zero_float3();
    }
    else if (output_type == materialx::Type::Color4) {
      node.float4_inputs["in1"] = zero_float4();
    }
    else if (output_type == materialx::Type::Vector2) {
      node.vector2_inputs["in1"] = zero_float2();
    }
    else if (output_type == materialx::Type::Vector3) {
      node.vector3_inputs["in1"] = zero_float3();
    }
    else {
      node.vector4_inputs["in1"] = zero_float4();
    }
    node.outputs["out"] = output_type;
    source.nodes.push_back(std::move(node));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["FloatSwitch"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["FloatSwitch"])->get_value(), 0.0f);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["FloatSwitchI"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["FloatSwitchI"])->get_value(), 0.0f);
  ASSERT_NE(dynamic_cast<ColorNode *>(nodes["Color3Switch"]), nullptr);
  EXPECT_EQ(dynamic_cast<ColorNode *>(nodes["Color3Switch"])->get_value(), zero_float3());
  ASSERT_NE(dynamic_cast<ColorNode *>(nodes["Color3SwitchI"]), nullptr);
  EXPECT_EQ(dynamic_cast<ColorNode *>(nodes["Color3SwitchI"])->get_value(), zero_float3());
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["Color4Switch"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Color4Switch.Alpha"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Color4Switch.Alpha"])->get_value1(), 0.0f);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["Color4SwitchI"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Color4SwitchI.Alpha"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Color4SwitchI.Alpha"])->get_value1(), 0.0f);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector2Switch"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineXYZNode *>(nodes["Vector2Switch"])->get_x(), 0.0f);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector2SwitchI"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineXYZNode *>(nodes["Vector2SwitchI"])->get_y(), 0.0f);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector3Switch"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineXYZNode *>(nodes["Vector3Switch"])->get_z(), 0.0f);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector3SwitchI"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<CombineXYZNode *>(nodes["Vector3SwitchI"])->get_z(), 0.0f);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector4Switch"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["Vector4Switch.W"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["Vector4Switch.W"])->get_value(), 0.0f);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector4SwitchI"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["Vector4SwitchI.W"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(nodes["Vector4SwitchI.W"])->get_value(), 0.0f);
}

TEST(materialx_graph, lowers_switch_vector4_selected_link_to_renderer)
{
  materialx::Node source;
  source.name = "Vector4Source";
  source.nodedef = "ND_constant_vector4";
  source.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  source.outputs["out"] = materialx::Type::Vector4;

  materialx::Node selector;
  selector.name = "Vector4Switch";
  selector.nodedef = "ND_switch_vector4";
  selector.inputs["which"] = 0.0f;
  selector.links["in1"] = {"Vector4Source", "out", materialx::Type::Vector4};
  selector.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, selector}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *vector = dynamic_cast<VectorMathNode *>(nodes["Vector4Switch"]);
  auto *w = dynamic_cast<MathNode *>(nodes["Vector4Switch.W"]);
  ASSERT_NE(vector, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(vector->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(vector->input("Vector1")->link, nodes["Vector4Source"]->output("Vector"));
  EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(w->input("Value1")->link, nodes["Vector4Source.W"]->output("Value"));
  EXPECT_FLOAT_EQ(w->get_value2(), 0.0f);
  EXPECT_TRUE(materialx::validate({{source, selector}}));
}

TEST(materialx_graph, lowers_switch_vector4_integer_selected_link_to_renderer)
{
  materialx::Node source;
  source.name = "Vector4Source";
  source.nodedef = "ND_constant_vector4";
  source.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  source.outputs["out"] = materialx::Type::Vector4;

  materialx::Node selector;
  selector.name = "Vector4SwitchI";
  selector.nodedef = "ND_switch_vector4I";
  selector.int_inputs["which"] = 0;
  selector.links["in1"] = {"Vector4Source", "out", materialx::Type::Vector4};
  selector.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, selector}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *vector = dynamic_cast<VectorMathNode *>(nodes["Vector4SwitchI"]);
  auto *w = dynamic_cast<MathNode *>(nodes["Vector4SwitchI.W"]);
  ASSERT_NE(vector, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(vector->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(vector->input("Vector1")->link, nodes["Vector4Source"]->output("Vector"));
  EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(w->input("Value1")->link, nodes["Vector4Source.W"]->output("Value"));
  EXPECT_FLOAT_EQ(w->get_value2(), 0.0f);
  EXPECT_TRUE(materialx::validate({{source, selector}}));
}

TEST(materialx_graph, lowers_switch_selected_link_arms_to_renderer)
{
  materialx::Node float_source;
  float_source.name = "FloatSource";
  float_source.nodedef = "ND_constant_float";
  float_source.inputs["value"] = 0.25f;
  float_source.outputs["out"] = materialx::Type::Float;

  materialx::Node color_source;
  color_source.name = "ColorSource";
  color_source.nodedef = "ND_constant_color3";
  color_source.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color_source.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4_source;
  color4_source.name = "Color4Source";
  color4_source.nodedef = "ND_constant_color4";
  color4_source.float4_inputs["value"] = make_float4(0.2f, 0.4f, 0.6f, 0.8f);
  color4_source.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector2_source;
  vector2_source.name = "Vector2Source";
  vector2_source.nodedef = "ND_constant_vector2";
  vector2_source.vector2_inputs["value"] = make_float2(1.0f, 2.0f);
  vector2_source.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3_source;
  vector3_source.name = "Vector3Source";
  vector3_source.nodedef = "ND_constant_vector3";
  vector3_source.vector3_inputs["value"] = make_float3(3.0f, 4.0f, 5.0f);
  vector3_source.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector4_source;
  vector4_source.name = "Vector4Source";
  vector4_source.nodedef = "ND_constant_vector4";
  vector4_source.vector4_inputs["value"] = make_float4(6.0f, 7.0f, 8.0f, 9.0f);
  vector4_source.outputs["out"] = materialx::Type::Vector4;

  struct Case {
    const char *name;
    const char *nodedef;
    const char *source;
    materialx::Type type;
    bool integer_selector;
  } cases[] = {{"FloatSwitch", "ND_switch_float", "FloatSource", materialx::Type::Float, false},
               {"FloatSwitchI", "ND_switch_floatI", "FloatSource", materialx::Type::Float, true},
               {"Color3Switch", "ND_switch_color3", "ColorSource", materialx::Type::Color3, false},
               {"Color3SwitchI", "ND_switch_color3I", "ColorSource", materialx::Type::Color3, true},
               {"Color4Switch", "ND_switch_color4", "Color4Source", materialx::Type::Color4, false},
               {"Color4SwitchI", "ND_switch_color4I", "Color4Source", materialx::Type::Color4, true},
               {"Vector2Switch", "ND_switch_vector2", "Vector2Source", materialx::Type::Vector2, false},
               {"Vector2SwitchI", "ND_switch_vector2I", "Vector2Source", materialx::Type::Vector2, true},
               {"Vector3Switch", "ND_switch_vector3", "Vector3Source", materialx::Type::Vector3, false},
               {"Vector3SwitchI", "ND_switch_vector3I", "Vector3Source", materialx::Type::Vector3, true},
               {"Vector4Switch", "ND_switch_vector4", "Vector4Source", materialx::Type::Vector4, false},
               {"Vector4SwitchI", "ND_switch_vector4I", "Vector4Source", materialx::Type::Vector4, true}};

  materialx::Graph source;
  source.nodes = {float_source, color_source, color4_source, vector2_source, vector3_source,
                  vector4_source};
  for (const Case &test : cases) {
    materialx::Node selector;
    selector.name = test.name;
    selector.nodedef = test.nodedef;
    if (test.integer_selector) {
      selector.int_inputs["which"] = 0;
    }
    else {
      selector.inputs["which"] = 0.0f;
    }
    selector.links["in1"] = {test.source, "out", test.type};
    selector.outputs["out"] = test.type;
    source.nodes.push_back(std::move(selector));
  }

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["FloatSwitch"])->input("Value1")->link,
            nodes["FloatSource"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["FloatSwitchI"])->input("Value1")->link,
            nodes["FloatSource"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MixNode *>(nodes["Color3Switch"])->input("Color2")->link,
            nodes["ColorSource"]->output("Color"));
  EXPECT_EQ(dynamic_cast<MixNode *>(nodes["Color3SwitchI"])->input("Color2")->link,
            nodes["ColorSource"]->output("Color"));
  EXPECT_EQ(dynamic_cast<MixNode *>(nodes["Color4Switch"])->input("Color2")->link,
            nodes["Color4Source"]->output("Color"));
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["Color4Switch.Alpha"])->input("Value1")->link,
            nodes["Color4Source.Alpha"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MixNode *>(nodes["Color4SwitchI"])->input("Color2")->link,
            nodes["Color4Source"]->output("Color"));
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["Color4SwitchI.Alpha"])->input("Value1")->link,
            nodes["Color4Source.Alpha"]->output("Value"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector2Switch"])->input("Vector1")->link,
            nodes["Vector2Source"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector2SwitchI"])->input("Vector1")->link,
            nodes["Vector2Source"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector3Switch"])->input("Vector1")->link,
            nodes["Vector3Source"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector3SwitchI"])->input("Vector1")->link,
            nodes["Vector3Source"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector4Switch"])->input("Vector1")->link,
            nodes["Vector4Source"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["Vector4Switch.W"])->input("Value1")->link,
            nodes["Vector4Source.W"]->output("Value"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector4SwitchI"])->input("Vector1")->link,
            nodes["Vector4Source"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["Vector4SwitchI.W"])->input("Value1")->link,
            nodes["Vector4Source.W"]->output("Value"));
}

TEST(materialx_graph, lowers_matrix33_switch_default_arms_to_zero_matrix)
{
  /* Matrix33 switch inputs have all-zero literal defaults in stdlib_defs.mtlx,
   * and the zero Matrix33 is representable by Cycles' Transform carrier.  This
   * is intentionally not extended to Matrix44: the all-zero Matrix44 default is
   * non-affine and cannot pass the native Transform boundary. */
  materialx::Node float_selector;
  float_selector.name = "Matrix33Switch";
  float_selector.nodedef = "ND_switch_matrix33";
  float_selector.inputs["which"] = 4.0f;
  float_selector.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node integer_selector;
  integer_selector.name = "Matrix33SwitchI";
  integer_selector.nodedef = "ND_switch_matrix33I";
  integer_selector.int_inputs["which"] = 7;
  integer_selector.outputs["out"] = materialx::Type::Matrix33;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{float_selector, integer_selector}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *matrix = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33Switch"]);
  auto *matrix_i = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33SwitchI"]);
  ASSERT_NE(matrix, nullptr);
  ASSERT_NE(matrix_i, nullptr);
  for (const Transform &transform : {matrix->get_ob_tfm(), matrix_i->get_ob_tfm()}) {
    EXPECT_FLOAT_EQ(transform.x.x, 0.0f);
    EXPECT_FLOAT_EQ(transform.x.y, 0.0f);
    EXPECT_FLOAT_EQ(transform.x.z, 0.0f);
    EXPECT_FLOAT_EQ(transform.x.w, 0.0f);
    EXPECT_FLOAT_EQ(transform.y.x, 0.0f);
    EXPECT_FLOAT_EQ(transform.y.y, 0.0f);
    EXPECT_FLOAT_EQ(transform.y.z, 0.0f);
    EXPECT_FLOAT_EQ(transform.y.w, 0.0f);
    EXPECT_FLOAT_EQ(transform.z.x, 0.0f);
    EXPECT_FLOAT_EQ(transform.z.y, 0.0f);
    EXPECT_FLOAT_EQ(transform.z.z, 0.0f);
    EXPECT_FLOAT_EQ(transform.z.w, 0.0f);
  }
}

CCL_NAMESPACE_END
