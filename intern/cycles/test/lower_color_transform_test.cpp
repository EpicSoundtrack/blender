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

TEST(materialx_graph, lowers_linked_float_contrast_parameters)
{
  const auto constant = [](const char *name, const float value) {
    materialx::Node node;
    node.name = name;
    node.nodedef = "ND_constant_float";
    node.inputs["value"] = value;
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  materialx::Node input = constant("Input", -0.25f);
  materialx::Node amount = constant("Amount", 0.5f);
  materialx::Node pivot = constant("Pivot", 0.5f);
  materialx::Node contrast;
  contrast.name = "Contrast";
  contrast.nodedef = "ND_contrast_float";
  for (const char *name : {"in", "amount", "pivot"}) {
    const char *source = name[0] == 'i' ? "Input" : name[0] == 'a' ? "Amount" : "Pivot";
    contrast.links[name] = {source, "out", materialx::Type::Float};
  }
  contrast.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, amount, pivot, contrast}}, &graph));
  const auto find = [&](const char *name) -> ShaderNode * {
    for (ShaderNode *node : graph.nodes) {
      if (node->name == name) {
        return node;
      }
    }
    return nullptr;
  };
  auto *subtract = dynamic_cast<MathNode *>(find("Contrast.subtract"));
  auto *multiply = dynamic_cast<MathNode *>(find("Contrast.multiply"));
  auto *add = dynamic_cast<MathNode *>(find("Contrast"));
  ASSERT_NE(subtract, nullptr);
  ASSERT_NE(multiply, nullptr);
  ASSERT_NE(add, nullptr);
  ASSERT_NE(find("Input"), nullptr);
  ASSERT_NE(find("Amount"), nullptr);
  ASSERT_NE(find("Pivot"), nullptr);
  EXPECT_EQ(subtract->input("Value1")->link, find("Input")->output("Value"));
  EXPECT_EQ(subtract->input("Value2")->link, find("Pivot")->output("Value"));
  EXPECT_EQ(multiply->input("Value2")->link, find("Amount")->output("Value"));
  EXPECT_EQ(add->input("Value2")->link, find("Pivot")->output("Value"));

  contrast.links["pivot"].type = materialx::Type::Color3;
  ShaderGraph rejected;
  const size_t original_node_count = rejected.nodes.size();
  string error;
  EXPECT_FALSE(materialx::lower({{input, amount, pivot, contrast}}, &rejected, &error));
  EXPECT_EQ(rejected.nodes.size(), original_node_count);
  EXPECT_NE(error.find("Contrast"), string::npos) << error;
}

TEST(materialx_graph, lowers_contrast_float_color3_and_vector_forms)
{
  materialx::Node scalar;
  scalar.name = "ScalarContrast";
  scalar.nodedef = "ND_contrast_float";
  scalar.inputs = {{"in", 0.25f}, {"amount", 2.0f}, {"pivot", 0.5f}};
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node color;
  color.name = "ColorContrast";
  color.nodedef = "ND_contrast_color3FA";
  color.color3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  color.inputs = {{"amount", 1.5f}, {"pivot", 0.25f}};
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node vector2;
  vector2.name = "Vector2Contrast";
  vector2.nodedef = "ND_contrast_vector2";
  vector2.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                            {"amount", make_float2(2.0f, 3.0f)},
                            {"pivot", make_float2(0.5f, 0.25f)}};
  vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2fa;
  vector2fa.name = "Vector2FAContrast";
  vector2fa.nodedef = "ND_contrast_vector2FA";
  vector2fa.vector2_inputs["in"] = make_float2(0.25f, 0.75f);
  vector2fa.inputs = {{"amount", 1.5f}, {"pivot", 0.25f}};
  vector2fa.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3;
  vector3.name = "Vector3Contrast";
  vector3.nodedef = "ND_contrast_vector3FA";
  vector3.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  vector3.inputs = {{"amount", 2.0f}, {"pivot", 0.5f}};
  vector3.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{scalar, color, vector2, vector2fa, vector3}}, &graph));

  std::unordered_map<string, MathNode *> math;
  CombineColorNode *color_combine = nullptr;
  CombineXYZNode *vector2_combine = nullptr;
  CombineXYZNode *vector2fa_combine = nullptr;
  CombineXYZNode *vector3_combine = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *lowered = dynamic_cast<MathNode *>(node)) {
      math[string(node->name.c_str())] = lowered;
    }
    if (node->name == "ColorContrast") {
      color_combine = dynamic_cast<CombineColorNode *>(node);
    }
    if (node->name == "Vector2Contrast") {
      vector2_combine = dynamic_cast<CombineXYZNode *>(node);
    }
    if (node->name == "Vector2FAContrast") {
      vector2fa_combine = dynamic_cast<CombineXYZNode *>(node);
    }
    if (node->name == "Vector3Contrast") {
      vector3_combine = dynamic_cast<CombineXYZNode *>(node);
    }
  }

  ASSERT_NE(math["ScalarContrast.subtract"], nullptr);
  EXPECT_EQ(math["ScalarContrast.subtract"]->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(math["ScalarContrast.subtract"]->get_value1(), 0.25f);
  EXPECT_FLOAT_EQ(math["ScalarContrast.subtract"]->get_value2(), 0.5f);
  ASSERT_NE(math["ScalarContrast.multiply"], nullptr);
  EXPECT_EQ(math["ScalarContrast.multiply"]->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(math["ScalarContrast.multiply"]->get_value2(), 2.0f);
  ASSERT_NE(math["ScalarContrast"], nullptr);
  EXPECT_EQ(math["ScalarContrast"]->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(math["ScalarContrast"]->get_value2(), 0.5f);

  ASSERT_NE(color_combine, nullptr);
  ASSERT_NE(vector2_combine, nullptr);
  ASSERT_NE(vector2fa_combine, nullptr);
  ASSERT_NE(vector3_combine, nullptr);
  EXPECT_EQ(color_combine->input("Red")->link, math["ColorContrast.Red"]->output("Value"));
  EXPECT_EQ(color_combine->input("Green")->link, math["ColorContrast.Green"]->output("Value"));
  EXPECT_EQ(color_combine->input("Blue")->link, math["ColorContrast.Blue"]->output("Value"));
  EXPECT_FLOAT_EQ(vector2_combine->get_z(), 0.0f);
  ASSERT_NE(math["ColorContrast.Red.multiply"], nullptr);
  EXPECT_FLOAT_EQ(math["ColorContrast.Red.multiply"]->get_value2(), 1.5f);
  ASSERT_NE(math["ColorContrast.Red.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["ColorContrast.Red.subtract"]->get_value1(), 0.25f);
  EXPECT_FLOAT_EQ(math["ColorContrast.Red.subtract"]->get_value2(), 0.25f);
  EXPECT_EQ(math["ColorContrast.Red.subtract"]->output("Value")->links.size(), 1);
  EXPECT_EQ(math["ColorContrast.Red.multiply"]->output("Value")->links.size(), 1);
  EXPECT_EQ(math["ColorContrast.Red"]->output("Value")->links.size(), 1);
  ASSERT_NE(math["Vector2Contrast.Y.multiply"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector2Contrast.Y.multiply"]->get_value2(), 3.0f);
  ASSERT_NE(math["Vector2Contrast.Y.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector2Contrast.Y.subtract"]->get_value1(), 0.75f);
  EXPECT_FLOAT_EQ(math["Vector2Contrast.Y.subtract"]->get_value2(), 0.25f);
  ASSERT_NE(math["Vector2FAContrast.X.multiply"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector2FAContrast.X.multiply"]->get_value2(), 1.5f);
  ASSERT_NE(math["Vector2FAContrast.X.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector2FAContrast.X.subtract"]->get_value2(), 0.25f);
  ASSERT_NE(math["Vector3Contrast.Z.multiply"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector3Contrast.Z.multiply"]->get_value2(), 2.0f);
  ASSERT_NE(math["Vector3Contrast.Z.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector3Contrast.Z.subtract"]->get_value1(), 0.75f);
  EXPECT_FLOAT_EQ(math["Vector3Contrast.Z.subtract"]->get_value2(), 0.5f);
}

TEST(materialx_graph, lowers_contrast_vector4_forms_preserving_w_sidecar)
{
  /* MaterialX stdlib_defs.mtlx declares ND_contrast_vector4 / Vector4FA in
   * nodegroup="adjustment"; stdlib_ng.mtlx NG_contrast_vector4/Vector4FA
   * expands both as (in - pivot) * amount + pivot for every component. */
  materialx::Node full;
  full.name = "Vector4Contrast";
  full.nodedef = "ND_contrast_vector4";
  full.vector4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 0.9f);
  full.vector4_inputs["amount"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  full.vector4_inputs["pivot"] = make_float4(0.5f, 0.25f, 0.125f, 0.1f);
  full.outputs["out"] = materialx::Type::Vector4;

  materialx::Node scalar;
  scalar.name = "Vector4FAContrast";
  scalar.nodedef = "ND_contrast_vector4FA";
  scalar.links["in"] = {"Vector4Contrast", "out", materialx::Type::Vector4};
  scalar.inputs = {{"amount", 1.5f}, {"pivot", 0.25f}};
  scalar.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extract;
  extract.name = "ExtractW";
  extract.nodedef = "ND_extract_vector4";
  extract.links["in"] = {"Vector4FAContrast", "out", materialx::Type::Vector4};
  extract.int_inputs["index"] = 3;
  extract.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{full, scalar, extract}}, &graph));

  std::unordered_map<string, MathNode *> math;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *lowered = dynamic_cast<MathNode *>(node)) {
      math[string(node->name.c_str())] = lowered;
    }
  }
  ASSERT_NE(math["Vector4Contrast.W.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector4Contrast.W.subtract"]->get_value1(), 0.9f);
  EXPECT_FLOAT_EQ(math["Vector4Contrast.W.subtract"]->get_value2(), 0.1f);
  ASSERT_NE(math["Vector4Contrast.W.multiply"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector4Contrast.W.multiply"]->get_value2(), 5.0f);
  ASSERT_NE(math["Vector4Contrast.X.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector4Contrast.X.subtract"]->get_value1(), 0.25f);
  EXPECT_FLOAT_EQ(math["Vector4Contrast.X.subtract"]->get_value2(), 0.5f);
  ASSERT_NE(math["Vector4Contrast.Y.subtract"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector4Contrast.Y.subtract"]->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(math["Vector4Contrast.Y.subtract"]->get_value2(), 0.25f);
  ASSERT_EQ(math["Vector4Contrast.X.subtract"]->input("Value1")->link, nullptr);
  ASSERT_EQ(math["Vector4Contrast.Y.subtract"]->input("Value1")->link, nullptr);
  ASSERT_NE(math["Vector4FAContrast.W"], nullptr);
  EXPECT_FLOAT_EQ(math["Vector4FAContrast.W"]->get_value2(), 0.25f);
  EXPECT_EQ(math["Vector4Contrast.X.subtract"]->input("Value1")->link, nullptr);
}

TEST(materialx_graph, lowers_colortransform_family_from_cmlib_reference_nodegraphs)
{
  const struct {
    const char *id;
    bool color4;
    bool gamma;
    bool srgb;
    bool matrix;
  } cases[] = {{"ND_g18_rec709_to_lin_rec709_color3", false, true, false, false},
               {"ND_g18_rec709_to_lin_rec709_color4", true, true, false, false},
               {"ND_g22_rec709_to_lin_rec709_color3", false, true, false, false},
               {"ND_g22_rec709_to_lin_rec709_color4", true, true, false, false},
               {"ND_rec709_display_to_lin_rec709_color3", false, true, false, false},
               {"ND_rec709_display_to_lin_rec709_color4", true, true, false, false},
               {"ND_acescg_to_lin_rec709_color3", false, false, false, true},
               {"ND_acescg_to_lin_rec709_color4", true, false, false, true},
               {"ND_g22_ap1_to_lin_rec709_color3", false, true, false, true},
               {"ND_g22_ap1_to_lin_rec709_color4", true, true, false, true},
               {"ND_srgb_texture_to_lin_rec709_color3", false, false, true, false},
               {"ND_srgb_texture_to_lin_rec709_color4", true, false, true, false},
               {"ND_lin_adobergb_to_lin_rec709_color3", false, false, false, true},
               {"ND_lin_adobergb_to_lin_rec709_color4", true, false, false, true},
               {"ND_adobergb_to_lin_rec709_color3", false, true, false, true},
               {"ND_adobergb_to_lin_rec709_color4", true, true, false, true},
               {"ND_srgb_displayp3_to_lin_rec709_color3", false, false, true, true},
               {"ND_srgb_displayp3_to_lin_rec709_color4", true, false, true, true},
               {"ND_lin_displayp3_to_lin_rec709_color3", false, false, false, true},
               {"ND_lin_displayp3_to_lin_rec709_color4", true, false, false, true}};

  for (const auto &test : cases) {
    materialx::Node transform;
    transform.name = "ColorTransform";
    transform.nodedef = test.id;
    if (test.color4) {
      transform.float4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 0.875f);
      transform.outputs["out"] = materialx::Type::Color4;
    }
    else {
      transform.color3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
      transform.outputs["out"] = materialx::Type::Color3;
    }

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{transform}}, &graph)) << test.id;
    CombineColorNode *combine = nullptr;
    MathNode *alpha = nullptr;
    bool found_gamma_or_srgb_power = false;
    bool found_srgb_condition = false;
    int matrix_multiplies = 0;
    for (ShaderNode *node : graph.nodes) {
      combine = node->name == "ColorTransform" ? dynamic_cast<CombineColorNode *>(node) : combine;
      alpha = node->name == "ColorTransform.Alpha" ? dynamic_cast<MathNode *>(node) : alpha;
      if (const auto *math = dynamic_cast<MathNode *>(node)) {
        found_gamma_or_srgb_power |= math->get_math_type() == NODE_MATH_POWER;
        found_srgb_condition |= node->name.find(".srgb.condition") != string::npos &&
                                math->get_math_type() == NODE_MATH_GREATER_THAN;
        matrix_multiplies += node->name.find(".matrix.") != string::npos &&
                             math->get_math_type() == NODE_MATH_MULTIPLY;
      }
    }
    ASSERT_NE(combine, nullptr) << test.id;
    EXPECT_EQ(alpha != nullptr, test.color4) << test.id;
    EXPECT_EQ(found_gamma_or_srgb_power, test.gamma || test.srgb) << test.id;
    EXPECT_EQ(found_srgb_condition, test.srgb) << test.id;
    EXPECT_EQ(matrix_multiplies, test.matrix ? 9 : 0) << test.id;
  }
}

CCL_NAMESPACE_END
