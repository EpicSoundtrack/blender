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

TEST(materialx_graph, lowers_hsvadjust_with_materialx_hue_wrapping)
{
  /* stdlib_ng.mtlx NG_hsvadjust_* adds amount.x to hue and feeds hsvtorgb;
   * mx_hsvtorgb wraps hue with h - floor(h). Cycles' native HSVNode adds a
   * different 0.5 bias, so the explicit graph must include the MaterialX
   * fraction step for both Color3 and Color4. */
  materialx::Node color3;
  color3.name = "HSVAdjust3";
  color3.nodedef = "ND_hsvadjust_color3";
  color3.color3_inputs["in"] = make_float3(0.9f, 0.1f, 0.2f);
  color3.vector3_inputs["amount"] = make_float3(0.75f, 0.5f, 1.25f);
  color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4;
  color4.name = "HSVAdjust4";
  color4.nodedef = "ND_hsvadjust_color4";
  color4.float4_inputs["in"] = make_float4(0.9f, 0.1f, 0.2f, 0.4f);
  color4.vector3_inputs["amount"] = make_float3(0.75f, 0.5f, 1.25f);
  color4.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color3, color4}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  for (const char *name : {"HSVAdjust3", "HSVAdjust4"}) {
    ASSERT_NE(dynamic_cast<MathNode *>(nodes[string(name) + ".hue.fract"]), nullptr) << name;
    EXPECT_EQ(dynamic_cast<MathNode *>(nodes[string(name) + ".hue.fract"])->get_math_type(),
              NODE_MATH_FRACTION)
        << name;
    ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes[name]), nullptr) << name;
    EXPECT_EQ(nodes[name]->input("Red")->link, nodes[string(name) + ".hue.fract"]->output("Value"))
        << name;
  }
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["HSVAdjust4.Alpha"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["HSVAdjust4.Alpha"])->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["HSVAdjust4.Alpha"])->get_value2(), 0.0f);
}

TEST(materialx_graph, lowers_hsvadjust_measured_overflow_hue_sample_with_literal_operands)
{
  /* Regression for the measured ADJUSTMENT_SAFE4 sample where MaterialX's
   * h - floor(h) hue wrap is required before hsvtorgb. Without the explicit
   * fraction node, Cycles' HSV combine treats hue 2.088... as sector 12 and
   * routes the negative saturation result to the wrong channel. */
  materialx::Node color3;
  color3.name = "HSVAdjustMeasured3";
  color3.nodedef = "ND_hsvadjust_color3";
  color3.color3_inputs["in"] = make_float3(0.8f, 0.2f, 0.6f);
  color3.vector3_inputs["amount"] = make_float3(1.2f, 1.5f, 0.6f);
  color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4;
  color4.name = "HSVAdjustMeasured4";
  color4.nodedef = "ND_hsvadjust_color4";
  color4.float4_inputs["in"] = make_float4(0.8f, 0.2f, 0.6f, 0.7f);
  color4.vector3_inputs["amount"] = make_float3(1.2f, 1.5f, 0.6f);
  color4.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color3, color4}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  for (const char *name : {"HSVAdjustMeasured3", "HSVAdjustMeasured4"}) {
    auto *hue = dynamic_cast<MathNode *>(nodes[string(name) + ".hue"]);
    auto *fract = dynamic_cast<MathNode *>(nodes[string(name) + ".hue.fract"]);
    ASSERT_NE(hue, nullptr) << name;
    ASSERT_NE(fract, nullptr) << name;
    EXPECT_EQ(hue->get_math_type(), NODE_MATH_ADD) << name;
    EXPECT_FLOAT_EQ(hue->get_value2(), 1.2f) << name;
    EXPECT_EQ(fract->get_math_type(), NODE_MATH_FRACTION) << name;
    ASSERT_NE(nodes[name], nullptr) << name;
    EXPECT_EQ(nodes[name]->input("Red")->link, fract->output("Value")) << name;
  }
  auto *alpha = dynamic_cast<MathNode *>(nodes["HSVAdjustMeasured4.Alpha"]);
  ASSERT_NE(alpha, nullptr);
  EXPECT_FLOAT_EQ(alpha->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(alpha->get_value2(), 0.0f);
}

TEST(materialx_graph, lowers_premult_and_unpremult_color4_preserving_alpha)
{
  /* Real MaterialX sources: libraries/stdlib/stdlib_defs.mtlx declares
   * ND_premult_color4 / ND_unpremult_color4 in nodegroup="compositing";
   * genosl/stdlib_genosl_impl.mtlx registers mx_premult_color4 and
   * mx_unpremult_color4 implementations for the same nodedefs. */
  materialx::Node source_color;
  source_color.name = "SourceColor";
  source_color.nodedef = "ND_constant_color4";
  source_color.float4_inputs["value"] = make_float4(0.2f, 0.4f, 0.6f, 0.5f);
  source_color.outputs["out"] = materialx::Type::Color4;

  materialx::Node premult;
  premult.name = "Premult";
  premult.nodedef = "ND_premult_color4";
  premult.links["in"] = {"SourceColor", "out", materialx::Type::Color4};
  premult.outputs["out"] = materialx::Type::Color4;

  materialx::Node unpremult;
  unpremult.name = "Unpremult";
  unpremult.nodedef = "ND_unpremult_color4";
  unpremult.links["in"] = {"Premult", "out", materialx::Type::Color4};
  unpremult.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source_color, premult, unpremult}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *premult_red = dynamic_cast<MathNode *>(nodes["Premult.Red"]);
  auto *premult_alpha = dynamic_cast<MathNode *>(nodes["Premult.Alpha"]);
  auto *unpremult_safe_alpha = dynamic_cast<MathNode *>(nodes["Unpremult.Red.safe_alpha"]);
  auto *unpremult_result = dynamic_cast<MathNode *>(nodes["Unpremult.Red.result"]);
  auto *unpremult_alpha = dynamic_cast<MathNode *>(nodes["Unpremult.Alpha"]);
  ASSERT_NE(premult_red, nullptr);
  ASSERT_NE(premult_alpha, nullptr);
  ASSERT_NE(unpremult_safe_alpha, nullptr);
  ASSERT_NE(unpremult_result, nullptr);
  ASSERT_NE(unpremult_alpha, nullptr);
  EXPECT_EQ(premult_red->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(premult_alpha->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(unpremult_safe_alpha->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(unpremult_result->get_math_type(), NODE_MATH_ADD);
  ASSERT_NE(premult_red->input("Value2")->link, nullptr);
  EXPECT_EQ(premult_red->input("Value2")->link->parent->name, "SourceColor.Alpha");
  EXPECT_EQ(unpremult_safe_alpha->input("Value1")->link, premult_alpha->output("Value"));
  EXPECT_EQ(unpremult_alpha->input("Value1")->link, premult_alpha->output("Value"));
  auto *absolute_alpha = dynamic_cast<MathNode *>(nodes["Unpremult.Alpha.absolute"]);
  auto *nonzero_alpha = dynamic_cast<MathNode *>(nodes["Unpremult.Alpha.nonzero"]);
  ASSERT_NE(absolute_alpha, nullptr);
  ASSERT_NE(nonzero_alpha, nullptr);
  EXPECT_EQ(absolute_alpha->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(nonzero_alpha->get_math_type(), NODE_MATH_GREATER_THAN);
  EXPECT_FLOAT_EQ(nonzero_alpha->get_value2(), 0.0f);
  EXPECT_EQ(absolute_alpha->input("Value1")->link, premult_alpha->output("Value"));
  EXPECT_EQ(nonzero_alpha->input("Value1")->link, absolute_alpha->output("Value"));
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *is_zero = dynamic_cast<MathNode *>(nodes[string("Unpremult.") + channel + ".is_zero"]);
    ASSERT_NE(is_zero, nullptr);
    EXPECT_EQ(is_zero->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_FLOAT_EQ(is_zero->get_value1(), 1.0f);
    EXPECT_EQ(is_zero->input("Value2")->link, nonzero_alpha->output("Value"));
  }
}

TEST(materialx_graph, lowers_premult_and_unpremult_color4_literal_operands_without_crashing)
{
  materialx::Node premult;
  premult.name = "PremultLiteral";
  premult.nodedef = "ND_premult_color4";
  premult.float4_inputs["in"] = make_float4(0.2f, 0.4f, 0.6f, 0.5f);
  premult.outputs["out"] = materialx::Type::Color4;

  materialx::Node unpremult;
  unpremult.name = "UnpremultLiteral";
  unpremult.nodedef = "ND_unpremult_color4";
  unpremult.float4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.5f);
  unpremult.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{premult, unpremult}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *premult_red = dynamic_cast<MathNode *>(nodes["PremultLiteral.Red"]);
  auto *premult_alpha = dynamic_cast<MathNode *>(nodes["PremultLiteral.Alpha"]);
  auto *unpremult_safe_alpha = dynamic_cast<MathNode *>(nodes["UnpremultLiteral.Red.safe_alpha"]);
  auto *unpremult_divide = dynamic_cast<MathNode *>(nodes["UnpremultLiteral.Red.divide"]);
  auto *unpremult_alpha = dynamic_cast<MathNode *>(nodes["UnpremultLiteral.Alpha"]);
  ASSERT_NE(premult_red, nullptr);
  ASSERT_NE(premult_alpha, nullptr);
  ASSERT_NE(unpremult_safe_alpha, nullptr);
  ASSERT_NE(unpremult_divide, nullptr);
  ASSERT_NE(unpremult_alpha, nullptr);
  EXPECT_FLOAT_EQ(premult_red->get_value1(), 0.2f);
  EXPECT_FLOAT_EQ(premult_red->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(premult_alpha->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(unpremult_safe_alpha->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(unpremult_divide->get_value1(), 0.1f);
  EXPECT_FLOAT_EQ(unpremult_alpha->get_value1(), 0.5f);
  auto *absolute_alpha = dynamic_cast<MathNode *>(nodes["UnpremultLiteral.Alpha.absolute"]);
  ASSERT_NE(absolute_alpha, nullptr);
  EXPECT_EQ(absolute_alpha->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_FLOAT_EQ(absolute_alpha->get_value1(), 0.5f);
  EXPECT_EQ(absolute_alpha->input("Value1")->link, nullptr);
}

TEST(materialx_graph, lowers_luminance_color3_with_literal_coefficients_and_nested_color_link)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node luminance;
  luminance.name = "Luminance";
  luminance.nodedef = "ND_luminance_color3";
  luminance.color3_inputs["lumacoeffs"] = make_float3(0.2126f, 0.7152f, 0.0722f);
  luminance.links["in"] = {"Color", "out", materialx::Type::Color3};
  luminance.outputs["out"] = materialx::Type::Color3;

  materialx::Node literal_luminance;
  literal_luminance.name = "LiteralLuminance";
  literal_luminance.nodedef = "ND_luminance_color3";
  literal_luminance.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  literal_luminance.color3_inputs["lumacoeffs"] = make_float3(0.2126f, 0.7152f, 0.0722f);
  literal_luminance.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"Luminance", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, luminance, literal_luminance, surface}}, &graph));

  VectorMathNode *dot = nullptr;
  VectorMathNode *literal_dot = nullptr;
  CombineColorNode *combine = nullptr;
  CombineColorNode *literal_combine = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Luminance.luminance") dot = dynamic_cast<VectorMathNode *>(node);
    if (node->name == "LiteralLuminance.luminance") {
      literal_dot = dynamic_cast<VectorMathNode *>(node);
    }
    if (node->name == "Luminance") combine = dynamic_cast<CombineColorNode *>(node);
    if (node->name == "LiteralLuminance") {
      literal_combine = dynamic_cast<CombineColorNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(dot, nullptr);
  ASSERT_NE(literal_dot, nullptr);
  ASSERT_NE(combine, nullptr);
  ASSERT_NE(literal_combine, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(dot->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dot->get_vector2(), make_float3(0.2126f, 0.7152f, 0.0722f));
  ASSERT_NE(dot->input("Vector1")->link, nullptr);
  EXPECT_EQ(dot->input("Vector1")->link->parent->name, "Luminance.vector");
  EXPECT_EQ(literal_dot->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(literal_dot->get_vector2(), make_float3(0.2126f, 0.7152f, 0.0722f));
  ASSERT_NE(literal_dot->input("Vector1")->link, nullptr);
  EXPECT_EQ(literal_dot->input("Vector1")->link->parent->name, "LiteralLuminance.vector");
  EXPECT_EQ(combine->input("Red")->link, dot->output("Value"));
  EXPECT_EQ(combine->input("Green")->link, dot->output("Value"));
  EXPECT_EQ(combine->input("Blue")->link, dot->output("Value"));
  EXPECT_EQ(literal_combine->input("Red")->link, literal_dot->output("Value"));
  EXPECT_EQ(literal_combine->input("Green")->link, literal_dot->output("Value"));
  EXPECT_EQ(literal_combine->input("Blue")->link, literal_dot->output("Value"));
  EXPECT_EQ(principled->input("Base Color")->link, combine->output("Color"));
}

TEST(materialx_graph, lowers_hsvadjust_color3_and_color4_as_reference_hsv_arithmetic)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node adjust;
  adjust.name = "HSVAdjust";
  adjust.nodedef = "ND_hsvadjust_color3";
  adjust.links["in"] = {"Color", "out", materialx::Type::Color3};
  adjust.vector3_inputs["amount"] = make_float3(0.125f, 0.5f, 1.25f);
  adjust.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4;
  color4.name = "Color4";
  color4.nodedef = "ND_constant_color4";
  color4.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node adjust4;
  adjust4.name = "HSVAdjust4";
  adjust4.nodedef = "ND_hsvadjust_color4";
  adjust4.links["in"] = {"Color4", "out", materialx::Type::Color4};
  adjust4.vector3_inputs["amount"] = make_float3(0.25f, 0.75f, 1.5f);
  adjust4.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract_alpha;
  extract_alpha.name = "ExtractAlpha";
  extract_alpha.nodedef = "ND_extract_color4";
  extract_alpha.links["in"] = {"HSVAdjust4", "out", materialx::Type::Color4};
  extract_alpha.int_inputs["index"] = 3;
  extract_alpha.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, adjust, color4, adjust4, extract_alpha}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["HSVAdjust.rgb_to_hsv"]), nullptr);
  EXPECT_EQ(dynamic_cast<SeparateColorNode *>(lowered["HSVAdjust.rgb_to_hsv"])->get_color_type(),
            NODE_COMBSEP_COLOR_HSV);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["HSVAdjust.hue"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["HSVAdjust.hue"])->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["HSVAdjust.hue"])->get_value2(), 0.125f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["HSVAdjust.saturation"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["HSVAdjust.saturation"])->get_math_type(),
            NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["HSVAdjust.saturation"])->get_value2(), 0.5f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["HSVAdjust.value"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["HSVAdjust.value"])->get_value2(), 1.25f);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(lowered["HSVAdjust"]), nullptr);
  EXPECT_EQ(dynamic_cast<CombineColorNode *>(lowered["HSVAdjust"])->get_color_type(),
            NODE_COMBSEP_COLOR_HSV);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["HSVAdjust4.Alpha"]), nullptr);
  EXPECT_EQ(lowered["HSVAdjust4.Alpha"]->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["HSVAdjust4.Alpha"])->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["HSVAdjust4.Alpha"])->get_value2(), 0.0f);
  EXPECT_TRUE(materialx::validate({{color, adjust, color4, adjust4, extract_alpha}}));
}

TEST(materialx_graph, lowers_rgb_hsv_color3_with_literal_operands)
{
  materialx::Node rgb_to_hsv;
  rgb_to_hsv.name = "RGBToHSVLiteral";
  rgb_to_hsv.nodedef = "ND_rgbtohsv_color3";
  rgb_to_hsv.color3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  rgb_to_hsv.outputs["out"] = materialx::Type::Color3;

  materialx::Node hsv_to_rgb;
  hsv_to_rgb.name = "HSVToRGBLiteral";
  hsv_to_rgb.nodedef = "ND_hsvtorgb_color3";
  hsv_to_rgb.color3_inputs["in"] = make_float3(0.5f, 0.6666667f, 0.75f);
  hsv_to_rgb.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{rgb_to_hsv, hsv_to_rgb}}, &graph));

  std::unordered_map<string, SeparateColorNode *> separate;
  std::unordered_map<string, CombineColorNode *> combine;
  for (ShaderNode *node : graph.nodes) {
    if (SeparateColorNode *lowered = dynamic_cast<SeparateColorNode *>(node)) {
      separate[string(node->name.c_str())] = lowered;
    }
    if (CombineColorNode *lowered = dynamic_cast<CombineColorNode *>(node)) {
      combine[string(node->name.c_str())] = lowered;
    }
  }

  ASSERT_NE(separate["RGBToHSVLiteral.separate"], nullptr);
  EXPECT_EQ(separate["RGBToHSVLiteral.separate"]->get_color_type(), NODE_COMBSEP_COLOR_HSV);
  EXPECT_EQ(separate["RGBToHSVLiteral.separate"]->get_color(), make_float3(0.25f, 0.5f, 0.75f));
  ASSERT_NE(combine["RGBToHSVLiteral"], nullptr);
  EXPECT_EQ(combine["RGBToHSVLiteral"]->get_color_type(), NODE_COMBSEP_COLOR_RGB);

  ASSERT_NE(separate["HSVToRGBLiteral.separate"], nullptr);
  EXPECT_EQ(separate["HSVToRGBLiteral.separate"]->get_color_type(), NODE_COMBSEP_COLOR_RGB);
  EXPECT_EQ(separate["HSVToRGBLiteral.separate"]->get_color(),
            make_float3(0.5f, 0.6666667f, 0.75f));
  ASSERT_NE(combine["HSVToRGBLiteral"], nullptr);
  EXPECT_EQ(combine["HSVToRGBLiteral"]->get_color_type(), NODE_COMBSEP_COLOR_HSV);
}

TEST(materialx_graph, lowers_colorcorrect_color3_and_color4_adjustment_chain)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node correct;
  correct.name = "ColorCorrect";
  correct.nodedef = "ND_colorcorrect_color3";
  correct.links["in"] = {"Color", "out", materialx::Type::Color3};
  correct.inputs = {{"hue", 0.125f},
                    {"saturation", 1.25f},
                    {"gamma", 1.0f},
                    {"lift", 0.2f},
                    {"gain", 1.25f},
                    {"contrast", 1.5f},
                    {"contrastpivot", 0.25f},
                    {"exposure", 2.0f}};
  correct.outputs["out"] = materialx::Type::Color3;

  materialx::Node correct4;
  correct4.name = "ColorCorrect4";
  correct4.nodedef = "ND_colorcorrect_color4";
  correct4.float4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  correct4.inputs = {{"hue", 0.25f},
                     {"saturation", 0.75f},
                     {"gamma", 1.0f},
                     {"lift", 0.1f},
                     {"gain", 1.5f},
                     {"contrast", 2.0f},
                     {"contrastpivot", 0.75f},
                     {"exposure", -1.0f}};
  correct4.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract_alpha;
  extract_alpha.name = "ExtractAlpha";
  extract_alpha.nodedef = "ND_extract_color4";
  extract_alpha.links["in"] = {"ColorCorrect4", "out", materialx::Type::Color4};
  extract_alpha.int_inputs["index"] = 3;
  extract_alpha.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, correct, correct4, extract_alpha}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["ColorCorrect.hsv.input"]), nullptr);
  EXPECT_EQ(dynamic_cast<SeparateColorNode *>(lowered["ColorCorrect.hsv.input"])->get_color_type(),
            NODE_COMBSEP_COLOR_HSV);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["ColorCorrect.hsv.hue"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect.hsv.hue"])->get_math_type(),
            NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect.hsv.hue"])->get_value2(), 0.125f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["ColorCorrect.hsv.hue.fract"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect.hsv.hue.fract"])->get_math_type(),
            NODE_MATH_FRACTION);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(lowered["ColorCorrect.hsv"]), nullptr);
  EXPECT_EQ(dynamic_cast<CombineColorNode *>(lowered["ColorCorrect.hsv"])->get_color_type(),
            NODE_COMBSEP_COLOR_HSV);
  EXPECT_EQ(dynamic_cast<MixNode *>(lowered["ColorCorrect.saturate"]), nullptr)
      << "MaterialX colorcorrect/saturate must not use the legacy MixNode, which clamps Fac";
  ASSERT_NE(dynamic_cast<MixColorNode *>(lowered["ColorCorrect.saturate"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MixColorNode *>(lowered["ColorCorrect.saturate"])->get_fac(), 1.25f);
  EXPECT_FALSE(dynamic_cast<MixColorNode *>(lowered["ColorCorrect.saturate"])->get_use_clamp());
  EXPECT_FALSE(dynamic_cast<MixColorNode *>(lowered["ColorCorrect.saturate"])->get_use_clamp_result());
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["ColorCorrect.saturate.luminance"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["ColorCorrect.saturate.luminance"])->get_vector2(),
            make_float3(0.2722287f, 0.6740818f, 0.0536895f));
  ASSERT_NE(dynamic_cast<GammaNode *>(lowered["ColorCorrect.gamma"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<GammaNode *>(lowered["ColorCorrect.gamma"])->get_gamma(), 1.0f);
  ASSERT_NE(dynamic_cast<MixNode *>(lowered["ColorCorrect.lift_mult"]), nullptr);
  EXPECT_EQ(dynamic_cast<MixNode *>(lowered["ColorCorrect.lift_mult"])->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(dynamic_cast<MixNode *>(lowered["ColorCorrect.lift_mult"])->get_color2(), make_float3(0.8f));
  ASSERT_NE(dynamic_cast<MixNode *>(lowered["ColorCorrect.gain"]), nullptr);
  EXPECT_EQ(dynamic_cast<MixNode *>(lowered["ColorCorrect.gain"])->get_color2(), make_float3(1.25f));
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["ColorCorrect.contrast.input"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(lowered["ColorCorrect.contrast"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["ColorCorrect.contrast.Red.subtract"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect.contrast.Red.subtract"])->get_math_type(),
            NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect.contrast.Red.subtract"])->get_value2(),
                  0.25f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["ColorCorrect.contrast.Red.multiply"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect.contrast.Red.multiply"])->get_value2(),
                  1.5f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["ColorCorrect.contrast.Red"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect.contrast.Red"])->get_value2(),
                  0.25f);
  ASSERT_NE(dynamic_cast<MixNode *>(lowered["ColorCorrect"]), nullptr);
  EXPECT_EQ(dynamic_cast<MixNode *>(lowered["ColorCorrect"])->get_color2(), make_float3(4.0f));
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["ColorCorrect4.Alpha"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["ColorCorrect4.Alpha"])->get_value1(), 0.4f);
  EXPECT_TRUE(materialx::validate({{color, correct, correct4, extract_alpha}}));
}

TEST(materialx_graph, lowers_colorcorrect_nonunit_gamma_with_materialx_signed_range)
{
  materialx::Node correct;
  correct.name = "ColorCorrectGamma";
  correct.nodedef = "ND_colorcorrect_color3";
  correct.color3_inputs["in"] = make_float3(-0.25f, 0.25f, 1.0f);
  correct.inputs = {{"hue", 0.0f},
                    {"saturation", 1.0f},
                    {"gamma", 2.0f},
                    {"lift", 0.0f},
                    {"gain", 1.0f},
                    {"contrast", 1.0f},
                    {"contrastpivot", 0.5f},
                    {"exposure", 0.0f}};
  correct.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{correct}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  EXPECT_EQ(dynamic_cast<GammaNode *>(lowered["ColorCorrectGamma.gamma"]), nullptr)
      << "MaterialX gamma must not use Cycles' clamping GammaNode";
  ASSERT_NE(dynamic_cast<CombineColorNode *>(lowered["ColorCorrectGamma.gamma"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["ColorCorrectGamma.gamma.separate"]), nullptr);
  for (const char *channel : {"Red", "Green", "Blue"}) {
    const string prefix = string("ColorCorrectGamma.gamma.") + channel;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[prefix + ".abs"]), nullptr) << channel;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[prefix + ".power"]), nullptr) << channel;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[prefix + ".sign"]), nullptr) << channel;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[prefix]), nullptr) << channel;
    EXPECT_EQ(dynamic_cast<MathNode *>(lowered[prefix + ".abs"])->get_math_type(),
              NODE_MATH_ABSOLUTE) << channel;
    EXPECT_EQ(dynamic_cast<MathNode *>(lowered[prefix + ".power"])->get_math_type(),
              NODE_MATH_POWER) << channel;
    EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered[prefix + ".power"])->get_value2(), 0.5f)
        << channel;
    EXPECT_EQ(dynamic_cast<MathNode *>(lowered[prefix + ".sign"])->get_math_type(), NODE_MATH_SIGN)
        << channel;
    EXPECT_EQ(dynamic_cast<MathNode *>(lowered[prefix])->get_math_type(), NODE_MATH_MULTIPLY)
        << channel;
  }
}

TEST(materialx_graph, lowers_measured_colorcorrect_literal_samples_without_alpha_drift)
{
  /* Regression coverage for the measured ADJUSTMENT_COLORCORRECT2 sample that
   * used every scalar control at once.  Earlier failures either collapsed RGB
   * to black on the non-unit gamma path or added Cycles' default MathNode 0.5 to
   * Color4 alpha.  lower() cannot be rendered here, so assert the native graph
   * carries the exact literal controls and preserves Color4 alpha as +0.0. */
  materialx::Node color3;
  color3.name = "MeasuredColorCorrect3";
  color3.nodedef = "ND_colorcorrect_color3";
  color3.color3_inputs["in"] = make_float3(0.1f, 0.4f, 0.8f);
  color3.inputs = {{"hue", -0.2f},
                   {"saturation", 1.5f},
                   {"gamma", 0.5f},
                   {"lift", -0.1f},
                   {"gain", 0.75f},
                   {"contrast", 0.8f},
                   {"contrastpivot", 0.25f},
                   {"exposure", 1.0f}};
  color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4 = color3;
  color4.name = "MeasuredColorCorrect4";
  color4.nodedef = "ND_colorcorrect_color4";
  color4.color3_inputs.clear();
  color4.float4_inputs["in"] = make_float4(0.1f, 0.4f, 0.8f, 0.7f);
  color4.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color3, color4}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  for (const char *name : {"MeasuredColorCorrect3", "MeasuredColorCorrect4"}) {
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[string(name) + ".hsv.hue"]), nullptr) << name;
    EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered[string(name) + ".hsv.hue"])->get_value2(),
                    -0.2f)
        << name;
    ASSERT_NE(dynamic_cast<MixColorNode *>(lowered[string(name) + ".saturate"]), nullptr) << name;
    EXPECT_FLOAT_EQ(dynamic_cast<MixColorNode *>(lowered[string(name) + ".saturate"])->get_fac(),
                    1.5f)
        << name;
    EXPECT_EQ(dynamic_cast<GammaNode *>(lowered[string(name) + ".gamma"]), nullptr)
        << name << " must use signed MaterialX range gamma, not Cycles GammaNode";
    ASSERT_NE(dynamic_cast<CombineColorNode *>(lowered[string(name) + ".gamma"]), nullptr)
        << name;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[string(name) + ".gamma.Red.power"]), nullptr)
        << name;
    EXPECT_FLOAT_EQ(
        dynamic_cast<MathNode *>(lowered[string(name) + ".gamma.Red.power"])->get_value2(),
        2.0f)
        << name;
    ASSERT_NE(dynamic_cast<MixNode *>(lowered[string(name) + ".lift_mult"]), nullptr) << name;
    EXPECT_EQ(dynamic_cast<MixNode *>(lowered[string(name) + ".lift_mult"])->get_color2(),
              make_float3(1.1f))
        << name;
    ASSERT_NE(dynamic_cast<MixNode *>(lowered[string(name) + ".gain"]), nullptr) << name;
    EXPECT_EQ(dynamic_cast<MixNode *>(lowered[string(name) + ".gain"])->get_color2(),
              make_float3(0.75f))
        << name;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[string(name) + ".contrast.Red.multiply"]), nullptr)
        << name;
    EXPECT_FLOAT_EQ(
        dynamic_cast<MathNode *>(lowered[string(name) + ".contrast.Red.multiply"])->get_value2(),
        0.8f)
        << name;
    ASSERT_NE(dynamic_cast<MixNode *>(lowered[name]), nullptr) << name;
    EXPECT_EQ(dynamic_cast<MixNode *>(lowered[name])->get_color2(), make_float3(2.0f)) << name;
  }

  auto *alpha = dynamic_cast<MathNode *>(lowered["MeasuredColorCorrect4.Alpha"]);
  ASSERT_NE(alpha, nullptr);
  EXPECT_FLOAT_EQ(alpha->get_value1(), 0.7f);
  EXPECT_FLOAT_EQ(alpha->get_value2(), 0.0f);
}

TEST(materialx_graph, lowers_saturate_color3_and_color4_with_luminance_mix)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node saturate;
  saturate.name = "Saturate";
  saturate.nodedef = "ND_saturate_color3";
  saturate.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  saturate.inputs["amount"] = 1.35f;
  saturate.color3_inputs["lumacoeffs"] = make_float3(0.2126f, 0.7152f, 0.0722f);
  saturate.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4;
  color4.name = "Color4";
  color4.nodedef = "ND_constant_color4";
  color4.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node saturate4;
  saturate4.name = "Saturate4";
  saturate4.nodedef = "ND_saturate_color4";
  saturate4.links["in"] = {"Color4", "out", materialx::Type::Color4};
  saturate4.inputs["amount"] = 0.75f;
  saturate4.color3_inputs["lumacoeffs"] = make_float3(0.2722287f, 0.6740818f, 0.0536895f);
  saturate4.outputs["out"] = materialx::Type::Color4;

  materialx::Node literal_saturate4;
  literal_saturate4.name = "LiteralSaturate4";
  literal_saturate4.nodedef = "ND_saturate_color4";
  literal_saturate4.float4_inputs["in"] = make_float4(0.4f, 0.5f, 0.6f, 0.25f);
  literal_saturate4.inputs["amount"] = 0.5f;
  literal_saturate4.color3_inputs["lumacoeffs"] = make_float3(0.2722287f, 0.6740818f, 0.0536895f);
  literal_saturate4.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract_alpha;
  extract_alpha.name = "ExtractAlpha";
  extract_alpha.nodedef = "ND_extract_color4";
  extract_alpha.links["in"] = {"Saturate4", "out", materialx::Type::Color4};
  extract_alpha.int_inputs["index"] = 3;
  extract_alpha.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, saturate, color4, saturate4, literal_saturate4, extract_alpha}},
                               &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Saturate.luminance"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Saturate.luminance"])->get_math_type(),
            NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Saturate.luminance"])->get_vector2(),
            make_float3(0.2126f, 0.7152f, 0.0722f));
  EXPECT_EQ(dynamic_cast<MixNode *>(lowered["Saturate"]), nullptr)
      << "MaterialX saturate must not use the legacy MixNode, which clamps Fac";
  ASSERT_NE(dynamic_cast<MixColorNode *>(lowered["Saturate"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MixColorNode *>(lowered["Saturate"])->get_fac(), 1.35f);
  EXPECT_FALSE(dynamic_cast<MixColorNode *>(lowered["Saturate"])->get_use_clamp());
  EXPECT_FALSE(dynamic_cast<MixColorNode *>(lowered["Saturate"])->get_use_clamp_result());
  EXPECT_EQ(dynamic_cast<MixColorNode *>(lowered["Saturate"])->get_b(),
            make_float3(0.2f, 0.4f, 0.6f));
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Saturate4.Alpha"]), nullptr);
  ASSERT_NE(lowered["Saturate4.Alpha"]->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Saturate4.Alpha"])->get_value2(), 0.0f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["LiteralSaturate4.Alpha"]), nullptr);
  EXPECT_EQ(lowered["LiteralSaturate4.Alpha"]->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["LiteralSaturate4.Alpha"])->get_value1(), 0.25f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["LiteralSaturate4.Alpha"])->get_value2(), 0.0f);
}

TEST(materialx_graph, lowers_color4_adjustment_hsv_and_luminance_forms)
{
  /* MaterialX stdlib_defs.mtlx declares ND_rgbtohsv_color4,
   * ND_hsvtorgb_color4, and ND_luminance_color4 in nodegroup="adjustment".
   * The real genglsl implementations use RGB-only HSV conversion with
   * alpha fixed to 1.0, and luminance_color4 as dot(in.rgb, lumacoeffs)
   * replicated to RGB while preserving input alpha. */
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color4";
  color.float4_inputs["value"] = make_float4(0.2f, 0.4f, 0.6f, 0.8f);
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node rgb_to_hsv;
  rgb_to_hsv.name = "RGBToHSV";
  rgb_to_hsv.nodedef = "ND_rgbtohsv_color4";
  rgb_to_hsv.links["in"] = {"Color", "out", materialx::Type::Color4};
  rgb_to_hsv.outputs["out"] = materialx::Type::Color4;

  materialx::Node hsv_to_rgb;
  hsv_to_rgb.name = "HSVToRGB";
  hsv_to_rgb.nodedef = "ND_hsvtorgb_color4";
  hsv_to_rgb.links["in"] = {"RGBToHSV", "out", materialx::Type::Color4};
  hsv_to_rgb.outputs["out"] = materialx::Type::Color4;

  materialx::Node luminance;
  luminance.name = "Luminance";
  luminance.nodedef = "ND_luminance_color4";
  luminance.links["in"] = {"HSVToRGB", "out", materialx::Type::Color4};
  luminance.color3_inputs["lumacoeffs"] = make_float3(0.2126f, 0.7152f, 0.0722f);
  luminance.outputs["out"] = materialx::Type::Color4;

  materialx::Node extract_alpha;
  extract_alpha.name = "ExtractAlpha";
  extract_alpha.nodedef = "ND_extract_color4";
  extract_alpha.links["in"] = {"Luminance", "out", materialx::Type::Color4};
  extract_alpha.int_inputs["index"] = 3;
  extract_alpha.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, rgb_to_hsv, hsv_to_rgb, luminance, extract_alpha}},
                               &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<CombineColorNode *>(lowered["RGBToHSV"]), nullptr);
  EXPECT_EQ(dynamic_cast<CombineColorNode *>(lowered["RGBToHSV"])->get_color_type(),
            NODE_COMBSEP_COLOR_RGB);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["RGBToHSV.Alpha"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["RGBToHSV.Alpha"])->get_value1(), 1.0f);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(lowered["HSVToRGB"]), nullptr);
  EXPECT_EQ(dynamic_cast<CombineColorNode *>(lowered["HSVToRGB"])->get_color_type(),
            NODE_COMBSEP_COLOR_HSV);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["HSVToRGB.Alpha"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["HSVToRGB.Alpha"])->get_value1(), 1.0f);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Luminance.luminance"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Luminance.luminance"])->get_math_type(),
            NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Luminance.luminance"])->get_vector2(),
            make_float3(0.2126f, 0.7152f, 0.0722f));
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Luminance.Alpha"]), nullptr);
  ASSERT_NE(lowered["Luminance.Alpha"]->input("Value1")->link, nullptr);
}

TEST(materialx_graph, unpremult_color4_consumer_divides_nonzero_tiny_alpha_exactly)
{
  /* GLSL/OSL unpremult preserves RGB only when alpha == 0. Tiny nonzero
   * alpha is not transparent-zero; W is an independent scalar observation. */
  for (const bool linked : {false, true}) {
    for (const bool zero_alpha : {false, true}) {
      for (const bool observe_alpha : {false, true}) {
        SCOPED_TRACE(linked ? "linked Color4" : "literal Color4");
        SCOPED_TRACE(zero_alpha ? "zero alpha" : "exact alpha 2^-24");
        SCOPED_TRACE(observe_alpha ? "alpha sidecar" : "RGB consumer");
        const float alpha = zero_alpha ? 0.0f : 0x1p-24f;
        const float4 input = zero_alpha ? make_float4(2.0f, 3.0f, 4.0f, 0.0f) :
                                         make_float4(0x1p-23f, 3.0f * 0x1p-24f,
                                                     0x1p-22f, alpha);
        materialx::Graph source;
        materialx::Node color;
        color.name = "TinyAlphaSource";
        color.nodedef = "ND_constant_color4";
        color.float4_inputs["value"] = input;
        color.outputs["out"] = materialx::Type::Color4;
        materialx::Node unpremult;
        unpremult.name = "TinyAlphaUnpremult";
        unpremult.nodedef = "ND_unpremult_color4";
        unpremult.outputs["out"] = materialx::Type::Color4;
        if (linked) {
          source.nodes.push_back(color);
          unpremult.links["in"] = {color.name, "out", materialx::Type::Color4};
        }
        else {
          unpremult.float4_inputs["in"] = input;
        }
        source.nodes.push_back(unpremult);
        materialx::Node observed;
        observed.name = "TinyAlphaObserved";
        observed.outputs["out"] = materialx::Type::Color3;
        if (observe_alpha) {
          materialx::Node extract;
          extract.name = "TinyAlphaExtract";
          extract.nodedef = "ND_extract_color4";
          extract.int_inputs["index"] = 3;
          extract.links["in"] = {unpremult.name, "out", materialx::Type::Color4};
          extract.outputs["out"] = materialx::Type::Float;
          source.nodes.push_back(extract);
          observed.nodedef = "ND_convert_float_color3";
          observed.links["in"] = {extract.name, "out", materialx::Type::Float};
        }
        else {
          observed.nodedef = "ND_convert_color4_color3";
          observed.links["in"] = {unpremult.name, "out", materialx::Type::Color4};
        }
        source.nodes.push_back(observed);
        materialx::Node surface;
        surface.name = "TinyAlphaSurface";
        surface.nodedef = "ND_surface_unlit";
        surface.inputs["emission"] = 1.0f;
        surface.links["emission_color"] = {observed.name, "out", materialx::Type::Color3};
        surface.outputs["out"] = materialx::Type::SurfaceShader;
        source.nodes.push_back(surface);
        BaseContractFoldGraph graph;
        string error;
        ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
        std::unordered_map<string, ShaderNode *> nodes;
        EmissionNode *emission = nullptr;
        for (ShaderNode *node : graph.nodes) {
          nodes[node->name.string()] = node;
          if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
            ASSERT_EQ(emission, nullptr);
            emission = candidate;
          }
        }
        auto *alpha_node = dynamic_cast<MathNode *>(nodes[unpremult.name + ".Alpha"]);
        ASSERT_NE(alpha_node, nullptr);
        if (linked) {
          auto *source_alpha = dynamic_cast<ValueNode *>(nodes[color.name + ".Alpha"]);
          ASSERT_NE(source_alpha, nullptr);
          EXPECT_EQ(alpha_node->input("Value1")->link, source_alpha->output("Value"));
          auto *separate = dynamic_cast<SeparateColorNode *>(nodes[unpremult.name + ".input"]);
          ASSERT_NE(separate, nullptr);
          ASSERT_NE(separate->input("Color")->link, nullptr);
        }
        ASSERT_NE(emission, nullptr);
        ASSERT_NE(emission->input("Color")->link, nullptr);
        ASSERT_NE(graph.output()->input("Surface")->link, nullptr);
        graph.fold_constants();
        ASSERT_EQ(emission->input("Color")->link, nullptr);
        const float3 expected = observe_alpha ? make_float3(alpha, alpha, alpha) :
                                               make_float3(2.0f, 3.0f, 4.0f);
        EXPECT_EQ(emission->get_color().x, expected.x);
        EXPECT_EQ(emission->get_color().y, expected.y);
        EXPECT_EQ(emission->get_color().z, expected.z);
      }
    }
  }
}

CCL_NAMESPACE_END
