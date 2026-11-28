/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* COMPOSITING family lowering tests, moved verbatim from
 * materialx_graph_test.cpp (phase 3.1 step-16 test carve-out):
 * mix variants, blend modes, burn/dodge and inside/outside masks
 * (the color4 variants exercised alongside their scalar/vector
 * twins stay in these tests; the lowering they exercise lives in
 * lower_color4_mix.cpp / lower_color4_composite.cpp). Suite names
 * are unchanged so printed test names stay stable. */
#include "testing/testing.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "materialx/authority.h"
#include "materialx/graph.h"
#include "kernel/svm/noisetex.h"
#include "kernel/svm/voronoi.h"
#include "kernel/svm/white_noise.h"
#include "kernel/svm/materialx_blackbody.h"
#include "kernel/svm/materialx_cellnoise.h"
#include "kernel/svm/materialx_heighttonormal.h"
#include "kernel/svm/materialx_math.h"
#include "kernel/svm/materialx_noise.h"
#include "kernel/svm/map_range.h"
#include "kernel/svm/math.h"
#include "kernel/svm/color_util.h"
#include "device/device.h"
#include "scene/constant_fold.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "util/color.h"
#include "util/colorspace.h"
#include "util/image_metadata.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

ShaderNode *materialx_divide_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}
void expect_materialx_color3_divide(ShaderGraph &graph, const string &name,
                                    bool scalar, ShaderOutput *first, ShaderOutput *second,
                                    const float3 a, const float3 b)
{
  auto *combine = dynamic_cast<CombineColorNode *>(materialx_divide_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  auto *left = dynamic_cast<SeparateColorNode *>(materialx_divide_named_node(graph, name + ".first"));
  ASSERT_NE(left, nullptr);
  EXPECT_EQ(left->input("Color")->link, first);
  auto *right = scalar ? nullptr : dynamic_cast<SeparateColorNode *>(
      materialx_divide_named_node(graph, name + ".second"));
  if (!scalar) { ASSERT_NE(right, nullptr); EXPECT_EQ(right->input("Color")->link, second); }
  int i = 0;
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, name + "." + channel));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
    EXPECT_EQ(combine->input(channel)->link, math->output("Value"));
    EXPECT_EQ(math->input("Value1")->link, first ? left->output(channel) : nullptr);
    EXPECT_EQ(math->input("Value2")->link,
              second ? (scalar ? second : right->output(channel)) : nullptr);
    if (!first) EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? a.x : i == 1 ? a.y : a.z);
    if (!second) EXPECT_FLOAT_EQ(math->get_value2(), scalar ? b.x : i == 0 ? b.x : i == 1 ? b.y : b.z);
    ++i;
  }
}

ShaderNode *materialx_multiply_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}
void expect_materialx_color3_multiply(ShaderGraph &graph, const string &name,
                                    bool scalar, ShaderOutput *first, ShaderOutput *second,
                                    const float3 a, const float3 b)
{
  auto *combine = dynamic_cast<CombineColorNode *>(materialx_multiply_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  auto *left = dynamic_cast<SeparateColorNode *>(materialx_multiply_named_node(graph, name + ".first"));
  ASSERT_NE(left, nullptr);
  EXPECT_EQ(left->input("Color")->link, first);
  auto *right = scalar ? nullptr : dynamic_cast<SeparateColorNode *>(
      materialx_multiply_named_node(graph, name + ".second"));
  if (!scalar) { ASSERT_NE(right, nullptr); EXPECT_EQ(right->input("Color")->link, second); }
  int i = 0;
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(graph, name + "." + channel));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
    EXPECT_EQ(combine->input(channel)->link, math->output("Value"));
    EXPECT_EQ(math->input("Value1")->link, first ? left->output(channel) : nullptr);
    EXPECT_EQ(math->input("Value2")->link,
              second ? (scalar ? second : right->output(channel)) : nullptr);
    if (!first) EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? a.x : i == 1 ? a.y : a.z);
    if (!second) EXPECT_FLOAT_EQ(math->get_value2(), scalar ? b.x : i == 0 ? b.x : i == 1 ? b.y : b.z);
    ++i;
  }
}

void expect_materialx_color3_component_edge(ShaderGraph &graph, const string &name,
                                    bool scalar, ShaderOutput *first, ShaderOutput *second,
                                    const float3 a, const float3 b, NodeMathType operation)
{
  auto *combine = dynamic_cast<CombineColorNode *>(materialx_multiply_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  auto *left = dynamic_cast<SeparateColorNode *>(materialx_multiply_named_node(graph, name + ".first"));
  ASSERT_NE(left, nullptr);
  EXPECT_EQ(left->input("Color")->link, first);
  auto *right = scalar ? nullptr : dynamic_cast<SeparateColorNode *>(
      materialx_multiply_named_node(graph, name + ".second"));
  if (!scalar) { ASSERT_NE(right, nullptr); EXPECT_EQ(right->input("Color")->link, second); }
  int i = 0;
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(graph, name + "." + channel));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), operation);
    EXPECT_EQ(combine->input(channel)->link, math->output("Value"));
    EXPECT_EQ(math->input("Value1")->link, first ? left->output(channel) : nullptr);
    EXPECT_EQ(math->input("Value2")->link,
              second ? (scalar ? second : right->output(channel)) : nullptr);
    if (!first) EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? a.x : i == 1 ? a.y : a.z);
    if (!second) EXPECT_FLOAT_EQ(math->get_value2(), scalar ? b.x : i == 0 ? b.x : i == 1 ? b.y : b.z);
    ++i;
  }
}

/* FA lowering must retain each input component and the original scalar factor. */
void expect_materialx_vector_color_connection(ShaderInput *consumer, ShaderOutput *producer)
{
  ASSERT_NE(consumer->link, nullptr);
  auto *convert = dynamic_cast<ConvertNode *>(consumer->link->parent);
  ASSERT_NE(convert, nullptr);
  EXPECT_EQ(convert->special_type, SHADER_SPECIAL_TYPE_AUTOCONVERT);
  ASSERT_EQ(convert->inputs.size(), 1);
  ASSERT_EQ(convert->outputs.size(), 1);
  EXPECT_EQ(convert->inputs[0]->type(), SocketType::VECTOR);
  EXPECT_EQ(convert->outputs[0]->type(), SocketType::COLOR);
  EXPECT_EQ(convert->inputs[0]->link, producer);
  EXPECT_EQ(consumer->link, convert->outputs[0]);
}

void expect_materialx_vector_fa_multiply(ShaderGraph &graph, const string &name,
                                       const string &input_name, const int width,
                                       const float factor, const string &factor_source = "")
{
  auto *combine = dynamic_cast<CombineXYZNode *>(materialx_multiply_named_node(graph, name));
  auto *separate = dynamic_cast<SeparateXYZNode *>(materialx_multiply_named_node(graph, name + ".first"));
  ShaderNode *input = materialx_multiply_named_node(graph, input_name);
  ASSERT_NE(combine, nullptr);
  ASSERT_NE(separate, nullptr);
  ASSERT_NE(input, nullptr);
  expect_materialx_vector_color_connection(separate->input("Vector"), input->output("Vector"));
  for (int i = 0; i < width; ++i) {
    const char *axis = i == 0 ? "X" : i == 1 ? "Y" : "Z";
    auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(graph, name + "." + axis));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
    EXPECT_EQ(math->input("Value1")->link, separate->output(axis));
    if (factor_source.empty()) {
      EXPECT_EQ(math->input("Value2")->link, nullptr);
      EXPECT_FLOAT_EQ(math->get_value2(), factor);
    }
    else {
      auto *scalar = dynamic_cast<ValueNode *>(materialx_multiply_named_node(graph, factor_source));
      ASSERT_NE(scalar, nullptr);
      EXPECT_FLOAT_EQ(scalar->get_value(), factor);
      EXPECT_EQ(math->input("Value2")->link, scalar->output("Value"));
    }
    EXPECT_EQ(combine->input(axis)->link, math->output("Value"));
  }
  if (width == 2) {
    EXPECT_EQ(combine->input("Z")->link, nullptr);
    EXPECT_FLOAT_EQ(combine->get_z(), 0.0f);
  }
}

/* Accurate MaterialX round is a source-preserving primitive graph. Check the
 * actual linked component result, rather than the retired native ROUND opcode. */
void expect_accurate_materialx_round_component(MathNode *result)
{
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->get_math_type(), NODE_MATH_ADD);
  ASSERT_NE(result->input("Value1")->link, nullptr);
  ASSERT_NE(result->input("Value2")->link, nullptr);
  MathNode *floor = dynamic_cast<MathNode *>(result->input("Value1")->link->parent);
  MathNode *step = dynamic_cast<MathNode *>(result->input("Value2")->link->parent);
  ASSERT_NE(floor, nullptr);
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(result->input("Value1")->link, floor->output("Value"));
  EXPECT_EQ(result->input("Value2")->link, step->output("Value"));
  EXPECT_EQ(floor->name.string(), result->name.string() + ".nearest.floor");
  EXPECT_EQ(step->name.string(), result->name.string() + ".nearest.step");
  EXPECT_EQ(floor->get_math_type(), NODE_MATH_FLOOR);
  EXPECT_EQ(step->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(step->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(step->get_value1(), 1.0f);
  ASSERT_NE(step->input("Value2")->link, nullptr);
  MathNode *below = dynamic_cast<MathNode *>(step->input("Value2")->link->parent);
  ASSERT_NE(below, nullptr);
  EXPECT_EQ(step->input("Value2")->link, below->output("Value"));
  EXPECT_EQ(below->name.string(), result->name.string() + ".nearest.below_half");
  EXPECT_EQ(below->get_math_type(), NODE_MATH_LESS_THAN);
  EXPECT_EQ(below->input("Value2")->link, nullptr);
  EXPECT_FLOAT_EQ(below->get_value2(), 0.5f);
  ASSERT_NE(below->input("Value1")->link, nullptr);
  MathNode *fraction = dynamic_cast<MathNode *>(below->input("Value1")->link->parent);
  ASSERT_NE(fraction, nullptr);
  EXPECT_EQ(below->input("Value1")->link, fraction->output("Value"));
  EXPECT_EQ(fraction->name.string(), result->name.string() + ".nearest.fraction");
  EXPECT_EQ(fraction->get_math_type(), NODE_MATH_FRACTION);
  EXPECT_EQ(floor->input("Value1")->link, fraction->input("Value1")->link);
  EXPECT_FLOAT_EQ(floor->get_value1(), fraction->get_value1());
  EXPECT_FLOAT_EQ(floor->get_value1(), result->get_value1());
}

class TemporaryImage {
 public:
  TemporaryImage()
      : path_(std::filesystem::temp_directory_path() / "cycles_materialx_graph_test.ppm")
  {
    std::ofstream file(path_, std::ios::binary);
    file << "P6\n1 1\n255\n";
    const char pixel[] = {0, static_cast<char>(255), 0};
    file.write(pixel, sizeof(pixel));
  }

  ~TemporaryImage()
  {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  string path() const
  {
    return path_.string();
  }

 private:
  std::filesystem::path path_;
};

}  // namespace




TEST(materialx_graph, lowers_unclamped_mix_float_color3_and_vector3_to_native_arithmetic)
{
  materialx::Node scalar_mix;
  scalar_mix.name = "ScalarMix";
  scalar_mix.nodedef = "ND_mix_float";
  scalar_mix.inputs = {{"bg", 2.0f}, {"fg", 6.0f}, {"mix", -0.5f}};
  scalar_mix.outputs["out"] = materialx::Type::Float;

  materialx::Node background;
  background.name = "Background";
  background.nodedef = "ND_constant_color3";
  background.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  background.outputs["out"] = materialx::Type::Color3;
  materialx::Node foreground = background;
  foreground.name = "Foreground";
  foreground.color3_inputs["value"] = make_float3(0.4f, 0.5f, 0.6f);
  materialx::Node color_mix;
  color_mix.name = "ColorMix";
  color_mix.nodedef = "ND_mix_color3";
  color_mix.links["bg"] = {"Background", "out", materialx::Type::Color3};
  color_mix.links["fg"] = {"Foreground", "out", materialx::Type::Color3};
  color_mix.links["mix"] = {"ScalarMix", "out", materialx::Type::Float};
  color_mix.outputs["out"] = materialx::Type::Color3;

  materialx::Node vector_background;
  vector_background.name = "VectorBackground";
  vector_background.nodedef = "ND_constant_vector3";
  vector_background.vector3_inputs["value"] = make_float3(1.0f, 2.0f, 3.0f);
  vector_background.outputs["out"] = materialx::Type::Vector3;
  materialx::Node vector_foreground = vector_background;
  vector_foreground.name = "VectorForeground";
  vector_foreground.vector3_inputs["value"] = make_float3(4.0f, 5.0f, 6.0f);
  materialx::Node vector_mix;
  vector_mix.name = "VectorMix";
  vector_mix.nodedef = "ND_mix_vector3";
  vector_mix.links["bg"] = {"VectorBackground", "out", materialx::Type::Vector3};
  vector_mix.links["fg"] = {"VectorForeground", "out", materialx::Type::Vector3};
  vector_mix.links["mix"] = {"ScalarMix", "out", materialx::Type::Float};
  vector_mix.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{scalar_mix, background, foreground, color_mix, vector_background, vector_foreground, vector_mix}},
      &graph));

  MathNode *scalar_delta = nullptr;
  MathNode *scalar_product = nullptr;
  MathNode *scalar_result = nullptr;
  CombineColorNode *color_factor = nullptr;
  CombineXYZNode *vector_factor = nullptr;
  for (ShaderNode *node : graph.nodes) {
    scalar_delta = node->name == "ScalarMix.delta" ? dynamic_cast<MathNode *>(node) : scalar_delta;
    scalar_product = node->name == "ScalarMix.product" ? dynamic_cast<MathNode *>(node) : scalar_product;
    scalar_result = node->name == "ScalarMix" ? dynamic_cast<MathNode *>(node) : scalar_result;
    color_factor = node->name == "ColorMix.factor" ? dynamic_cast<CombineColorNode *>(node) : color_factor;
    vector_factor = node->name == "VectorMix.factor" ? dynamic_cast<CombineXYZNode *>(node) : vector_factor;
  }
  ASSERT_NE(scalar_delta, nullptr);
  ASSERT_NE(scalar_product, nullptr);
  ASSERT_NE(scalar_result, nullptr);
  EXPECT_EQ(scalar_delta->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(scalar_product->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(scalar_result->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(scalar_product->get_value2(), -0.5f);
  ASSERT_NE(color_factor, nullptr);
  ASSERT_NE(vector_factor, nullptr);
  EXPECT_EQ(color_factor->input("Red")->link, scalar_result->output("Value"));
  EXPECT_EQ(vector_factor->input("X")->link, scalar_result->output("Value"));
}

TEST(materialx_graph, lowers_chained_scalar_compositing_blends_to_native_mix_modes)
{
  struct BlendCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const BlendCase cases[] = {{"Plus", "ND_plus_float", NODE_MIX_ADD},
                             {"Minus", "ND_minus_float", NODE_MIX_SUB},
                             {"Difference", "ND_difference_float", NODE_MIX_DIFF},
                             {"Screen", "ND_screen_float", NODE_MIX_SCREEN},
                             {"Overlay", "ND_overlay_float", NODE_MIX_OVERLAY}};
  materialx::Graph source;
  for (size_t index = 0; index < std::size(cases); index++) {
    materialx::Node blend;
    blend.name = cases[index].name;
    blend.nodedef = cases[index].nodedef;
    blend.inputs["bg"] = 0.2f + float(index) * 0.01f;
    blend.inputs["mix"] = 0.75f;
    if (index == 0) {
      blend.inputs["fg"] = 0.8f;
    }
    else {
      blend.links["fg"] = {cases[index - 1].name, "out", materialx::Type::Float};
    }
    blend.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(blend));
  }
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Overlay", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(std::move(surface));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MixColorNode *> blends;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *blend = dynamic_cast<MixColorNode *>(node)) {
      blends.emplace(node->name, blend);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  for (const BlendCase &test_case : cases) {
    ASSERT_NE(blends[test_case.name], nullptr) << test_case.nodedef;
    EXPECT_EQ(blends[test_case.name]->get_blend_type(), test_case.mix_type);
    EXPECT_FALSE(blends[test_case.name]->get_use_clamp());
    EXPECT_FALSE(blends[test_case.name]->get_use_clamp_result());
  }
  for (size_t index = 1; index < std::size(cases); index++) {
    EXPECT_EQ(blends[cases[index].name]->input("B")->link,
              blends[cases[index - 1].name]->output("Result"));
  }
  EXPECT_NE(principled->input("Roughness")->link, nullptr);
}

TEST(materialx_graph, lowers_scalar_burn_and_dodge_to_materialx_arithmetic)
{
  materialx::Node background;
  background.name = "Background";
  background.nodedef = "ND_constant_float";
  background.inputs["value"] = 0.4f;
  background.outputs["out"] = materialx::Type::Float;

  materialx::Node burn;
  burn.name = "Burn";
  burn.nodedef = "ND_burn_float";
  burn.inputs = {{"fg", 0.0f}, {"mix", 0.5f}};
  burn.links["bg"] = {"Background", "out", materialx::Type::Float};
  burn.outputs["out"] = materialx::Type::Float;

  materialx::Node dodge;
  dodge.name = "Dodge";
  dodge.nodedef = "ND_dodge_float";
  dodge.inputs = {{"fg", 1.0f}, {"bg", 0.6f}, {"mix", 0.25f}};
  dodge.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{background, burn, dodge}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["Burn"]), nullptr)
      << "ND_burn_float must not use Cycles blend-mode semantics";
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["Dodge"]), nullptr)
      << "ND_dodge_float must not use Cycles blend-mode semantics";
  auto *burn_result = dynamic_cast<MathNode *>(nodes["Burn"]);
  auto *dodge_result = dynamic_cast<MathNode *>(nodes["Dodge"]);
  ASSERT_NE(burn_result, nullptr);
  ASSERT_NE(dodge_result, nullptr);
  EXPECT_EQ(burn_result->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(dodge_result->get_math_type(), NODE_MATH_MULTIPLY);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Burn.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Burn.safe_denominator"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Dodge.denominator_abs"]), nullptr);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Burn.condition"])->get_value2(), 1.0e-8f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Dodge.condition"])->get_value2(), 1.0e-8f);
  EXPECT_EQ(dynamic_cast<MathNode *>(nodes["Burn.background_product"])->input("Value2")->link,
            dynamic_cast<ValueNode *>(nodes["Background"])->output("Value"));
}

TEST(materialx_graph, lowers_scalar_burn_and_dodge_measured_edge_literals)
{
  materialx::Node burn;
  burn.name = "BurnNegativeResult";
  burn.nodedef = "ND_burn_float";
  burn.inputs = {{"fg", 0.5f}, {"bg", -0.5f}, {"mix", 1.0f}};
  burn.outputs["out"] = materialx::Type::Float;

  materialx::Node dodge;
  dodge.name = "DodgeUnitForeground";
  dodge.nodedef = "ND_dodge_float";
  dodge.inputs = {{"fg", 1.0f}, {"bg", 0.6f}, {"mix", 0.25f}};
  dodge.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{burn, dodge}}, &graph));

  std::unordered_map<string, MathNode *> math;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *lowered = dynamic_cast<MathNode *>(node)) {
      math[node->name.string()] = lowered;
    }
  }

  ASSERT_NE(math["BurnNegativeResult.condition"], nullptr);
  ASSERT_NE(math["BurnNegativeResult.inverse_condition"], nullptr);
  ASSERT_NE(math["BurnNegativeResult"], nullptr);
  EXPECT_FLOAT_EQ(math["BurnNegativeResult.foreground_abs"]->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(math["BurnNegativeResult.one_minus_background"]->get_value2(), -0.5f);
  EXPECT_FLOAT_EQ(math["BurnNegativeResult.mix_product"]->get_value2(), 1.0f);
  EXPECT_EQ(math["BurnNegativeResult"]->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_NE(math["BurnNegativeResult"]->input("Value2")->link, nullptr);

  ASSERT_NE(math["DodgeUnitForeground.condition"], nullptr);
  ASSERT_NE(math["DodgeUnitForeground.inverse_condition"], nullptr);
  ASSERT_NE(math["DodgeUnitForeground"], nullptr);
  EXPECT_FLOAT_EQ(math["DodgeUnitForeground.denominator"]->get_value2(), 1.0f);
  EXPECT_FLOAT_EQ(math["DodgeUnitForeground.condition"]->get_value2(), 1.0e-8f);
  EXPECT_FLOAT_EQ(math["DodgeUnitForeground.background_product"]->get_value2(), 0.6f);
  EXPECT_EQ(math["DodgeUnitForeground"]->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_NE(math["DodgeUnitForeground"]->input("Value2")->link, nullptr);
}

TEST(materialx_graph, lowers_color3_compositing_blends_and_color_factor_mix)
{
  struct BlendCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const BlendCase cases[] = {{"Plus", "ND_plus_color3", NODE_MIX_ADD},
                             {"Minus", "ND_minus_color3", NODE_MIX_SUB},
                             {"Difference", "ND_difference_color3", NODE_MIX_DIFF},
                             {"Burn", "ND_burn_color3", NODE_MIX_BURN},
                             {"Dodge", "ND_dodge_color3", NODE_MIX_DODGE},
                             {"Screen", "ND_screen_color3", NODE_MIX_SCREEN},
                             {"Overlay", "ND_overlay_color3", NODE_MIX_OVERLAY}};
  materialx::Graph source;
  for (const auto &[name, value] :
       {std::pair{"Background", make_float3(0.2f, 0.4f, 0.6f)},
        std::pair{"Foreground", make_float3(0.8f, 0.3f, 0.1f)},
        std::pair{"ColorFactor", make_float3(0.2f, 0.5f, 0.8f)}})
  {
    materialx::Node constant;
    constant.name = name;
    constant.nodedef = "ND_constant_color3";
    constant.color3_inputs["value"] = value;
    constant.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(constant));
  }
  for (size_t index = 0; index < std::size(cases); index++) {
    materialx::Node blend;
    blend.name = cases[index].name;
    blend.nodedef = cases[index].nodedef;
    blend.links["bg"] = {index == 0 ? "Background" : cases[index - 1].name,
                         "out",
                         materialx::Type::Color3};
    blend.links["fg"] = {"Foreground", "out", materialx::Type::Color3};
    blend.inputs["mix"] = 0.25f + 0.05f * float(index);
    blend.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(blend));
  }
  materialx::Node mix;
  mix.name = "ColorFactorMix";
  mix.nodedef = "ND_mix_color3_color3";
  mix.links["bg"] = {"Overlay", "out", materialx::Type::Color3};
  mix.links["fg"] = {"Foreground", "out", materialx::Type::Color3};
  mix.links["mix"] = {"ColorFactor", "out", materialx::Type::Color3};
  mix.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(mix);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, MixColorNode *> blends;
  MixNode *product = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *blend = dynamic_cast<MixColorNode *>(node)) {
      blends.emplace(node->name, blend);
    }
    product = node->name == "ColorFactorMix.product" ? dynamic_cast<MixNode *>(node) : product;
  }
  for (size_t index = 0; index < std::size(cases); index++) {
    if (string(cases[index].nodedef) == "ND_burn_color3" ||
        string(cases[index].nodedef) == "ND_dodge_color3")
    {
      EXPECT_EQ(blends.count(cases[index].name), 0);
      continue;
    }
    ASSERT_NE(blends[cases[index].name], nullptr);
    EXPECT_EQ(blends[cases[index].name]->get_blend_type(), cases[index].mix_type);
    EXPECT_FLOAT_EQ(blends[cases[index].name]->get_fac(), 0.25f + 0.05f * float(index));
    EXPECT_FALSE(blends[cases[index].name]->get_use_clamp());
    EXPECT_FALSE(blends[cases[index].name]->get_use_clamp_result());
  }
  ASSERT_NE(product, nullptr);
  EXPECT_EQ(product->get_mix_type(), NODE_MIX_MUL);
  ASSERT_NE(product->input("Color2")->link, nullptr);
  EXPECT_EQ(product->input("Color2")->link->parent->name, "ColorFactor");
  EXPECT_EQ(std::count_if(graph.nodes.begin(),
                          graph.nodes.end(),
                          [](ShaderNode *node) {
                            return node->name == "ColorFactorMix.factor";
                          }),
            0);
}

TEST(materialx_graph, lowers_compositing_vector2_vector3_and_color4_mix_variants)
{
  /* Real MaterialX stdlib_defs.mtlx compositing mix siblings declare
   * mix(bg, fg, mix) for vector2/vector3/vector4/color4, with either float or
   * same-typed per-component factors; genosl/stdlib_genosl_impl.mtlx lines
   * IM_mix_* lower each to sourcecode="mix({{bg}}, {{fg}}, {{mix}})". */
  materialx::Graph source;

  materialx::Node scalar_factor;
  scalar_factor.name = "ScalarFactor";
  scalar_factor.nodedef = "ND_constant_float";
  scalar_factor.inputs["value"] = 0.5f;
  scalar_factor.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(scalar_factor);

  materialx::Node vector2_factor_source;
  vector2_factor_source.name = "Vector2Factor";
  vector2_factor_source.nodedef = "ND_constant_vector2";
  vector2_factor_source.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  vector2_factor_source.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(vector2_factor_source);

  materialx::Node vector3_factor_source;
  vector3_factor_source.name = "Vector3Factor";
  vector3_factor_source.nodedef = "ND_constant_vector3";
  vector3_factor_source.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  vector3_factor_source.outputs["out"] = materialx::Type::Vector3;
  source.nodes.push_back(vector3_factor_source);

  materialx::Node vector4_factor_source;
  vector4_factor_source.name = "Vector4Factor";
  vector4_factor_source.nodedef = "ND_constant_vector4";
  vector4_factor_source.vector4_inputs["value"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  vector4_factor_source.outputs["out"] = materialx::Type::Vector4;
  source.nodes.push_back(vector4_factor_source);

  materialx::Node color4_factor_source;
  color4_factor_source.name = "Color4Factor";
  color4_factor_source.nodedef = "ND_constant_color4";
  color4_factor_source.float4_inputs["value"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  color4_factor_source.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(color4_factor_source);

  materialx::Node vector2;
  vector2.name = "Vector2Mix";
  vector2.nodedef = "ND_mix_vector2";
  vector2.vector2_inputs["bg"] = make_float2(0.1f, 0.2f);
  vector2.vector2_inputs["fg"] = make_float2(0.7f, 0.8f);
  vector2.links["mix"] = {"ScalarFactor", "out", materialx::Type::Float};
  vector2.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(vector2);

  materialx::Node vector2_factor;
  vector2_factor.name = "Vector2FactorMix";
  vector2_factor.nodedef = "ND_mix_vector2_vector2";
  vector2_factor.vector2_inputs["bg"] = make_float2(0.1f, 0.2f);
  vector2_factor.vector2_inputs["fg"] = make_float2(0.7f, 0.8f);
  vector2_factor.links["mix"] = {"Vector2Factor", "out", materialx::Type::Vector2};
  vector2_factor.outputs["out"] = materialx::Type::Vector2;
  source.nodes.push_back(vector2_factor);

  materialx::Node vector3_factor;
  vector3_factor.name = "Vector3FactorMix";
  vector3_factor.nodedef = "ND_mix_vector3_vector3";
  vector3_factor.vector3_inputs["bg"] = make_float3(0.1f, 0.2f, 0.3f);
  vector3_factor.vector3_inputs["fg"] = make_float3(0.7f, 0.8f, 0.9f);
  vector3_factor.links["mix"] = {"Vector3Factor", "out", materialx::Type::Vector3};
  vector3_factor.outputs["out"] = materialx::Type::Vector3;
  source.nodes.push_back(vector3_factor);

  materialx::Node vector4;
  vector4.name = "Vector4Mix";
  vector4.nodedef = "ND_mix_vector4";
  vector4.vector4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector4.vector4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  vector4.links["mix"] = {"ScalarFactor", "out", materialx::Type::Float};
  vector4.outputs["out"] = materialx::Type::Vector4;
  source.nodes.push_back(vector4);

  materialx::Node vector4_factor;
  vector4_factor.name = "Vector4FactorMix";
  vector4_factor.nodedef = "ND_mix_vector4_vector4";
  vector4_factor.vector4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector4_factor.vector4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  vector4_factor.links["mix"] = {"Vector4Factor", "out", materialx::Type::Vector4};
  vector4_factor.outputs["out"] = materialx::Type::Vector4;
  source.nodes.push_back(vector4_factor);

  materialx::Node color4;
  color4.name = "Color4Mix";
  color4.nodedef = "ND_mix_color4";
  color4.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4.float4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  color4.links["mix"] = {"ScalarFactor", "out", materialx::Type::Float};
  color4.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(color4);

  materialx::Node color4_factor;
  color4_factor.name = "Color4FactorMix";
  color4_factor.nodedef = "ND_mix_color4_color4";
  color4_factor.float4_inputs["bg"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4_factor.float4_inputs["fg"] = make_float4(0.7f, 0.8f, 0.9f, 1.0f);
  color4_factor.links["mix"] = {"Color4Factor", "out", materialx::Type::Color4};
  color4_factor.outputs["out"] = materialx::Type::Color4;
  source.nodes.push_back(color4_factor);

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  for (const char *name : {"Vector2Mix", "Vector2FactorMix", "Vector3FactorMix", "Vector4Mix", "Vector4FactorMix"}) {
    EXPECT_TRUE(nodes.contains(name)) << name;
    if (!nodes.contains(name)) {
      continue;
    }
    auto *sum = dynamic_cast<VectorMathNode *>(nodes.at(name));
    ASSERT_NE(sum, nullptr) << name;
    EXPECT_EQ(sum->get_math_type(), NODE_VECTOR_MATH_ADD) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".product")) << name;
    if (!nodes.contains(string(name) + ".delta") || !nodes.contains(string(name) + ".product")) {
      continue;
    }
    EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes.at(string(name) + ".delta")), nullptr) << name;
    EXPECT_NE(dynamic_cast<VectorMathNode *>(nodes.at(string(name) + ".product")), nullptr) << name;
  }

  ASSERT_TRUE(nodes.contains("Vector2Mix.factor"));
  auto *vector2_factor_node = dynamic_cast<CombineXYZNode *>(nodes.at("Vector2Mix.factor"));
  ASSERT_NE(vector2_factor_node, nullptr);
  EXPECT_FLOAT_EQ(vector2_factor_node->get_z(), 0.0f);
  EXPECT_EQ(nodes.count("Vector2FactorMix.factor"), 0);
  EXPECT_EQ(nodes.count("Vector3FactorMix.factor"), 0);
  ASSERT_TRUE(nodes.contains("Vector4Mix.factor"));
  EXPECT_NE(dynamic_cast<CombineXYZNode *>(nodes.at("Vector4Mix.factor")), nullptr);
  EXPECT_EQ(nodes.count("Vector4FactorMix.factor"), 0);
  for (const char *name : {"Vector4Mix", "Vector4FactorMix"}) {
    EXPECT_TRUE(nodes.contains(string(name) + ".W")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".W.delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".W.product")) << name;
    if (nodes.contains(string(name) + ".W")) {
      EXPECT_EQ(dynamic_cast<MathNode *>(nodes.at(string(name) + ".W"))->get_math_type(),
                NODE_MATH_ADD) << name;
      EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes.at(string(name) + ".W"))->get_value2(), 0.0f)
          << name;
    }
  }

  for (const char *name : {"Color4Mix", "Color4FactorMix"}) {
    EXPECT_TRUE(nodes.contains(name)) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".Alpha")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".product")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".Alpha.delta")) << name;
    EXPECT_TRUE(nodes.contains(string(name) + ".Alpha.product")) << name;
    if (!nodes.contains(name) || !nodes.contains(string(name) + ".Alpha") ||
        !nodes.contains(string(name) + ".delta") || !nodes.contains(string(name) + ".product") ||
        !nodes.contains(string(name) + ".Alpha.delta") ||
        !nodes.contains(string(name) + ".Alpha.product"))
    {
      continue;
    }
    auto *sum = dynamic_cast<MixNode *>(nodes.at(name));
    auto *alpha_sum = dynamic_cast<MathNode *>(nodes.at(string(name) + ".Alpha"));
    ASSERT_NE(sum, nullptr) << name;
    ASSERT_NE(alpha_sum, nullptr) << name;
    EXPECT_EQ(sum->get_mix_type(), NODE_MIX_ADD) << name;
    EXPECT_EQ(alpha_sum->get_math_type(), NODE_MATH_ADD) << name;
    EXPECT_FLOAT_EQ(alpha_sum->get_value2(), 0.0f) << name;
    EXPECT_NE(dynamic_cast<MixNode *>(nodes.at(string(name) + ".delta")), nullptr) << name;
    EXPECT_NE(dynamic_cast<MixNode *>(nodes.at(string(name) + ".product")), nullptr) << name;
    EXPECT_NE(dynamic_cast<MathNode *>(nodes.at(string(name) + ".Alpha.delta")), nullptr) << name;
    EXPECT_NE(dynamic_cast<MathNode *>(nodes.at(string(name) + ".Alpha.product")), nullptr) << name;
  }
  ASSERT_TRUE(nodes.contains("Color4Mix.factor"));
  EXPECT_NE(dynamic_cast<CombineColorNode *>(nodes.at("Color4Mix.factor")), nullptr);
  EXPECT_EQ(nodes.count("Color4FactorMix.factor"), 0);
}

TEST(materialx_graph, lowers_literal_vector4_mix_values_with_selected_output_sidecar)
{
  materialx::Node scalar;
  scalar.name = "Vector4ScalarMix";
  scalar.nodedef = "ND_mix_vector4";
  scalar.vector4_inputs["bg"] = make_float4(-1.0f, 0.0f, 1.0f, 2.0f);
  scalar.vector4_inputs["fg"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  scalar.inputs["mix"] = 0.25f;
  scalar.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector;
  vector.name = "Vector4VectorMix";
  vector.nodedef = "ND_mix_vector4_vector4";
  vector.vector4_inputs["bg"] = make_float4(-1.0f, 0.0f, 1.0f, 2.0f);
  vector.vector4_inputs["fg"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  vector.vector4_inputs["mix"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  vector.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extract_w;
  extract_w.name = "Vector4ScalarMixW";
  extract_w.nodedef = "ND_extract_vector4";
  extract_w.links["in"] = {"Vector4ScalarMix", "out", materialx::Type::Vector4};
  extract_w.int_inputs["index"] = 3;
  extract_w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{scalar, vector, extract_w}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *scalar_delta = dynamic_cast<VectorMathNode *>(nodes["Vector4ScalarMix.delta"]);
  auto *scalar_product = dynamic_cast<VectorMathNode *>(nodes["Vector4ScalarMix.product"]);
  auto *scalar_sum = dynamic_cast<VectorMathNode *>(nodes["Vector4ScalarMix"]);
  auto *scalar_w = dynamic_cast<MathNode *>(nodes["Vector4ScalarMix.W"]);
  auto *vector_product = dynamic_cast<VectorMathNode *>(nodes["Vector4VectorMix.product"]);
  auto *vector_sum = dynamic_cast<VectorMathNode *>(nodes["Vector4VectorMix"]);
  auto *vector_w = dynamic_cast<MathNode *>(nodes["Vector4VectorMix.W"]);
  ASSERT_NE(scalar_delta, nullptr);
  ASSERT_NE(scalar_product, nullptr);
  ASSERT_NE(scalar_sum, nullptr);
  ASSERT_NE(scalar_w, nullptr);
  ASSERT_NE(vector_product, nullptr);
  ASSERT_NE(vector_sum, nullptr);
  ASSERT_NE(vector_w, nullptr);
  EXPECT_EQ(scalar_delta->get_vector1(), make_float3(2.0f, 3.0f, 4.0f));
  EXPECT_EQ(scalar_delta->get_vector2(), make_float3(-1.0f, 0.0f, 1.0f));
  ASSERT_NE(nodes["Vector4ScalarMix.factor"], nullptr);
  auto *scalar_factor = dynamic_cast<CombineXYZNode *>(nodes["Vector4ScalarMix.factor"]);
  ASSERT_NE(scalar_factor, nullptr);
  EXPECT_FLOAT_EQ(scalar_factor->get_x(), 0.25f);
  EXPECT_FLOAT_EQ(scalar_factor->get_y(), 0.25f);
  EXPECT_FLOAT_EQ(scalar_factor->get_z(), 0.25f);
  EXPECT_EQ(scalar_product->input("Vector1")->link, scalar_delta->output("Vector"));
  EXPECT_NE(scalar_product->input("Vector2")->link, nullptr);
  EXPECT_EQ(scalar_sum->get_vector1(), make_float3(-1.0f, 0.0f, 1.0f));
  EXPECT_FLOAT_EQ(scalar_w->get_value1(), 2.0f);
  EXPECT_FLOAT_EQ(scalar_w->get_value2(), 0.0f);
  EXPECT_EQ(vector_product->get_vector2(), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_EQ(vector_sum->get_vector1(), make_float3(-1.0f, 0.0f, 1.0f));
  EXPECT_FLOAT_EQ(vector_w->get_value1(), 2.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["Vector4VectorMix.W.product"])->get_value2(),
                  1.0f);
}

TEST(materialx_graph, rejects_invalid_color_compositing_literals_without_mutation)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (const auto &[nodedef, color_factor] :
       {std::pair{"ND_plus_color3", false}, std::pair{"ND_mix_color3_color3", true}})
  {
    materialx::Node node;
    node.name = "Invalid";
    node.nodedef = nodedef;
    node.color3_inputs["bg"] = make_float3(nan, 0.2f, 0.3f);
    node.color3_inputs["fg"] = make_float3(0.4f, 0.5f, 0.6f);
    if (color_factor) {
      node.color3_inputs["mix"] = make_float3(0.2f, 0.5f, 0.8f);
    }
    else {
      node.inputs["mix"] = 0.5f;
    }
    node.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t node_count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{node}}, &graph));
    EXPECT_EQ(graph.nodes.size(), node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission"));
  }

  for (const auto &[nodedef, wrong_type, nonfinite] :
       {std::tuple{"ND_plus_color3", true, false},
        std::tuple{"ND_plus_color3", false, true},
        std::tuple{"ND_mix_color3_color3", true, false},
        std::tuple{"ND_mix_color3_color3", false, true}})
  {
    materialx::Node node;
    node.name = "InvalidFactor";
    node.nodedef = nodedef;
    node.color3_inputs["bg"] = make_float3(0.1f, 0.2f, 0.3f);
    node.color3_inputs["fg"] = make_float3(0.4f, 0.5f, 0.6f);
    const bool expects_color = string(nodedef) == "ND_mix_color3_color3";
    const bool provide_color = wrong_type ? !expects_color : expects_color;
    if (provide_color) {
      node.color3_inputs["mix"] = make_float3(
          nonfinite ? nan : 0.2f, 0.5f, 0.8f);
    }
    else {
      node.inputs["mix"] = nonfinite ? nan : 0.5f;
    }
    node.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t node_count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{node}}, &graph));
    EXPECT_EQ(graph.nodes.size(), node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission"));
  }
}

TEST(materialx_graph, lowers_burn_and_dodge_color3_and_color4_to_materialx_arithmetic)
{
  materialx::Graph source;
  for (const auto &[name, nodedef, color4] :
       {std::tuple{"Burn", "ND_burn_color3", false},
        std::tuple{"Dodge", "ND_dodge_color3", false},
        std::tuple{"BurnColor4", "ND_burn_color4", true},
        std::tuple{"DodgeColor4", "ND_dodge_color4", true}})
  {
    materialx::Node blend;
    blend.name = name;
    blend.nodedef = nodedef;
    if (color4) {
      blend.float4_inputs["fg"] = make_float4(0.0f, 0.25f, 1.0f, 0.75f);
      blend.float4_inputs["bg"] = make_float4(0.2f, 0.4f, 0.6f, 0.5f);
      blend.outputs["out"] = materialx::Type::Color4;
    }
    else {
      blend.color3_inputs["fg"] = make_float3(0.0f, 0.25f, 1.0f);
      blend.color3_inputs["bg"] = make_float3(0.2f, 0.4f, 0.6f);
      blend.outputs["out"] = materialx::Type::Color3;
    }
    blend.inputs["mix"] = 0.5f;
    source.nodes.push_back(std::move(blend));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const char *name : {"Burn", "Dodge", "BurnColor4", "DodgeColor4"}) {
    EXPECT_EQ(std::count_if(graph.nodes.begin(),
                            graph.nodes.end(),
                            [&](ShaderNode *node) {
                              return node->name == name &&
                                     dynamic_cast<MixColorNode *>(node) != nullptr;
                            }),
              0)
        << name << " must not use Cycles blend-mode semantics";
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      if (channel[0] == 'A' && string(name).find("Color4") == string::npos) {
        continue;
      }
      const string prefix = string(name) + "." + channel + ".";
      MathNode *condition = nullptr;
      MathNode *divide = nullptr;
      MathNode *safe_denominator = nullptr;
      MathNode *mix_product = nullptr;
      MathNode *background_product = nullptr;
      MathNode *sum = nullptr;
      MathNode *result = nullptr;
      for (ShaderNode *node : graph.nodes) {
        condition = node->name == prefix + "condition" ? dynamic_cast<MathNode *>(node) :
                                                         condition;
        divide = node->name == prefix + "divide" ? dynamic_cast<MathNode *>(node) : divide;
        safe_denominator = node->name == prefix + "safe_denominator" ?
                               dynamic_cast<MathNode *>(node) :
                               safe_denominator;
        mix_product = node->name == prefix + "mix_product" ?
                          dynamic_cast<MathNode *>(node) :
                          mix_product;
        background_product = node->name == prefix + "background_product" ?
                                 dynamic_cast<MathNode *>(node) :
                                 background_product;
        sum = node->name == prefix + "sum" ? dynamic_cast<MathNode *>(node) : sum;
        result = node->name == prefix + "result" ? dynamic_cast<MathNode *>(node) : result;
      }
      ASSERT_NE(condition, nullptr);
      ASSERT_NE(divide, nullptr);
      ASSERT_NE(mix_product, nullptr);
      ASSERT_NE(background_product, nullptr);
      ASSERT_NE(sum, nullptr);
      ASSERT_NE(result, nullptr);
      EXPECT_EQ(condition->get_math_type(), NODE_MATH_LESS_THAN);
      EXPECT_FLOAT_EQ(condition->get_value2(), 1.0e-8f);
      EXPECT_EQ(divide->get_math_type(), NODE_MATH_DIVIDE);
      if (string(name).find("Burn") == 0 || string(name).find("Dodge") == 0) {
        ASSERT_NE(safe_denominator, nullptr);
        EXPECT_EQ(safe_denominator->get_math_type(), NODE_MATH_ADD);
        ASSERT_NE(divide->input("Value2")->link, nullptr);
        EXPECT_EQ(divide->input("Value2")->link->parent, safe_denominator);
        ASSERT_NE(safe_denominator->input("Value2")->link, nullptr);
        EXPECT_EQ(safe_denominator->input("Value2")->link->parent, condition);
      }
      EXPECT_EQ(mix_product->get_math_type(), NODE_MATH_MULTIPLY);
      EXPECT_FLOAT_EQ(mix_product->get_value2(), 0.5f);
      ASSERT_NE(background_product->input("Value1")->link, nullptr);
      EXPECT_FLOAT_EQ(
          static_cast<MathNode *>(background_product->input("Value1")->link->parent)->get_value2(),
          0.5f);
      EXPECT_EQ(sum->input("Value1")->link->parent, mix_product);
      EXPECT_EQ(sum->input("Value2")->link->parent, background_product);
      EXPECT_EQ(result->get_math_type(), NODE_MATH_MULTIPLY);
      EXPECT_EQ(result->input("Value1")->link->parent, sum);
      EXPECT_NE(result->input("Value2")->link, nullptr);
      EXPECT_EQ(result->input("Value2")->link->parent->name, prefix + "inverse_condition");
    }
  }

  const auto materialx_burn = [](const float fg, const float bg, const float mix) {
    return std::abs(fg) < 1.0e-8f ? 0.0f :
                                      mix * (1.0f - ((1.0f - bg) / fg)) +
                                          (1.0f - mix) * bg;
  };
  const auto materialx_dodge = [](const float fg, const float bg, const float mix) {
    return std::abs(1.0f - fg) < 1.0e-8f ?
               0.0f :
               mix * (bg / (1.0f - fg)) + (1.0f - mix) * bg;
  };
  EXPECT_FLOAT_EQ(materialx_burn(0.0f, 0.2f, 0.5f), 0.0f);
  EXPECT_FLOAT_EQ(
      materialx_burn(std::numeric_limits<float>::denorm_min(), 0.2f, 0.5f), 0.0f);
  EXPECT_NEAR(materialx_burn(0.25f, 0.4f, 0.5f), -0.5f, 1.0e-6f);
  EXPECT_FLOAT_EQ(materialx_dodge(1.0f, 0.6f, 0.5f), 0.0f);
  EXPECT_NEAR(materialx_dodge(0.25f, 0.4f, 0.5f), 0.46666667f, 1.0e-6f);
}

TEST(materialx_graph, lowers_inside_outside_float_color3_and_color4_masks)
{
  /* MaterialX stdlib_defs.mtlx declares <inside> as in * mask and <outside>
   * as in * (1 - mask) for float, color3, and color4. */
  materialx::Node inside_float;
  inside_float.name = "InsideFloat";
  inside_float.nodedef = "ND_inside_float";
  inside_float.inputs = {{"in", 0.5f}, {"mask", 0.25f}};
  inside_float.outputs["out"] = materialx::Type::Float;

  materialx::Node outside_color3;
  outside_color3.name = "OutsideColor3";
  outside_color3.nodedef = "ND_outside_color3";
  outside_color3.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  outside_color3.inputs["mask"] = 0.75f;
  outside_color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node inside_color4;
  inside_color4.name = "InsideColor4";
  inside_color4.nodedef = "ND_inside_color4";
  inside_color4.float4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  inside_color4.inputs["mask"] = 0.5f;
  inside_color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node outside_color4;
  outside_color4.name = "OutsideColor4";
  outside_color4.nodedef = "ND_outside_color4";
  outside_color4.float4_inputs["in"] = make_float4(0.2f, 0.4f, 0.6f, 0.8f);
  outside_color4.inputs["mask"] = 0.25f;
  outside_color4.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{inside_float, outside_color3, inside_color4, outside_color4}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *float_multiply = dynamic_cast<MathNode *>(nodes["InsideFloat"]);
  ASSERT_NE(float_multiply, nullptr);
  EXPECT_EQ(float_multiply->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(float_multiply->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(float_multiply->get_value2(), 0.25f);

  auto *one_minus = dynamic_cast<MathNode *>(nodes["OutsideColor3.mask"]);
  auto *color_mask = dynamic_cast<CombineColorNode *>(nodes["OutsideColor3.mask_color"]);
  auto *color_multiply = dynamic_cast<MixNode *>(nodes["OutsideColor3"]);
  ASSERT_NE(one_minus, nullptr);
  ASSERT_NE(color_mask, nullptr);
  ASSERT_NE(color_multiply, nullptr);
  EXPECT_EQ(one_minus->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(one_minus->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(one_minus->get_value2(), 0.75f);
  EXPECT_EQ(color_multiply->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(color_multiply->get_color1(), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_EQ(color_multiply->input("Color2")->link, color_mask->output("Color"));

  auto *color4_multiply = dynamic_cast<MixNode *>(nodes["InsideColor4"]);
  auto *alpha = dynamic_cast<MathNode *>(nodes["InsideColor4.Alpha"]);
  ASSERT_NE(color4_multiply, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_EQ(color4_multiply->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(color4_multiply->get_color1(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(alpha->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(alpha->get_value1(), 0.4f);
  EXPECT_FLOAT_EQ(alpha->get_value2(), 0.5f);

  auto *outside_color4_mask = dynamic_cast<MathNode *>(nodes["OutsideColor4.mask"]);
  auto *outside_color4_multiply = dynamic_cast<MixNode *>(nodes["OutsideColor4"]);
  auto *outside_alpha = dynamic_cast<MathNode *>(nodes["OutsideColor4.Alpha"]);
  ASSERT_NE(outside_color4_mask, nullptr);
  ASSERT_NE(outside_color4_multiply, nullptr);
  ASSERT_NE(outside_alpha, nullptr);
  EXPECT_EQ(outside_color4_mask->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(outside_color4_mask->get_value2(), 0.25f);
  EXPECT_EQ(outside_color4_multiply->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(outside_alpha->input("Value2")->link, outside_color4_mask->output("Value"));
}

CCL_NAMESPACE_END
