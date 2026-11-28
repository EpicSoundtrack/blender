/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

#include "materialx/graph.h"
#include "kernel/svm/math.h"
#include "scene/constant_fold.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace {
/* The same constant-fold scaffolding class as the remaining god test TU,
 * under a file-local name. */
class BaseContractFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

ShaderNode *materialx_divide_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}

/* The same round-graph evaluation scaffolding as the remaining god test TU,
 * copied file-locally. */
float materialx_round_test_scalar(ShaderOutput *output);
float3 materialx_round_test_vector(ShaderOutput *output);
float materialx_round_test_input(ShaderInput *input)
{
  return input->link ? materialx_round_test_scalar(input->link) :
                       input->parent->get_float(input->socket_type);
}
float3 materialx_round_test_vector_input(ShaderInput *input)
{
  return input->link ? materialx_round_test_vector(input->link) :
                       input->parent->get_float3(input->socket_type);
}
float3 materialx_round_test_vector(ShaderOutput *output)
{
  if (auto *value = dynamic_cast<ColorNode *>(output->parent)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<VectorMathNode *>(output->parent)) {
    float scalar = 0.0f;
    float3 vector;
    svm_vector_math(&scalar, &vector, math->get_math_type(),
                    materialx_round_test_vector_input(math->input("Vector1")),
                    materialx_round_test_vector_input(math->input("Vector2")),
                    materialx_round_test_vector_input(math->input("Vector3")),
                    materialx_round_test_input(math->input("Scale")));
    return vector;
  }
  if (auto *combine = dynamic_cast<CombineXYZNode *>(output->parent)) {
    return make_float3(materialx_round_test_input(combine->input("X")),
                       materialx_round_test_input(combine->input("Y")),
                       materialx_round_test_input(combine->input("Z")));
  }
  if (auto *combine = dynamic_cast<CombineColorNode *>(output->parent)) {
    return make_float3(materialx_round_test_input(combine->input("Red")),
                       materialx_round_test_input(combine->input("Green")),
                       materialx_round_test_input(combine->input("Blue")));
  }
  if (auto *convert = dynamic_cast<ConvertNode *>(output->parent)) {
    const auto from = convert->inputs[0]->type();
    const auto to = output->type();
    if (from == SocketType::FLOAT && to == SocketType::VECTOR) {
      /* Match ConvertNode::constant_fold and SVM NODE_CONVERT_FV scalar splat. */
      const float value = materialx_round_test_input(convert->inputs[0]);
      return make_float3(value, value, value);
    }
    if ((from == SocketType::COLOR && to == SocketType::VECTOR) ||
        (from == SocketType::VECTOR && to == SocketType::COLOR))
    {
      /* Actual Cycles color/vector adapters copy the same three components. */
      return materialx_round_test_vector_input(convert->inputs[0]);
    }
  }
  ADD_FAILURE() << "Unexpected actual vector producer in MaterialX round graph";
  return make_float3(-999.0f);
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
  if (auto *separate = dynamic_cast<SeparateXYZNode *>(output->parent)) {
    const float3 value = materialx_round_test_vector_input(separate->input("Vector"));
    return output == separate->output("X") ? value.x :
           output == separate->output("Y") ? value.y : value.z;
  }
  if (auto *separate = dynamic_cast<SeparateColorNode *>(output->parent)) {
    const float3 value = materialx_round_test_vector_input(separate->input("Color"));
    return output == separate->output("Red") ? value.x :
           output == separate->output("Green") ? value.y : value.z;
  }
  if (auto *math = dynamic_cast<VectorMathNode *>(output->parent)) {
    float scalar = 0.0f;
    float3 vector;
    svm_vector_math(&scalar, &vector, math->get_math_type(),
                    materialx_round_test_vector_input(math->input("Vector1")),
                    materialx_round_test_vector_input(math->input("Vector2")),
                    materialx_round_test_vector_input(math->input("Vector3")),
                    materialx_round_test_input(math->input("Scale")));
    return scalar;
  }
  ADD_FAILURE() << "Unexpected actual scalar producer in MaterialX round graph";
  return -999.0f;
}
}  // namespace

TEST(materialx_graph, lowers_checkerboard_color3_with_literal_texcoord)
{
  const struct {
    const char *name;
    float2 texcoord;
    float3 expected;
  } cases[] = {{"CheckerBlack", make_float2(0.05f, 0.05f), make_float3(0.0f, 0.0f, 0.0f)},
               {"CheckerWhite", make_float2(0.2f, 0.05f), make_float3(1.0f, 1.0f, 1.0f)}};

  for (const auto &test : cases) {
    materialx::Node checker;
    checker.name = test.name;
    checker.nodedef = "ND_checkerboard_color3";
    checker.color3_inputs["color1"] = make_float3(1.0f, 1.0f, 1.0f);
    checker.color3_inputs["color2"] = make_float3(0.0f, 0.0f, 0.0f);
    checker.vector2_inputs["texcoord"] = test.texcoord;
    checker.vector2_inputs["uvtiling"] = make_float2(8.0f, 8.0f);
    checker.vector2_inputs["uvoffset"] = zero_float2();
    checker.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{checker}}, &graph, &error)) << test.name << ": " << error;

    ColorNode *lowered = nullptr;
    for (ShaderNode *node : graph.nodes) {
      lowered = node->name == test.name ? dynamic_cast<ColorNode *>(node) : lowered;
    }
    ASSERT_NE(lowered, nullptr) << test.name;
    EXPECT_EQ(lowered->get_value(), test.expected) << test.name;
  }
}

TEST(materialx_graph, lowers_checkerboard_color3_with_linked_texcoord)
{
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.05f, 0.05f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node checker;
  checker.name = "Checker";
  checker.nodedef = "ND_checkerboard_color3";
  checker.color3_inputs["color1"] = make_float3(1.0f, 1.0f, 1.0f);
  checker.color3_inputs["color2"] = make_float3(0.0f, 0.0f, 0.0f);
  checker.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  checker.vector2_inputs["uvtiling"] = make_float2(8.0f, 8.0f);
  checker.vector2_inputs["uvoffset"] = zero_float2();
  checker.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{texcoord, checker}}, &graph, &error)) << error;

  MixNode *lowered = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered = node->name == "Checker" ? dynamic_cast<MixNode *>(node) : lowered;
  }
  ASSERT_NE(lowered, nullptr);
  EXPECT_EQ(lowered->get_mix_type(), NODE_MIX_BLEND);
  EXPECT_EQ(lowered->get_color1(), make_float3(0.0f, 0.0f, 0.0f));
  EXPECT_EQ(lowered->get_color2(), make_float3(1.0f, 1.0f, 1.0f));
  ASSERT_NE(lowered->input("Fac")->link, nullptr);
}

TEST(materialx_graph, lowers_measured_checkerboard_fixture_literal_samples)
{
  /* Deterministic literal-texcoord samples for the MaterialX stdlib
   * checkerboard node: the exact failure class was wrong-value
   * native lowering, not reader admission. Keep the three literal sample
   * coordinates covered by lower() so regressions cannot silently drop back to
   * the default Vector socket value. */
  const float2 samples[] = {make_float2(0.05f, 0.05f),
                            make_float2(0.05f, 0.2f),
                            make_float2(0.2f, 0.05f)};

  for (const float2 sample : samples) {
    materialx::Node checker;
    checker.name = "Checker";
    checker.nodedef = "ND_checkerboard_color3";
    checker.color3_inputs["color1"] = make_float3(1.0f, 1.0f, 1.0f);
    checker.color3_inputs["color2"] = make_float3(0.0f, 0.0f, 0.0f);
    checker.vector2_inputs["texcoord"] = sample;
    checker.vector2_inputs["uvtiling"] = make_float2(8.0f, 8.0f);
    checker.vector2_inputs["uvoffset"] = zero_float2();
    checker.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{checker}}, &graph, &error)) << error;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *constant = dynamic_cast<ColorNode *>(nodes["Checker"]);
    ASSERT_NE(constant, nullptr);
    const float parity = std::floor(sample.x * 8.0f) + std::floor(sample.y * 8.0f);
    const float value = parity - std::floor(parity / 2.0f) * 2.0f;
    EXPECT_EQ(constant->get_value(), make_float3(value, value, value));
  }
}

TEST(materialx_graph, folds_measured_checkerboard_fixture_literal_samples_to_constants)
{
  const struct {
    float2 texcoord;
    float3 expected;
  } cases[] = {{make_float2(0.05f, 0.05f), make_float3(0.0f, 0.0f, 0.0f)},
               {make_float2(0.05f, 0.2f), make_float3(1.0f, 1.0f, 1.0f)},
               {make_float2(0.2f, 0.05f), make_float3(1.0f, 1.0f, 1.0f)}};

  for (const auto &test : cases) {
    materialx::Node checker;
    checker.name = "Checker";
    checker.nodedef = "ND_checkerboard_color3";
    checker.color3_inputs["color1"] = make_float3(1.0f, 1.0f, 1.0f);
    checker.color3_inputs["color2"] = make_float3(0.0f, 0.0f, 0.0f);
    checker.vector2_inputs["texcoord"] = test.texcoord;
    checker.vector2_inputs["uvtiling"] = make_float2(8.0f, 8.0f);
    checker.vector2_inputs["uvoffset"] = zero_float2();
    checker.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{checker}}, &graph, &error)) << error;

    ColorNode *constant = nullptr;
    for (ShaderNode *node : graph.nodes) {
      constant = node->name == "Checker" ? dynamic_cast<ColorNode *>(node) : constant;
      EXPECT_NE(node->name, "Checker.modulo");
    }
    ASSERT_NE(constant, nullptr);
    EXPECT_EQ(constant->get_value(), test.expected);
  }
}

TEST(materialx_graph, folds_measured_grid_fixture_literal_samples_to_constants)
{
  const struct {
    float2 texcoord;
    float3 expected;
  } cases[] = {{make_float2(0.5f, 0.5f), make_float3(0.0f, 0.0f, 0.0f)},
               {make_float2(0.0f, 0.3f), make_float3(1.0f, 1.0f, 1.0f)},
               {make_float2(0.3f, 0.0f), make_float3(1.0f, 1.0f, 1.0f)}};

  for (const auto &test : cases) {
    materialx::Node grid;
    grid.name = "Grid";
    grid.nodedef = "ND_grid_color3";
    grid.vector2_inputs["texcoord"] = test.texcoord;
    grid.vector2_inputs["uvtiling"] = make_float2(1.0f, 1.0f);
    grid.vector2_inputs["uvoffset"] = zero_float2();
    grid.inputs["thickness"] = 0.05f;
    grid.int_inputs["staggered"] = 0;
    grid.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{grid}}, &graph, &error)) << error;

    ColorNode *constant = nullptr;
    for (ShaderNode *node : graph.nodes) {
      constant = node->name == "Grid" ? dynamic_cast<ColorNode *>(node) : constant;
      EXPECT_NE(node->name, "Grid.mask");
    }
    ASSERT_NE(constant, nullptr);
    EXPECT_EQ(constant->get_value(), test.expected);
  }
}

TEST(materialx_graph, lowers_checkerboard_color3_with_linked_colors)
{
  materialx::Node color1;
  color1.name = "White";
  color1.nodedef = "ND_constant_color3";
  color1.color3_inputs["value"] = make_float3(1.0f, 1.0f, 1.0f);
  color1.outputs["out"] = materialx::Type::Color3;

  materialx::Node color2;
  color2.name = "Black";
  color2.nodedef = "ND_constant_color3";
  color2.color3_inputs["value"] = make_float3(0.0f, 0.0f, 0.0f);
  color2.outputs["out"] = materialx::Type::Color3;

  materialx::Node checker;
  checker.name = "Checker";
  checker.nodedef = "ND_checkerboard_color3";
  checker.links["color1"] = {"White", "out", materialx::Type::Color3};
  checker.links["color2"] = {"Black", "out", materialx::Type::Color3};
  checker.vector2_inputs["texcoord"] = make_float2(0.05f, 0.05f);
  checker.vector2_inputs["uvtiling"] = make_float2(8.0f, 8.0f);
  checker.vector2_inputs["uvoffset"] = zero_float2();
  checker.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{color1, color2, checker}}, &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *mix = dynamic_cast<MixNode *>(nodes["Checker"]);
  auto *white = dynamic_cast<ColorNode *>(nodes["White"]);
  auto *black = dynamic_cast<ColorNode *>(nodes["Black"]);
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(white, nullptr);
  ASSERT_NE(black, nullptr);
  EXPECT_EQ(mix->input("Color2")->link, white->output("Color"));
  EXPECT_EQ(mix->input("Color1")->link, black->output("Color"));
  EXPECT_EQ(mix->get_color1(), zero_float3());
  EXPECT_EQ(mix->get_color2(), zero_float3());
}

TEST(materialx_graph, lowers_procedural2d_grid_mask_to_color3)
{
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  for (const bool staggered : {false, true}) {
    materialx::Node grid;
    grid.name = staggered ? "GridStaggered" : "Grid";
    grid.nodedef = "ND_grid_color3";
    if (staggered) {
      grid.vector2_inputs["texcoord"] = make_float2(0.125f, 0.875f);
    }
    else {
      grid.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
    }
    grid.vector2_inputs["uvtiling"] = make_float2(2.0f, 3.0f);
    grid.vector2_inputs["uvoffset"] = make_float2(0.25f, 0.5f);
    grid.inputs["thickness"] = 0.125f;
    grid.int_inputs["staggered"] = staggered ? 1 : 0;
    grid.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{texcoord, grid}}, &graph));

    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *node : graph.nodes) {
      lowered[node->name.string()] = node;
    }

    auto *scale = dynamic_cast<VectorMathNode *>(lowered[grid.name + ".scale"]);
    auto *offset = dynamic_cast<VectorMathNode *>(lowered[grid.name + ".offset"]);
    auto *alternate = dynamic_cast<MathNode *>(lowered[grid.name + ".alternate_shift"]);
    auto *sub_x = dynamic_cast<MathNode *>(lowered[grid.name + ".sub_x"]);
    auto *detect_x = dynamic_cast<MathNode *>(lowered[grid.name + ".detect_x"]);
    auto *detect_y = dynamic_cast<MathNode *>(lowered[grid.name + ".detect_y"]);
    auto *inside_x = dynamic_cast<MathNode *>(lowered[grid.name + ".inside_x"]);
    auto *inside_y = dynamic_cast<MathNode *>(lowered[grid.name + ".inside_y"]);
    auto *mask = dynamic_cast<MathNode *>(lowered[grid.name + ".mask"]);
    auto *invert = dynamic_cast<MathNode *>(lowered[grid.name + ".invert"]);
    auto *color = dynamic_cast<CombineColorNode *>(lowered[grid.name]);
    ASSERT_NE(scale, nullptr);
    ASSERT_NE(offset, nullptr);
    ASSERT_NE(alternate, nullptr);
    ASSERT_NE(sub_x, nullptr);
    ASSERT_NE(detect_x, nullptr);
    ASSERT_NE(detect_y, nullptr);
    ASSERT_NE(inside_x, nullptr);
    ASSERT_NE(inside_y, nullptr);
    ASSERT_NE(mask, nullptr);
    ASSERT_NE(invert, nullptr);
    ASSERT_NE(color, nullptr);
    EXPECT_EQ(scale->get_math_type(), NODE_VECTOR_MATH_MULTIPLY);
    EXPECT_EQ(offset->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
    EXPECT_FLOAT_EQ(alternate->get_value2(), 0.5f);
    EXPECT_FLOAT_EQ(sub_x->get_value2(), 1.0f);
    EXPECT_EQ(detect_x->get_math_type(), NODE_MATH_GREATER_THAN);
    EXPECT_EQ(detect_y->get_math_type(), NODE_MATH_GREATER_THAN);
    EXPECT_EQ(inside_x->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(inside_y->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(mask->get_math_type(), NODE_MATH_MINIMUM);
    EXPECT_EQ(invert->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(invert->input("Value2")->link, mask->output("Value"));
    EXPECT_EQ(color->input("Red")->link, invert->output("Value"));
    EXPECT_EQ(color->input("Green")->link, invert->output("Value"));
    EXPECT_EQ(color->input("Blue")->link, invert->output("Value"));
  }
}

TEST(materialx_graph, lowers_procedural2d_grid_mask_with_reference_lattice_semantics)
{
  materialx::Node grid;
  grid.name = "Grid";
  grid.nodedef = "ND_grid_color3";
  grid.vector2_inputs["texcoord"] = make_float2(0.5f, 0.5f);
  grid.vector2_inputs["uvtiling"] = make_float2(1.0f, 1.0f);
  grid.vector2_inputs["uvoffset"] = make_float2(0.0f, 0.0f);
  grid.inputs["thickness"] = 0.05f;
  grid.int_inputs["staggered"] = 0;
  grid.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{grid}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *color = dynamic_cast<ColorNode *>(lowered["Grid"]);
  ASSERT_NE(color, nullptr);
  /* MaterialX mx_mod is GLSL-style floor-based mod, not C fmod; this all-literal
   * measured cell-center case now folds the exact lattice result directly. */
  EXPECT_EQ(color->get_value(), make_float3(0.0f, 0.0f, 0.0f));
}

TEST(materialx_graph, lowers_measured_grid_fixture_literal_samples)
{
  /* Deterministic literal-texcoord samples for the MaterialX stdlib grid
   * node. The measured failing sample at the cell
   * center must drive the exact MaterialX lattice chain to the inverted grid
   * mask instead of leaving a default constant color path. */
  const float2 samples[] = {make_float2(0.5f, 0.5f),
                            make_float2(0.0f, 0.3f),
                            make_float2(0.3f, 0.0f)};

  for (const float2 sample : samples) {
    materialx::Node grid;
    grid.name = "Grid";
    grid.nodedef = "ND_grid_color3";
    grid.vector2_inputs["texcoord"] = sample;
    grid.vector2_inputs["uvtiling"] = make_float2(1.0f, 1.0f);
    grid.vector2_inputs["uvoffset"] = zero_float2();
    grid.inputs["thickness"] = 0.05f;
    grid.int_inputs["staggered"] = 0;
    grid.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{grid}}, &graph, &error)) << error;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *color = dynamic_cast<ColorNode *>(nodes["Grid"]);
    ASSERT_NE(color, nullptr);
    const float mod_x = sample.x - std::floor(sample.x);
    const float mod_y = sample.y - std::floor(sample.y);
    const float x_detect = std::fabs(mod_x * 2.0f - 1.0f) > 0.95f ? 0.0f : 1.0f;
    const float y_detect = std::fabs(mod_y * 2.0f - 1.0f) > 0.95f ? 0.0f : 1.0f;
    const float value = 1.0f - std::min(x_detect, y_detect);
    EXPECT_EQ(color->get_value(), make_float3(value, value, value));
  }
}

TEST(materialx_graph, lowers_measured_crosshatch_fixture_literal_samples)
{
  /* Deterministic literal-texcoord samples for the MaterialX stdlib
   * crosshatch node. These samples exercise the literal
   * texcoord path through the shared grid prelude and the two native diagonal
   * line masks that form the crosshatch output. */
  const float2 samples[] = {make_float2(0.5f, 0.5f),
                            make_float2(0.0f, 0.0f),
                            make_float2(0.25f, 0.75f)};

  for (const float2 sample : samples) {
    materialx::Node crosshatch;
    crosshatch.name = "Crosshatch";
    crosshatch.nodedef = "ND_crosshatch_color3";
    crosshatch.vector2_inputs["texcoord"] = sample;
    crosshatch.vector2_inputs["uvtiling"] = make_float2(1.0f, 1.0f);
    crosshatch.vector2_inputs["uvoffset"] = zero_float2();
    crosshatch.inputs["thickness"] = 0.05f;
    crosshatch.int_inputs["staggered"] = 0;
    crosshatch.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{crosshatch}}, &graph, &error)) << error;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *scale = dynamic_cast<VectorMathNode *>(nodes["Crosshatch.scale"]);
    auto *mod_x = dynamic_cast<MathNode *>(nodes["Crosshatch.mod_x"]);
    auto *mod_y = dynamic_cast<MathNode *>(nodes["Crosshatch.mod_y"]);
    auto *sample_vec = dynamic_cast<CombineXYZNode *>(nodes["Crosshatch.sample_vec"]);
    auto *line1 = dynamic_cast<MathNode *>(nodes["Crosshatch.line_diag1"]);
    auto *line2 = dynamic_cast<MathNode *>(nodes["Crosshatch.line_diag2"]);
    auto *composite = dynamic_cast<MathNode *>(nodes["Crosshatch.composite_diags"]);
    auto *color = dynamic_cast<CombineColorNode *>(nodes["Crosshatch"]);
    ASSERT_NE(scale, nullptr);
    ASSERT_NE(mod_x, nullptr);
    ASSERT_NE(mod_y, nullptr);
    ASSERT_NE(sample_vec, nullptr);
    ASSERT_NE(line1, nullptr);
    ASSERT_NE(line2, nullptr);
    ASSERT_NE(composite, nullptr);
    ASSERT_NE(color, nullptr);
    EXPECT_EQ(scale->get_vector1(), make_float3(sample, 0.0f));
    EXPECT_EQ(scale->input("Vector1")->link, nullptr);
    EXPECT_EQ(mod_x->get_math_type(), NODE_MATH_FLOORED_MODULO);
    EXPECT_EQ(mod_y->get_math_type(), NODE_MATH_FLOORED_MODULO);
    EXPECT_NE(sample_vec->input("X")->link, nullptr);
    EXPECT_NE(sample_vec->input("Y")->link, nullptr);
    EXPECT_EQ(line1->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(line2->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(composite->get_math_type(), NODE_MATH_MAXIMUM);
    EXPECT_EQ(color->input("Red")->link, composite->output("Value"));
    EXPECT_EQ(color->input("Green")->link, composite->output("Value"));
    EXPECT_EQ(color->input("Blue")->link, composite->output("Value"));
  }
}

TEST(materialx_graph, lowers_measured_scalar_shape_fixture_literal_samples)
{
  /* Mirrors the PROCEDURAL2DSHAPES6 deterministic samples for the scalar
   * procedural2d masks. The test keeps each measured literal coordinate routed
   * into the native graph instead of silently falling back to the default zero
   * vector on the entry node. */
  const struct {
    const char *id;
    const char *name;
    float2 center;
    float radius;
    float2 point1;
    float2 point2;
    float2 samples[3];
  } cases[] = {{"ND_line_float",
                "Line",
                zero_float2(),
                0.1f,
                make_float2(0.25f, 0.25f),
                make_float2(0.75f, 0.75f),
                {make_float2(0.5f, 0.5f), make_float2(0.5f, 0.7f), zero_float2()}},
               {"ND_circle_float",
                "Circle",
                zero_float2(),
                0.5f,
                zero_float2(),
                zero_float2(),
                {make_float2(0.1f, 0.1f), make_float2(0.5f, 0.0f), make_float2(1.0f, 1.0f)}},
               {"ND_cloverleaf_float",
                "Cloverleaf",
                zero_float2(),
                0.5f,
                zero_float2(),
                zero_float2(),
                {zero_float2(), make_float2(0.4f, 0.0f), make_float2(0.9f, 0.9f)}}};

  for (const auto &test : cases) {
    for (const float2 sample : test.samples) {
      materialx::Node shape;
      shape.name = test.name;
      shape.nodedef = test.id;
      shape.vector2_inputs["texcoord"] = sample;
      shape.vector2_inputs["center"] = test.center;
      shape.inputs["radius"] = test.radius;
      if (string(test.id) == "ND_line_float") {
        shape.vector2_inputs["point1"] = test.point1;
        shape.vector2_inputs["point2"] = test.point2;
      }
      shape.outputs["out"] = materialx::Type::Float;

      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower({{shape}}, &graph, &error)) << test.id << ": " << error;

      std::unordered_map<string, ShaderNode *> nodes;
      for (ShaderNode *node : graph.nodes) {
        nodes[node->name.string()] = node;
      }
      auto *result = dynamic_cast<MathNode *>(nodes[test.name]);
      ASSERT_NE(result, nullptr) << test.id;
      if (string(test.id) == "ND_cloverleaf_float") {
        auto *sample_double = dynamic_cast<VectorMathNode *>(nodes[string(test.name) + ".sample_double"]);
        auto *petal = dynamic_cast<VectorMathNode *>(nodes[string(test.name) + ".circle1.dist_square"]);
        ASSERT_NE(sample_double, nullptr) << test.id;
        ASSERT_NE(petal, nullptr) << test.id;
        EXPECT_EQ(sample_double->get_vector1(), make_float3(sample, 0.0f)) << test.id;
        EXPECT_EQ(sample_double->input("Vector1")->link, nullptr) << test.id;
        EXPECT_EQ(sample_double->get_math_type(), NODE_VECTOR_MATH_SCALE) << test.id;
        EXPECT_FLOAT_EQ(sample_double->get_scale(), 2.0f) << test.id;
        EXPECT_EQ(result->get_math_type(), NODE_MATH_MAXIMUM) << test.id;
        EXPECT_NE(result->input("Value1")->link, nullptr) << test.id;
      }
      else {
        auto *delta = dynamic_cast<VectorMathNode *>(nodes[string(test.name) + ".delta"]);
        auto *condition = dynamic_cast<MathNode *>(nodes[string(test.name) + ".condition"]);
        ASSERT_NE(delta, nullptr) << test.id;
        ASSERT_NE(condition, nullptr) << test.id;
        EXPECT_EQ(delta->get_vector1(), make_float3(sample, 0.0f)) << test.id;
        EXPECT_EQ(delta->input("Vector1")->link, nullptr) << test.id;
        EXPECT_EQ(condition->get_math_type(), NODE_MATH_GREATER_THAN) << test.id;
        EXPECT_FLOAT_EQ(condition->get_value2(), string(test.id) == "ND_circle_float" ?
                                                     test.radius * test.radius :
                                                     test.radius)
            << test.id;
        EXPECT_EQ(result->get_math_type(), NODE_MATH_SUBTRACT) << test.id;
        EXPECT_EQ(result->input("Value2")->link, condition->output("Value")) << test.id;
      }
    }
  }
}

TEST(materialx_graph, lowers_tiledcircles_color3_regular_pattern_with_literal_texcoord)
{
  materialx::Node tiled;
  tiled.name = "TiledCircles";
  tiled.nodedef = "ND_tiledcircles_color3";
  tiled.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
  tiled.vector2_inputs["uvtiling"] = make_float2(2.0f, 3.0f);
  tiled.vector2_inputs["uvoffset"] = make_float2(0.125f, 0.25f);
  tiled.inputs["size"] = 0.4f;
  tiled.int_inputs["staggered"] = 0;
  tiled.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{tiled}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *scale = dynamic_cast<VectorMathNode *>(lowered["TiledCircles.scale"]);
  auto *offset = dynamic_cast<VectorMathNode *>(lowered["TiledCircles.offset"]);
  auto *wrap = dynamic_cast<VectorMathNode *>(lowered["TiledCircles.wrap"]);
  auto *double_coord = dynamic_cast<VectorMathNode *>(lowered["TiledCircles.double"]);
  auto *recenter = dynamic_cast<VectorMathNode *>(lowered["TiledCircles.recenter"]);
  auto *dist_square = dynamic_cast<VectorMathNode *>(lowered["TiledCircles.dist_square"]);
  auto *radius_square = dynamic_cast<MathNode *>(lowered["TiledCircles.radius_square"]);
  auto *condition = dynamic_cast<MathNode *>(lowered["TiledCircles.condition"]);
  auto *mask = dynamic_cast<MathNode *>(lowered["TiledCircles.mask"]);
  auto *color = dynamic_cast<CombineColorNode *>(lowered["TiledCircles"]);
  ASSERT_NE(scale, nullptr);
  ASSERT_NE(offset, nullptr);
  ASSERT_NE(wrap, nullptr);
  ASSERT_NE(double_coord, nullptr);
  ASSERT_NE(recenter, nullptr);
  ASSERT_NE(dist_square, nullptr);
  ASSERT_NE(radius_square, nullptr);
  ASSERT_NE(condition, nullptr);
  ASSERT_NE(mask, nullptr);
  ASSERT_NE(color, nullptr);
  EXPECT_EQ(scale->get_math_type(), NODE_VECTOR_MATH_MULTIPLY);
  EXPECT_EQ(scale->get_vector1(), make_float3(0.25f, 0.75f, 0.0f));
  EXPECT_EQ(scale->input("Vector1")->link, nullptr);
  EXPECT_EQ(offset->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(wrap->get_math_type(), NODE_VECTOR_MATH_MODULO);
  EXPECT_EQ(double_coord->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_FLOAT_EQ(double_coord->get_scale(), 2.0f);
  EXPECT_EQ(recenter->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(dist_square->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(radius_square->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(radius_square->get_value1(), 0.4f);
  EXPECT_EQ(condition->get_math_type(), NODE_MATH_GREATER_THAN);
  EXPECT_EQ(mask->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(color->input("Red")->link, mask->output("Value"));
  EXPECT_EQ(color->input("Green")->link, mask->output("Value"));
  EXPECT_EQ(color->input("Blue")->link, mask->output("Value"));
}

TEST(materialx_graph, lowers_tiledcloverleafs_color3_regular_pattern_with_literal_texcoord)
{
  materialx::Node tiled;
  tiled.name = "TiledCloverleafs";
  tiled.nodedef = "ND_tiledcloverleafs_color3";
  tiled.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
  tiled.vector2_inputs["uvtiling"] = make_float2(2.0f, 3.0f);
  tiled.vector2_inputs["uvoffset"] = make_float2(0.125f, 0.25f);
  tiled.inputs["size"] = 0.4f;
  tiled.int_inputs["staggered"] = 0;
  tiled.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{tiled}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *scale = dynamic_cast<VectorMathNode *>(lowered["TiledCloverleafs.scale"]);
  auto *recenter = dynamic_cast<VectorMathNode *>(lowered["TiledCloverleafs.recenter"]);
  auto *shape = dynamic_cast<MathNode *>(lowered["TiledCloverleafs.cloverleaf_regular"]);
  auto *color = dynamic_cast<CombineColorNode *>(lowered["TiledCloverleafs"]);
  ASSERT_NE(scale, nullptr);
  ASSERT_NE(recenter, nullptr);
  ASSERT_NE(shape, nullptr);
  ASSERT_NE(color, nullptr);
  EXPECT_EQ(scale->get_vector1(), make_float3(0.25f, 0.75f, 0.0f));
  EXPECT_EQ(scale->input("Vector1")->link, nullptr);
  EXPECT_EQ(recenter->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(shape->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_EQ(color->input("Red")->link, shape->output("Value"));
  EXPECT_EQ(color->input("Green")->link, shape->output("Value"));
  EXPECT_EQ(color->input("Blue")->link, shape->output("Value"));
}

/* Batch 16 (b15x packet n L3/L4): NG_tiledcloverleafs_color3's staggered branch
 * -- stagg_Y = mod(y, 1) > 0.5 shifts x by 0.5; mod_Y_1 = mod(y, 0.5); three
 * size/2 cloverleafs at (x, y), (1 - x, y), (x - 0.5, 0.5 - y), max-combined. */
TEST(materialx_graph, lowers_tiledcloverleafs_color3_staggered_pattern_with_literal_texcoord)
{
  materialx::Node tiled;
  tiled.name = "TiledCloverleafs";
  tiled.nodedef = "ND_tiledcloverleafs_color3";
  tiled.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
  tiled.vector2_inputs["uvtiling"] = make_float2(2.0f, 3.0f);
  tiled.vector2_inputs["uvoffset"] = make_float2(0.125f, 0.25f);
  tiled.inputs["size"] = 0.4f;
  tiled.int_inputs["staggered"] = 1;
  tiled.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{tiled}}, &graph, &error)) << error;
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  const string n = "TiledCloverleafs";
  auto *offset = dynamic_cast<VectorMathNode *>(lowered[n + ".offset"]);
  auto *separate = dynamic_cast<SeparateXYZNode *>(lowered[n + ".staggered.separate"]);
  auto *row = dynamic_cast<MathNode *>(lowered[n + ".staggered.row"]);
  auto *gate = dynamic_cast<MathNode *>(lowered[n + ".staggered.gate"]);
  auto *delta_x = dynamic_cast<MathNode *>(lowered[n + ".staggered.delta_x"]);
  auto *mod_x = dynamic_cast<MathNode *>(lowered[n + ".staggered.mod_x"]);
  auto *mod_y = dynamic_cast<MathNode *>(lowered[n + ".staggered.mod_y"]);
  auto *adj1 = dynamic_cast<MathNode *>(lowered[n + ".staggered.coord_adj1"]);
  auto *adj2 = dynamic_cast<MathNode *>(lowered[n + ".staggered.coord_adj2"]);
  auto *adj3 = dynamic_cast<MathNode *>(lowered[n + ".staggered.coord_adj3"]);
  auto *maximum = dynamic_cast<MathNode *>(lowered[n + ".staggered.max"]);
  auto *color = dynamic_cast<CombineColorNode *>(lowered[n]);
  ASSERT_NE(offset, nullptr);
  ASSERT_NE(separate, nullptr);
  ASSERT_NE(row, nullptr);
  ASSERT_NE(gate, nullptr);
  ASSERT_NE(delta_x, nullptr);
  ASSERT_NE(mod_x, nullptr);
  ASSERT_NE(mod_y, nullptr);
  ASSERT_NE(adj1, nullptr);
  ASSERT_NE(adj2, nullptr);
  ASSERT_NE(adj3, nullptr);
  ASSERT_NE(maximum, nullptr);
  ASSERT_NE(color, nullptr);
  EXPECT_EQ(lowered.count(n + ".hexagon_staggered1"), 0u);
  /* connect() may route the offset through an implicit convert node. */
  ASSERT_NE(separate->input("Vector")->link, nullptr);
  ShaderNode *separate_source = separate->input("Vector")->link->parent;
  if (separate_source != offset) {
    ASSERT_FALSE(separate_source->inputs.empty());
    ASSERT_NE(separate_source->inputs[0]->link, nullptr);
    separate_source = separate_source->inputs[0]->link->parent;
  }
  EXPECT_EQ(separate_source, offset);
  EXPECT_EQ(row->get_math_type(), NODE_MATH_FLOORED_MODULO);
  EXPECT_FLOAT_EQ(row->get_value2(), 1.0f);
  EXPECT_EQ(gate->get_math_type(), NODE_MATH_GREATER_THAN);
  EXPECT_FLOAT_EQ(gate->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(delta_x->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(mod_x->get_value2(), 1.0f);
  EXPECT_EQ(mod_y->get_math_type(), NODE_MATH_FLOORED_MODULO);
  EXPECT_FLOAT_EQ(mod_y->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(adj1->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(adj2->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(adj3->get_value1(), 0.5f);
  EXPECT_EQ(adj3->input("Value2")->link, mod_y->output("Value"));
  for (const char *suffix : {"1", "2", "3"}) {
    const string prefix = n + ".cloverleaf_staggered" + suffix;
    auto *shape = dynamic_cast<MathNode *>(lowered[prefix]);
    auto *sample = dynamic_cast<VectorMathNode *>(lowered[prefix + ".sample_double"]);
    auto *petal = dynamic_cast<MathNode *>(lowered[prefix + ".circle1.condition"]);
    auto *coord = dynamic_cast<CombineXYZNode *>(lowered[n + ".staggered.coord" + suffix]);
    ASSERT_NE(shape, nullptr) << prefix;
    ASSERT_NE(sample, nullptr) << prefix;
    ASSERT_NE(petal, nullptr) << prefix;
    ASSERT_NE(coord, nullptr) << prefix;
    EXPECT_EQ(sample->input("Vector1")->link, coord->output("Vector"));
    /* radius = size / 2 = 0.2. */
    EXPECT_FLOAT_EQ(petal->get_value2(), 0.04f);
  }
  EXPECT_EQ(maximum->input("Value2")->link,
            lowered[n + ".cloverleaf_staggered3"]->output("Value"));
  EXPECT_EQ(color->input("Red")->link, maximum->output("Value"));
  EXPECT_EQ(color->input("Green")->link, maximum->output("Value"));
  EXPECT_EQ(color->input("Blue")->link, maximum->output("Value"));
}

TEST(materialx_graph, lowers_tiledhexagons_color3_regular_pattern_with_literal_texcoord)
{
  materialx::Node tiled;
  tiled.name = "TiledHexagons";
  tiled.nodedef = "ND_tiledhexagons_color3";
  tiled.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
  tiled.vector2_inputs["uvtiling"] = make_float2(2.0f, 3.0f);
  tiled.vector2_inputs["uvoffset"] = make_float2(0.125f, 0.25f);
  tiled.inputs["size"] = 0.4f;
  tiled.int_inputs["staggered"] = 0;
  tiled.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{tiled}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *scale = dynamic_cast<VectorMathNode *>(lowered["TiledHexagons.scale"]);
  auto *recenter = dynamic_cast<VectorMathNode *>(lowered["TiledHexagons.recenter"]);
  auto *shape = dynamic_cast<MathNode *>(lowered["TiledHexagons.hexagon_regular"]);
  auto *color = dynamic_cast<CombineColorNode *>(lowered["TiledHexagons"]);
  ASSERT_NE(scale, nullptr);
  ASSERT_NE(recenter, nullptr);
  ASSERT_NE(shape, nullptr);
  ASSERT_NE(color, nullptr);
  EXPECT_EQ(scale->get_vector1(), make_float3(0.25f, 0.75f, 0.0f));
  EXPECT_EQ(scale->input("Vector1")->link, nullptr);
  EXPECT_EQ(recenter->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(shape->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(color->input("Red")->link, shape->output("Value"));
  EXPECT_EQ(color->input("Green")->link, shape->output("Value"));
  EXPECT_EQ(color->input("Blue")->link, shape->output("Value"));
}

TEST(materialx_graph, lowers_tiledhexagons_color3_staggered_pattern_with_literal_texcoord)
{
  materialx::Node tiled;
  tiled.name = "TiledHexagons";
  tiled.nodedef = "ND_tiledhexagons_color3";
  tiled.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
  tiled.vector2_inputs["uvtiling"] = make_float2(2.0f, 3.0f);
  tiled.vector2_inputs["uvoffset"] = make_float2(0.125f, 0.25f);
  tiled.inputs["size"] = 0.4f;
  tiled.int_inputs["staggered"] = 1;
  tiled.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{tiled}}, &graph, &error)) << error;

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *scale = dynamic_cast<VectorMathNode *>(lowered["TiledHexagons.scale"]);
  auto *mod_y = dynamic_cast<MathNode *>(lowered["TiledHexagons.staggered.mod_y"]);
  auto *delta_x = dynamic_cast<MathNode *>(lowered["TiledHexagons.staggered.delta_x"]);
  auto *coord1 = dynamic_cast<CombineXYZNode *>(lowered["TiledHexagons.staggered.coord1"]);
  auto *hex1 = dynamic_cast<MathNode *>(lowered["TiledHexagons.hexagon_staggered1"]);
  auto *hex2 = dynamic_cast<MathNode *>(lowered["TiledHexagons.hexagon_staggered2"]);
  auto *hex3 = dynamic_cast<MathNode *>(lowered["TiledHexagons.hexagon_staggered3"]);
  auto *maximum = dynamic_cast<MathNode *>(lowered["TiledHexagons.staggered.max"]);
  auto *color = dynamic_cast<CombineColorNode *>(lowered["TiledHexagons"]);
  ASSERT_NE(scale, nullptr);
  ASSERT_NE(mod_y, nullptr);
  ASSERT_NE(delta_x, nullptr);
  ASSERT_NE(coord1, nullptr);
  ASSERT_NE(hex1, nullptr);
  ASSERT_NE(hex2, nullptr);
  ASSERT_NE(hex3, nullptr);
  ASSERT_NE(maximum, nullptr);
  ASSERT_NE(color, nullptr);
  EXPECT_EQ(scale->get_vector1(), make_float3(0.25f, 0.75f, 0.0f));
  EXPECT_EQ(scale->input("Vector1")->link, nullptr);
  EXPECT_EQ(mod_y->get_math_type(), NODE_MATH_FLOORED_MODULO);
  EXPECT_FLOAT_EQ(mod_y->get_value2(), 0.866025f);
  EXPECT_EQ(delta_x->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(delta_x->get_value2(), 0.5f);
  EXPECT_NE(coord1->input("X")->link, nullptr);
  EXPECT_NE(coord1->input("Y")->link, nullptr);
  EXPECT_EQ(hex1->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(hex2->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(hex3->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(maximum->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_EQ(maximum->input("Value1")->link, lowered["TiledHexagons.staggered.max1"]->output("Value"));
  EXPECT_EQ(maximum->input("Value2")->link, hex3->output("Value"));
  EXPECT_EQ(color->input("Red")->link, maximum->output("Value"));
  EXPECT_EQ(color->input("Green")->link, maximum->output("Value"));
  EXPECT_EQ(color->input("Blue")->link, maximum->output("Value"));
}

TEST(materialx_graph, lowers_procedural2d_crosshatch_mask_to_color3)
{
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node crosshatch;
  crosshatch.name = "Crosshatch";
  crosshatch.nodedef = "ND_crosshatch_color3";
  crosshatch.vector2_inputs["texcoord"] = make_float2(0.125f, 0.875f);
  crosshatch.vector2_inputs["uvtiling"] = make_float2(2.0f, 3.0f);
  crosshatch.vector2_inputs["uvoffset"] = make_float2(0.25f, 0.5f);
  crosshatch.inputs["thickness"] = 0.125f;
  crosshatch.int_inputs["staggered"] = 1;
  crosshatch.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{crosshatch}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *sample_vec = dynamic_cast<CombineXYZNode *>(lowered["Crosshatch.sample_vec"]);
  auto *line1 = dynamic_cast<MathNode *>(lowered["Crosshatch.line_diag1"]);
  auto *line2 = dynamic_cast<MathNode *>(lowered["Crosshatch.line_diag2"]);
  auto *line1_distance = dynamic_cast<VectorMathNode *>(lowered["Crosshatch.line_diag1.distance"]);
  auto *line2_projected = dynamic_cast<VectorMathNode *>(lowered["Crosshatch.line_diag2.projected"]);
  auto *composite = dynamic_cast<MathNode *>(lowered["Crosshatch.composite_diags"]);
  auto *color = dynamic_cast<CombineColorNode *>(lowered["Crosshatch"]);
  ASSERT_NE(sample_vec, nullptr);
  ASSERT_NE(line1, nullptr);
  ASSERT_NE(line2, nullptr);
  ASSERT_NE(line1_distance, nullptr);
  ASSERT_NE(line2_projected, nullptr);
  ASSERT_NE(composite, nullptr);
  ASSERT_NE(color, nullptr);
  EXPECT_NE(sample_vec->input("X")->link, nullptr);
  EXPECT_NE(sample_vec->input("Y")->link, nullptr);
  EXPECT_EQ(line1->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(line2->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(line1_distance->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
  EXPECT_EQ(line2_projected->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_EQ(composite->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_EQ(composite->input("Value1")->link, line1->output("Value"));
  EXPECT_EQ(composite->input("Value2")->link, line2->output("Value"));
  EXPECT_EQ(color->input("Red")->link, composite->output("Value"));
  EXPECT_EQ(color->input("Green")->link, composite->output("Value"));
  EXPECT_EQ(color->input("Blue")->link, composite->output("Value"));
}

TEST(materialx_graph, lowers_procedural2d_circle_and_line_masks)
{
  materialx::Node texcoord;
  texcoord.name = "Texcoord";
  texcoord.nodedef = "ND_constant_vector2";
  texcoord.vector2_inputs["value"] = make_float2(0.125f, 0.875f);
  texcoord.outputs["out"] = materialx::Type::Vector2;

  materialx::Node circle;
  circle.name = "Circle";
  circle.nodedef = "ND_circle_float";
  circle.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  circle.vector2_inputs["center"] = make_float2(0.5f, 0.5f);
  circle.inputs["radius"] = 0.25f;
  circle.outputs["out"] = materialx::Type::Float;

  materialx::Node line;
  line.name = "Line";
  line.nodedef = "ND_line_float";
  line.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  line.vector2_inputs["center"] = make_float2(0.5f, 0.5f);
  line.vector2_inputs["point1"] = make_float2(0.0f, 0.0f);
  line.vector2_inputs["point2"] = make_float2(1.0f, 0.0f);
  line.inputs["radius"] = 0.1f;
  line.outputs["out"] = materialx::Type::Float;

  materialx::Node cloverleaf;
  cloverleaf.name = "Cloverleaf";
  cloverleaf.nodedef = "ND_cloverleaf_float";
  cloverleaf.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  cloverleaf.vector2_inputs["center"] = make_float2(0.5f, 0.5f);
  cloverleaf.inputs["radius"] = 0.125f;
  cloverleaf.outputs["out"] = materialx::Type::Float;

  materialx::Node hexagon;
  hexagon.name = "Hexagon";
  hexagon.nodedef = "ND_hexagon_float";
  hexagon.links["texcoord"] = {"Texcoord", "out", materialx::Type::Vector2};
  hexagon.vector2_inputs["center"] = make_float2(0.5f, 0.5f);
  hexagon.inputs["radius"] = 0.25f;
  hexagon.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{texcoord, circle, line, cloverleaf, hexagon}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  auto *circle_delta = dynamic_cast<VectorMathNode *>(lowered["Circle.delta"]);
  auto *circle_distance = dynamic_cast<VectorMathNode *>(lowered["Circle.dist_square"]);
  auto *circle_condition = dynamic_cast<MathNode *>(lowered["Circle.condition"]);
  auto *circle_result = dynamic_cast<MathNode *>(lowered["Circle"]);
  ASSERT_NE(circle_delta, nullptr);
  ASSERT_NE(circle_distance, nullptr);
  ASSERT_NE(circle_condition, nullptr);
  ASSERT_NE(circle_result, nullptr);
  EXPECT_EQ(circle_delta->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(circle_distance->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(circle_condition->get_math_type(), NODE_MATH_GREATER_THAN);
  EXPECT_FLOAT_EQ(circle_condition->get_value2(), 0.0625f);
  EXPECT_EQ(circle_result->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(circle_result->input("Value2")->link, circle_condition->output("Value"));

  auto *line_projected = dynamic_cast<VectorMathNode *>(lowered["Line.projected"]);
  auto *line_distance = dynamic_cast<VectorMathNode *>(lowered["Line.distance"]);
  auto *line_condition = dynamic_cast<MathNode *>(lowered["Line.condition"]);
  ASSERT_NE(line_projected, nullptr);
  ASSERT_NE(line_distance, nullptr);
  ASSERT_NE(line_condition, nullptr);
  EXPECT_EQ(line_projected->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_EQ(line_distance->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
  EXPECT_EQ(line_condition->get_math_type(), NODE_MATH_GREATER_THAN);
  EXPECT_FLOAT_EQ(line_condition->get_value2(), 0.1f);
  EXPECT_NE(line_projected->input("Scale")->link, nullptr);

  auto *cloverleaf_sample = dynamic_cast<VectorMathNode *>(lowered["Cloverleaf.sample_double"]);
  auto *cloverleaf_petal = dynamic_cast<VectorMathNode *>(lowered["Cloverleaf.circle1.dist_square"]);
  auto *cloverleaf_mask = dynamic_cast<MathNode *>(lowered["Cloverleaf.circle1.mask"]);
  auto *cloverleaf_max = dynamic_cast<MathNode *>(lowered["Cloverleaf"]);
  ASSERT_NE(cloverleaf_sample, nullptr);
  ASSERT_NE(cloverleaf_petal, nullptr);
  ASSERT_NE(cloverleaf_mask, nullptr);
  ASSERT_NE(cloverleaf_max, nullptr);
  EXPECT_EQ(cloverleaf_sample->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_FLOAT_EQ(cloverleaf_sample->get_scale(), 2.0f);
  EXPECT_EQ(cloverleaf_petal->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(cloverleaf_mask->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(cloverleaf_max->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_NE(cloverleaf_max->input("Value1")->link, nullptr);

  auto *hexagon_delta_abs = dynamic_cast<VectorMathNode *>(lowered["Hexagon.delta_abs"]);
  auto *hexagon_clamp = dynamic_cast<ClampNode *>(lowered["Hexagon.clamp"]);
  auto *hexagon_sum = dynamic_cast<VectorMathNode *>(lowered["Hexagon.p3_sum"]);
  auto *hexagon_result = dynamic_cast<MathNode *>(lowered["Hexagon"]);
  ASSERT_NE(hexagon_delta_abs, nullptr);
  ASSERT_NE(hexagon_clamp, nullptr);
  ASSERT_NE(hexagon_sum, nullptr);
  ASSERT_NE(hexagon_result, nullptr);
  EXPECT_EQ(hexagon_delta_abs->get_math_type(), NODE_VECTOR_MATH_ABSOLUTE);
  EXPECT_FLOAT_EQ(hexagon_clamp->get_min(), -0.57735f * 0.25f);
  EXPECT_FLOAT_EQ(hexagon_clamp->get_max(), 0.57735f * 0.25f);
  EXPECT_EQ(hexagon_sum->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(hexagon_result->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_NE(hexagon_result->input("Value2")->link, nullptr);
}

TEST(materialx_graph, lowers_procedural2d_scalar_shapes_with_literal_texcoords)
{
  const struct {
    const char *id;
    bool line;
  } cases[] = {{"ND_circle_float", false},
               {"ND_line_float", true},
               {"ND_cloverleaf_float", false},
               {"ND_hexagon_float", false}};

  for (const auto &test : cases) {
    materialx::Node node;
    node.name = "Shape";
    node.nodedef = test.id;
    node.vector2_inputs["texcoord"] = make_float2(0.125f, 0.875f);
    node.vector2_inputs["center"] = make_float2(0.5f, 0.5f);
    node.inputs["radius"] = test.line ? 0.1f : 0.25f;
    if (test.line) {
      node.vector2_inputs["point1"] = make_float2(0.0f, 0.0f);
      node.vector2_inputs["point2"] = make_float2(1.0f, 0.0f);
    }
    node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *shader_node : graph.nodes) {
      lowered[shader_node->name.string()] = shader_node;
    }

    if (string(test.id) == "ND_cloverleaf_float") {
      auto *sample = dynamic_cast<VectorMathNode *>(lowered["Shape.sample_double"]);
      ASSERT_NE(sample, nullptr) << test.id;
      EXPECT_EQ(sample->get_vector1(), make_float3(0.125f, 0.875f, 0.0f)) << test.id;
      EXPECT_EQ(sample->input("Vector1")->link, nullptr) << test.id;
    }
    else {
      auto *delta = dynamic_cast<VectorMathNode *>(lowered["Shape.delta"]);
      ASSERT_NE(delta, nullptr) << test.id;
      EXPECT_EQ(delta->get_vector1(), make_float3(0.125f, 0.875f, 0.0f)) << test.id;
      EXPECT_EQ(delta->input("Vector1")->link, nullptr) << test.id;
    }
  }
}

TEST(materialx_graph, lowers_split_defaults_and_linked_inputs_with_materialx_signature)
{
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node center;
  center.name = "Center";
  center.nodedef = "ND_constant_float";
  center.inputs["value"] = 0.5f;
  center.outputs["out"] = materialx::Type::Float;

  materialx::Node left;
  left.name = "Left";
  left.nodedef = "ND_constant_color4";
  left.float4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  left.outputs["out"] = materialx::Type::Color4;

  materialx::Node split;
  split.name = "Split";
  split.nodedef = "ND_splitlr_color4";
  split.links["valuel"] = {"Left", "out", materialx::Type::Color4};
  split.links["center"] = {"Center", "out", materialx::Type::Float};
  split.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  split.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{uv, center, left, split}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *mix = dynamic_cast<MixNode *>(nodes["Split"]);
  auto *factor = dynamic_cast<MathNode *>(nodes["Split.factor"]);
  auto *alpha = dynamic_cast<MixFloatNode *>(nodes["Split.Alpha"]);
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(factor, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_TRUE(alpha->get_use_clamp());
  EXPECT_EQ(factor->input("Value2")->link, nodes["Center"]->output("Value"));
  EXPECT_EQ(factor->get_math_type(), NODE_MATH_LESS_THAN);
  /* factor = (x < center) selects the first mix operand, so valuel is Color2/B. */
  EXPECT_EQ(mix->input("Color2")->link, nodes["Left"]->output("Color"));
  EXPECT_FLOAT_EQ(mix->get_color1().x, 0.0f);
  EXPECT_FLOAT_EQ(mix->get_color1().y, 0.0f);
  EXPECT_FLOAT_EQ(mix->get_color1().z, 0.0f);
  EXPECT_EQ(alpha->input("B")->link, nodes["Left.Alpha"]->output("Value"));
  EXPECT_EQ(alpha->input("Factor")->link, factor->output("Value"));
  EXPECT_EQ(alpha->input("A")->link, nullptr);
  EXPECT_FLOAT_EQ(alpha->get_a(), 0.0f);
  ASSERT_NE(alpha->output("Result"), nullptr);
}

TEST(materialx_graph, rejects_split_invalid_shape_before_mutating_destination)
{
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node split;
  split.name = "Split";
  split.nodedef = "ND_splitlr_float";
  split.inputs["valuel"] = 0.0f;
  split.inputs["valuer"] = 1.0f;
  split.inputs["center"] = std::numeric_limits<float>::infinity();
  split.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  split.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  graph.create_node<PrincipledBsdfNode>();
  EXPECT_FALSE(materialx::lower({{uv, split}}, &graph));
  int principled_count = 0;
  for (ShaderNode *node : graph.nodes) {
    principled_count += node->type == PrincipledBsdfNode::get_node_type();
  }
  EXPECT_EQ(principled_count, 1);
}

TEST(materialx_graph, lowers_split_family_with_literal_texcoords)
{
  /* Pinned MaterialX 1.39.4 GenGLSL and GenOSL use
   * mix(valuel, valuer, aastep(center, x)) and
   * mix(valuet, valueb, aastep(center, y)). Constant coordinates strictly
   * off the edge select the first/second endpoint below/above center, and
   * an unfiltered step(center, axis) selects the second endpoint at equality.
   * No claim about derivatives at the discontinuity is made. */
  class SplitFoldGraph : public ShaderGraph {
   public:
    void fold_constants()
    {
      constant_fold(nullptr);
    }
  };
  const struct {
    const char *type_name;
    materialx::Type type;
  } types[] = {{"float", materialx::Type::Float},
               {"color3", materialx::Type::Color3},
               {"color4", materialx::Type::Color4},
               {"vector2", materialx::Type::Vector2},
               {"vector3", materialx::Type::Vector3},
               {"vector4", materialx::Type::Vector4}};
  for (const auto &test : types) {
    for (const bool cancellation : {false, true}) {
      if (cancellation && test.type != materialx::Type::Float &&
          test.type != materialx::Type::Color4 && test.type != materialx::Type::Vector4) continue;
      SCOPED_TRACE(cancellation ? "selected endpoint cancellation" : "moderate endpoints");
      /* Preserve the selected endpoint exactly: first+(second-first)*1
       * loses 1.0f when first is 2^26. Color4/Vector4 vary only W/alpha, so their
       * RGB remains an independent moderate-endpoint control. */
      const float4 first = cancellation ?
          make_float4(test.type == materialx::Type::Float ? 0x1p26f : -0.125f,
                      0.25f, -0.375f, 0x1p26f) :
          make_float4(-0.125f, 0.25f, -0.375f, 0.5f);
      const float4 second = cancellation ?
          make_float4(test.type == materialx::Type::Float ? 1.0f : 0.625f,
                      -0.75f, 0.875f, 1.0f) :
          make_float4(0.625f, -0.75f, 0.875f, -1.0f);
    for (const bool top_to_bottom : {false, true}) {
      const string id = string(top_to_bottom ? "ND_splittb_" : "ND_splitlr_") + test.type_name;
      SCOPED_TRACE(id);
      const char *first_name = top_to_bottom ? "valuet" : "valuel";
      const char *second_name = top_to_bottom ? "valueb" : "valuer";
      const bool four = test.type == materialx::Type::Color4 ||
                        test.type == materialx::Type::Vector4;
      const auto set_value = [&](materialx::Node &node, const char *port, const float4 value) {
        if (test.type == materialx::Type::Float) node.inputs[port] = value.x;
        else if (test.type == materialx::Type::Color3)
          node.color3_inputs[port] = make_float3(value.x, value.y, value.z);
        else if (test.type == materialx::Type::Color4) node.float4_inputs[port] = value;
        else if (test.type == materialx::Type::Vector2)
          node.vector2_inputs[port] = make_float2(value.x, value.y);
        else if (test.type == materialx::Type::Vector3)
          node.vector3_inputs[port] = make_float3(value.x, value.y, value.z);
        else node.vector4_inputs[port] = value;
      };
      for (const float2 uv : {make_float2(0.75f, 0.25f), make_float2(0.25f, 0.75f),
                               make_float2(0.5f, 0.5f)}) {
        for (const bool linked : {false, true}) {
          for (const bool observe_w : {false, true}) {
            if (observe_w && !four) continue;
            SCOPED_TRACE(linked ? "linked endpoints" : "literal endpoints");
            SCOPED_TRACE(observe_w ? "W/alpha consumer" : "RGB consumer");
            materialx::Graph source;
            materialx::Node split{"Split", id};
            split.inputs["center"] = 0.5f;
            split.vector2_inputs["texcoord"] = uv;
            split.outputs["out"] = test.type;
            if (linked) {
              for (const bool is_second : {false, true}) {
                materialx::Node endpoint{is_second ? "Second" : "First",
                                         string("ND_constant_") + test.type_name};
                set_value(endpoint, "value", is_second ? second : first);
                endpoint.outputs["out"] = test.type;
                split.links[is_second ? second_name : first_name] =
                    {endpoint.name, "out", test.type};
                source.nodes.push_back(endpoint);
              }
            }
            else {
              set_value(split, first_name, first);
              set_value(split, second_name, second);
            }
            source.nodes.push_back(split);
            materialx::Node observed{"Observed", ""};
            observed.outputs["out"] = materialx::Type::Color3;
            if (observe_w) {
              materialx::Node extract{"Extract", test.type == materialx::Type::Color4 ?
                                                    "ND_extract_color4" : "ND_extract_vector4"};
              extract.int_inputs["index"] = 3;
              extract.links["in"] = {split.name, "out", test.type};
              extract.outputs["out"] = materialx::Type::Float;
              source.nodes.push_back(extract);
              observed.nodedef = "ND_convert_float_color3";
              observed.links["in"] = {extract.name, "out", materialx::Type::Float};
            }
            else if (test.type != materialx::Type::Color3) {
              observed.nodedef = string("ND_convert_") + test.type_name + "_color3";
              observed.links["in"] = {split.name, "out", test.type};
            }
            materialx::Node surface{"Surface", "ND_surface_unlit"};
            surface.inputs["emission"] = 1.0f;
            surface.links["emission_color"] =
                {test.type == materialx::Type::Color3 ? split.name : observed.name,
                 "out", materialx::Type::Color3};
            surface.outputs["out"] = materialx::Type::SurfaceShader;
            if (test.type != materialx::Type::Color3) source.nodes.push_back(observed);
            source.nodes.push_back(surface);
            SplitFoldGraph graph;
            string error;
            ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
            std::unordered_map<string, ShaderNode *> nodes;
            EmissionNode *emission = nullptr;
            for (ShaderNode *node : graph.nodes) {
              nodes[node->name.string()] = node;
              if (auto *candidate = dynamic_cast<EmissionNode *>(node)) emission = candidate;
            }
            auto *coordinate = dynamic_cast<SeparateXYZNode *>(nodes["Split.coordinate"]);
            auto *factor = dynamic_cast<MathNode *>(nodes["Split.factor"]);
            ASSERT_NE(coordinate, nullptr);
            ASSERT_NE(factor, nullptr);
            EXPECT_EQ(coordinate->get_vector(), make_float3(uv.x, uv.y, 0.0f));
            EXPECT_EQ(coordinate->input("Vector")->link, nullptr);
            EXPECT_EQ(factor->input("Value1")->link,
                      coordinate->output(top_to_bottom ? "Y" : "X"));
            EXPECT_FLOAT_EQ(factor->get_value2(), 0.5f);
            EXPECT_EQ(factor->get_math_type(), NODE_MATH_LESS_THAN);
            if (linked) {
              const char *output = test.type == materialx::Type::Float ? "Value" :
                                   test.type == materialx::Type::Color3 ||
                                           test.type == materialx::Type::Color4 ? "Color" : "Vector";
              ASSERT_NE(nodes["First"], nullptr);
              ASSERT_NE(nodes["Second"], nullptr);
              ASSERT_NE(nodes["Split"], nullptr);
              if (test.type == materialx::Type::Float) {
                auto *selector = dynamic_cast<MixFloatNode *>(nodes["Split"]);
                ASSERT_NE(selector, nullptr);
                EXPECT_TRUE(selector->get_use_clamp());
                EXPECT_EQ(selector->input("A")->link, nodes["Second"]->output(output));
                EXPECT_EQ(selector->input("B")->link, nodes["First"]->output(output));
                EXPECT_EQ(selector->input("Factor")->link, factor->output("Value"));
                ASSERT_NE(selector->output("Result"), nullptr);
              }
              else {
                const bool color = test.type == materialx::Type::Color3 ||
                                   test.type == materialx::Type::Color4;
                EXPECT_EQ(nodes["Split"]->input(color ? "Color1" : "A")->link,
                          nodes["Second"]->output(output));
                EXPECT_EQ(nodes["Split"]->input(color ? "Color2" : "B")->link,
                          nodes["First"]->output(output));
              }
              if (four) {
                const string suffix = test.type == materialx::Type::Color4 ? ".Alpha" : ".W";
                auto *selector = dynamic_cast<MixFloatNode *>(nodes["Split" + suffix]);
                ASSERT_NE(selector, nullptr);
                ASSERT_NE(nodes["First" + suffix], nullptr);
                ASSERT_NE(nodes["Second" + suffix], nullptr);
                EXPECT_TRUE(selector->get_use_clamp());
                EXPECT_EQ(selector->input("A")->link, nodes["Second" + suffix]->output("Value"));
                EXPECT_EQ(selector->input("B")->link, nodes["First" + suffix]->output("Value"));
                EXPECT_EQ(selector->input("Factor")->link, factor->output("Value"));
                ASSERT_NE(selector->output("Result"), nullptr);
              }
            }
            ASSERT_NE(emission, nullptr);
            ASSERT_NE(emission->input("Color")->link, nullptr);
            ASSERT_NE(graph.output()->input("Surface")->link, nullptr);
            graph.fold_constants();
            ASSERT_EQ(emission->input("Color")->link, nullptr);
            const bool high = (top_to_bottom ? uv.y : uv.x) >= 0.5f;
            const float4 expected = high ? second : first;
            const float3 rgb = observe_w ? make_float3(expected.w) :
                               test.type == materialx::Type::Float ? make_float3(expected.x) :
                               test.type == materialx::Type::Vector2 ?
                                   make_float3(expected.x, expected.y, 0.0f) :
                                   make_float3(expected.x, expected.y, expected.z);
            EXPECT_EQ(emission->get_color(), rgb);
          }
        }
      }
    }
    }
  }
}

TEST(materialx_graph, split_float_linked_operands_keep_varying_native_consumers)
{
  for (const bool tb : {false, true}) {
    materialx::Node uv{"UV", "ND_texcoord_vector2"};
    uv.int_inputs["index"] = 0;
    uv.outputs["out"] = materialx::Type::Vector2;
    materialx::Node position{"Position", "ND_position_vector3"};
    position.string_inputs["space"] = "world";
    position.outputs["out"] = materialx::Type::Vector3;
    materialx::Node first{"First", "ND_extract_vector3"};
    first.int_inputs["index"] = 0;
    first.links["in"] = {"Position", "out", materialx::Type::Vector3};
    first.outputs["out"] = materialx::Type::Float;
    materialx::Node second{"Second", "ND_constant_float"};
    second.inputs["value"] = 2.75f;
    second.outputs["out"] = materialx::Type::Float;
    materialx::Node center = first;
    center.name = "Center";
    center.int_inputs["index"] = 1;
    materialx::Node split{"Split", tb ? "ND_splittb_float" : "ND_splitlr_float"};
    const char *a = tb ? "valuet" : "valuel";
    const char *b = tb ? "valueb" : "valuer";
    split.links[a] = {"First", "out", materialx::Type::Float};
    split.links[b] = {"Second", "out", materialx::Type::Float};
    split.links["center"] = {"Center", "out", materialx::Type::Float};
    split.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
    split.outputs["out"] = materialx::Type::Float;
    materialx::Node color{"Color", "ND_convert_float_color3"};
    color.links["in"] = {"Split", "out", materialx::Type::Float};
    color.outputs["out"] = materialx::Type::Color3;
    materialx::Node surface{"Surface", "ND_surface_unlit"};
    surface.inputs["emission"] = 1.0f;
    surface.links["emission_color"] = {"Color", "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    materialx::Graph source{{uv, position, first, second, center, split, color, surface}};
    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *n : graph.nodes) nodes[n->name.string()] = n;
    ASSERT_EQ(nodes.at("Split")->type, MixFloatNode::get_node_type());
    auto *mix = static_cast<MixFloatNode *>(nodes.at("Split"));
    ASSERT_NE(mix->input("A")->link, nullptr);
    ASSERT_NE(mix->input("B")->link, nullptr);
    /* factor = (axis < center) selects A, so the first endpoint is B. */
    EXPECT_EQ(mix->input("A")->link->parent, nodes.at("Second"));
    EXPECT_EQ(mix->input("B")->link->parent, nodes.at("First"));
    ASSERT_NE(nodes.at("Split.factor")->input("Value2")->link, nullptr);
    EXPECT_EQ(nodes.at("Split.factor")->input("Value2")->link->parent, nodes.at("Center"));
    ASSERT_NE(mix->input("Factor")->link, nullptr);
    EXPECT_EQ(mix->input("Factor")->link->parent, nodes.at("Split.factor"));
    graph.fold_constants();
    EXPECT_NE(mix->input("B")->link, nullptr);
    EXPECT_NE(mix->input("Factor")->link, nullptr);
    ASSERT_NE(graph.output()->input("Surface")->link, nullptr);
  }
}

/* Literal-operand class: checkerboard/grid/crosshatch uvtiling and uvoffset
 * connected (retained K/V graphs refused "requires literal ... 'uvtiling'"). The
 * link must drive the same scale/offset sockets the literal seeds: the lowered
 * (texcoord * uvtiling - uvoffset) is identical for a literal and a connected
 * constant, and a link plus a literal is rejected. */
TEST(materialx_graph, procedural2d_tiling_accepts_connected_uvtiling_and_uvoffset)
{
  const float2 tiling = make_float2(2.5f, 1.5f);
  const float2 offset = make_float2(0.25f, -0.75f);
  const float2 texcoord = make_float2(0.3f, 0.7f);
  for (const char *nodedef : {"ND_checkerboard_color3", "ND_grid_color3", "ND_crosshatch_color3"}) {
    float3 results[2];
    for (const bool linked : {false, true}) {
      SCOPED_TRACE(testing::Message() << nodedef << " linked=" << linked);
      materialx::Node k_tiling{"KTiling", "ND_constant_vector2"};
      k_tiling.vector2_inputs["value"] = tiling;
      k_tiling.outputs["out"] = materialx::Type::Vector2;
      materialx::Node k_offset{"KOffset", "ND_constant_vector2"};
      k_offset.vector2_inputs["value"] = offset;
      k_offset.outputs["out"] = materialx::Type::Vector2;
      /* A linked texcoord keeps both variants on the runtime (non-folded) route. */
      materialx::Node k_texcoord{"KTexcoord", "ND_constant_vector2"};
      k_texcoord.vector2_inputs["value"] = texcoord;
      k_texcoord.outputs["out"] = materialx::Type::Vector2;
      materialx::Node pattern{"Pattern", nodedef};
      pattern.links["texcoord"] = {"KTexcoord", "out", materialx::Type::Vector2};
      if (linked) {
        pattern.links["uvtiling"] = {"KTiling", "out", materialx::Type::Vector2};
        pattern.links["uvoffset"] = {"KOffset", "out", materialx::Type::Vector2};
      }
      else {
        pattern.vector2_inputs["uvtiling"] = tiling;
        pattern.vector2_inputs["uvoffset"] = offset;
      }
      if (string(nodedef) == "ND_checkerboard_color3") {
        pattern.color3_inputs["color1"] = make_float3(1.0f, 0.0f, 0.0f);
        pattern.color3_inputs["color2"] = make_float3(0.0f, 0.0f, 1.0f);
      }
      else {
        pattern.inputs["thickness"] = 0.1f;
        pattern.int_inputs["staggered"] = 1;
      }
      pattern.outputs["out"] = materialx::Type::Color3;
      const materialx::Graph source{{k_texcoord, k_tiling, k_offset, pattern}};
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
      ShaderNode *scale = materialx_divide_named_node(graph, "Pattern.scale");
      ShaderNode *biased = materialx_divide_named_node(graph, "Pattern.offset");
      ASSERT_NE(scale, nullptr);
      ASSERT_NE(biased, nullptr);
      EXPECT_EQ(scale->input("Vector2")->link != nullptr, linked);
      EXPECT_EQ(biased->input("Vector2")->link != nullptr, linked);
      results[linked ? 1 : 0] = materialx_round_test_vector(biased->output("Vector"));
    }
    EXPECT_NEAR(results[0].x, texcoord.x * tiling.x - offset.x, 1e-6f);
    EXPECT_NEAR(results[0].y, texcoord.y * tiling.y - offset.y, 1e-6f);
    EXPECT_EQ(results[1].x, results[0].x);
    EXPECT_EQ(results[1].y, results[0].y);

    /* Link plus literal for the same operand is ambiguous. */
    materialx::Node k_tiling{"KTiling", "ND_constant_vector2"};
    k_tiling.vector2_inputs["value"] = tiling;
    k_tiling.outputs["out"] = materialx::Type::Vector2;
    materialx::Node both{"Pattern", nodedef};
    both.vector2_inputs["texcoord"] = texcoord;
    both.links["uvtiling"] = {"KTiling", "out", materialx::Type::Vector2};
    both.vector2_inputs["uvtiling"] = tiling;
    both.vector2_inputs["uvoffset"] = offset;
    if (string(nodedef) == "ND_checkerboard_color3") {
      both.color3_inputs["color1"] = make_float3(1.0f);
      both.color3_inputs["color2"] = make_float3(0.0f);
    }
    else {
      both.inputs["thickness"] = 0.1f;
      both.int_inputs["staggered"] = 0;
    }
    both.outputs["out"] = materialx::Type::Color3;
    EXPECT_FALSE(materialx::validate({{k_tiling, both}}));
  }
}

/* Batch 9, literal-operand class: ND_grid_color3 / ND_crosshatch_color3
 * 'thickness' and ND_time_float 'fps' accept a connected float (guard + seed +
 * wire). The connected value drives the same sockets the literal seeds. */
TEST(materialx_graph, grid_crosshatch_thickness_and_time_fps_accept_connected_floats)
{
  materialx::Node thickness{"Thickness", "ND_constant_float"};
  thickness.inputs["value"] = 0.125f;
  thickness.outputs["out"] = materialx::Type::Float;
  materialx::Node fps{"Fps", "ND_constant_float"};
  fps.inputs["value"] = 24.0f;
  fps.outputs["out"] = materialx::Type::Float;
  const auto pattern = [](const char *name, const char *nodedef) {
    materialx::Node node{name, nodedef};
    node.vector2_inputs["texcoord"] = make_float2(0.3f, 0.7f);
    node.vector2_inputs["uvtiling"] = make_float2(4.0f, 4.0f);
    node.vector2_inputs["uvoffset"] = make_float2(0.0f, 0.0f);
    node.links["thickness"] = {"Thickness", "out", materialx::Type::Float};
    node.int_inputs["staggered"] = 0;
    node.outputs["out"] = materialx::Type::Color3;
    return node;
  };
  materialx::Node time{"Time", "ND_time_float"};
  time.links["fps"] = {"Fps", "out", materialx::Type::Float};
  time.outputs["out"] = materialx::Type::Float;
  const materialx::Graph source{{thickness, fps, pattern("Grid", "ND_grid_color3"),
                                 pattern("Crosshatch", "ND_crosshatch_color3"), time}};
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  for (const char *name : {"Grid", "Crosshatch"}) {
    ShaderNode *thick_to_size = lowered.at(string(name) + ".thick_to_size");
    ASSERT_NE(thick_to_size->input("Value2")->link, nullptr) << name;
    EXPECT_EQ(thick_to_size->input("Value2")->link->parent, lowered.at("Thickness")) << name;
    EXPECT_NEAR(materialx_round_test_scalar(thick_to_size->output("Value")), 0.875f, 1e-6f)
        << name;
  }
  for (const char *line : {"Crosshatch.line_diag1.condition", "Crosshatch.line_diag2.condition"}) {
    ShaderInput *radius = lowered.at(line)->input("Value2");
    ASSERT_NE(radius->link, nullptr) << line;
    EXPECT_EQ(radius->link->parent, lowered.at("Thickness")) << line;
  }
  ShaderInput *divisor = lowered.at("Time")->input("Value2");
  ASSERT_NE(divisor->link, nullptr);
  EXPECT_EQ(divisor->link->parent, lowered.at("Fps"));

  /* Literal XOR link. */
  materialx::Node both = pattern("Both", "ND_grid_color3");
  both.inputs["thickness"] = 0.1f;
  EXPECT_FALSE(materialx::validate({{thickness, both}}));
  materialx::Node time_both = time;
  time_both.inputs["fps"] = 30.0f;
  EXPECT_FALSE(materialx::validate({{fps, time_both}}));
  materialx::Node wrong = pattern("Wrong", "ND_grid_color3");
  wrong.links["thickness"] = {"Missing", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::validate({{thickness, wrong}}));
}

/* Batch 10: grid/crosshatch accept a connected Boolean 'staggered' (grid V0
 * geompropvalue_boolean, K1/K2 constant_boolean). The linked gate must give
 * exactly the same tile coordinate as the literal false/true route. */
TEST(materialx_graph, grid_crosshatch_accept_connected_boolean_staggered)
{
  for (const char *nodedef : {"ND_grid_color3", "ND_crosshatch_color3"}) {
    for (const int flag : {0, 1}) {
      SCOPED_TRACE(string(nodedef) + (flag ? " true" : " false"));
      materialx::Node boolean{"Staggered", "ND_constant_boolean"};
      boolean.int_inputs["value"] = flag;
      boolean.outputs["out"] = materialx::Type::Boolean;
      const auto pattern = [&](const char *name, const bool linked) {
        materialx::Node node{name, nodedef};
        /* Row 1 (y * tiling = 1.6): the alternate-row shift is active. */
        node.vector2_inputs["texcoord"] = make_float2(0.3f, 0.4f);
        node.vector2_inputs["uvtiling"] = make_float2(4.0f, 4.0f);
        node.vector2_inputs["uvoffset"] = make_float2(0.0f, 0.0f);
        /* Linked thickness keeps the literal grid off its constant-fold path. */
        node.links["thickness"] = {"Thickness", "out", materialx::Type::Float};
        if (linked) {
          node.links["staggered"] = {"Staggered", "out", materialx::Type::Boolean};
        }
        else {
          node.int_inputs["staggered"] = flag;
        }
        node.outputs["out"] = materialx::Type::Color3;
        return node;
      };
      materialx::Node thickness{"Thickness", "ND_constant_float"};
      thickness.inputs["value"] = 0.25f;
      thickness.outputs["out"] = materialx::Type::Float;
      const materialx::Graph source{
          {boolean, thickness, pattern("Literal", false), pattern("Linked", true)}};
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
      std::unordered_map<string, ShaderNode *> lowered;
      for (ShaderNode *node : graph.nodes) {
        lowered[node->name.string()] = node;
      }
      ShaderNode *gate = lowered.at("Linked.staggered_gate");
      ASSERT_NE(gate->input("Value2")->link, nullptr);
      EXPECT_EQ(lowered.at("Linked.shift_x")->input("Value2")->link, gate->output("Value"));
      EXPECT_EQ(lowered.at("Linked.mod_x")->input("Value1")->link,
                lowered.at("Linked.shift_x")->output("Value"));
      const float literal = materialx_round_test_scalar(lowered.at("Literal.mod_x")->output("Value"));
      const float linked = materialx_round_test_scalar(lowered.at("Linked.mod_x")->output("Value"));
      EXPECT_EQ(literal, linked);
      EXPECT_NEAR(linked, flag ? 0.7f : 0.2f, 1e-5f);
      EXPECT_EQ(materialx_round_test_scalar(lowered.at("Literal.mask")->output("Value")),
                materialx_round_test_scalar(lowered.at("Linked.mask")->output("Value")));
    }
  }
  /* Literal XOR link, and the link must be Boolean. */
  materialx::Node boolean{"Staggered", "ND_constant_boolean"};
  boolean.int_inputs["value"] = 1;
  boolean.outputs["out"] = materialx::Type::Boolean;
  materialx::Node grid{"Grid", "ND_grid_color3"};
  grid.vector2_inputs["texcoord"] = make_float2(0.3f, 0.4f);
  grid.vector2_inputs["uvtiling"] = make_float2(4.0f, 4.0f);
  grid.vector2_inputs["uvoffset"] = make_float2(0.0f, 0.0f);
  grid.inputs["thickness"] = 0.25f;
  grid.links["staggered"] = {"Staggered", "out", materialx::Type::Boolean};
  grid.outputs["out"] = materialx::Type::Color3;
  materialx::Node both = grid;
  both.int_inputs["staggered"] = 1;
  EXPECT_FALSE(materialx::validate({{boolean, both}}));
  materialx::Node wrong = grid;
  wrong.links["staggered"] = {"Staggered", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::validate({{boolean, wrong}}));
}
CCL_NAMESPACE_END
