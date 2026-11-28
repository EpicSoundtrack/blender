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
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace {

/* The same round-graph evaluation scaffolding as the remaining god test
 * TU, copied file-locally (both TUs' tests walk the shared exact-round
 * networks). */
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

/* Evaluates a lowered ramp_gradient math network at x (moved with the
 * family's tests; its only callers live in this TU). */
float ramp_gradient_evaluate(ShaderOutput *output, ShaderNode *x_node, const float x)
{
  ShaderNode *node = output->parent;
  auto *math = dynamic_cast<MathNode *>(node);
  if (math == nullptr) {
    ADD_FAILURE() << "unexpected node in ramp_gradient network: " << node->type->name;
    return 0.0f;
  }
  if (node == x_node) {
    return x;
  }
  const auto operand = [&](const char *name, const float value) {
    ShaderInput *input = math->input(name);
    return input->link ? ramp_gradient_evaluate(input->link, x_node, x) : value;
  };
  const float a = operand("Value1", math->get_value1());
  const float b = operand("Value2", math->get_value2());
  switch (math->get_math_type()) {
    case NODE_MATH_ADD:
      return a + b;
    case NODE_MATH_SUBTRACT:
      return a - b;
    case NODE_MATH_MULTIPLY:
      return a * b;
    case NODE_MATH_DIVIDE:
      return b != 0.0f ? a / b : 0.0f;
    case NODE_MATH_MINIMUM:
      return min(a, b);
    case NODE_MATH_MAXIMUM:
      return max(a, b);
    case NODE_MATH_GREATER_THAN:
      return a > b ? 1.0f : 0.0f;
    default:
      ADD_FAILURE() << "unexpected math type";
      return 0.0f;
  }
}

}  // namespace

TEST(materialx_graph, lowers_top_to_bottom_color_ramp_to_clamped_y_coordinate)
{
  materialx::Node coordinate;
  coordinate.name = "UV";
  coordinate.nodedef = "ND_constant_vector2";
  coordinate.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  coordinate.outputs["out"] = materialx::Type::Vector2;

  materialx::Node ramp;
  ramp.name = "Ramp";
  ramp.nodedef = "ND_ramptb_color3";
  ramp.color3_inputs["valuet"] = make_float3(0.1f, 0.2f, 0.3f);
  ramp.color3_inputs["valueb"] = make_float3(0.7f, 0.8f, 0.9f);
  ramp.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  ramp.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"Ramp", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {coordinate, ramp, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  MixNode *mix = nullptr;
  SeparateXYZNode *separate = nullptr;
  ClampNode *clamp = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Ramp") mix = dynamic_cast<MixNode *>(node);
    if (node->name == "Ramp.coordinate") separate = dynamic_cast<SeparateXYZNode *>(node);
    if (node->name == "Ramp.factor") clamp = dynamic_cast<ClampNode *>(node);
  }
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(separate, nullptr);
  ASSERT_NE(clamp, nullptr);
  EXPECT_EQ(mix->get_mix_type(), NODE_MIX_BLEND);
  EXPECT_EQ(mix->get_color1(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(mix->get_color2(), make_float3(0.7f, 0.8f, 0.9f));
  EXPECT_EQ(clamp->get_clamp_type(), NODE_CLAMP_MINMAX);
  EXPECT_FLOAT_EQ(clamp->get_min(), 0.0f);
  EXPECT_FLOAT_EQ(clamp->get_max(), 1.0f);
  EXPECT_EQ(clamp->input("Value")->link, separate->output("Y"));
  EXPECT_EQ(mix->input("Fac")->link, clamp->output("Result"));
}

TEST(materialx_graph, lowers_scalar_ramps_to_explicit_clamped_arithmetic)
{
  materialx::Node coordinate;
  coordinate.name = "UV";
  coordinate.nodedef = "ND_constant_vector2";
  coordinate.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  coordinate.outputs["out"] = materialx::Type::Vector2;

  materialx::Node ramp;
  ramp.name = "TopToBottomRamp";
  ramp.nodedef = "ND_ramptb_float";
  ramp.inputs["valuet"] = 0.1f;
  ramp.inputs["valueb"] = 0.9f;
  ramp.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  ramp.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"TopToBottomRamp", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {coordinate, ramp, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  SeparateXYZNode *lowered_coordinate = nullptr;
  ClampNode *clamp = nullptr;
  MathNode *delta = nullptr;
  MathNode *product = nullptr;
  MathNode *sum = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered_coordinate = node->name == "TopToBottomRamp.coordinate" ? dynamic_cast<SeparateXYZNode *>(node) : lowered_coordinate;
    clamp = node->name == "TopToBottomRamp.factor" ? dynamic_cast<ClampNode *>(node) : clamp;
    delta = node->name == "TopToBottomRamp.delta" ? dynamic_cast<MathNode *>(node) : delta;
    product = node->name == "TopToBottomRamp.product" ? dynamic_cast<MathNode *>(node) : product;
    sum = node->name == "TopToBottomRamp" ? dynamic_cast<MathNode *>(node) : sum;
  }
  ASSERT_NE(lowered_coordinate, nullptr);
  ASSERT_NE(clamp, nullptr);
  ASSERT_NE(delta, nullptr);
  ASSERT_NE(product, nullptr);
  ASSERT_NE(sum, nullptr);
  EXPECT_EQ(delta->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(product->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(sum->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(delta->get_value1(), 0.9f);
  EXPECT_FLOAT_EQ(delta->get_value2(), 0.1f);
  EXPECT_FLOAT_EQ(sum->get_value1(), 0.1f);
  EXPECT_EQ(clamp->input("Value")->link, lowered_coordinate->output("Y"));
  EXPECT_EQ(product->input("Value2")->link, clamp->output("Result"));
  EXPECT_EQ(product->input("Value1")->link, delta->output("Value"));
  EXPECT_EQ(sum->input("Value2")->link, product->output("Value"));
}

TEST(materialx_graph, lowers_lr_tb_ramps_with_literal_texcoords)
{
  const struct {
    const char *name;
    const char *id;
    materialx::Type type;
    bool top_to_bottom;
  } cases[] = {{"ScalarLR", "ND_ramplr_float", materialx::Type::Float, false},
               {"ScalarTB", "ND_ramptb_float", materialx::Type::Float, true},
               {"ColorLR", "ND_ramplr_color3", materialx::Type::Color3, false},
               {"ColorTB", "ND_ramptb_color3", materialx::Type::Color3, true}};

  for (const auto &test : cases) {
    materialx::Node ramp;
    ramp.name = test.name;
    ramp.nodedef = test.id;
    const char *first_name = test.top_to_bottom ? "valuet" : "valuel";
    const char *second_name = test.top_to_bottom ? "valueb" : "valuer";
    if (test.type == materialx::Type::Float) {
      ramp.inputs[first_name] = 0.1f;
      ramp.inputs[second_name] = 0.9f;
    }
    else {
      ramp.color3_inputs[first_name] = make_float3(0.1f, 0.2f, 0.3f);
      ramp.color3_inputs[second_name] = make_float3(0.7f, 0.8f, 0.9f);
    }
    ramp.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
    ramp.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{ramp}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *coordinate = dynamic_cast<SeparateXYZNode *>(nodes[string(test.name) + ".coordinate"]);
    ASSERT_NE(coordinate, nullptr) << test.id;
    EXPECT_EQ(coordinate->get_vector(), make_float3(0.25f, 0.75f, 0.0f)) << test.id;
    EXPECT_EQ(coordinate->input("Vector")->link, nullptr) << test.id;

    if (test.type == materialx::Type::Float) {
      auto *sum = dynamic_cast<MathNode *>(nodes[test.name]);
      ASSERT_NE(sum, nullptr) << test.id;
      EXPECT_FLOAT_EQ(sum->get_value1(), 0.1f) << test.id;
    }
    else {
      auto *mix = dynamic_cast<MixNode *>(nodes[test.name]);
      ASSERT_NE(mix, nullptr) << test.id;
      EXPECT_EQ(mix->get_color1(), make_float3(0.1f, 0.2f, 0.3f)) << test.id;
      EXPECT_EQ(mix->get_color2(), make_float3(0.7f, 0.8f, 0.9f)) << test.id;
    }
  }
}

TEST(materialx_graph, lowers_color4_lr_tb_ramps_preserving_alpha)
{
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Graph source;
  source.nodes.push_back(uv);
  for (const char *nodedef : {"ND_ramplr_color4", "ND_ramptb_color4"}) {
    materialx::Node ramp;
    ramp.name = nodedef;
    ramp.nodedef = nodedef;
    ramp.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
    if (string(nodedef) == "ND_ramplr_color4") {
      ramp.float4_inputs["valuel"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
      ramp.float4_inputs["valuer"] = make_float4(0.5f, 0.6f, 0.7f, 0.8f);
    }
    else {
      ramp.float4_inputs["valuet"] = make_float4(0.1f, 0.2f, 0.3f, 0.45f);
      ramp.float4_inputs["valueb"] = make_float4(0.5f, 0.6f, 0.7f, 0.85f);
    }
    ramp.outputs["out"] = materialx::Type::Color4;
    source.nodes.push_back(std::move(ramp));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  for (const char *name : {"ND_ramplr_color4", "ND_ramptb_color4"}) {
    ASSERT_NE(dynamic_cast<MixNode *>(nodes[name]), nullptr) << name;
    ASSERT_NE(dynamic_cast<SeparateXYZNode *>(nodes[string(name) + ".coordinate"]), nullptr)
        << name;
    ASSERT_NE(dynamic_cast<ClampNode *>(nodes[string(name) + ".factor"]), nullptr) << name;
    MathNode *alpha_delta = dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha.delta"]);
    MathNode *alpha_product = dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha.product"]);
    MathNode *alpha_sum = dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha"]);
    ASSERT_NE(alpha_delta, nullptr) << name;
    ASSERT_NE(alpha_product, nullptr) << name;
    ASSERT_NE(alpha_sum, nullptr) << name;
    EXPECT_EQ(alpha_delta->get_math_type(), NODE_MATH_SUBTRACT) << name;
    EXPECT_EQ(alpha_product->get_math_type(), NODE_MATH_MULTIPLY) << name;
    EXPECT_EQ(alpha_sum->get_math_type(), NODE_MATH_ADD) << name;
  }
}

TEST(materialx_graph, lowers_literal_ramp_gradient_to_color4_constant)
{
  /* Real MaterialX 1.39 stdlib sources:
   * libraries/stdlib/stdlib_defs.mtlx declares ND_ramp_gradient as ND_ramp's
   * Color4 interval helper; libraries/stdlib/stdlib_ng.mtlx selects previous
   * color outside the active interval/final interval and otherwise mixes
   * color1/color2 with linear, smooth, or step interpolation. This scoped
   * lowering folds only literal controls, preserving RGB plus alpha sidecar. */
  const struct {
    const char *name;
    float x;
    int interpolation;
    float expected_r;
    float expected_alpha;
  } cases[] = {{"Linear", 0.25f, 0, 0.25f, 0.625f},
               {"Smooth", 0.5f, 1, 0.5f, 0.75f},
               {"Step", 0.75f, 2, 0.0f, 0.5f}};

  for (const auto &test : cases) {
    materialx::Node gradient{test.name, "ND_ramp_gradient"};
    gradient.inputs = {{"x", test.x}, {"interval1", 0.0f}, {"interval2", 1.0f}};
    gradient.int_inputs = {{"interpolation", test.interpolation},
                           {"interval_num", 1},
                           {"num_intervals", 2}};
    gradient.float4_inputs = {{"color1", make_float4(0.0f, 0.1f, 0.2f, 0.5f)},
                              {"color2", make_float4(1.0f, 0.9f, 0.8f, 1.0f)},
                              {"prev_color", make_float4(0.25f, 0.25f, 0.25f, 0.25f)}};
    gradient.outputs["out"] = materialx::Type::Color4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{gradient}}, &graph)) << test.name;

    CombineColorNode *color = nullptr;
    ValueNode *alpha = nullptr;
    for (ShaderNode *node : graph.nodes) {
      color = node->name == test.name ? dynamic_cast<CombineColorNode *>(node) : color;
      alpha = node->name == string(test.name) + ".Alpha" ? dynamic_cast<ValueNode *>(node) : alpha;
    }
    ASSERT_NE(color, nullptr) << test.name;
    ASSERT_NE(alpha, nullptr) << test.name;
    EXPECT_FLOAT_EQ(color->get_r(), test.expected_r) << test.name;
    EXPECT_FLOAT_EQ(alpha->get_value(), test.expected_alpha) << test.name;
  }
}

TEST(materialx_graph, folds_literal_ramp_to_exact_color4_constant)
{
  materialx::Node ramp{"Ramp", "ND_ramp"};
  ramp.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
  ramp.int_inputs = {{"type", 0}, {"interpolation", 0}, {"num_intervals", 3}};
  for (int index = 1; index <= 10; index++) {
    ramp.inputs["interval" + std::to_string(index)] = index <= 3 ? float(index - 1) * 0.5f : 1.0f;
    ramp.float4_inputs["color" + std::to_string(index)] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  }
  ramp.float4_inputs["color1"] = make_float4(0.0f, 0.0f, 0.0f, 0.2f);
  ramp.float4_inputs["color2"] = make_float4(1.0f, 0.0f, 0.0f, 0.6f);
  ramp.float4_inputs["color3"] = make_float4(0.0f, 0.0f, 1.0f, 1.0f);
  ramp.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{ramp}}, &graph));

  CombineColorNode *color = nullptr;
  ValueNode *alpha = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color = node->name == "Ramp" ? dynamic_cast<CombineColorNode *>(node) : color;
    alpha = node->name == "Ramp.Alpha" ? dynamic_cast<ValueNode *>(node) : alpha;
  }
  ASSERT_NE(color, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_FLOAT_EQ(color->get_r(), 0.5f);
  EXPECT_FLOAT_EQ(color->get_g(), 0.0f);
  EXPECT_FLOAT_EQ(color->get_b(), 0.0f);
  EXPECT_FLOAT_EQ(alpha->get_value(), 0.4f);
}

TEST(materialx_graph, lowers_vector_ramps_and_splits_to_native_vector_mix)
{
  materialx::Node uv{"UV", "ND_constant_vector2"};
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  const struct {
    const char *id;
    materialx::Type type;
    bool split;
    bool top_to_bottom;
  } cases[] = {{"ND_ramplr_vector2", materialx::Type::Vector2, false, false},
               {"ND_ramptb_vector2", materialx::Type::Vector2, false, true},
               {"ND_ramplr_vector3", materialx::Type::Vector3, false, false},
               {"ND_ramptb_vector3", materialx::Type::Vector3, false, true},
               {"ND_splitlr_vector2", materialx::Type::Vector2, true, false},
               {"ND_splittb_vector2", materialx::Type::Vector2, true, true},
               {"ND_splitlr_vector3", materialx::Type::Vector3, true, false},
               {"ND_splittb_vector3", materialx::Type::Vector3, true, true}};

  for (const auto &test : cases) {
    materialx::Node node{"Procedural", test.id};
    const char *first_name = test.top_to_bottom ? "valuet" : "valuel";
    const char *second_name = test.top_to_bottom ? "valueb" : "valuer";
    if (test.type == materialx::Type::Vector2) {
      node.vector2_inputs[first_name] = make_float2(0.1f, 0.2f);
      node.vector2_inputs[second_name] = make_float2(0.7f, 0.8f);
    }
    else {
      node.vector3_inputs[first_name] = make_float3(0.1f, 0.2f, 0.3f);
      node.vector3_inputs[second_name] = make_float3(0.7f, 0.8f, 0.9f);
    }
    if (test.split) {
      node.inputs["center"] = 0.375f;
    }
    node.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
    node.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{uv, node}}, &graph)) << test.id;
    MixVectorNode *mix = nullptr;
    ShaderNode *axis = nullptr;
    ShaderNode *factor = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      mix = lowered->name == "Procedural" ? dynamic_cast<MixVectorNode *>(lowered) : mix;
      axis = lowered->name == "Procedural.coordinate" ? lowered : axis;
      factor = lowered->name == "Procedural.factor" ? lowered : factor;
    }
    ASSERT_NE(mix, nullptr) << test.id;
    ASSERT_NE(axis, nullptr) << test.id;
    ASSERT_NE(factor, nullptr) << test.id;
    EXPECT_EQ(mix->input("Factor")->link, factor->output(test.split ? "Value" : "Result"))
        << test.id;
    EXPECT_EQ(factor->input(test.split ? "Value1" : "Value")->link,
              axis->output(test.top_to_bottom ? "Y" : "X"))
        << test.id;
    /* Splits reverse the endpoints: factor = (axis < center) selects A. */
    const float3 first = make_float3(0.1f, 0.2f, test.type == materialx::Type::Vector2 ? 0.0f : 0.3f);
    const float3 second = make_float3(0.7f, 0.8f, test.type == materialx::Type::Vector2 ? 0.0f : 0.9f);
    EXPECT_EQ(mix->get_a(), test.split ? second : first) << test.id;
    EXPECT_EQ(mix->get_b(), test.split ? first : second) << test.id;
  }
}

TEST(materialx_graph, lowers_vector_ramps_with_literal_texcoords)
{
  const struct {
    const char *id;
    materialx::Type type;
    bool top_to_bottom;
  } cases[] = {{"ND_ramplr_vector2", materialx::Type::Vector2, false},
               {"ND_ramptb_vector2", materialx::Type::Vector2, true},
               {"ND_ramplr_vector3", materialx::Type::Vector3, false},
               {"ND_ramptb_vector3", materialx::Type::Vector3, true}};

  for (const auto &test : cases) {
    materialx::Node node{"VectorRamp", test.id};
    const char *first_name = test.top_to_bottom ? "valuet" : "valuel";
    const char *second_name = test.top_to_bottom ? "valueb" : "valuer";
    if (test.type == materialx::Type::Vector2) {
      node.vector2_inputs[first_name] = make_float2(0.1f, 0.2f);
      node.vector2_inputs[second_name] = make_float2(0.7f, 0.8f);
    }
    else {
      node.vector3_inputs[first_name] = make_float3(0.1f, 0.2f, 0.3f);
      node.vector3_inputs[second_name] = make_float3(0.7f, 0.8f, 0.9f);
    }
    node.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
    node.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *lowered : graph.nodes) {
      nodes[lowered->name.string()] = lowered;
    }
    auto *mix = dynamic_cast<MixVectorNode *>(nodes["VectorRamp"]);
    auto *axis = dynamic_cast<SeparateXYZNode *>(nodes["VectorRamp.coordinate"]);
    ASSERT_NE(mix, nullptr) << test.id;
    ASSERT_NE(axis, nullptr) << test.id;
    EXPECT_EQ(axis->get_vector(), make_float3(0.25f, 0.75f, 0.0f)) << test.id;
    EXPECT_EQ(axis->input("Vector")->link, nullptr) << test.id;
    EXPECT_EQ(mix->get_a(), make_float3(0.1f, 0.2f, test.type == materialx::Type::Vector2 ? 0.0f : 0.3f))
        << test.id;
    EXPECT_EQ(mix->get_b(), make_float3(0.7f, 0.8f, test.type == materialx::Type::Vector2 ? 0.0f : 0.9f))
        << test.id;
  }
}

TEST(materialx_graph, lowers_procedural2d_remainder_ramp4_scalar_color_and_vector4)
{
  /* Real MaterialX 1.39 stdlib sources:
   * libraries/stdlib/stdlib_defs.mtlx declares ND_ramp4_float/color3/color4/vector4
   * in nodegroup="procedural2d"; libraries/stdlib/stdlib_ng.mtlx NG_ramp4_*
   * clamps texcoord, extracts s/t, mixes the top and bottom rows by s, then
   * mixes those row results by t. */
  materialx::Node uv{"UV", "ND_constant_vector2"};
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node scalar{"Ramp4Float", "ND_ramp4_float"};
  scalar.inputs = {{"valuetl", 0.1f}, {"valuetr", 0.3f}, {"valuebl", 0.5f}, {"valuebr", 0.7f}};
  scalar.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node color3{"Ramp4Color3", "ND_ramp4_color3"};
  color3.color3_inputs = {{"valuetl", make_float3(0.1f, 0.2f, 0.3f)},
                          {"valuetr", make_float3(0.4f, 0.5f, 0.6f)},
                          {"valuebl", make_float3(0.7f, 0.8f, 0.9f)},
                          {"valuebr", make_float3(1.0f, 1.1f, 1.2f)}};
  color3.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node color4{"Ramp4Color4", "ND_ramp4_color4"};
  color4.float4_inputs = {{"valuetl", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                          {"valuetr", make_float4(0.5f, 0.6f, 0.7f, 0.8f)},
                          {"valuebl", make_float4(0.9f, 1.0f, 1.1f, 1.2f)},
                          {"valuebr", make_float4(1.3f, 1.4f, 1.5f, 1.6f)}};
  color4.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  color4.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector4{"Ramp4Vector4", "ND_ramp4_vector4"};
  vector4.vector4_inputs = {{"valuetl", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                            {"valuetr", make_float4(0.5f, 0.6f, 0.7f, 0.8f)},
                            {"valuebl", make_float4(0.9f, 1.0f, 1.1f, 1.2f)},
                            {"valuebr", make_float4(1.3f, 1.4f, 1.5f, 1.6f)}};
  vector4.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  vector4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extract_alpha{"ExtractAlpha", "ND_extract_color4"};
  extract_alpha.links["in"] = {"Ramp4Color4", "out", materialx::Type::Color4};
  extract_alpha.int_inputs["index"] = 3;
  extract_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node extract_w{"ExtractW", "ND_extract_vector4"};
  extract_w.links["in"] = {"Ramp4Vector4", "out", materialx::Type::Vector4};
  extract_w.int_inputs["index"] = 3;
  extract_w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{uv, scalar, color3, color4, vector4, extract_alpha, extract_w}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Ramp4Float"]), nullptr);
  ASSERT_NE(dynamic_cast<MixNode *>(nodes["Ramp4Color3"]), nullptr);
  ASSERT_NE(dynamic_cast<MixNode *>(nodes["Ramp4Color4"]), nullptr);
  ASSERT_NE(dynamic_cast<MixVectorNode *>(nodes["Ramp4Vector4"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Ramp4Color4.Alpha"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Ramp4Vector4.W"]), nullptr);
  EXPECT_EQ(nodes["Ramp4Float"]->input("Value2")->link,
            nodes["Ramp4Float.product"]->output("Value"));
  EXPECT_EQ(nodes["Ramp4Color3"]->input("Color1")->link,
            nodes["Ramp4Color3.top"]->output("Color"));
  EXPECT_EQ(nodes["Ramp4Color4.Alpha"]->input("Value1")->link,
            nodes["Ramp4Color4.Alpha.top"]->output("Value"));
  EXPECT_EQ(nodes["Ramp4Vector4.W"]->input("Value1")->link,
            nodes["Ramp4Vector4.W.top"]->output("Value"));
  EXPECT_FALSE(nodes.contains("ExtractW"));
}

TEST(materialx_graph, lowers_procedural2d_remainder_vector4_ramps_and_splits)
{
  /* Real MaterialX 1.39 stdlib_defs.mtlx declares ND_ramplr_vector4,
   * ND_ramptb_vector4, ND_splitlr_vector4, and ND_splittb_vector4 in
   * nodegroup="procedural2d" next to the existing vector2/vector3 forms. */
  materialx::Node uv{"UV", "ND_constant_vector2"};
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  const struct {
    const char *name;
    const char *id;
    bool top_to_bottom;
    bool split;
  } cases[] = {{"RampLR", "ND_ramplr_vector4", false, false},
               {"RampTB", "ND_ramptb_vector4", true, false},
               {"SplitLR", "ND_splitlr_vector4", false, true},
               {"SplitTB", "ND_splittb_vector4", true, true}};

  materialx::Graph source;
  source.nodes.push_back(uv);
  for (const auto &test : cases) {
    materialx::Node node{test.name, test.id};
    node.vector4_inputs[test.top_to_bottom ? "valuet" : "valuel"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
    node.vector4_inputs[test.top_to_bottom ? "valueb" : "valuer"] = make_float4(0.5f, 0.6f, 0.7f, 0.8f);
    if (test.split) {
      node.inputs["center"] = 0.375f;
    }
    node.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
    node.outputs["out"] = materialx::Type::Vector4;
    source.nodes.push_back(std::move(node));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  for (const auto &test : cases) {
    ASSERT_NE(dynamic_cast<MixVectorNode *>(nodes[test.name]), nullptr) << test.id;
    if (test.split) {
      auto *w = dynamic_cast<MixFloatNode *>(nodes[string(test.name) + ".W"]);
      ASSERT_NE(w, nullptr) << test.id;
      EXPECT_FLOAT_EQ(w->get_a(), 0.8f);
      EXPECT_FLOAT_EQ(w->get_b(), 0.4f);
      EXPECT_TRUE(w->get_use_clamp());
      ASSERT_NE(nodes[string(test.name) + ".factor"], nullptr) << test.id;
      EXPECT_EQ(w->input("Factor")->link,
                nodes[string(test.name) + ".factor"]->output("Value")) << test.id;
      ASSERT_NE(w->output("Result"), nullptr) << test.id;
    }
    else {
      ASSERT_NE(dynamic_cast<MathNode *>(nodes[string(test.name) + ".W"]), nullptr) << test.id;
      ASSERT_NE(nodes[string(test.name) + ".W"]->input("Value2")->link, nullptr) << test.id;
    }
  }
}

TEST(materialx_graph, lowers_vector2_and_vector3_ramp4_bilinear_mixes)
{
  /* MaterialX stdlib_defs.mtlx declares ND_ramp4_vector2/vector3 in the
   * procedural2d group. stdlib_ng.mtlx NG_ramp4_vector2/vector3 clamps the
   * Vector2 texcoord, extracts s/t, mixes top and bottom rows by s, then
   * mixes those two results by t. */
  materialx::Node uv{"UV", "ND_constant_vector2"};
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  const struct {
    const char *id;
    materialx::Type type;
  } cases[] = {{"ND_ramp4_vector2", materialx::Type::Vector2},
               {"ND_ramp4_vector3", materialx::Type::Vector3}};

  for (const auto &test : cases) {
    materialx::Node ramp{"Ramp4", test.id};
    if (test.type == materialx::Type::Vector2) {
      ramp.vector2_inputs["valuetl"] = make_float2(0.1f, 0.2f);
      ramp.vector2_inputs["valuetr"] = make_float2(0.3f, 0.4f);
      ramp.vector2_inputs["valuebl"] = make_float2(0.5f, 0.6f);
      ramp.vector2_inputs["valuebr"] = make_float2(0.7f, 0.8f);
    }
    else {
      ramp.vector3_inputs["valuetl"] = make_float3(0.1f, 0.2f, 0.3f);
      ramp.vector3_inputs["valuetr"] = make_float3(0.4f, 0.5f, 0.6f);
      ramp.vector3_inputs["valuebl"] = make_float3(0.7f, 0.8f, 0.9f);
      ramp.vector3_inputs["valuebr"] = make_float3(1.0f, 1.1f, 1.2f);
    }
    ramp.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
    ramp.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{uv, ramp}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *coordinate_minimum = dynamic_cast<VectorMathNode *>(nodes["Ramp4.coordinate.minimum"]);
    auto *coordinate = dynamic_cast<VectorMathNode *>(nodes["Ramp4.coordinate"]);
    auto *axis = dynamic_cast<SeparateXYZNode *>(nodes["Ramp4.axis"]);
    auto *top = dynamic_cast<MixVectorNode *>(nodes["Ramp4.top"]);
    auto *bottom = dynamic_cast<MixVectorNode *>(nodes["Ramp4.bottom"]);
    auto *result = dynamic_cast<MixVectorNode *>(nodes["Ramp4"]);
    ASSERT_NE(coordinate_minimum, nullptr) << test.id;
    ASSERT_NE(coordinate, nullptr) << test.id;
    ASSERT_NE(axis, nullptr) << test.id;
    ASSERT_NE(top, nullptr) << test.id;
    ASSERT_NE(bottom, nullptr) << test.id;
    ASSERT_NE(result, nullptr) << test.id;
    EXPECT_EQ(coordinate_minimum->get_math_type(), NODE_VECTOR_MATH_MINIMUM) << test.id;
    EXPECT_EQ(coordinate->get_math_type(), NODE_VECTOR_MATH_MAXIMUM) << test.id;
    EXPECT_EQ(coordinate_minimum->get_vector2(), make_float3(1.0f)) << test.id;
    EXPECT_EQ(coordinate->get_vector2(), zero_float3()) << test.id;
    ASSERT_NE(axis->input("Vector")->link, nullptr) << test.id;
    EXPECT_FALSE(coordinate->output("Vector")->links.empty()) << test.id;
    EXPECT_EQ(top->input("Factor")->link, axis->output("X")) << test.id;
    EXPECT_EQ(bottom->input("Factor")->link, axis->output("X")) << test.id;
    EXPECT_EQ(result->input("Factor")->link, axis->output("Y")) << test.id;
    EXPECT_EQ(result->input("A")->link, top->output("Result")) << test.id;
    EXPECT_EQ(result->input("B")->link, bottom->output("Result")) << test.id;
    EXPECT_EQ(result->get_a(), zero_float3()) << test.id;
    EXPECT_EQ(result->get_b(), zero_float3()) << test.id;
    if (test.type == materialx::Type::Vector2) {
      EXPECT_EQ(top->get_a(), make_float3(0.1f, 0.2f, 0.0f)) << test.id;
      EXPECT_EQ(bottom->get_b(), make_float3(0.7f, 0.8f, 0.0f)) << test.id;
    }
    else {
      EXPECT_EQ(top->get_a(), make_float3(0.1f, 0.2f, 0.3f)) << test.id;
      EXPECT_EQ(bottom->get_b(), make_float3(1.0f, 1.1f, 1.2f)) << test.id;
    }
  }
}

TEST(materialx_graph, lowers_ramp4_family_with_literal_texcoords)
{
  const struct {
    const char *name;
    const char *id;
    materialx::Type type;
  } cases[] = {{"Ramp4Float", "ND_ramp4_float", materialx::Type::Float},
               {"Ramp4Color3", "ND_ramp4_color3", materialx::Type::Color3},
               {"Ramp4Color4", "ND_ramp4_color4", materialx::Type::Color4},
               {"Ramp4Vector2", "ND_ramp4_vector2", materialx::Type::Vector2},
               {"Ramp4Vector3", "ND_ramp4_vector3", materialx::Type::Vector3},
               {"Ramp4Vector4", "ND_ramp4_vector4", materialx::Type::Vector4}};

  for (const auto &test : cases) {
    materialx::Node ramp{test.name, test.id};
    if (test.type == materialx::Type::Float) {
      ramp.inputs = {{"valuetl", 0.1f}, {"valuetr", 0.3f}, {"valuebl", 0.5f}, {"valuebr", 0.7f}};
    }
    else if (test.type == materialx::Type::Color3) {
      ramp.color3_inputs = {{"valuetl", make_float3(0.1f, 0.2f, 0.3f)},
                            {"valuetr", make_float3(0.4f, 0.5f, 0.6f)},
                            {"valuebl", make_float3(0.7f, 0.8f, 0.9f)},
                            {"valuebr", make_float3(1.0f, 1.1f, 1.2f)}};
    }
    else if (test.type == materialx::Type::Color4) {
      ramp.float4_inputs = {{"valuetl", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                            {"valuetr", make_float4(0.5f, 0.6f, 0.7f, 0.8f)},
                            {"valuebl", make_float4(0.9f, 1.0f, 1.1f, 1.2f)},
                            {"valuebr", make_float4(1.3f, 1.4f, 1.5f, 1.6f)}};
    }
    else if (test.type == materialx::Type::Vector2) {
      ramp.vector2_inputs = {{"valuetl", make_float2(0.1f, 0.2f)},
                             {"valuetr", make_float2(0.3f, 0.4f)},
                             {"valuebl", make_float2(0.5f, 0.6f)},
                             {"valuebr", make_float2(0.7f, 0.8f)}};
    }
    else if (test.type == materialx::Type::Vector3) {
      ramp.vector3_inputs = {{"valuetl", make_float3(0.1f, 0.2f, 0.3f)},
                             {"valuetr", make_float3(0.4f, 0.5f, 0.6f)},
                             {"valuebl", make_float3(0.7f, 0.8f, 0.9f)},
                             {"valuebr", make_float3(1.0f, 1.1f, 1.2f)}};
    }
    else {
      ramp.vector4_inputs = {{"valuetl", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                             {"valuetr", make_float4(0.5f, 0.6f, 0.7f, 0.8f)},
                             {"valuebl", make_float4(0.9f, 1.0f, 1.1f, 1.2f)},
                             {"valuebr", make_float4(1.3f, 1.4f, 1.5f, 1.6f)}};
    }
    ramp.vector2_inputs["texcoord"] = make_float2(0.25f, 0.75f);
    ramp.outputs["out"] = test.type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{ramp}}, &graph)) << test.id;

    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
    }
    auto *coordinate_minimum = dynamic_cast<VectorMathNode *>(nodes[string(test.name) + ".coordinate.minimum"]);
    ASSERT_NE(coordinate_minimum, nullptr) << test.id;
    EXPECT_EQ(coordinate_minimum->get_vector1(), make_float3(0.25f, 0.75f, 0.0f)) << test.id;
    EXPECT_EQ(coordinate_minimum->input("Vector1")->link, nullptr) << test.id;
  }
}

TEST(materialx_graph, lowers_measured_procedural2d_ramp_fixture_literal_samples)
{
  /* Every ramplr/ramptb/ramp4 typed sibling is
   * exercised with the deterministic literal texcoords [-0.5,0.25],
   * [0.25,0.75], and [1.5,1.5]. The clamp endpoints are the measured-risk
   * cases: lowering must seed the literal coordinate into the native clamp
   * prelude instead of evaluating from the default zero vector. */
  const struct {
    const char *category;
    const char *suffix;
    materialx::Type type;
  } cases[] = {{"ramplr", "color3", materialx::Type::Color3},
               {"ramplr", "color4", materialx::Type::Color4},
               {"ramplr", "float", materialx::Type::Float},
               {"ramplr", "vector2", materialx::Type::Vector2},
               {"ramplr", "vector3", materialx::Type::Vector3},
               {"ramplr", "vector4", materialx::Type::Vector4},
               {"ramptb", "color3", materialx::Type::Color3},
               {"ramptb", "color4", materialx::Type::Color4},
               {"ramptb", "float", materialx::Type::Float},
               {"ramptb", "vector2", materialx::Type::Vector2},
               {"ramptb", "vector3", materialx::Type::Vector3},
               {"ramptb", "vector4", materialx::Type::Vector4},
               {"ramp4", "color3", materialx::Type::Color3},
               {"ramp4", "color4", materialx::Type::Color4},
               {"ramp4", "float", materialx::Type::Float},
               {"ramp4", "vector2", materialx::Type::Vector2},
               {"ramp4", "vector3", materialx::Type::Vector3},
               {"ramp4", "vector4", materialx::Type::Vector4}};
  const float2 samples[] = {make_float2(-0.5f, 0.25f),
                            make_float2(0.25f, 0.75f),
                            make_float2(1.5f, 1.5f)};

  const auto set_value = [](materialx::Node &node,
                            const char *name,
                            const materialx::Type type,
                            const float seed) {
    if (type == materialx::Type::Float) {
      node.inputs[name] = seed + 0.25f;
    }
    else if (type == materialx::Type::Color3) {
      node.color3_inputs[name] = make_float3(seed + 0.25f, seed + 1.25f, seed + 2.25f);
    }
    else if (type == materialx::Type::Color4) {
      node.float4_inputs[name] = make_float4(seed + 0.25f,
                                             seed + 1.25f,
                                             seed + 2.25f,
                                             seed + 3.25f);
    }
    else if (type == materialx::Type::Vector2) {
      node.vector2_inputs[name] = make_float2(seed + 0.25f, seed + 1.25f);
    }
    else if (type == materialx::Type::Vector3) {
      node.vector3_inputs[name] = make_float3(seed + 0.25f, seed + 1.25f, seed + 2.25f);
    }
    else {
      node.vector4_inputs[name] = make_float4(seed + 0.25f,
                                             seed + 1.25f,
                                             seed + 2.25f,
                                             seed + 3.25f);
    }
  };

  for (const auto &test : cases) {
    const string nodedef = string("ND_") + test.category + "_" + test.suffix;
    for (int sample_index = 0; sample_index < 3; sample_index++) {
      materialx::Node ramp;
      ramp.name = string(test.category) + "_" + test.suffix;
      ramp.nodedef = nodedef;
      const char *ports[] = {"valuetl", "valuetr", "valuebl", "valuebr"};
      const char *lr_ports[] = {"valuel", "valuer"};
      const char *tb_ports[] = {"valuet", "valueb"};
      const int port_count = string(test.category) == "ramp4" ? 4 : 2;
      const char **active_ports = string(test.category) == "ramp4" ? ports :
                                  string(test.category) == "ramplr" ? lr_ports :
                                                                       tb_ports;
      for (int port = 0; port < port_count; port++) {
        set_value(ramp, active_ports[port], test.type, sample_index * 5.0f + port);
      }
      ramp.vector2_inputs["texcoord"] = samples[sample_index];
      ramp.outputs["out"] = test.type;

      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower({{ramp}}, &graph, &error)) << nodedef << ": " << error;

      std::unordered_map<string, ShaderNode *> nodes;
      for (ShaderNode *node : graph.nodes) {
        nodes[node->name.string()] = node;
      }
      if (string(test.category) == "ramp4") {
        auto *coordinate_minimum = dynamic_cast<VectorMathNode *>(
            nodes[ramp.name + ".coordinate.minimum"]);
        ASSERT_NE(coordinate_minimum, nullptr) << nodedef;
        EXPECT_EQ(coordinate_minimum->get_vector1(), make_float3(samples[sample_index], 0.0f))
            << nodedef;
        EXPECT_EQ(coordinate_minimum->input("Vector1")->link, nullptr) << nodedef;
      }
      else {
        auto *coordinate = dynamic_cast<SeparateXYZNode *>(nodes[ramp.name + ".coordinate"]);
        ASSERT_NE(coordinate, nullptr) << nodedef;
        EXPECT_EQ(coordinate->get_vector(), make_float3(samples[sample_index], 0.0f))
            << nodedef;
        EXPECT_EQ(coordinate->input("Vector")->link, nullptr) << nodedef;
      }
    }
  }
}

TEST(materialx_graph, lowers_color4_ramps_with_installed_zero_color_defaults)
{
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  for (const char *nodedef : {"ND_ramplr_color4", "ND_ramptb_color4"}) {
    materialx::Node ramp;
    ramp.name = nodedef;
    ramp.nodedef = nodedef;
    ramp.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
    ramp.outputs["out"] = materialx::Type::Color4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{uv, ramp}}, &graph)) << nodedef;
    MixNode *mix = nullptr;
    MathNode *alpha_delta = nullptr;
    MathNode *alpha_sum = nullptr;
    for (ShaderNode *node : graph.nodes) {
      mix = node->name == nodedef ? dynamic_cast<MixNode *>(node) : mix;
      alpha_delta = node->name == string(nodedef) + ".Alpha.delta" ?
                        dynamic_cast<MathNode *>(node) :
                        alpha_delta;
      alpha_sum = node->name == string(nodedef) + ".Alpha" ? dynamic_cast<MathNode *>(node) :
                                                             alpha_sum;
    }
    ASSERT_NE(mix, nullptr) << nodedef;
    ASSERT_NE(alpha_delta, nullptr) << nodedef;
    ASSERT_NE(alpha_sum, nullptr) << nodedef;
    EXPECT_EQ(mix->get_color1(), zero_float3()) << nodedef;
    EXPECT_EQ(mix->get_color2(), zero_float3()) << nodedef;
    EXPECT_FLOAT_EQ(alpha_delta->get_value1(), 0.0f) << nodedef;
    EXPECT_FLOAT_EQ(alpha_delta->get_value2(), 0.0f) << nodedef;
    EXPECT_FLOAT_EQ(alpha_sum->get_value1(), 0.0f) << nodedef;
  }
}

TEST(materialx_graph, rejects_invalid_linked_color4_ramp_values_atomically)
{
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(1.0f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node ramp;
  ramp.name = "Ramp";
  ramp.nodedef = "ND_ramplr_color4";
  ramp.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  ramp.links["valuel"] = {"Color", "out", materialx::Type::Color4};
  ramp.outputs["out"] = materialx::Type::Color4;

  EXPECT_FALSE(materialx::validate({{uv, color, ramp}}));
  ShaderGraph graph;
  graph.create_node<PrincipledBsdfNode>();
  EXPECT_FALSE(materialx::lower({{uv, color, ramp}}, &graph));
  int principled_count = 0;
  for (ShaderNode *shader_node : graph.nodes) {
    if (shader_node->type == PrincipledBsdfNode::get_node_type()) {
      principled_count++;
    }
  }
  EXPECT_EQ(principled_count, 1);
}

/* Batch 10: ND_ramp with a connected texcoord lowers to a per-pixel math-node
 * expansion of NG_ramp. SVM-evaluate it against the literal fold of the same
 * ramp at the same texcoord, for every type and interpolation. */
TEST(materialx_graph, connected_texcoord_ramp_matches_literal_fold_per_pixel)
{
  const float2 samples[] = {make_float2(0.05f, 0.9f), make_float2(0.3f, 0.2f),
                            make_float2(0.5f, 0.5f), make_float2(0.62f, 0.41f),
                            make_float2(0.77f, 0.13f), make_float2(0.95f, 0.66f),
                            make_float2(0.25f, 0.75f), make_float2(0.0f, 1.0f)};
  for (int type = 0; type <= 3; type++) {
    for (int interpolation = 0; interpolation <= 2; interpolation++) {
      for (const float2 uv : samples) {
        SCOPED_TRACE(std::to_string(type) + "/" + std::to_string(interpolation) + " @ " +
                     std::to_string(uv.x) + "," + std::to_string(uv.y));
        materialx::Node ramp{"Ramp", "ND_ramp"};
        ramp.int_inputs = {{"type", type}, {"interpolation", interpolation}, {"num_intervals", 4}};
        const float intervals[] = {0.1f, 0.35f, 0.6f, 0.85f};
        for (int index = 1; index <= 10; index++) {
          ramp.inputs["interval" + std::to_string(index)] = index <= 4 ? intervals[index - 1] : 1.0f;
          ramp.float4_inputs["color" + std::to_string(index)] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
        ramp.float4_inputs["color1"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
        ramp.float4_inputs["color2"] = make_float4(0.9f, 0.1f, 0.5f, 0.2f);
        ramp.float4_inputs["color3"] = make_float4(0.2f, 0.8f, 0.1f, 0.9f);
        ramp.float4_inputs["color4"] = make_float4(0.6f, 0.6f, 0.9f, 0.5f);
        ramp.outputs["out"] = materialx::Type::Color4;
        materialx::Node literal = ramp;
        literal.vector2_inputs["texcoord"] = uv;
        ShaderGraph literal_graph;
        ASSERT_TRUE(materialx::lower({{literal}}, &literal_graph));
        float3 expected_rgb = zero_float3();
        float expected_alpha = 0.0f;
        for (ShaderNode *node : literal_graph.nodes) {
          if (node->name == "Ramp") {
            expected_rgb = materialx_round_test_vector(node->output("Color"));
          }
          if (node->name == "Ramp.Alpha") {
            expected_alpha = materialx_round_test_scalar(node->output("Value"));
          }
        }
        materialx::Node coordinate{"UV", "ND_constant_vector2"};
        coordinate.vector2_inputs["value"] = uv;
        coordinate.outputs["out"] = materialx::Type::Vector2;
        materialx::Node dynamic = ramp;
        dynamic.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
        const materialx::Graph source{{coordinate, dynamic}};
        ASSERT_TRUE(materialx::validate(source));
        ShaderGraph graph;
        string error;
        ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
        ShaderNode *color = nullptr;
        ShaderNode *alpha = nullptr;
        for (ShaderNode *node : graph.nodes) {
          color = node->name == "Ramp" ? node : color;
          alpha = node->name == "Ramp.Alpha" ? node : alpha;
        }
        ASSERT_NE(color, nullptr);
        ASSERT_NE(alpha, nullptr);
        ASSERT_NE(color->input("Red")->link, nullptr);
        const float3 rgb = materialx_round_test_vector(color->output("Color"));
        EXPECT_NEAR(rgb.x, expected_rgb.x, 2e-6f);
        EXPECT_NEAR(rgb.y, expected_rgb.y, 2e-6f);
        EXPECT_NEAR(rgb.z, expected_rgb.z, 2e-6f);
        EXPECT_NEAR(materialx_round_test_scalar(alpha->output("Value")), expected_alpha, 2e-6f);
      }
    }
  }
  /* Literal XOR link. */
  materialx::Node both{"Ramp", "ND_ramp"};
  both.int_inputs = {{"type", 0}, {"interpolation", 0}, {"num_intervals", 2}};
  for (int index = 1; index <= 10; index++) {
    both.inputs["interval" + std::to_string(index)] = index == 1 ? 0.0f : 1.0f;
    both.float4_inputs["color" + std::to_string(index)] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  }
  both.outputs["out"] = materialx::Type::Color4;
  both.vector2_inputs["texcoord"] = make_float2(0.5f, 0.5f);
  both.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  materialx::Node coordinate{"UV", "ND_constant_vector2"};
  coordinate.vector2_inputs["value"] = make_float2(0.5f, 0.5f);
  coordinate.outputs["out"] = materialx::Type::Vector2;
  EXPECT_FALSE(materialx::validate({{coordinate, both}}));
}

/* Batch 11: NG_ramp_gradient is MaterialX-defined for any interval order and
 * interpolation (1.39.4 genglsl/genmdl): reversed intervals select color2 for
 * linear (clamp -> i2, remap -> 1), smooth (x >= i2 -> 1) and step; a missing
 * switch arm (interpolation >= 3) is the (0,0,0,0) default; linear with
 * interval1 == interval2 and x > interval1 is 0/0 and stays refused. */
TEST(materialx_graph, ramp_gradient_reversed_equal_and_missing_arm_intervals)
{
  const float4 color1 = make_float4(-2.0f, 0.5f, 1.0f, -1.0f);
  const float4 color2 = make_float4(2.0f, -1.0f, 3.0f, 0.5f);
  const float4 previous = make_float4(-3.0f, 2.0f, -0.5f, -2.0f);
  const struct {
    const char *name;
    float x, interval1, interval2;
    int interpolation, interval_num, num_intervals;
    bool valid;
    float4 expected;
  } cases[] = {
      {"ReversedLinear", 1.5f, 1.0f, 0.0f, 0, 1, 2, true, color2},
      {"ReversedSmooth", 1.5f, 1.0f, 0.0f, 1, 1, 2, true, color2},
      {"ReversedStep", 1.5f, 1.0f, 0.0f, 2, 1, 2, true, color2},
      {"ReversedMissingArm", 1.5f, 1.0f, 0.0f, 3, 1, 2, true, make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
      {"ReversedCountOverride", 1.5f, 1.0f, 0.0f, 0, 2, 2, true, previous},
      {"ReversedPrevious", -0.5f, 1.0f, 0.0f, 0, 1, 2, true, previous},
      {"NegativeInterpolationIsLinear", 0.25f, 0.0f, 1.0f, -1, 1, 2, true,
       color1 * 0.75f + color2 * 0.25f},
      {"EqualSmooth", 0.75f, 0.5f, 0.5f, 1, 1, 2, true, color2},
      {"EqualStep", 0.75f, 0.5f, 0.5f, 2, 1, 2, true, color2},
      {"EqualLinearPrevious", 0.25f, 0.5f, 0.5f, 0, 1, 2, true, previous},
      {"EqualLinearNaN", 0.75f, 0.5f, 0.5f, 0, 1, 2, false, previous},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    materialx::Node gradient{test.name, "ND_ramp_gradient"};
    gradient.inputs = {{"x", test.x}, {"interval1", test.interval1}, {"interval2", test.interval2}};
    gradient.int_inputs = {{"interpolation", test.interpolation},
                           {"interval_num", test.interval_num},
                           {"num_intervals", test.num_intervals}};
    gradient.float4_inputs = {{"color1", color1}, {"color2", color2}, {"prev_color", previous}};
    gradient.outputs["out"] = materialx::Type::Color4;
    EXPECT_EQ(materialx::validate({{gradient}}), test.valid);
    if (!test.valid) {
      continue;
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{gradient}}, &graph));
    CombineColorNode *color = nullptr;
    ValueNode *alpha = nullptr;
    for (ShaderNode *node : graph.nodes) {
      color = node->name == test.name ? dynamic_cast<CombineColorNode *>(node) : color;
      alpha = node->name == string(test.name) + ".Alpha" ? dynamic_cast<ValueNode *>(node) : alpha;
    }
    ASSERT_NE(color, nullptr);
    ASSERT_NE(alpha, nullptr);
    EXPECT_FLOAT_EQ(color->get_r(), test.expected.x);
    EXPECT_FLOAT_EQ(color->get_g(), test.expected.y);
    EXPECT_FLOAT_EQ(color->get_b(), test.expected.z);
    EXPECT_FLOAT_EQ(alpha->get_value(), test.expected.w);
  }
}

/* Batch 11: a static-texcoord ND_ramp with non-increasing active intervals
 * folds through the same exact NG_ramp chain; the linked-texcoord route still
 * requires increasing intervals. */
TEST(materialx_graph, literal_ramp_folds_reversed_intervals_and_refuses_them_per_pixel)
{
  materialx::Node ramp{"Ramp", "ND_ramp"};
  ramp.vector2_inputs["texcoord"] = make_float2(0.7f, 0.25f);
  ramp.int_inputs = {{"type", 0}, {"interpolation", 0}, {"num_intervals", 3}};
  for (int index = 1; index <= 10; index++) {
    ramp.inputs["interval" + std::to_string(index)] = 1.0f;
    ramp.float4_inputs["color" + std::to_string(index)] = make_float4(9.0f, 9.0f, 9.0f, 9.0f);
  }
  /* intervals 0.5, 0.25, 0.75: gradient1 (0.5 -> 0.25) is reversed and
   * x=0.7 > 0.5 selects color2; gradient2 (0.25 -> 0.75) mixes color2/color3
   * at t = (0.7 - 0.25) / 0.5 = 0.9. */
  ramp.inputs["interval1"] = 0.5f;
  ramp.inputs["interval2"] = 0.25f;
  ramp.inputs["interval3"] = 0.75f;
  ramp.float4_inputs["color1"] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  ramp.float4_inputs["color2"] = make_float4(1.0f, 0.0f, 0.0f, 1.0f);
  ramp.float4_inputs["color3"] = make_float4(0.0f, 1.0f, 0.0f, 0.5f);
  ramp.outputs["out"] = materialx::Type::Color4;
  ASSERT_TRUE(materialx::validate({{ramp}}));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{ramp}}, &graph));
  CombineColorNode *color = nullptr;
  ValueNode *alpha = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color = node->name == "Ramp" ? dynamic_cast<CombineColorNode *>(node) : color;
    alpha = node->name == "Ramp.Alpha" ? dynamic_cast<ValueNode *>(node) : alpha;
  }
  ASSERT_NE(color, nullptr);
  ASSERT_NE(alpha, nullptr);
  const float t = (0.7f - 0.25f) / (0.75f - 0.25f);
  EXPECT_FLOAT_EQ(color->get_r(), 1.0f * (1.0f - t));
  EXPECT_FLOAT_EQ(color->get_g(), 1.0f * t);
  EXPECT_FLOAT_EQ(alpha->get_value(), 1.0f * (1.0f - t) + 0.5f * t);

  materialx::Node uv{"UV", "ND_geompropvalue_vector2"};
  uv.string_inputs["geomprop"] = "st";
  uv.outputs["out"] = materialx::Type::Vector2;
  materialx::Node linked = ramp;
  linked.vector2_inputs.clear();
  linked.links["texcoord"] = {"UV", "out", materialx::Type::Vector2};
  EXPECT_FALSE(materialx::validate({{uv, linked}}));
}

/* Batch 12 (b10x K0/V0): ND_ramp_gradient with a linked x lowers to a
 * per-pixel expansion that matches the literal NG_ramp_gradient fold for every
 * interpolation, interval order and active/inactive interval. */
TEST(materialx_graph, ramp_gradient_linked_x_matches_literal_fold)
{
  struct Case {
    int interpolation, interval_num, num_intervals;
    float i1, i2;
  };
  const Case cases[] = {{0, 1, 2, 0.25f, 0.85f}, {1, 1, 2, 0.25f, 0.85f},
                        {2, 1, 2, 0.25f, 0.85f}, {3, 1, 2, 0.25f, 0.85f},
                        {0, 1, 2, 0.85f, 0.25f}, {1, 1, 2, 0.85f, 0.25f},
                        {1, 1, 2, 0.5f, 0.5f},   {2, 2, 2, 0.25f, 0.85f}};
  for (const Case &c : cases) {
    SCOPED_TRACE(c.interpolation * 100 + c.interval_num * 10 + int(c.i1 > c.i2));
    const auto make_gradient = [&](const bool linked) {
      materialx::Node gradient{"Gradient", "ND_ramp_gradient"};
      if (linked) {
        gradient.links["x"] = {"X", "out", materialx::Type::Float};
      }
      gradient.inputs["interval1"] = c.i1;
      gradient.inputs["interval2"] = c.i2;
      gradient.int_inputs = {{"interpolation", c.interpolation},
                             {"interval_num", c.interval_num},
                             {"num_intervals", c.num_intervals}};
      gradient.float4_inputs = {{"color1", make_float4(0.1f, 0.2f, 0.3f, 1.0f)},
                                {"color2", make_float4(0.9f, 0.6f, 0.3f, 0.5f)},
                                {"prev_color", make_float4(0.5f, 0.4f, 0.7f, 0.25f)}};
      gradient.outputs["out"] = materialx::Type::Color4;
      return gradient;
    };
    materialx::Node x{"X", "ND_geompropvalue_float"};
    x.string_inputs["geomprop"] = "ramp_x";
    x.outputs["out"] = materialx::Type::Float;
    const materialx::Graph linked{{x, make_gradient(true)}};
    ASSERT_TRUE(materialx::validate(linked));
    ShaderGraph dynamic;
    string error;
    ASSERT_TRUE(materialx::lower(linked, &dynamic, &error)) << error;
    ShaderNode *x_node = nullptr;
    CombineColorNode *color = nullptr;
    MathNode *alpha = nullptr;
    for (ShaderNode *node : dynamic.nodes) {
      x_node = node->name == "Gradient.ramp_gradient.x" ? node : x_node;
      color = dynamic_cast<CombineColorNode *>(node) ? dynamic_cast<CombineColorNode *>(node) :
                                                       color;
      alpha = node->name == "Gradient.Alpha" ? dynamic_cast<MathNode *>(node) : alpha;
    }
    ASSERT_NE(x_node, nullptr);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(alpha, nullptr);
    ASSERT_NE(x_node->input("Value1")->link, nullptr);
    for (const float sample : {-0.5f, 0.1f, 0.25f, 0.3f, 0.5f, 0.62f, 0.85f, 0.9f, 2.0f}) {
      SCOPED_TRACE(sample);
      materialx::Node literal_gradient = make_gradient(false);
      literal_gradient.inputs["x"] = sample;
      const materialx::Graph literal{{literal_gradient}};
      if (!materialx::validate(literal)) {
        continue; /* only the refused linear 0/0 case */
      }
      ShaderGraph folded;
      ASSERT_TRUE(materialx::lower(literal, &folded));
      CombineColorNode *expected_color = nullptr;
      ValueNode *expected_alpha = nullptr;
      for (ShaderNode *node : folded.nodes) {
        expected_color = dynamic_cast<CombineColorNode *>(node) ?
                             dynamic_cast<CombineColorNode *>(node) :
                             expected_color;
        expected_alpha = node->name == "Gradient.Alpha" ? dynamic_cast<ValueNode *>(node) :
                                                          expected_alpha;
      }
      ASSERT_NE(expected_color, nullptr);
      ASSERT_NE(expected_alpha, nullptr);
      const auto channel = [&](const char *name, const float literal_value) {
        ShaderInput *input = color->input(name);
        return input->link ? ramp_gradient_evaluate(input->link, x_node, sample) : literal_value;
      };
      EXPECT_NEAR(channel("Red", color->get_r()), expected_color->get_r(), 1e-6f);
      EXPECT_NEAR(channel("Green", color->get_g()), expected_color->get_g(), 1e-6f);
      EXPECT_NEAR(channel("Blue", color->get_b()), expected_color->get_b(), 1e-6f);
      const float alpha_value = alpha->input("Value1")->link ?
                                    ramp_gradient_evaluate(alpha->input("Value1")->link,
                                                           x_node, sample) :
                                    alpha->get_value1();
      EXPECT_NEAR(alpha_value, expected_alpha->get_value(), 1e-6f);
    }
  }
  /* linear with interval1 == interval2 is 0/0 wherever x > interval1: refused. */
  materialx::Node x{"X", "ND_geompropvalue_float"};
  x.string_inputs["geomprop"] = "ramp_x";
  x.outputs["out"] = materialx::Type::Float;
  materialx::Node degenerate{"Gradient", "ND_ramp_gradient"};
  degenerate.links["x"] = {"X", "out", materialx::Type::Float};
  degenerate.inputs = {{"interval1", 0.5f}, {"interval2", 0.5f}};
  degenerate.int_inputs = {{"interpolation", 0}, {"interval_num", 1}, {"num_intervals", 2}};
  degenerate.float4_inputs = {{"color1", make_float4(0.0f)},
                              {"color2", make_float4(1.0f)},
                              {"prev_color", make_float4(0.5f)}};
  degenerate.outputs["out"] = materialx::Type::Color4;
  EXPECT_FALSE(materialx::validate({{x, degenerate}}));
  /* a literal x alongside the link is refused */
  degenerate.inputs = {{"x", 0.1f}, {"interval1", 0.25f}, {"interval2", 0.5f}};
  EXPECT_FALSE(materialx::validate({{x, degenerate}}));
}
CCL_NAMESPACE_END
